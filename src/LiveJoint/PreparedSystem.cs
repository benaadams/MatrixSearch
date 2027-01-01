using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    // Pre-parsed nonzero entry of a tied column image: avoids rescanning hundreds of
    // zero coordinates across slots that share the same orbit map.
    internal readonly struct SparseImageEntry(ushort legDelta, byte a, byte coordA, int coeff)
    {
        internal readonly ushort LegDelta = legDelta;
        internal readonly byte A = a;
        internal readonly byte CoordA = coordA;
        internal readonly int Coeff = coeff;
    }

    // Compact 4-byte pre-shifted entry for small-modulus multi-entry scatter.
    internal readonly struct SmallColEntry(ushort cellA, byte prodId, byte coeffRow)
    {
        internal readonly ushort CellA = cellA;
        internal readonly byte ProdId = prodId;
        internal readonly byte CoeffRow = coeffRow;
    }

    // Per-(map, axis) plan computed once per unique orbit map & axis and reused across all slots.
    internal struct AxisMapPlan
    {
        internal bool Parsed;
        internal int ProdKeyStart;
        internal int ProdKeyCount;
        internal int MaxColEntries;
        internal int MaxLegDelta;
        internal byte Axis0;
        internal byte TwoP1Idx;
        internal bool IsTwoEntrySameAxis;
        internal bool IsTwoEntryUnitSigned;
    }

    // Each signed batch owns one workspace per system until GPU packing and replay finish.
    // Standalone preparations keep independent, exact-sized arrays.
    internal sealed class TiedColumnWorkspace
    {
        internal int[] Terms = new int[4096];
        internal readonly byte[] Rhs = new byte[4096];
        internal int[] Offsets = [];
        internal int[] Axes = [];
        internal readonly int[] Sum = new int[4096];
        private readonly byte[] _sumBytesRaw;
        internal readonly int SumBytesOffset;
        internal readonly ulong[] Cells = new ulong[64];
        internal int[]?[]?[] UniqueMaps = new int[]?[]?[8];
        internal SparseImageEntry[] EntryBuf = new SparseImageEntry[512];
        internal SmallColEntry[] SmallEntryBuf = new SmallColEntry[512];
        internal int[] SlotPairsBuf = new int[1024];
        internal ushort[] Support = new ushort[256];
        internal int[] SlotMapId = new int[64];
        internal int[] EntryStarts = new int[256];
        internal int[] EntryLens = new int[256];
        internal AxisMapPlan[] AxisPlans = new AxisMapPlan[24];
        internal int[] PlanProdKeys = new int[256];
        internal readonly int[] ProdOffs = new int[64];
        internal readonly int[] ProdLens = new int[64];
        internal readonly int[] PackedPairs0 = new int[256];
        internal readonly int[] PackedPairs1Plus = new int[256];
        internal readonly int[] PackedPairs1Minus = new int[256];
        internal readonly int[] MergedSamePlus = new int[512];
        internal readonly int[] MergedSameMinus = new int[512];

        internal TiedColumnWorkspace()
        {
            _sumBytesRaw = GC.AllocateArray<byte>(4096 + 64, pinned: true);
            nint addr = Marshal.UnsafeAddrOfPinnedArrayElement(_sumBytesRaw, 0);
            SumBytesOffset = (int)((64 - ((nuint)addr & 63)) & 63);
        }

        internal Span<byte> SumBytesSpan => _sumBytesRaw.AsSpan(SumBytesOffset, 4096);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal int[] EnsureOffsets(int length)
        {
            if (Offsets.Length != length)
                Offsets = GC.AllocateUninitializedArray<int>(length);
            return Offsets;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal int[] EnsureAxes(int length)
        {
            if (Axes.Length != length)
                Axes = GC.AllocateUninitializedArray<int>(length);
            return Axes;
        }

        internal static T[] EnsureLength<T>(ref T[] array, int needed)
        {
            if (array.Length < needed)
                array = GC.AllocateUninitializedArray<T>(Math.Max(needed, array.Length * 2));
            return array;
        }
    }

    [ThreadStatic]
    private static TiedColumnWorkspace? tlsTiedScratch;

    // One live window owns these buffers until its final pass. Replay always writes
    // new factors into a separate vector. Rotating the axes only changes the columns,
    // so the axis-zero RHS survives a rejected pass and can reuse a verified residual.
    internal sealed class JointResidual(int p)
    {
        private readonly byte[] rhs = GC.AllocateUninitializedArray<byte>(4096);
        private int[]? rhsFactors, residualFactors, residual;
        internal (int Tried, bool Accepted) ShortlistTail;
        internal (int Tried, int[]? Candidate)? ChangedTie;

        internal int[]? For(int[] x, int modulus) =>
            modulus == p && ReferenceEquals(x, residualFactors) ? residual : null;

        internal int[] Compute(int[] x, int modulus)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(modulus, p);
            residual ??= GC.AllocateUninitializedArray<int>(4096);
            FieldResidual(x, p, residual);
            residualFactors = x;
            rhsFactors = null;
            return residual;
        }

        internal byte[] PrepareRhs(int[] x, int modulus, int[]? knownSparseSupport)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(modulus, p);
            ShortlistTail = default;
            ChangedTie = null;
            if (ReferenceEquals(x, rhsFactors))
                return rhs;
            if (For(x, p) is { } verified)
                PrimeFieldSimd.NarrowCanonicalIntsToBytes(verified, rhs);
            else
                FillJointRhs(x, p, knownSparseSupport, rhs);
            rhsFactors = x;
            return rhs;
        }
    }

    private static void FillJointRhs(int[] x, int p, int[]? support, Span<byte> rhs)
    {
        if (support == null)
        {
            FieldResidualBytes(x, p, rhs);
            return;
        }
        rhs.Clear();
        foreach (int h in support)
            rhs[h >> 8] = (byte)(h & 255);
    }

    private const int JointReplayPrefix = 24;
    private const int DefaultJointMaxDistinct = 48;

    internal sealed record JointPrepared(int[] X, int P, int[] Starts, int[] Axes, int[][]? Images,
        int[]?[][]? Blocks, int Cols, int Trials, uint Seed, int[] Offsets, int[] Terms, byte[] Rhs,
        Func<int[], bool>? Accept, int MaxDistinct = DefaultJointMaxDistinct, int ScoreCeiling = int.MaxValue, JointResidual? Residual = null,
        bool CollectChangedTie = false)
    {
        internal int ReplayLimit => Math.Clamp(MaxDistinct, 1, 256);

        // Ordinary replay uses the 48 finalists already returned by CUDA.
        // Preserve the extra slots for the wider signed and tied systems.
        internal int ShortlistSize => Math.Min(Trials, ReplayLimit <= DefaultJointMaxDistinct
            ? DefaultJointMaxDistinct : Math.Min(ReplayLimit + 16, 256));

        // The last column offset delimits the populated prefix of a reusable buffer.
        internal ReadOnlySpan<int> PackedTerms => Offsets.Length == 0 ? [] : Terms.AsSpan(0, Offsets[^1]);
    }

    [SkipLocalsInit]
    internal static JointPrepared PrepareJoint(int[] x, int p, int[] starts, int[] axes, int[][]? images,
        int seed, int trials, int[]?[][]? blocks = null, Func<int[], bool>? accept = null, int maxDistinct = DefaultJointMaxDistinct,
        int[]? knownSparseSupport = null, int scoreCeiling = int.MaxValue, TiedColumnWorkspace? workspace = null,
        JointResidual? residual = null, bool collectChangedTie = false)
    {
        int n = 16 * starts.Length;
        int[] offsets = workspace is not null ? workspace.EnsureOffsets(n + 1) : GC.AllocateUninitializedArray<int>(n + 1);
        offsets[0] = 0;
        byte[] rhs;
        if (residual != null)
            rhs = residual.PrepareRhs(x, p, knownSparseSupport);
        else
        {
            rhs = knownSparseSupport == null && workspace != null ? workspace.Rhs : GC.AllocateUninitializedArray<byte>(4096);
            FillJointRhs(x, p, knownSparseSupport, rhs);
        }

        ReadOnlySpan<int> inverse = PrimeFieldSimd.TryGetInverseTable(p) ?? ComputeInverseTable(p);

        InlineBuf64<ushort> editBuf = default;
        Span<ushort> editable = starts.Length <= 64 ? ((Span<ushort>)editBuf)[..starts.Length] : new ushort[starts.Length];
        int[] terms = TryGetEditableColumns(axes, images, blocks, editable)
            ? BuildJointColumns(x, p, starts, axes, editable, offsets, inverse)
            : BuildTiedColumns(x, p, starts, axes, images, blocks, offsets, inverse, workspace);
        return new(x, p, starts, axes, images, blocks, n, trials, (uint)seed, offsets, terms, rhs, accept, maxDistinct, scoreCeiling, residual, collectChangedTie);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int[] ComputeInverseTable(int p)
    {
        int[] inv = new int[p];
        for (int v = 1; v < p; v++)
            inv[v] = Reciprocal(v, p);
        return inv;
    }

    // A null image changes just the coordinate. An empty one locks it. A nonempty
    // image couples several coordinates and needs the general accumulation path.
    private static bool TryGetEditableColumns(int[] axes, int[][]? images, int[]?[][]? blocks, Span<ushort> editable)
    {
        editable.Fill(ushort.MaxValue);
        if (images == null && blocks == null)
            return true;
        for (int slot = 0; slot < editable.Length; slot++)
        {
            var map = blocks?[slot] ?? images;
            if (map == null)
                continue;
            int axisBase = 16 * axes[slot];
            for (int i = 0; i < 16; i++)
            {
                var image = map[axisBase + i];
                if (image == null)
                    continue;
                if (image.Length > 0)
                    return false;
                editable[slot] &= (ushort)~(1 << i);
            }
        }
        return true;
    }

    [SkipLocalsInit]
    private static int[] BuildJointColumns(int[] x, int p, int[] starts, int[] axes, ReadOnlySpan<ushort> editable,
        int[] offsets, ReadOnlySpan<int> inverse)
    {
        if (PrimeFieldSimd.IsSmallPrime(p) && PrimeFieldSimd.AllInCanonicalRange(x, p))
        {
            var tbl = PrimeFieldSimd.GetSmallTable(p);
            ushort[] mulInv = tbl.MulAndInvPacked;
            ReadOnlySpan<int> xSpan = x;
            int lenSmall = 0;
            for (int k = 0; k < starts.Length; k++)
            {
                int b = starts[k] + 16 * ((axes[k] + 1) % 3);
                int c = starts[k] + 16 * ((axes[k] + 2) % 3);
                int nzB = BitOperations.PopCount(PrimeFieldSimd.NonZeroMask16(xSpan.Slice(b, 16)));
                int nzC = BitOperations.PopCount(PrimeFieldSimd.NonZeroMask16(xSpan.Slice(c, 16)));
                lenSmall += BitOperations.PopCount(editable[k]) * nzB * nzC;
            }
            int[] termsSmall = lenSmall == 0 ? [] : GC.AllocateUninitializedArray<int>(lenSmall);
            InlineBuf256<int> pairsBuf = default;
            Span<int> pairsSmall = pairsBuf;
            int curSmall = 0;
            for (int k = 0; k < starts.Length; k++)
            {
                int axis = axes[k], first = axis == 0 ? 1 : 0, second = axis == 2 ? 1 : 2;
                int shiftFirst = 8 - 4 * first, shiftSecond = 8 - 4 * second;
                var bLeg = xSpan.Slice(starts[k] + (first << 4), 16);
                var cLeg = xSpan.Slice(starts[k] + (second << 4), 16);
                uint maskB = PrimeFieldSimd.NonZeroMask16(bLeg);
                uint maskC = PrimeFieldSimd.NonZeroMask16(cLeg);
                int count = 0;
                if (maskB != 0 && maskC != 0)
                {
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        int bRow = bLeg[j] << 4;
                        int cellJ = j << (shiftFirst + 8);
                        for (uint mc = maskC; mc != 0; mc &= mc - 1)
                        {
                            int l = BitOperations.TrailingZeroCount(mc);
                            int packedVI = mulInv[bRow | cLeg[l]];
                            if (packedVI != 0)
                                pairsSmall[count++] = cellJ | (l << (shiftSecond + 8)) | packedVI;
                        }
                    }
                }
                int axisShift = 16 - 4 * axis;
                ushort editMask = editable[k];
                int kOff = k << 4;
                var pairsSlice = pairsSmall[..count];
                for (int i = 0; i < 16; i++)
                {
                    if ((editMask & (1 << i)) != 0)
                    {
                        if (count > 0)
                        {
                            PrimeFieldSimd.BitwiseOrInt32(pairsSlice, i << axisShift, termsSmall.AsSpan(curSmall, count));
                            curSmall += count;
                        }
                    }
                    offsets[kOff + i + 1] = curSmall;
                }
            }
            if (curSmall < termsSmall.Length)
                Array.Resize(ref termsSmall, curSmall);
            return termsSmall;
        }

        return BuildJointColumnsGeneral(x, p, starts, axes, editable, offsets, inverse);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int[] BuildJointColumnsGeneral(int[] x, int p, int[] starts, int[] axes, ReadOnlySpan<ushort> editable,
        int[] offsets, ReadOnlySpan<int> inverse)
    {
        int length = 0;
        for (int k = 0; k < starts.Length; k++)
        {
            int b = starts[k] + 16 * ((axes[k] + 1) % 3);
            int c = starts[k] + 16 * ((axes[k] + 2) % 3);
            int nzB = 0, nzC = 0;
            for (int j = 0; j < 16; j++)
            {
                if (x[b + j] % p != 0)
                    nzB++;
                if (x[c + j] % p != 0)
                    nzC++;
            }
            length += BitOperations.PopCount(editable[k]) * nzB * nzC;
        }

        // Visit the two fixed axes in tensor index order. Every editable column
        // repeats the same sorted outer product, shifted along the remaining axis.
        int[] terms = new int[length];
        InlineBuf256<int> pairsLBuf = default;
        Span<int> pairs = pairsLBuf;
        int cursor = 0;
        for (int k = 0; k < starts.Length; k++)
        {
            int axis = axes[k], first = axis == 0 ? 1 : 0, second = axis == 2 ? 1 : 2;
            int count = 0;
            for (int j = 0; j < 16; j++)
            {
                int b = Mod(x[starts[k] + 16 * first + j], p);
                if (b == 0)
                    continue;
                for (int l = 0; l < 16; l++)
                {
                    int c = Mod(x[starts[k] + 16 * second + l], p);
                    if (c == 0)
                        continue;
                    int product = b * c % p;
                    int cell = (j << (8 - 4 * first)) | (l << (8 - 4 * second));
                    pairs[count++] = (cell << 8) | (product << 4) | inverse[product];
                }
            }
            for (int i = 0; i < 16; i++)
            {
                if ((editable[k] & (1 << i)) != 0)
                {
                    int shift = i << (16 - 4 * axis);
                    for (int q = 0; q < count; q++)
                        terms[cursor++] = shift | pairs[q];
                }
                offsets[16 * k + i + 1] = cursor;
            }
        }
        return terms;
    }

    // Builds the sorted sparse outer product u_first (x) u_second (mod p) for (baseLeg, axis) once per slot.
    // Each packed int is (cellBC << 4) | val, where cellBC is in exact tensor-address order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int BuildSlotOuterProductSmall(ReadOnlySpan<int> x, ReadOnlySpan<ushort> support, int baseLeg, int axis,
        ReadOnlySpan<byte> mulMod, Span<int> dst)
    {
        int first = axis == 0 ? 1 : 0;
        int second = axis == 2 ? 1 : 2;
        uint maskF = support[baseLeg + first];
        uint maskS = support[baseLeg + second];
        if ((maskF == 0) | (maskS == 0))
            return 0;

        int shiftF = 12 - (first << 2);   // (8 - 4 * first) + 4
        int shiftS = 12 - (second << 2);  // (8 - 4 * second) + 4
        var xF = x.Slice((baseLeg + first) << 4, 16);
        var xS = x.Slice((baseLeg + second) << 4, 16);
        int count = 0;
        for (uint mf = maskF; mf != 0; mf &= mf - 1)
        {
            int j = BitOperations.TrailingZeroCount(mf);
            int fRow = xF[j] << 4;
            int cellJ = j << shiftF;
            for (uint ms = maskS; ms != 0; ms &= ms - 1)
            {
                int l = BitOperations.TrailingZeroCount(ms);
                int prod = mulMod[fRow | xS[l]];
                if (prod != 0)
                    dst[count++] = cellJ | (l << shiftS) | prod;
            }
        }
        return count;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackPairsWithCoeff(ReadOnlySpan<int> rawPairs, int coeff, ushort[] mulInv, Span<int> dst)
    {
        int coeffRow = coeff << 4;
        for (int i = 0; i < rawPairs.Length; i++)
        {
            int pv = rawPairs[i];
            dst[i] = ((pv & ~15) << 4) | mulInv[coeffRow | (pv & 15)];
        }
    }

    // Merges two sorted (cellBC << 4) | val sequences on the same coordinate plane with coeff0 = 1 and coeff1 in {1, p - 1}.
    private static int MergeSameCoordPairs(ReadOnlySpan<int> pairs0, ReadOnlySpan<int> pairs1,
        int coeff1, PrimeFieldSimd.SmallModTable tbl, Span<int> dst)
    {
        ushort[] mulInv = tbl.MulAndInvPacked;
        byte[] mulMod = tbl.MulMod;
        byte[] inv = tbl.Inv;
        int p = tbl.P;
        int c1Row = coeff1 << 4;
        int i0 = 0, i1 = 0, len0 = pairs0.Length, len1 = pairs1.Length, outLen = 0;
        while (i0 < len0 && i1 < len1)
        {
            int pv0 = pairs0[i0];
            int pv1 = pairs1[i1];
            int cell0 = pv0 & ~15;
            int cell1 = pv1 & ~15;
            if (cell0 < cell1)
            {
                int v0 = pv0 & 15;
                dst[outLen++] = (cell0 << 4) | (v0 << 4) | inv[v0];
                i0++;
            }
            else if (cell1 < cell0)
            {
                dst[outLen++] = (cell1 << 4) | mulInv[c1Row | (pv1 & 15)];
                i1++;
            }
            else
            {
                int v = (pv0 & 15) + mulMod[c1Row | (pv1 & 15)];
                if (v >= p)
                    v -= p;
                if (v != 0)
                    dst[outLen++] = (cell0 << 4) | (v << 4) | inv[v];
                i0++;
                i1++;
            }
        }
        while (i0 < len0)
        {
            int pv0 = pairs0[i0++];
            int v0 = pv0 & 15;
            dst[outLen++] = ((pv0 & ~15) << 4) | (v0 << 4) | inv[v0];
        }
        while (i1 < len1)
        {
            int pv1 = pairs1[i1++];
            dst[outLen++] = ((pv1 & ~15) << 4) | mulInv[c1Row | (pv1 & 15)];
        }
        return outLen;
    }

    // Emits a 2-entry same-axis column with arbitrary coefficients via zero-scratch 2-way sorted merge.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int EmitTwoEntrySameAxisSmall(
        ReadOnlySpan<int> pairs0, int coord0, int coeff0,
        ReadOnlySpan<int> pairs1, int coord1, int coeff1,
        int axis, PrimeFieldSimd.SmallModTable tbl, Span<int> terms, int cursor)
    {
        ushort[] mulInv = tbl.MulAndInvPacked;
        int shiftA = 8 - (axis << 2);
        int c0Row = coeff0 << 4;
        int c1Row = coeff1 << 4;

        if (axis == 0 && coord0 != coord1)
        {
            // Disjoint 256-cell planes along mode 0: emit lower plane then higher plane directly.
            if (coord0 < coord1)
            {
                int hi0 = coord0 << 16;
                for (int i = 0; i < pairs0.Length; i++)
                {
                    int pv = pairs0[i];
                    terms[cursor++] = hi0 | ((pv & ~15) << 4) | mulInv[c0Row | (pv & 15)];
                }
                int hi1 = coord1 << 16;
                for (int i = 0; i < pairs1.Length; i++)
                {
                    int pv = pairs1[i];
                    terms[cursor++] = hi1 | ((pv & ~15) << 4) | mulInv[c1Row | (pv & 15)];
                }
            }
            else
            {
                int hi1 = coord1 << 16;
                for (int i = 0; i < pairs1.Length; i++)
                {
                    int pv = pairs1[i];
                    terms[cursor++] = hi1 | ((pv & ~15) << 4) | mulInv[c1Row | (pv & 15)];
                }
                int hi0 = coord0 << 16;
                for (int i = 0; i < pairs0.Length; i++)
                {
                    int pv = pairs0[i];
                    terms[cursor++] = hi0 | ((pv & ~15) << 4) | mulInv[c0Row | (pv & 15)];
                }
            }
            return cursor;
        }

        int i0 = 0, i1 = 0;
        int len0 = pairs0.Length, len1 = pairs1.Length;
        int a0Bits = coord0 << shiftA;
        int a1Bits = coord1 << shiftA;

        if (coord0 == coord1)
        {
            // Overlapping plane: 2-way merge summing colliding cellBC values mod p.
            byte[] mulMod = tbl.MulMod;
            byte[] inv = tbl.Inv;
            int p = tbl.P;
            int aShift = a0Bits << 8;
            while (i0 < len0 && i1 < len1)
            {
                int pv0 = pairs0[i0];
                int pv1 = pairs1[i1];
                int cell0 = pv0 >> 4;
                int cell1 = pv1 >> 4;
                if (cell0 < cell1)
                {
                    terms[cursor++] = aShift | (cell0 << 8) | mulInv[c0Row | (pv0 & 15)];
                    i0++;
                }
                else if (cell1 < cell0)
                {
                    terms[cursor++] = aShift | (cell1 << 8) | mulInv[c1Row | (pv1 & 15)];
                    i1++;
                }
                else
                {
                    int v = mulMod[c0Row | (pv0 & 15)] + mulMod[c1Row | (pv1 & 15)];
                    if (v >= p)
                        v -= p;
                    if (v != 0)
                        terms[cursor++] = aShift | (cell0 << 8) | (v << 4) | inv[v];
                    i0++;
                    i1++;
                }
            }
            while (i0 < len0)
            {
                int pv0 = pairs0[i0++];
                terms[cursor++] = aShift | ((pv0 & ~15) << 4) | mulInv[c0Row | (pv0 & 15)];
            }
            while (i1 < len1)
            {
                int pv1 = pairs1[i1++];
                terms[cursor++] = aShift | ((pv1 & ~15) << 4) | mulInv[c1Row | (pv1 & 15)];
            }
            return cursor;
        }

        // Disjoint slices on axis 1 or 2: both sequences are strictly increasing in full tensor id.
        while (i0 < len0 && i1 < len1)
        {
            int pv0 = pairs0[i0];
            int pv1 = pairs1[i1];
            int id0 = a0Bits | (pv0 >> 4);
            int id1 = a1Bits | (pv1 >> 4);
            if (id0 < id1)
            {
                terms[cursor++] = (id0 << 8) | mulInv[c0Row | (pv0 & 15)];
                i0++;
            }
            else
            {
                terms[cursor++] = (id1 << 8) | mulInv[c1Row | (pv1 & 15)];
                i1++;
            }
        }
        while (i0 < len0)
        {
            int pv0 = pairs0[i0++];
            terms[cursor++] = ((a0Bits | (pv0 >> 4)) << 8) | mulInv[c0Row | (pv0 & 15)];
        }
        while (i1 < len1)
        {
            int pv1 = pairs1[i1++];
            terms[cursor++] = ((a1Bits | (pv1 >> 4)) << 8) | mulInv[c1Row | (pv1 & 15)];
        }
        return cursor;
    }

    // Emit the outer product of the fixed legs for each nonzero image entry (general modulus fallback).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ulong AccumulateSparseEntriesGeneral(ReadOnlySpan<int> x, ReadOnlySpan<ushort> support, int startLeg,
        ReadOnlySpan<SparseImageEntry> entries, Span<int> sum, Span<ulong> cells)
    {
        ulong groups = 0;
        for (int e = 0; e < entries.Length; e++)
        {
            var entry = entries[e];
            int a = entry.A;
            int b = a == 2 ? 0 : a + 1;
            int c = b == 2 ? 0 : b + 1;
            int baseLeg = startLeg + entry.LegDelta;
            uint supportB = support[baseLeg + b];
            uint supportC = support[baseLeg + c];
            if ((supportB == 0) | (supportC == 0))
                continue;

            int cellA = entry.CoordA << (8 - (a << 2));
            int shiftB = 8 - (b << 2);
            int shiftC = 8 - (c << 2);
            int coeff = entry.Coeff;
            var xB = x.Slice((baseLeg + b) << 4, 16);
            var xC = x.Slice((baseLeg + c) << 4, 16);

            for (uint bv = supportB; bv != 0; bv &= bv - 1)
            {
                int v = BitOperations.TrailingZeroCount(bv);
                int cellAB = cellA | (v << shiftB);
                int factor = coeff * xB[v];
                for (uint cw = supportC; cw != 0; cw &= cw - 1)
                {
                    int w = BitOperations.TrailingZeroCount(cw);
                    int id = cellAB | (w << shiftC);
                    sum[id] += factor * xC[w];
                    int grp = id >> 6;
                    groups |= 1UL << grp;
                    cells[grp] |= 1UL << (id & 63);
                }
            }
        }
        return groups;
    }

    private static void ParseImageColumn(int[]? image, int col, int p, ref SparseImageEntry[] buf, ref int bufCount,
        out int entryStart, out int entryLen)
    {
        entryStart = bufCount;
        if (image == null)
        {
            if (bufCount + 1 > buf.Length)
                Array.Resize(ref buf, Math.Max(bufCount + 1, buf.Length * 2));
            int leg = col >> 4;
            int a = leg % 3;
            buf[bufCount++] = new((ushort)(leg - a), (byte)a, (byte)(col & 15), 1);
            entryLen = 1;
            return;
        }
        if (image.Length == 0)
        {
            entryLen = 0;
            return;
        }

        ReadOnlySpan<int> imgSpan = image;
        int imgLen = imgSpan.Length;
        int fullLegs = imgLen >> 4;
        for (int leg = 0; leg < fullLegs; leg++)
        {
            uint mask = PrimeFieldSimd.AnyNonZeroMask16(imgSpan.Slice(leg << 4, 16));
            if (mask == 0)
                continue;
            int a = leg % 3;
            ushort legDelta = (ushort)(leg - a);
            for (; mask != 0; mask &= mask - 1)
            {
                int coord = BitOperations.TrailingZeroCount(mask);
                int coeff = imgSpan[(leg << 4) + coord];
                if ((uint)coeff >= (uint)p)
                {
                    coeff = Mod(coeff, p);
                    if (coeff == 0)
                        continue;
                }
                if (bufCount + 1 > buf.Length)
                    Array.Resize(ref buf, Math.Max(bufCount + 1, buf.Length * 2));
                buf[bufCount++] = new(legDelta, (byte)a, (byte)coord, coeff);
            }
        }
        for (int i = fullLegs << 4; i < imgLen; i++)
        {
            int coeff = imgSpan[i];
            if (coeff == 0)
                continue;
            if ((uint)coeff >= (uint)p)
            {
                coeff = Mod(coeff, p);
                if (coeff == 0)
                    continue;
            }
            int leg = i >> 4;
            int a = leg % 3;
            if (bufCount + 1 > buf.Length)
                Array.Resize(ref buf, Math.Max(bufCount + 1, buf.Length * 2));
            buf[bufCount++] = new((ushort)(leg - a), (byte)a, (byte)(i & 15), coeff);
        }
        entryLen = bufCount - entryStart;
    }

    [SkipLocalsInit]
    private static int[] BuildTiedColumns(int[] x, int p, int[] starts, int[] axes, int[][]? images,
        int[]?[][]? blocks, int[] offsets, ReadOnlySpan<int> inverse, TiedColumnWorkspace? workspace)
    {
        var scratch = workspace ?? (tlsTiedScratch ??= new TiedColumnWorkspace());

        // Every image of a tied variable reuses two of these leg supports.
        ReadOnlySpan<int> xSpan = x;
        int legCount = x.Length >> 4;
        ushort[] supportArr = TiedColumnWorkspace.EnsureLength(ref scratch.Support, legCount);
        Span<ushort> support = supportArr.AsSpan(0, legCount);
        for (int leg = 0; leg < legCount; leg++)
            support[leg] = (ushort)PrimeFieldSimd.AnyNonZeroMask16(xSpan.Slice(leg << 4, 16));

        // Validate slot starts and axes before touching reusable TLS scratch state.
        int slotCount = starts.Length;
        for (int slot = 0; slot < slotCount; slot++)
        {
            if (starts[slot] < 0 || (starts[slot] & 15) != 0 || (uint)axes[slot] >= 3u)
                throw new IndexOutOfRangeException();
        }

        // Deduplicate identical orbit maps across slots (e.g., all 23 H2 slots or all 7 SkewS3 blocks).
        int[] slotMapId = TiedColumnWorkspace.EnsureLength(ref scratch.SlotMapId, slotCount);
        int[]?[]?[] uniqueMaps = scratch.UniqueMaps;
        int mapCount = 0;
        for (int slot = 0; slot < slotCount; slot++)
        {
            int[]?[]? map = blocks?[slot] ?? images;
            int found = -1;
            for (int m = 0; m < mapCount; m++)
                if (ReferenceEquals(uniqueMaps[m], map))
                {
                    found = m;
                    break;
                }
            if (found < 0)
            {
                if (mapCount == uniqueMaps.Length)
                {
                    Array.Resize(ref uniqueMaps, uniqueMaps.Length * 2);
                    scratch.UniqueMaps = uniqueMaps;
                }
                found = mapCount;
                uniqueMaps[mapCount++] = map;
            }
            slotMapId[slot] = found;
        }

        // One AxisMapPlan per (uniqueMap, axis): parses columns and builds unique product keys ONCE per axis.
        int totalMapAxes = mapCount * 3;
        int totalMapCols = mapCount * 48;
        int[] entryStarts = TiedColumnWorkspace.EnsureLength(ref scratch.EntryStarts, totalMapCols);
        int[] entryLens = TiedColumnWorkspace.EnsureLength(ref scratch.EntryLens, totalMapCols);
        AxisMapPlan[] axisPlans = TiedColumnWorkspace.EnsureLength(ref scratch.AxisPlans, totalMapAxes);
        for (int ma = 0; ma < totalMapAxes; ma++)
            axisPlans[ma].Parsed = false;

        int entryCount = 0;
        int planProdKeyCount = 0;
        int cursor = 0;
        int[] terms = scratch.Terms;
        bool fastSmall = PrimeFieldSimd.IsSmallPrime(p) && PrimeFieldSimd.AllInCanonicalRange(x, p);
        var smallTbl = fastSmall ? PrimeFieldSimd.GetSmallTable(p) : null;

        for (int slot = 0; slot < slotCount; slot++)
        {
            int startLeg = starts[slot] >> 4;
            int axis = axes[slot];
            int mapId = slotMapId[slot];
            int mapAxis = mapId * 3 + axis;
            int mapColBase = mapAxis << 4;
            int slotColBase = slot << 4;

            if (!axisPlans[mapAxis].Parsed)
                BuildAxisMapPlan(uniqueMaps[mapId], axis << 4, mapColBase, p, fastSmall,
                    scratch, entryStarts, entryLens, ref entryCount, ref planProdKeyCount, ref axisPlans[mapAxis]);

            ref readonly var plan = ref axisPlans[mapAxis];
            if (plan.MaxLegDelta >= 0 && ((uint)startLeg >= (uint)legCount || startLeg + plan.MaxLegDelta + 2 >= legCount))
            {
                scratch.UniqueMaps.AsSpan(0, mapCount).Clear();
                throw new IndexOutOfRangeException();
            }
            if (smallTbl is not null)
            {
                if (plan.IsTwoEntrySameAxis)
                {
                    cursor = EmitSignedSlotSmall(xSpan, support, startLeg, mapColBase, slotColBase,
                        in plan, smallTbl, scratch, offsets, ref terms, cursor);
                }
                else if (plan.ProdKeyCount <= 64)
                {
                    cursor = plan.MaxColEntries * (p - 1) <= 255
                        ? EmitMultiEntrySlotByteSmall(xSpan, support, startLeg, mapColBase, slotColBase,
                            in plan, smallTbl, scratch, offsets, ref terms, cursor)
                        : EmitMultiEntrySlotIntSmall(xSpan, support, startLeg, mapColBase, slotColBase,
                            in plan, smallTbl, scratch, offsets, ref terms, cursor);
                }
                else
                {
                    cursor = EmitTiedSlotGeneral(xSpan, support, startLeg, mapColBase, slotColBase, p,
                        scratch.EntryBuf, entryStarts, entryLens, smallTbl.InvInt, scratch, offsets, ref terms, cursor);
                }
            }
            else
            {
                cursor = EmitTiedSlotGeneral(xSpan, support, startLeg, mapColBase, slotColBase, p,
                    scratch.EntryBuf, entryStarts, entryLens, inverse, scratch, offsets, ref terms, cursor);
            }
        }
        scratch.Terms = terms;
        scratch.UniqueMaps.AsSpan(0, mapCount).Clear();
        if (workspace == null)
            return terms.AsSpan(0, cursor).ToArray();
        return terms;
    }

    // Parses all 16 columns of one (map, axis) once, deduplicates its (legDelta, a) product keys,
    // classifies 2-entry signed maps, and fills compact 4-byte SmallColEntry records.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void BuildAxisMapPlan(int[]?[]? map, int axisBase, int mapColBase, int p, bool fastSmall,
        TiedColumnWorkspace scratch, int[] entryStarts, int[] entryLens,
        ref int entryCount, ref int planProdKeyCount, ref AxisMapPlan plan)
    {
        var entryBuf = scratch.EntryBuf;
        int maxLegDelta = -1;
        for (int c = 0; c < 16; c++)
        {
            int col = axisBase + c;
            ParseImageColumn(map?[col], col, p, ref entryBuf, ref entryCount, out int eStart, out int eLen);
            entryStarts[mapColBase + c] = eStart;
            entryLens[mapColBase + c] = eLen;
            for (int e = 0; e < eLen; e++)
            {
                int ld = entryBuf[eStart + e].LegDelta;
                if (ld > maxLegDelta)
                    maxLegDelta = ld;
            }
        }
        scratch.EntryBuf = entryBuf;

        plan.Parsed = true;
        plan.ProdKeyStart = planProdKeyCount;
        plan.ProdKeyCount = 0;
        plan.MaxColEntries = 0;
        plan.MaxLegDelta = maxLegDelta;
        plan.IsTwoEntrySameAxis = false;
        plan.IsTwoEntryUnitSigned = false;
        plan.Axis0 = 0;
        plan.TwoP1Idx = 0;

        if (!fastSmall)
            return;

        if (scratch.SmallEntryBuf.Length < entryCount)
            Array.Resize(ref scratch.SmallEntryBuf, Math.Max(entryCount, scratch.SmallEntryBuf.Length * 2));
        var smallEntryBuf = scratch.SmallEntryBuf;
        int[] planProdKeys = scratch.PlanProdKeys;

        int keyBase = planProdKeyCount;
        int uniqueProds = 0;
        int maxColEntries = 0;
        bool allTwoSameAxis = true;
        bool allUnitSigned = true;
        int twoKey0 = -1, twoKey1 = -1;
        int pMinus1 = p - 1;

        for (int c = 0; c < 16; c++)
        {
            int mc = mapColBase + c;
            int eStart = entryStarts[mc];
            int eLen = entryLens[mc];
            if (eLen > maxColEntries)
                maxColEntries = eLen;

            if (eLen != 2)
            {
                allTwoSameAxis = false;
            }
            else
            {
                var e0 = entryBuf[eStart];
                var e1 = entryBuf[eStart + 1];
                int k0 = (e0.LegDelta << 2) | e0.A;
                int k1 = (e1.LegDelta << 2) | e1.A;
                if (e0.A != e1.A)
                    allTwoSameAxis = false;
                else if (twoKey0 < 0)
                {
                    twoKey0 = k0;
                    twoKey1 = k1;
                }
                else if (k0 != twoKey0 || k1 != twoKey1)
                    allTwoSameAxis = false;
                if (e0.Coeff != 1 || (e1.Coeff != 1 && e1.Coeff != pMinus1))
                    allUnitSigned = false;
            }

            if (uniqueProds <= 64)
            {
                for (int e = 0; e < eLen; e++)
                {
                    var ent = entryBuf[eStart + e];
                    int key = (ent.LegDelta << 2) | ent.A;
                    int found = -1;
                    for (int u = 0; u < uniqueProds; u++)
                        if (planProdKeys[keyBase + u] == key)
                        {
                            found = u;
                            break;
                        }
                    if (found < 0)
                    {
                        if (uniqueProds < 64)
                        {
                            if (keyBase + uniqueProds >= planProdKeys.Length)
                            {
                                Array.Resize(ref planProdKeys, Math.Max(planProdKeys.Length * 2, keyBase + uniqueProds + 1));
                                scratch.PlanProdKeys = planProdKeys;
                            }
                            found = uniqueProds;
                            planProdKeys[keyBase + uniqueProds] = key;
                            uniqueProds++;
                        }
                        else
                        {
                            uniqueProds = 65;
                            break;
                        }
                    }
                    ushort cellA = (ushort)(ent.CoordA << (8 - (ent.A << 2)));
                    smallEntryBuf[eStart + e] = new(cellA, (byte)found, (byte)(ent.Coeff << 4));
                }
            }
        }

        planProdKeyCount = uniqueProds <= 64 ? keyBase + uniqueProds : keyBase;
        plan.ProdKeyCount = uniqueProds;
        plan.MaxColEntries = maxColEntries;
        if (allTwoSameAxis && uniqueProds <= 2 && twoKey0 >= 0)
        {
            plan.IsTwoEntrySameAxis = true;
            plan.IsTwoEntryUnitSigned = allUnitSigned;
            plan.Axis0 = (byte)(twoKey0 & 3);
            plan.TwoP1Idx = (byte)(uniqueProds == 2 ? 1 : 0);
        }
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int EmitSignedSlotSmall(ReadOnlySpan<int> xSpan, ReadOnlySpan<ushort> support,
        int startLeg, int mapColBase, int slotColBase, in AxisMapPlan plan,
        PrimeFieldSimd.SmallModTable smallTbl, TiedColumnWorkspace scratch,
        int[] offsets, ref int[] terms, int cursor)
    {
        byte[] smallMulMod = smallTbl.MulMod;
        int[] planProdKeys = scratch.PlanProdKeys;
        int[] slotPairsBuf = scratch.SlotPairsBuf;
        int key0 = planProdKeys[plan.ProdKeyStart];
        int len0 = BuildSlotOuterProductSmall(xSpan, support, startLeg + (key0 >> 2), key0 & 3,
            smallMulMod, slotPairsBuf.AsSpan(0, 256));
        int len1;
        int p1Off;
        if (plan.TwoP1Idx == 1)
        {
            int key1 = planProdKeys[plan.ProdKeyStart + 1];
            p1Off = len0;
            len1 = BuildSlotOuterProductSmall(xSpan, support, startLeg + (key1 >> 2), key1 & 3,
                smallMulMod, slotPairsBuf.AsSpan(p1Off, 256));
        }
        else
        {
            p1Off = 0;
            len1 = len0;
        }

        int maxPerSlot = 16 * (len0 + len1);
        if (terms.Length - cursor < maxPerSlot)
        {
            int nextLen = Math.Max(terms.Length * 2, cursor + maxPerSlot);
            int[] larger = GC.AllocateUninitializedArray<int>(nextLen);
            terms.AsSpan(0, cursor).CopyTo(larger);
            terms = larger;
        }

        var p0Span = slotPairsBuf.AsSpan(0, len0);
        var p1Span = slotPairsBuf.AsSpan(p1Off, len1);
        var entryBuf = scratch.EntryBuf;
        var entryStarts = scratch.EntryStarts;
        int axis0 = plan.Axis0;

        if (!plan.IsTwoEntryUnitSigned)
        {
            for (int c = 0; c < 16; c++)
            {
                int eStart = entryStarts[mapColBase + c];
                var e0 = entryBuf[eStart];
                var e1 = entryBuf[eStart + 1];
                cursor = EmitTwoEntrySameAxisSmall(p0Span, e0.CoordA, e0.Coeff, p1Span, e1.CoordA, e1.Coeff,
                    axis0, smallTbl, terms, cursor);
                offsets[slotColBase + c + 1] = cursor;
            }
            return cursor;
        }

        int pMinus1 = smallTbl.P - 1;
        ushort[] smallMulInv = smallTbl.MulAndInvPacked;
        var p0Packed = scratch.PackedPairs0.AsSpan(0, len0);
        PackPairsWithCoeff(p0Span, 1, smallMulInv, p0Packed);
        Span<int> p1Plus = scratch.PackedPairs1Plus.AsSpan(0, len1);
        Span<int> p1Minus = scratch.PackedPairs1Minus.AsSpan(0, len1);
        bool hasPlus = false, hasMinus = false;
        int mergedPlusLen = -1, mergedMinusLen = -1;
        int axisShift = 16 - (axis0 << 2);

        for (int c = 0; c < 16; c++)
        {
            int eStart = entryStarts[mapColBase + c];
            var e0 = entryBuf[eStart];
            var e1 = entryBuf[eStart + 1];
            bool isPlus = e1.Coeff == 1;
            int coord0 = e0.CoordA;
            int coord1 = e1.CoordA;
            if (coord0 == coord1)
            {
                int[] mergedArr;
                int mLen;
                if (isPlus)
                {
                    if (mergedPlusLen < 0)
                        mergedPlusLen = MergeSameCoordPairs(p0Span, p1Span, 1, smallTbl, scratch.MergedSamePlus);
                    mergedArr = scratch.MergedSamePlus;
                    mLen = mergedPlusLen;
                }
                else
                {
                    if (mergedMinusLen < 0)
                        mergedMinusLen = MergeSameCoordPairs(p0Span, p1Span, pMinus1, smallTbl, scratch.MergedSameMinus);
                    mergedArr = scratch.MergedSameMinus;
                    mLen = mergedMinusLen;
                }
                if (mLen > 0)
                {
                    PrimeFieldSimd.BitwiseOrInt32(mergedArr.AsSpan(0, mLen), coord0 << axisShift, terms.AsSpan(cursor, mLen));
                    cursor += mLen;
                }
            }
            else
            {
                ReadOnlySpan<int> p1Active;
                if (isPlus)
                {
                    if (!hasPlus)
                    {
                        PackPairsWithCoeff(p1Span, 1, smallMulInv, p1Plus);
                        hasPlus = true;
                    }
                    p1Active = p1Plus;
                }
                else
                {
                    if (!hasMinus)
                    {
                        PackPairsWithCoeff(p1Span, pMinus1, smallMulInv, p1Minus);
                        hasMinus = true;
                    }
                    p1Active = p1Minus;
                }

                if (axis0 == 0)
                {
                    int hi0 = coord0 << 16;
                    int hi1 = coord1 << 16;
                    if (coord0 < coord1)
                    {
                        if (len0 > 0)
                        {
                            PrimeFieldSimd.BitwiseOrInt32(p0Packed, hi0, terms.AsSpan(cursor, len0));
                            cursor += len0;
                        }
                        if (len1 > 0)
                        {
                            PrimeFieldSimd.BitwiseOrInt32(p1Active, hi1, terms.AsSpan(cursor, len1));
                            cursor += len1;
                        }
                    }
                    else
                    {
                        if (len1 > 0)
                        {
                            PrimeFieldSimd.BitwiseOrInt32(p1Active, hi1, terms.AsSpan(cursor, len1));
                            cursor += len1;
                        }
                        if (len0 > 0)
                        {
                            PrimeFieldSimd.BitwiseOrInt32(p0Packed, hi0, terms.AsSpan(cursor, len0));
                            cursor += len0;
                        }
                    }
                }
                else
                {
                    int a0Shift = coord0 << axisShift;
                    int a1Shift = coord1 << axisShift;
                    int i0 = 0, i1 = 0;
                    while (i0 < len0 && i1 < len1)
                    {
                        int v0 = a0Shift | p0Packed[i0];
                        int v1 = a1Shift | p1Active[i1];
                        if (v0 < v1)
                        {
                            terms[cursor++] = v0;
                            i0++;
                        }
                        else
                        {
                            terms[cursor++] = v1;
                            i1++;
                        }
                    }
                    while (i0 < len0)
                        terms[cursor++] = a0Shift | p0Packed[i0++];
                    while (i1 < len1)
                        terms[cursor++] = a1Shift | p1Active[i1++];
                }
            }
            offsets[slotColBase + c + 1] = cursor;
        }
        return cursor;
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int EmitMultiEntrySlotByteSmall(ReadOnlySpan<int> xSpan, ReadOnlySpan<ushort> support,
        int startLeg, int mapColBase, int slotColBase, in AxisMapPlan plan,
        PrimeFieldSimd.SmallModTable smallTbl, TiedColumnWorkspace scratch,
        int[] offsets, ref int[] terms, int cursor)
    {
        byte[] smallMulMod = smallTbl.MulMod;
        ushort[] smallModInv = smallTbl.ModAndInvPacked;
        Span<byte> sumBytes = scratch.SumBytesSpan;
        if (sumBytes.Length < 4096 || smallMulMod.Length < 256 || smallModInv.Length < 256)
            return cursor;

        // Build each unique (legDelta, a) outer product ONCE for this slot directly from the cached axis plan.
        int[] planProdKeys = scratch.PlanProdKeys;
        int[] slotPairsBuf = scratch.SlotPairsBuf;
        int[] prodOffs = scratch.ProdOffs;
        int[] prodLens = scratch.ProdLens;
        int uniqueProds = plan.ProdKeyCount;
        int keyBase = plan.ProdKeyStart;
        int slotPairsUsed = 0;
        for (int u = 0; u < uniqueProds; u++)
        {
            if (slotPairsUsed + 256 > slotPairsBuf.Length)
            {
                Array.Resize(ref slotPairsBuf, slotPairsBuf.Length * 2);
                scratch.SlotPairsBuf = slotPairsBuf;
            }
            int key = planProdKeys[keyBase + u];
            int cnt = BuildSlotOuterProductSmall(xSpan, support, startLeg + (key >> 2), key & 3,
                smallMulMod, slotPairsBuf.AsSpan(slotPairsUsed, 256));
            prodOffs[u] = slotPairsUsed;
            prodLens[u] = cnt;
            slotPairsUsed += cnt;
        }

        var smallEntryBuf = scratch.SmallEntryBuf;
        var entryStarts = scratch.EntryStarts;
        var entryLens = scratch.EntryLens;

        for (int c = 0; c < 16; c++)
        {
            int mc = mapColBase + c;
            int eStart = entryStarts[mc];
            int eLen = entryLens[mc];
            if (eLen == 0)
            {
                offsets[slotColBase + c + 1] = cursor;
                continue;
            }

            if (terms.Length - cursor < 4096)
            {
                int[] larger = GC.AllocateUninitializedArray<int>(terms.Length * 2);
                terms.AsSpan(0, cursor).CopyTo(larger);
                terms = larger;
            }

            ulong groups = 0;
            var colEntries = smallEntryBuf.AsSpan(eStart, eLen);
            for (int e = 0; e < colEntries.Length; e++)
            {
                var ent = colEntries[e];
                int pid = ent.ProdId;
                int pLen = prodLens[pid];
                if (pLen == 0)
                    continue;
                var pSpan = slotPairsBuf.AsSpan(prodOffs[pid], pLen);
                int cellA = ent.CellA;
                int coeffRow = ent.CoeffRow;
                for (int q = 0; q < pSpan.Length; q++)
                {
                    int pv = pSpan[q];
                    int id = (cellA | (pv >> 4)) & 4095;
                    sumBytes[id] = (byte)(sumBytes[id] + smallMulMod[(coeffRow | (pv & 15)) & 255]);
                    groups |= 1UL << (id >> 6);
                }
            }

            cursor = GatherGroupsByteSmall(sumBytes, groups, smallModInv, terms, cursor);
            offsets[slotColBase + c + 1] = cursor;
        }
        return cursor;
    }

    // Extracts nonzero cells from each touched 64-byte aligned cache line of sumBytes via wide SIMD
    // (eliminating the cells[64] bitmap writes during scatter) and clears each line in one vector store.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GatherGroupsByteSmall(Span<byte> sumBytes, ulong groups, ushort[] smallModInv, int[] terms, int cursor)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var zero = Vector512<byte>.Zero;
            for (; groups != 0; groups &= groups - 1)
            {
                int group = BitOperations.TrailingZeroCount(groups);
                int baseId = group << 6;
                var line = sumBytes.Slice(baseId, 64);
                var v = Vector512.Create<byte>(line);
                ulong bits = ~Vector512.Equals(v, zero).ExtractMostSignificantBits();
                while (bits != 0)
                {
                    int id = (baseId + BitOperations.TrailingZeroCount(bits)) & 4095;
                    int packed = smallModInv[sumBytes[id]];
                    terms[cursor] = (id << 8) | packed;
                    cursor += packed != 0 ? 1 : 0;
                    bits &= bits - 1;
                }
                zero.CopyTo(line);
            }
            return cursor;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var zero = Vector256<byte>.Zero;
            for (; groups != 0; groups &= groups - 1)
            {
                int group = BitOperations.TrailingZeroCount(groups);
                int baseId = group << 6;
                var line = sumBytes.Slice(baseId, 64);
                uint lo = ~Vector256.Equals(Vector256.Create<byte>(line), zero).ExtractMostSignificantBits();
                uint hi = ~Vector256.Equals(Vector256.Create<byte>(line[32..]), zero).ExtractMostSignificantBits();
                ulong bits = lo | ((ulong)hi << 32);
                while (bits != 0)
                {
                    int id = (baseId + BitOperations.TrailingZeroCount(bits)) & 4095;
                    int packed = smallModInv[sumBytes[id]];
                    terms[cursor] = (id << 8) | packed;
                    cursor += packed != 0 ? 1 : 0;
                    bits &= bits - 1;
                }
                zero.CopyTo(line);
                zero.CopyTo(line[32..]);
            }
            return cursor;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var zero = Vector128<byte>.Zero;
            for (; groups != 0; groups &= groups - 1)
            {
                int group = BitOperations.TrailingZeroCount(groups);
                int baseId = group << 6;
                var line = sumBytes.Slice(baseId, 64);
                ulong m0 = (~Vector128.Equals(Vector128.Create<byte>(line), zero).ExtractMostSignificantBits()) & 0xFFFFu;
                ulong m1 = (~Vector128.Equals(Vector128.Create<byte>(line[16..]), zero).ExtractMostSignificantBits()) & 0xFFFFu;
                ulong m2 = (~Vector128.Equals(Vector128.Create<byte>(line[32..]), zero).ExtractMostSignificantBits()) & 0xFFFFu;
                ulong m3 = (~Vector128.Equals(Vector128.Create<byte>(line[48..]), zero).ExtractMostSignificantBits()) & 0xFFFFu;
                ulong bits = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
                while (bits != 0)
                {
                    int id = (baseId + BitOperations.TrailingZeroCount(bits)) & 4095;
                    int packed = smallModInv[sumBytes[id]];
                    terms[cursor] = (id << 8) | packed;
                    cursor += packed != 0 ? 1 : 0;
                    bits &= bits - 1;
                }
                zero.CopyTo(line);
                zero.CopyTo(line[16..]);
                zero.CopyTo(line[32..]);
                zero.CopyTo(line[48..]);
            }
            return cursor;
        }
        for (; groups != 0; groups &= groups - 1)
        {
            int group = BitOperations.TrailingZeroCount(groups);
            int baseId = group << 6;
            var words = MemoryMarshal.Cast<byte, ulong>(sumBytes.Slice(baseId, 64));
            for (int w = 0; w < 8; w++)
            {
                ulong word = words[w];
                if (word == 0)
                    continue;
                words[w] = 0;
                int wordBase = baseId + (w << 3);
                for (int b = 0; b < 8; b++)
                {
                    int raw = (int)((word >> (b << 3)) & 0xFF);
                    if (raw == 0)
                        continue;
                    int packed = smallModInv[raw];
                    if (packed != 0)
                        terms[cursor++] = ((wordBase + b) << 8) | packed;
                }
            }
        }
        return cursor;
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int EmitMultiEntrySlotIntSmall(ReadOnlySpan<int> xSpan, ReadOnlySpan<ushort> support,
        int startLeg, int mapColBase, int slotColBase, in AxisMapPlan plan,
        PrimeFieldSimd.SmallModTable smallTbl, TiedColumnWorkspace scratch,
        int[] offsets, ref int[] terms, int cursor)
    {
        int[] sum = scratch.Sum;
        ulong[] cells = scratch.Cells;
        int[] planProdKeys = scratch.PlanProdKeys;
        int[] slotPairsBuf = scratch.SlotPairsBuf;
        int[] prodOffs = scratch.ProdOffs;
        int[] prodLens = scratch.ProdLens;
        byte[] smallMulMod = smallTbl.MulMod;
        byte[] smallModP = smallTbl.ModP;
        byte[] smallInv = smallTbl.Inv;

        int uniqueProds = plan.ProdKeyCount;
        int keyBase = plan.ProdKeyStart;
        int slotPairsUsed = 0;
        for (int u = 0; u < uniqueProds; u++)
        {
            if (slotPairsUsed + 256 > slotPairsBuf.Length)
            {
                Array.Resize(ref slotPairsBuf, slotPairsBuf.Length * 2);
                scratch.SlotPairsBuf = slotPairsBuf;
            }
            int key = planProdKeys[keyBase + u];
            int cnt = BuildSlotOuterProductSmall(xSpan, support, startLeg + (key >> 2), key & 3,
                smallMulMod, slotPairsBuf.AsSpan(slotPairsUsed, 256));
            prodOffs[u] = slotPairsUsed;
            prodLens[u] = cnt;
            slotPairsUsed += cnt;
        }

        var smallEntryBuf = scratch.SmallEntryBuf;
        var entryStarts = scratch.EntryStarts;
        var entryLens = scratch.EntryLens;

        for (int c = 0; c < 16; c++)
        {
            int mc = mapColBase + c;
            int eStart = entryStarts[mc];
            int eLen = entryLens[mc];
            if (eLen == 0)
            {
                offsets[slotColBase + c + 1] = cursor;
                continue;
            }

            if (terms.Length - cursor < 4096)
            {
                int[] larger = GC.AllocateUninitializedArray<int>(terms.Length * 2);
                terms.AsSpan(0, cursor).CopyTo(larger);
                terms = larger;
            }

            ulong groups = 0;
            var colEntries = smallEntryBuf.AsSpan(eStart, eLen);
            for (int e = 0; e < colEntries.Length; e++)
            {
                var ent = colEntries[e];
                int pid = ent.ProdId;
                int pLen = prodLens[pid];
                if (pLen == 0)
                    continue;
                var pSpan = slotPairsBuf.AsSpan(prodOffs[pid], pLen);
                int cellA = ent.CellA;
                int coeffRow = ent.CoeffRow;
                for (int q = 0; q < pSpan.Length; q++)
                {
                    int pv = pSpan[q];
                    int id = (cellA | (pv >> 4)) & 4095;
                    sum[id] += smallMulMod[(coeffRow | (pv & 15)) & 255];
                    int grp = id >> 6;
                    groups |= 1UL << grp;
                    cells[grp] |= 1UL << (id & 63);
                }
            }

            for (; groups != 0; groups &= groups - 1)
            {
                int group = BitOperations.TrailingZeroCount(groups);
                ulong bits = cells[group];
                cells[group] = 0;
                int baseId = group << 6;
                for (; bits != 0; bits &= bits - 1)
                {
                    int id = (baseId + BitOperations.TrailingZeroCount(bits)) & 4095;
                    int raw = sum[id];
                    sum[id] = 0;
                    int v = (uint)raw < 256u
                        ? smallModP[raw]
                        : PrimeFieldSimd.ModSmallPositive(raw, smallTbl);
                    if (v != 0)
                        terms[cursor++] = (id << 8) | (v << 4) | smallInv[v];
                }
            }
            offsets[slotColBase + c + 1] = cursor;
        }
        return cursor;
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int EmitTiedSlotGeneral(ReadOnlySpan<int> xSpan, ReadOnlySpan<ushort> support,
        int startLeg, int mapColBase, int slotColBase, int p,
        SparseImageEntry[] entryBuf, int[] entryStarts, int[] entryLens,
        ReadOnlySpan<int> inverse, TiedColumnWorkspace scratch,
        int[] offsets, ref int[] terms, int cursor)
    {
        int[] sum = scratch.Sum;
        ulong[] cells = scratch.Cells;
        for (int c = 0; c < 16; c++)
        {
            int mc = mapColBase + c;
            int eStart = entryStarts[mc];
            int eLen = entryLens[mc];
            if (eLen == 0)
            {
                offsets[slotColBase + c + 1] = cursor;
                continue;
            }

            ulong groups = AccumulateSparseEntriesGeneral(xSpan, support, startLeg,
                entryBuf.AsSpan(eStart, eLen), sum, cells);

            if (terms.Length - cursor < 4096)
            {
                int[] larger = GC.AllocateUninitializedArray<int>(terms.Length * 2);
                terms.AsSpan(0, cursor).CopyTo(larger);
                terms = larger;
            }

            for (; groups != 0; groups &= groups - 1)
            {
                int group = BitOperations.TrailingZeroCount(groups);
                ulong bits = cells[group];
                cells[group] = 0;
                int baseId = group << 6;
                for (; bits != 0; bits &= bits - 1)
                {
                    int id = (baseId + BitOperations.TrailingZeroCount(bits)) & 4095;
                    int v = Mod(sum[id], p);
                    sum[id] = 0;
                    if (v != 0)
                        terms[cursor++] = (id << 8) | (v << 4) | inverse[v];
                }
            }
            offsets[slotColBase + c + 1] = cursor;
        }
        return cursor;
    }
}
