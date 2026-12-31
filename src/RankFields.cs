using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    private static readonly int[] FieldPrimes = [2, 3, 5];

    internal sealed record FieldState
    {
        public ConstraintPool Repair { get; set; } = new();
        public int Modulus { get; init; }
        public int[]? Best { get; set; }
        public int Errors { get; set; } = 4097;
        public int? WarmErrors { get; set; }
        public int[]? Alternate { get; set; }
        public int AlternateErrors { get; set; } = 4097;
        public long PairMoves { get; set; }
        public long JointTrials { get; set; }
        public long JointWins { get; set; }
        public long Blocks { get; set; }
        public long BlockGain { get; set; }
        public long PairEscapes { get; set; }
        public long AlternateStarts { get; set; }
        public long Starts { get; set; }
        public long Matches { get; set; }
        public long Lifts { get; set; }
        public int HighestPower { get; set; }
    }

    internal static int Mod(long value, int p)
    {
        int residue = (int)(value % p);
        return residue < 0 ? residue + p : residue;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int Reciprocal(int value, int p)
    {
        if (PrimeFieldSimd.TryGetInverseTable(p) is { } invTable)
        {
            int v = (uint)value < (uint)p ? value : Mod(value, p);
            int inv = invTable[v];
            if (inv != 0)
                return inv;
            throw new ArgumentException("No inverse in this field");
        }
        if (p > 1)
        {
            int t = 0, newT = 1, r = p, newR = Mod(value, p);
            while (newR != 0)
            {
                int q = r / newR;
                (t, newT) = (newT, t - q * newT);
                (r, newR) = (newR, r - q * newR);
            }
            if (r == 1)
                return t < 0 ? t + p : t;
        }
        throw new ArgumentException("No inverse in this field");
    }

    internal static bool HasProducts(int[] values)
    {
        ref int r = ref MemoryMarshal.GetArrayDataReference(values);
        nuint len = (nuint)values.Length;
        if (Vector512.IsHardwareAccelerated)
        {
            var zero = Vector512<int>.Zero;
            for (nuint offset = 0; offset + 16 <= len; offset += 16)
                if (Vector512.LoadUnsafe(ref r, offset) == zero)
                    return false;
            return true;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var zero = Vector256<int>.Zero;
            for (nuint offset = 0; offset + 16 <= len; offset += 16)
                if ((Vector256.LoadUnsafe(ref r, offset) | Vector256.LoadUnsafe(ref r, offset + 8)) == zero)
                    return false;
            return true;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var zero = Vector128<int>.Zero;
            for (nuint offset = 0; offset + 16 <= len; offset += 16)
                if ((Vector128.LoadUnsafe(ref r, offset) | Vector128.LoadUnsafe(ref r, offset + 4) |
                     Vector128.LoadUnsafe(ref r, offset + 8) | Vector128.LoadUnsafe(ref r, offset + 12)) == zero)
                    return false;
            return true;
        }
        for (int offset = 0; offset < values.Length; offset += 16)
            if (!values.AsSpan(offset, 16).ContainsAnyExcept(0))
                return false;
        return true;
    }

    private static readonly int[] FieldTarget4 = Formulas.Target(4);

    internal static int[] FieldResidual(int[] factors, int modulus)
    {
        int[] residual = GC.AllocateUninitializedArray<int>(4096);
        FieldResidual(factors, modulus, residual);
        return residual;
    }

    [ThreadStatic]
    private static ushort[]? tlsResidualAcc;

    [ThreadStatic]
    private static int tlsResidualAccOffset;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Span<ushort> GetAlignedResidualAcc()
    {
        ushort[]? buf = tlsResidualAcc;
        if (buf is null)
            return InitAlignedResidualAcc();
        return buf.AsSpan(tlsResidualAccOffset, 4096);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static unsafe Span<ushort> InitAlignedResidualAcc()
    {
        ushort[] buf = GC.AllocateArray<ushort>(4096 + 32, pinned: true);
        nuint addr = (nuint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(buf));
        int offset = (int)(((64 - (addr & 63)) & 63) >> 1);
        tlsResidualAcc = buf;
        tlsResidualAccOffset = offset;
        return buf.AsSpan(offset, 4096);
    }

    // Supply a separate output buffer when the residual need not outlive this calculation.
    internal static void FieldResidual(ReadOnlySpan<int> factors, int modulus, Span<int> residual)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(residual.Length, 4096);
        ArgumentOutOfRangeException.ThrowIfNotEqual(factors.Length % Width, 0, nameof(factors));
        ArgumentOutOfRangeException.ThrowIfLessThan(modulus, 2);

        if (modulus <= 256 && factors.Length <= 64 * Width &&
            PrimeFieldSimd.AllInCanonicalRange(factors, modulus))
        {
            if (modulus <= PrimeFieldSimd.MaxSmallModulus)
            {
                Span<ushort> acc = GetAlignedResidualAcc();
                AccumulateResidualShort(factors, modulus, acc, seedTargets: false);
                ReduceShortToInt(acc, modulus, residual);
                AddTargetOnes(residual, modulus);
                return;
            }
            AccumulateResidualUInt32(factors, modulus, MemoryMarshal.Cast<int, uint>(residual));
            return;
        }

        // Signed coefficients and larger moduli require a reduction before
        // multiplying by the third factor, even with a 64-bit intermediate.
        FieldTarget4.CopyTo(residual);
        for (int t = 0; t < factors.Length; t += Width)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    long ab = (long)factors[t + i] * factors[t + 16 + j] % modulus;
                    if (ab == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        int index = i * 256 + j * 16 + k;
                        residual[index] = Mod(residual[index] - ab * factors[t + 32 + k], modulus);
                    }
                }
    }

    [SkipLocalsInit]
    internal static void FieldResidualBytes(ReadOnlySpan<int> factors, int modulus, Span<byte> residual) =>
        FieldResidualBytesForAxis(factors, modulus, axis: 0, residual);

    /// <summary>
    /// Computes the cyclic-shifted residual byte table <c>residual[256 * i + (j &lt;&lt; 4) + k]</c> for the requested
    /// <paramref name="axis"/> and optionally populates the 16 per-fibre error counts in <paramref name="fibreScores"/>.
    /// </summary>
    [SkipLocalsInit]
    internal static void FieldResidualBytesForAxis(ReadOnlySpan<int> factors, int modulus, int axis,
        Span<byte> residual, Span<int> fibreScores = default)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(residual.Length, 4096);
        ArgumentOutOfRangeException.ThrowIfNotEqual(factors.Length % Width, 0, nameof(factors));
        ArgumentOutOfRangeException.ThrowIfLessThan(modulus, 2);

        if (modulus <= PrimeFieldSimd.MaxSmallModulus && factors.Length <= 64 * Width &&
            PrimeFieldSimd.AllInCanonicalRange(factors, modulus))
        {
            Span<ushort> acc = GetAlignedResidualAcc();
            AccumulateResidualShort(factors, modulus, acc, seedTargets: false, axis: axis);
            ReduceShortToBytes(acc, modulus, residual);
            AddTargetOnesBytes(residual, modulus);
            if (!fibreScores.IsEmpty)
            {
                for (int i = 0; i < 16; i++)
                    fibreScores[i] = PrimeFieldSimd.CountNonZeroBytes256(residual.Slice(i << 8, 256));
            }
            return;
        }

        FieldResidualBytesForAxisFallback(factors, modulus, axis, residual, fibreScores);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void FieldResidualBytesForAxisFallback(ReadOnlySpan<int> factors, int modulus, int axis,
        Span<byte> residual, Span<int> fibreScores)
    {
        int[] wideArr = ArrayPool<int>.Shared.Rent(4096);
        Span<int> wide = wideArr.AsSpan(0, 4096);
        FieldResidual(factors, modulus, wide);
        if (axis == 0)
        {
            PrimeFieldSimd.NarrowCanonicalIntsToBytes(wide, residual);
        }
        else
        {
            int shiftA = 8 - 4 * axis;
            int shiftB = 8 - 4 * ((axis + 1) % 3);
            int shiftC = 8 - 4 * ((axis + 2) % 3);
            for (int i = 0; i < 16; i++)
            {
                int iOff = i << shiftA;
                int dstBase = i << 8;
                for (int j = 0; j < 16; j++)
                {
                    int ijOff = iOff | (j << shiftB);
                    int dstRow = dstBase | (j << 4);
                    for (int k = 0; k < 16; k++)
                        residual[dstRow | k] = (byte)wide[ijOff | (k << shiftC)];
                }
            }
        }
        ArrayPool<int>.Shared.Return(wideArr);
        if (!fibreScores.IsEmpty)
        {
            for (int i = 0; i < 16; i++)
                fibreScores[i] = PrimeFieldSimd.CountNonZeroBytes256(residual.Slice(i << 8, 256));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddTargetOnes(Span<int> residual, int p)
    {
        ref int dstRef = ref MemoryMarshal.GetReference(residual);
        ref ushort targetsRef = ref MemoryMarshal.GetArrayDataReference(PrimeFieldSimd.TargetIndices64);
        for (int q = 0; q < 64; q++)
        {
            ref int cell = ref Unsafe.Add(ref dstRef, Unsafe.Add(ref targetsRef, q));
            int v = cell + 1;
            cell = v == p ? 0 : v;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddTargetOnesBytes(Span<byte> residual, int p)
    {
        ref byte dstRef = ref MemoryMarshal.GetReference(residual);
        ref ushort targetsRef = ref MemoryMarshal.GetArrayDataReference(PrimeFieldSimd.TargetIndices64);
        for (int q = 0; q < 64; q++)
        {
            ref byte cell = ref Unsafe.Add(ref dstRef, Unsafe.Add(ref targetsRef, q));
            int v = cell + 1;
            cell = v == p ? (byte)0 : (byte)v;
        }
    }

    // Accumulates acc[u] = (seedTargets ? (p - 1)*target[u] : 0) + sum_t a_i * b_j * c_k into a 64-byte-aligned 8 KB ushort buffer.
    // Deferring target +1 until after SIMD reduction avoids 2-byte -> 32/64-byte store-to-load forwarding stalls.
    // Direct a * b * c is used whenever (p - 1) + rank * (p - 1)^3 <= 65,535 (e.g., all ranks <= 64 for p <= 11,
    // rank <= 37 for p = 13, rank <= 29 for p = 14, rank <= 23 for p = 15).
    // Above that threshold, reducing a * b mod p keeps max sum <= 14 + 64 * 196 = 12,558 <= 65,535.
    private static void AccumulateResidualShort(ReadOnlySpan<int> factors, int p, Span<ushort> acc, bool seedTargets, int axis = 0)
    {
        acc.Clear();
        ref ushort accRef = ref MemoryMarshal.GetReference(acc);
        if (seedTargets)
        {
            ushort targetSeed = (ushort)(p - 1);
            ref ushort targetsRef = ref MemoryMarshal.GetArrayDataReference(PrimeFieldSimd.TargetIndices64);
            for (int q = 0; q < 64; q++)
                Unsafe.Add(ref accRef, Unsafe.Add(ref targetsRef, q)) = targetSeed;
        }

        ref int fRef = ref MemoryMarshal.GetReference(factors);
        int len = factors.Length;
        int maxCoeff = p - 1;
        int maxCube = maxCoeff * maxCoeff * maxCoeff;
        bool directMul = (len / Width) <= (ushort.MaxValue - maxCoeff) / maxCube;
        int offA = axis << 4;
        int offB = ((axis + 1) % 3) << 4;
        int offC = ((axis + 2) % 3) << 4;

        if (directMul)
        {
            if (Vector256.IsHardwareAccelerated)
            {
                for (int t = 0; t < len; t += Width)
                {
                    ref int termRef = ref Unsafe.Add(ref fRef, t);
                    ref int aBase = ref Unsafe.Add(ref termRef, offA);
                    uint maskA = PrimeFieldSimd.NonZeroMask16(ref aBase);
                    if (maskA == 0)
                        continue;
                    ref int bBase = ref Unsafe.Add(ref termRef, offB);
                    uint maskB = PrimeFieldSimd.NonZeroMask16(ref bBase);
                    if (maskB == 0)
                        continue;
                    var cVec = PrimeFieldSimd.LoadLegUInt16(ref Unsafe.Add(ref termRef, offC));
                    if (cVec == Vector256<ushort>.Zero)
                        continue;
                    for (uint ma = maskA; ma != 0; ma &= ma - 1)
                    {
                        int i = BitOperations.TrailingZeroCount(ma);
                        var ca = cVec * (ushort)Unsafe.Add(ref aBase, i);
                        ref ushort planeRef = ref Unsafe.Add(ref accRef, i << 8);
                        for (uint mb = maskB; mb != 0; mb &= mb - 1)
                        {
                            int j = BitOperations.TrailingZeroCount(mb);
                            ref ushort dst = ref Unsafe.Add(ref planeRef, j << 4);
                            (Vector256.LoadUnsafe(ref dst) + ca * (ushort)Unsafe.Add(ref bBase, j)).StoreUnsafe(ref dst);
                        }
                    }
                }
                return;
            }
            if (Vector128.IsHardwareAccelerated)
            {
                for (int t = 0; t < len; t += Width)
                {
                    ref int termRef = ref Unsafe.Add(ref fRef, t);
                    ref int aBase = ref Unsafe.Add(ref termRef, offA);
                    uint maskA = PrimeFieldSimd.NonZeroMask16(ref aBase);
                    if (maskA == 0)
                        continue;
                    ref int bBase = ref Unsafe.Add(ref termRef, offB);
                    uint maskB = PrimeFieldSimd.NonZeroMask16(ref bBase);
                    if (maskB == 0)
                        continue;
                    ref int cBase = ref Unsafe.Add(ref termRef, offC);
                    var cLo = Vector128.Narrow(
                        Vector128.LoadUnsafe(ref cBase).AsUInt32(),
                        Vector128.LoadUnsafe(ref cBase, 4).AsUInt32());
                    var cHi = Vector128.Narrow(
                        Vector128.LoadUnsafe(ref cBase, 8).AsUInt32(),
                        Vector128.LoadUnsafe(ref cBase, 12).AsUInt32());
                    if ((cLo | cHi) == Vector128<ushort>.Zero)
                        continue;
                    for (uint ma = maskA; ma != 0; ma &= ma - 1)
                    {
                        int i = BitOperations.TrailingZeroCount(ma);
                        ushort a = (ushort)Unsafe.Add(ref aBase, i);
                        var caLo = cLo * a;
                        var caHi = cHi * a;
                        ref ushort planeRef = ref Unsafe.Add(ref accRef, i << 8);
                        for (uint mb = maskB; mb != 0; mb &= mb - 1)
                        {
                            int j = BitOperations.TrailingZeroCount(mb);
                            ushort b = (ushort)Unsafe.Add(ref bBase, j);
                            ref ushort dst = ref Unsafe.Add(ref planeRef, j << 4);
                            (Vector128.LoadUnsafe(ref dst) + caLo * b).StoreUnsafe(ref dst);
                            (Vector128.LoadUnsafe(ref dst, 8) + caHi * b).StoreUnsafe(ref dst, 8);
                        }
                    }
                }
                return;
            }
            for (int t = 0; t < len; t += Width)
            {
                ref int termRef = ref Unsafe.Add(ref fRef, t);
                ref int aBase = ref Unsafe.Add(ref termRef, offA);
                uint maskA = PrimeFieldSimd.NonZeroMask16(ref aBase);
                if (maskA == 0)
                    continue;
                ref int bBase = ref Unsafe.Add(ref termRef, offB);
                uint maskB = PrimeFieldSimd.NonZeroMask16(ref bBase);
                if (maskB == 0)
                    continue;
                ref int cBase = ref Unsafe.Add(ref termRef, offC);
                uint maskC = PrimeFieldSimd.NonZeroMask16(ref cBase);
                if (maskC == 0)
                    continue;
                for (uint ma = maskA; ma != 0; ma &= ma - 1)
                {
                    int i = BitOperations.TrailingZeroCount(ma);
                    int a = Unsafe.Add(ref aBase, i);
                    ref ushort planeRef = ref Unsafe.Add(ref accRef, i << 8);
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        int ab = a * Unsafe.Add(ref bBase, j);
                        ref ushort dst = ref Unsafe.Add(ref planeRef, j << 4);
                        for (uint mc = maskC; mc != 0; mc &= mc - 1)
                        {
                            int k = BitOperations.TrailingZeroCount(mc);
                            Unsafe.Add(ref dst, k) += (ushort)(ab * Unsafe.Add(ref cBase, k));
                        }
                    }
                }
            }
            return;
        }

        // Reduced ab path when direct a * b * c could overflow ushort (keeps acc <= 14 + 64 * 196 = 12,558).
        ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(PrimeFieldSimd.GetSmallTable(p).MulMod);
        if (Vector256.IsHardwareAccelerated)
        {
            for (int t = 0; t < len; t += Width)
            {
                ref int termRef = ref Unsafe.Add(ref fRef, t);
                ref int aBase = ref Unsafe.Add(ref termRef, offA);
                uint maskA = PrimeFieldSimd.NonZeroMask16(ref aBase);
                if (maskA == 0)
                    continue;
                ref int bBase = ref Unsafe.Add(ref termRef, offB);
                uint maskB = PrimeFieldSimd.NonZeroMask16(ref bBase);
                if (maskB == 0)
                    continue;
                var cVec = PrimeFieldSimd.LoadLegUInt16(ref Unsafe.Add(ref termRef, offC));
                if (cVec == Vector256<ushort>.Zero)
                    continue;
                for (uint ma = maskA; ma != 0; ma &= ma - 1)
                {
                    int i = BitOperations.TrailingZeroCount(ma);
                    int aShift = Unsafe.Add(ref aBase, i) << 4;
                    ref ushort planeRef = ref Unsafe.Add(ref accRef, i << 8);
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        ushort ab = Unsafe.Add(ref mulModRef, aShift | Unsafe.Add(ref bBase, j));
                        if (ab == 0)
                            continue;
                        ref ushort dst = ref Unsafe.Add(ref planeRef, j << 4);
                        (Vector256.LoadUnsafe(ref dst) + cVec * ab).StoreUnsafe(ref dst);
                    }
                }
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            for (int t = 0; t < len; t += Width)
            {
                ref int termRef = ref Unsafe.Add(ref fRef, t);
                ref int aBase = ref Unsafe.Add(ref termRef, offA);
                uint maskA = PrimeFieldSimd.NonZeroMask16(ref aBase);
                if (maskA == 0)
                    continue;
                ref int bBase = ref Unsafe.Add(ref termRef, offB);
                uint maskB = PrimeFieldSimd.NonZeroMask16(ref bBase);
                if (maskB == 0)
                    continue;
                ref int cBase = ref Unsafe.Add(ref termRef, offC);
                var cLo = Vector128.Narrow(
                    Vector128.LoadUnsafe(ref cBase).AsUInt32(),
                    Vector128.LoadUnsafe(ref cBase, 4).AsUInt32());
                var cHi = Vector128.Narrow(
                    Vector128.LoadUnsafe(ref cBase, 8).AsUInt32(),
                    Vector128.LoadUnsafe(ref cBase, 12).AsUInt32());
                if ((cLo | cHi) == Vector128<ushort>.Zero)
                    continue;
                for (uint ma = maskA; ma != 0; ma &= ma - 1)
                {
                    int i = BitOperations.TrailingZeroCount(ma);
                    int aShift = Unsafe.Add(ref aBase, i) << 4;
                    ref ushort planeRef = ref Unsafe.Add(ref accRef, i << 8);
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        ushort ab = Unsafe.Add(ref mulModRef, aShift | Unsafe.Add(ref bBase, j));
                        if (ab == 0)
                            continue;
                        ref ushort dst = ref Unsafe.Add(ref planeRef, j << 4);
                        (Vector128.LoadUnsafe(ref dst) + cLo * ab).StoreUnsafe(ref dst);
                        (Vector128.LoadUnsafe(ref dst, 8) + cHi * ab).StoreUnsafe(ref dst, 8);
                    }
                }
            }
            return;
        }
        for (int t = 0; t < len; t += Width)
        {
            ref int termRef = ref Unsafe.Add(ref fRef, t);
            ref int aBase = ref Unsafe.Add(ref termRef, offA);
            uint maskA = PrimeFieldSimd.NonZeroMask16(ref aBase);
            if (maskA == 0)
                continue;
            ref int bBase = ref Unsafe.Add(ref termRef, offB);
            uint maskB = PrimeFieldSimd.NonZeroMask16(ref bBase);
            if (maskB == 0)
                continue;
            ref int cBase = ref Unsafe.Add(ref termRef, offC);
            uint maskC = PrimeFieldSimd.NonZeroMask16(ref cBase);
            if (maskC == 0)
                continue;
            for (uint ma = maskA; ma != 0; ma &= ma - 1)
            {
                int i = BitOperations.TrailingZeroCount(ma);
                int aShift = Unsafe.Add(ref aBase, i) << 4;
                ref ushort planeRef = ref Unsafe.Add(ref accRef, i << 8);
                for (uint mb = maskB; mb != 0; mb &= mb - 1)
                {
                    int j = BitOperations.TrailingZeroCount(mb);
                    int ab = Unsafe.Add(ref mulModRef, aShift | Unsafe.Add(ref bBase, j));
                    if (ab == 0)
                        continue;
                    ref ushort dst = ref Unsafe.Add(ref planeRef, j << 4);
                    for (uint mc = maskC; mc != 0; mc &= mc - 1)
                    {
                        int k = BitOperations.TrailingZeroCount(mc);
                        Unsafe.Add(ref dst, k) += (ushort)(ab * Unsafe.Add(ref cBase, k));
                    }
                }
            }
        }
    }

    // For every v in [0, 65535] and p >= 2, M = floor(65536 / p) satisfies
    // 0 <= v - ((v * M) >> 16) * p <= 2p - 2, so one Min(r, r - p) gives exact v % p,
    // and Min(p - r, 0 - r) gives exact (-v) mod p in [0, p - 1].
    private static void ReduceShortToInt(ReadOnlySpan<ushort> acc, int p, Span<int> residual)
    {
        ushort m = PrimeFieldSimd.GetSmallTable(p).MagicUInt16;
        ref ushort srcRef = ref MemoryMarshal.GetReference(acc);
        ref int dstRef = ref MemoryMarshal.GetReference(residual);

        if (Avx512BW.IsSupported)
        {
            var pVec = Vector512.Create((ushort)p);
            var mVec = Vector512.Create(m);
            var zero = Vector512<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 64)
            {
                var v0 = Vector512.LoadUnsafe(ref srcRef, i);
                var v1 = Vector512.LoadUnsafe(ref srcRef, i + 32);
                var r0 = v0 - PrimeFieldSimd.MultiplyHighUInt16(v0, mVec) * pVec;
                var r1 = v1 - PrimeFieldSimd.MultiplyHighUInt16(v1, mVec) * pVec;
                r0 = Vector512.Min(r0, r0 - pVec);
                r1 = Vector512.Min(r1, r1 - pVec);
                var n0 = Vector512.Min(pVec - r0, zero - r0);
                var n1 = Vector512.Min(pVec - r1, zero - r1);
                var (lo0, hi0) = Vector512.Widen(n0);
                var (lo1, hi1) = Vector512.Widen(n1);
                lo0.AsInt32().StoreUnsafe(ref dstRef, i);
                hi0.AsInt32().StoreUnsafe(ref dstRef, i + 16);
                lo1.AsInt32().StoreUnsafe(ref dstRef, i + 32);
                hi1.AsInt32().StoreUnsafe(ref dstRef, i + 48);
            }
            return;
        }
        if (Avx2.IsSupported)
        {
            var pVec = Vector256.Create((ushort)p);
            var mVec = Vector256.Create(m);
            var zero = Vector256<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 32)
            {
                var v0 = Vector256.LoadUnsafe(ref srcRef, i);
                var v1 = Vector256.LoadUnsafe(ref srcRef, i + 16);
                var r0 = v0 - PrimeFieldSimd.MultiplyHighUInt16(v0, mVec) * pVec;
                var r1 = v1 - PrimeFieldSimd.MultiplyHighUInt16(v1, mVec) * pVec;
                r0 = Vector256.Min(r0, r0 - pVec);
                r1 = Vector256.Min(r1, r1 - pVec);
                var n0 = Vector256.Min(pVec - r0, zero - r0);
                var n1 = Vector256.Min(pVec - r1, zero - r1);
                var (lo0, hi0) = Vector256.Widen(n0);
                var (lo1, hi1) = Vector256.Widen(n1);
                lo0.AsInt32().StoreUnsafe(ref dstRef, i);
                hi0.AsInt32().StoreUnsafe(ref dstRef, i + 8);
                lo1.AsInt32().StoreUnsafe(ref dstRef, i + 16);
                hi1.AsInt32().StoreUnsafe(ref dstRef, i + 24);
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var pVec = Vector128.Create((ushort)p);
            var mVec = Vector128.Create(m);
            var zero = Vector128<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 8)
            {
                var v = Vector128.LoadUnsafe(ref srcRef, i);
                var q = PrimeFieldSimd.MultiplyHighUInt16(v, mVec);
                var r = v - q * pVec;
                r = Vector128.Min(r, r - pVec);
                var neg = Vector128.Min(pVec - r, zero - r);
                var (lo, hi) = Vector128.Widen(neg);
                lo.AsInt32().StoreUnsafe(ref dstRef, i);
                hi.AsInt32().StoreUnsafe(ref dstRef, i + 4);
            }
            return;
        }
        uint up = (uint)p, um = m;
        for (int i = 0; i < 4096; i++)
        {
            uint v = Unsafe.Add(ref srcRef, i);
            uint r = v - ((v * um) >> 16) * up;
            if (r >= up)
                r -= up;
            Unsafe.Add(ref dstRef, i) = r == 0 ? 0 : (int)(up - r);
        }
    }

    private static void ReduceShortToBytes(ReadOnlySpan<ushort> acc, int p, Span<byte> residual)
    {
        ushort m = PrimeFieldSimd.GetSmallTable(p).MagicUInt16;
        ref ushort srcRef = ref MemoryMarshal.GetReference(acc);
        ref byte dstRef = ref MemoryMarshal.GetReference(residual);

        if (Avx512BW.IsSupported)
        {
            var pVec = Vector512.Create((ushort)p);
            var mVec = Vector512.Create(m);
            var zero = Vector512<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 32)
            {
                var v = Vector512.LoadUnsafe(ref srcRef, i);
                var q = PrimeFieldSimd.MultiplyHighUInt16(v, mVec);
                var r = v - q * pVec;
                r = Vector512.Min(r, r - pVec);
                var neg = Vector512.Min(pVec - r, zero - r);
                Vector256.Narrow(neg.GetLower(), neg.GetUpper()).StoreUnsafe(ref dstRef, i);
            }
            return;
        }
        if (Avx2.IsSupported)
        {
            var pVec = Vector256.Create((ushort)p);
            var mVec = Vector256.Create(m);
            var zero = Vector256<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 16)
            {
                var v = Vector256.LoadUnsafe(ref srcRef, i);
                var q = PrimeFieldSimd.MultiplyHighUInt16(v, mVec);
                var r = v - q * pVec;
                r = Vector256.Min(r, r - pVec);
                var neg = Vector256.Min(pVec - r, zero - r);
                Vector128.Narrow(neg.GetLower(), neg.GetUpper()).StoreUnsafe(ref dstRef, i);
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var pVec = Vector128.Create((ushort)p);
            var mVec = Vector128.Create(m);
            var zero = Vector128<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 16)
            {
                var v0 = Vector128.LoadUnsafe(ref srcRef, i);
                var r0 = v0 - PrimeFieldSimd.MultiplyHighUInt16(v0, mVec) * pVec;
                r0 = Vector128.Min(r0, r0 - pVec);
                var n0 = Vector128.Min(pVec - r0, zero - r0);

                var v1 = Vector128.LoadUnsafe(ref srcRef, i + 8);
                var r1 = v1 - PrimeFieldSimd.MultiplyHighUInt16(v1, mVec) * pVec;
                r1 = Vector128.Min(r1, r1 - pVec);
                var n1 = Vector128.Min(pVec - r1, zero - r1);

                Vector128.Narrow(n0, n1).StoreUnsafe(ref dstRef, i);
            }
            return;
        }
        uint up = (uint)p, um = m;
        for (int i = 0; i < 4096; i++)
        {
            uint v = Unsafe.Add(ref srcRef, i);
            uint r = v - ((v * um) >> 16) * up;
            if (r >= up)
                r -= up;
            Unsafe.Add(ref dstRef, i) = r == 0 ? (byte)0 : (byte)(up - r);
        }
    }

    private static int CountNonZeroShort(ReadOnlySpan<ushort> acc, int p)
    {
        ushort m = PrimeFieldSimd.GetSmallTable(p).MagicUInt16;
        ref ushort srcRef = ref MemoryMarshal.GetReference(acc);
        int zeros = 0;

        if (Avx512BW.IsSupported)
        {
            var pVec = Vector512.Create((ushort)p);
            var mVec = Vector512.Create(m);
            var zero = Vector512<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 32)
            {
                var v = Vector512.LoadUnsafe(ref srcRef, i);
                var r = v - PrimeFieldSimd.MultiplyHighUInt16(v, mVec) * pVec;
                ulong eq = (Vector512.Equals(r, zero) | Vector512.Equals(r, pVec)).ExtractMostSignificantBits();
                zeros += BitOperations.PopCount(eq);
            }
            return 4096 - zeros;
        }
        if (Avx2.IsSupported)
        {
            var pVec = Vector256.Create((ushort)p);
            var mVec = Vector256.Create(m);
            var zero = Vector256<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 16)
            {
                var v = Vector256.LoadUnsafe(ref srcRef, i);
                var r = v - PrimeFieldSimd.MultiplyHighUInt16(v, mVec) * pVec;
                uint eq = (Vector256.Equals(r, zero) | Vector256.Equals(r, pVec)).ExtractMostSignificantBits();
                zeros += BitOperations.PopCount(eq);
            }
            return 4096 - zeros;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var pVec = Vector128.Create((ushort)p);
            var mVec = Vector128.Create(m);
            var zero = Vector128<ushort>.Zero;
            for (nuint i = 0; i < 4096; i += 8)
            {
                var v = Vector128.LoadUnsafe(ref srcRef, i);
                var r = v - PrimeFieldSimd.MultiplyHighUInt16(v, mVec) * pVec;
                uint eq = (Vector128.Equals(r, zero) | Vector128.Equals(r, pVec)).ExtractMostSignificantBits();
                zeros += BitOperations.PopCount(eq);
            }
            return 4096 - zeros;
        }
        uint up = (uint)p, um = m;
        for (int i = 0; i < 4096; i++)
        {
            uint v = Unsafe.Add(ref srcRef, i);
            uint r = v - ((v * um) >> 16) * up;
            if (r == 0 || r == up)
                zeros++;
        }
        return 4096 - zeros;
    }

    // For 16 <= p <= 256 and rank <= 64, acc[u] <= 255 + 64 * 255^3 = 1,061,208,255 < 2^31.
    // Magic M = floor(2^32 / p) satisfies 0 <= v - ((v * M) >> 32) * p <= 2p - 2.
    private static void AccumulateResidualUInt32(ReadOnlySpan<int> factors, int p, Span<uint> acc)
    {
        acc.Clear();
        ref uint accRef = ref MemoryMarshal.GetReference(acc);
        uint targetSeed = (uint)(p - 1);
        ref ushort targetsRef = ref MemoryMarshal.GetArrayDataReference(PrimeFieldSimd.TargetIndices64);
        for (int q = 0; q < 64; q++)
            Unsafe.Add(ref accRef, Unsafe.Add(ref targetsRef, q)) = targetSeed;

        ref int fRef = ref MemoryMarshal.GetReference(factors);
        int len = factors.Length;

        if (Vector512.IsHardwareAccelerated)
        {
            for (int t = 0; t < len; t += Width)
            {
                ref int termRef = ref Unsafe.Add(ref fRef, t);
                uint maskA = PrimeFieldSimd.NonZeroMask16(ref termRef);
                if (maskA == 0)
                    continue;
                uint maskB = PrimeFieldSimd.NonZeroMask16(ref Unsafe.Add(ref termRef, 16));
                if (maskB == 0)
                    continue;
                var cVec = Vector512.LoadUnsafe(ref Unsafe.Add(ref termRef, 32)).AsUInt32();
                if (cVec == Vector512<uint>.Zero)
                    continue;
                ref int bBase = ref Unsafe.Add(ref termRef, 16);
                for (uint ma = maskA; ma != 0; ma &= ma - 1)
                {
                    int i = BitOperations.TrailingZeroCount(ma);
                    var ca = cVec * (uint)Unsafe.Add(ref termRef, i);
                    ref uint planeRef = ref Unsafe.Add(ref accRef, i << 8);
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        uint b = (uint)Unsafe.Add(ref bBase, j);
                        ref uint dst = ref Unsafe.Add(ref planeRef, j << 4);
                        (Vector512.LoadUnsafe(ref dst) + ca * b).StoreUnsafe(ref dst);
                    }
                }
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            for (int t = 0; t < len; t += Width)
            {
                ref int termRef = ref Unsafe.Add(ref fRef, t);
                uint maskA = PrimeFieldSimd.NonZeroMask16(ref termRef);
                if (maskA == 0)
                    continue;
                uint maskB = PrimeFieldSimd.NonZeroMask16(ref Unsafe.Add(ref termRef, 16));
                if (maskB == 0)
                    continue;
                ref int cBase = ref Unsafe.Add(ref termRef, 32);
                var cLo = Vector256.LoadUnsafe(ref cBase).AsUInt32();
                var cHi = Vector256.LoadUnsafe(ref cBase, 8).AsUInt32();
                if ((cLo | cHi) == Vector256<uint>.Zero)
                    continue;
                ref int bBase = ref Unsafe.Add(ref termRef, 16);
                for (uint ma = maskA; ma != 0; ma &= ma - 1)
                {
                    int i = BitOperations.TrailingZeroCount(ma);
                    uint a = (uint)Unsafe.Add(ref termRef, i);
                    var caLo = cLo * a;
                    var caHi = cHi * a;
                    ref uint planeRef = ref Unsafe.Add(ref accRef, i << 8);
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        uint b = (uint)Unsafe.Add(ref bBase, j);
                        ref uint dst = ref Unsafe.Add(ref planeRef, j << 4);
                        (Vector256.LoadUnsafe(ref dst) + caLo * b).StoreUnsafe(ref dst);
                        (Vector256.LoadUnsafe(ref dst, 8) + caHi * b).StoreUnsafe(ref dst, 8);
                    }
                }
            }
        }
        else
        {
            for (int t = 0; t < len; t += Width)
            {
                ref int termRef = ref Unsafe.Add(ref fRef, t);
                uint maskA = PrimeFieldSimd.NonZeroMask16(ref termRef);
                if (maskA == 0)
                    continue;
                uint maskB = PrimeFieldSimd.NonZeroMask16(ref Unsafe.Add(ref termRef, 16));
                if (maskB == 0)
                    continue;
                uint maskC = PrimeFieldSimd.NonZeroMask16(ref Unsafe.Add(ref termRef, 32));
                if (maskC == 0)
                    continue;
                ref int bBase = ref Unsafe.Add(ref termRef, 16);
                ref int cBase = ref Unsafe.Add(ref termRef, 32);
                for (uint ma = maskA; ma != 0; ma &= ma - 1)
                {
                    int i = BitOperations.TrailingZeroCount(ma);
                    uint a = (uint)Unsafe.Add(ref termRef, i);
                    ref uint planeRef = ref Unsafe.Add(ref accRef, i << 8);
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        uint ab = a * (uint)Unsafe.Add(ref bBase, j);
                        ref uint dst = ref Unsafe.Add(ref planeRef, j << 4);
                        for (uint mc = maskC; mc != 0; mc &= mc - 1)
                        {
                            int k = BitOperations.TrailingZeroCount(mc);
                            Unsafe.Add(ref dst, k) += ab * (uint)Unsafe.Add(ref cBase, k);
                        }
                    }
                }
            }
        }

        uint up = (uint)p;
        uint m = (uint)((1UL << 32) / up);
        if (Avx512F.IsSupported)
        {
            var pVec = Vector512.Create(up);
            var mVec = Vector512.Create(m);
            var zero = Vector512<uint>.Zero;
            for (nuint i = 0; i < 4096; i += 16)
            {
                var v = Vector512.LoadUnsafe(ref accRef, i);
                var q = PrimeFieldSimd.MultiplyHighUInt32(v, mVec);
                var r = v - q * pVec;
                r = Vector512.Min(r, r - pVec);
                Vector512.Min(pVec - r, zero - r).StoreUnsafe(ref accRef, i);
            }
            return;
        }
        if (Avx2.IsSupported)
        {
            var pVec = Vector256.Create(up);
            var mVec = Vector256.Create(m);
            var zero = Vector256<uint>.Zero;
            for (nuint i = 0; i < 4096; i += 8)
            {
                var v = Vector256.LoadUnsafe(ref accRef, i);
                var q = PrimeFieldSimd.MultiplyHighUInt32(v, mVec);
                var r = v - q * pVec;
                r = Vector256.Min(r, r - pVec);
                Vector256.Min(pVec - r, zero - r).StoreUnsafe(ref accRef, i);
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var pVec = Vector128.Create(up);
            var mVec = Vector128.Create(m);
            var zero = Vector128<uint>.Zero;
            for (nuint i = 0; i < 4096; i += 4)
            {
                var v = Vector128.LoadUnsafe(ref accRef, i);
                var q = PrimeFieldSimd.MultiplyHighUInt32(v, mVec);
                var r = v - q * pVec;
                r = Vector128.Min(r, r - pVec);
                Vector128.Min(pVec - r, zero - r).StoreUnsafe(ref accRef, i);
            }
            return;
        }
        for (int i = 0; i < 4096; i++)
        {
            uint v = Unsafe.Add(ref accRef, i);
            uint q = (uint)(((ulong)v * m) >> 32);
            uint r = v - q * up;
            if (r >= up)
                r -= up;
            Unsafe.Add(ref accRef, i) = r == 0 ? 0u : up - r;
        }
    }

    private static int CountNonzero(ReadOnlySpan<int> values) => values.Length - values.Count(0);

    [SkipLocalsInit]
    internal static int CountFieldErrors(ReadOnlySpan<int> factors, int modulus)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(factors.Length % Width, 0, nameof(factors));
        ArgumentOutOfRangeException.ThrowIfLessThan(modulus, 2);
        if (modulus <= PrimeFieldSimd.MaxSmallModulus && factors.Length <= 64 * Width &&
            PrimeFieldSimd.AllInCanonicalRange(factors, modulus))
        {
            Span<ushort> acc = GetAlignedResidualAcc();
            AccumulateResidualShort(factors, modulus, acc, seedTargets: true);
            return CountNonZeroShort(acc, modulus);
        }
        Span<int> residual = stackalloc int[4096];
        FieldResidual(factors, modulus, residual);
        return CountNonzero(residual);
    }

    // Every affected equation votes for the unique increment that makes it zero.
    private static int FieldSweep(int[] values, int p, Random random, int[]? terms = null)
    {
        Span<int> residual = stackalloc int[4096];
        FieldResidual(values, p, residual);
        int[] order = terms == null ? Enumerable.Range(0, values.Length / 16).ToArray() :
            terms.SelectMany(term => Enumerable.Range(3 * term, 3)).ToArray();
        random.Shuffle(order);
        Span<int> addresses = stackalloc int[256], weights = stackalloc int[256], inverse = stackalloc int[p];
        Span<int> votes = stackalloc int[p];
        for (int i = 1; i < p; i++)
            inverse[i] = Reciprocal(i, p);
        foreach (int row in order)
        {
            int t = row / 3 * Width, leg = row % 3, active = 0, count = 0;
            int step = 1 << (8 - 4 * leg);
            for (int i = 0; i < 16; i++)
            {
                if (values[16 * row + i] != 0)
                    active++;
                for (int j = 0; j < 16; j++)
                {
                    int product = values[t + ((leg + 1) % 3) * 16 + i] * values[t + ((leg + 2) % 3) * 16 + j] % p;
                    if (product == 0)
                        continue;
                    addresses[count] = leg switch { 0 => 16 * i + j, 1 => 256 * j + i, _ => 256 * i + 16 * j };
                    weights[count++] = product;
                }
            }
            int first = random.Next(16);
            for (int offset = 0; offset < 16; offset++)
            {
                int coord = (first + offset) % 16, index = row * 16 + coord;
                int shift = coord * step;
                votes.Clear();
                for (int i = 0; i < count; i++)
                    votes[residual[shift + addresses[i]] * inverse[weights[i]] % p]++;
                int best = 0;
                for (int delta = 1; delta < p; delta++)
                {
                    if (active == 1 && values[index] + delta == p)
                        continue;
                    if (votes[delta] > votes[best])
                        best = delta;
                }
                if (best == 0)
                    continue;
                if (values[index] == 0)
                    active++;
                values[index] = (values[index] + best) % p;
                if (values[index] == 0)
                    active--;
                for (int i = 0; i < count; i++)
                {
                    int slot = shift + addresses[i];
                    residual[slot] = Mod(residual[slot] - best * weights[i], p);
                }
            }
        }
        return residual.Length - residual.Count(0);
    }

    private static int[]? FieldSeed(double[] source, int p)
    {
        int[] result = new int[source.Length];
        for (int i = 0; i < source.Length; i++)
        {
            int scaled = RoundFraction(source[i]);
            if (scaled / (double)Scale != source[i])
                return null;
            int denominator = Scale;
            while (denominator % p == 0 && scaled % p == 0)
            {
                denominator /= p;
                scaled /= p;
            }
            if (denominator % p == 0)
                return null;
            result[i] = Mod((long)scaled * Reciprocal(denominator % p, p), p);
        }
        return HasProducts(result) ? result : null;
    }

    // Replace one product by a rank-one interpolation through an unsatisfied equation.
    // Keep the replacement only when the full modular residual loses nonzero entries.
    private static int ReplaceFieldProduct(int[] values, int p, int errors, Random random)
    {
        int offset = random.Next(values.Length / Width) * Width;
        Span<int> original = stackalloc int[Width];
        values.AsSpan(offset, Width).CopyTo(original);
        Array.Clear(values, offset, Width);
        Span<int> residual = stackalloc int[4096];
        FieldResidual(values, p, residual);
        int pivot = -1, count = 0;
        for (int i = 0; i < residual.Length; i++)
            if (residual[i] != 0 && random.Next(++count) == 0)
                pivot = i;
        if (pivot >= 0)
        {
            int inv = Reciprocal(residual[pivot], p);
            for (int i = 0; i < 16; i++)
            {
                values[offset + i] = residual[(pivot & 255) | i << 8];
                values[offset + 16 + i] = residual[(pivot & 3855) | i << 4] * inv % p;
                values[offset + 32 + i] = residual[(pivot & 4080) | i] * inv % p;
            }
            FieldResidual(values, p, residual);
            int next = residual.Length - residual.Count(0);
            if (next < errors)
                return next;
        }
        original.CopyTo(values.AsSpan(offset));
        return errors;
    }

    private static void RandomLeg(int[] factors, int offset, int p, Random random)
    {
        Array.Clear(factors, offset, 16);
        int count = random.Next(1, 5);
        for (int i = 0; i < count; i++)
            factors[offset + random.Next(16)] = random.Next(1, p);
    }

    private static int[]? SearchField(FieldState state, int rank, int seed, double[]? source)
    {
        int p = state.Modulus;
        Random random = new(unchecked(seed + rank * 7877 + p * 463 + (int)state.Starts * 10657));
        int[] current = new int[rank * Width];
        if (state.Best != null && (state.Starts == 0 || state.Starts % 8 is 2 or 5 or 6))
        {
            bool alternate = state.Starts % 8 == 2 && state.Alternate != null;
            if (alternate)
                state.AlternateStarts++;
            (alternate ? state.Alternate! : state.Best).CopyTo(current, 0);
            int[] residual = FieldResidual(current, p);
            if (FieldPair(current, residual, p, random))
            {
                state.PairMoves++;
                int[] paired = FieldResidual(current, p);
                if (SingleFieldProduct(residual, p) && !SingleFieldProduct(paired, p))
                    state.PairEscapes++;
                KeepField(state, current, paired.Count(x => x != 0));
            }
            else if (residual.AsSpan().ContainsAnyExcept(0))
                RandomLeg(current, random.Next(rank * 3) * 16, p, random);
        }
        else if (state.Best != null && state.Starts % 4 != 0)
        {
            state.Best.CopyTo(current, 0);
            int changes = state.Starts % 8 == 3 ? 0 : random.Next(1, 9);
            for (int i = 0; i < changes; i++)
                RandomLeg(current, random.Next(rank * 3) * 16, p, random);
        }
        else
        {
            int[]? reduced = null;
            if (source != null && state.Starts % 8 == 0)
            {
                double[] truncated = new double[current.Length];
                DeleteTerms(source, truncated, state.Starts / 8);
                reduced = FieldSeed(truncated, p);
            }
            if (reduced != null)
                current = reduced;
            else
                for (int i = 0; i < current.Length; i += 16)
                    RandomLeg(current, i, p, random);
        }
        state.Starts++;
        if (state.Starts % 8 is 4 or 7 && state.Best != null && state.Errors > 0)
        {
            current = (int[])(state.Starts % 8 == 7 && state.Alternate != null ? state.Alternate : state.Best).Clone();
            JointFieldMove(current, state, random);
        }
        int errors = FieldSweep(current, p, random);
        if (errors > 0)
            errors = FieldBlock(current, p, random, state);
        for (int i = 0; i < 4 && errors > 0; i++)
            errors = ReplaceFieldProduct(current, p, errors, random);
        if (errors != 0)
            errors = FieldSweep(current, p, random);
        KeepField(state, current, errors);
        if (errors != 0)
        {
            int[]? repaired = RepairField(state, random);
            if (repaired == null)
                return null;
            current = repaired;
        }
        if (!HasProducts(current) || CountFieldErrors(current, p) != 0)
            return null;
        state.Matches++;
        int[]? solution = LiftField(current, p, out int power, state.Repair);
        state.HighestPower = Math.Max(state.HighestPower, power);
        if (solution != null)
            state.Lifts++;
        return solution;
    }

    private static bool ValidFields(FieldState[] fields, int rank)
    {
        if (!fields.Select(f => f.Modulus).SequenceEqual(FieldPrimes))
            return false;
        foreach (FieldState f in fields)
        {
            ConstraintPool pool = f.Repair;
            if (pool.Stale < 0 || pool.Propagations < 0 || pool.Replacements < 0 || pool.SingleTraps < 0 ||
                pool.Escapes < 0 || pool.Escapes > pool.SingleTraps || pool.LiftNodes < 0 ||
                pool.Searches < 0 || pool.Searches > f.Starts || pool.Branches < 0 || pool.Improvements < 0 ||
                pool.Matches < 0 || pool.Matches > f.Matches || pool.Unlocked < 0 || pool.Unlocked > rank ||
                pool.Errors < f.Errors || !Valid(pool.Best, pool.Errors, false))
                return false;
            if (f.JointTrials < 0 || f.JointWins < 0 || f.JointWins > f.JointTrials || f.JointTrials > f.Starts ||
                f.Starts < 0 || f.Matches < 0 || f.Lifts < 0 || f.Matches > f.Starts || f.Lifts > f.Matches)
                return false;
            if (f.Blocks < 0 || f.Blocks > f.Starts || f.BlockGain < 0 ||
                f.PairMoves < 0 || f.PairMoves > f.Starts || f.PairEscapes < 0 || f.PairEscapes > f.PairMoves ||
                f.AlternateStarts < 0 || f.AlternateStarts > f.Starts || f.WarmErrors is < 0 or > 4096 ||
                f.WarmErrors < f.Errors || f.AlternateErrors < f.Errors)
                return false;
            if (f.Best == null && (f.Starts != 0 || f.WarmErrors != null))
                return false;
            if (!Valid(f.Best, f.Errors, false) || !Valid(f.Alternate, f.AlternateErrors, true))
                return false;

            bool Valid(int[]? values, int errors, bool alternate)
            {
                if (values == null)
                    return errors == 4097;
                if (values.Length != rank * Width || values.Any(x => x < 0 || x >= f.Modulus) || !HasProducts(values))
                    return false;
                Span<int> residual = stackalloc int[4096];
                FieldResidual(values, f.Modulus, residual);
                return CountNonzero(residual) == errors && (!alternate || errors > 0 && !SingleFieldProduct(residual, f.Modulus));
            }
        }
        return true;
    }
}
