using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static int[][]? s_coordToBlocks216;
        private static byte[][]? s_coordBlockLookup216;
        private static int[][] CoordToBlocks216 => s_coordToBlocks216 ??= BuildCoordToBlocks216();
        private static byte[][] CoordBlockLookup216 => s_coordBlockLookup216 ??= BuildCoordBlockLookup216();

        private static int[][] BuildCoordToBlocks216()
        {
            var res = new int[Width][];
            for (int h = 0; h < Width; h++)
            {
                int a = h / 16, c = h % 16;
                var list = new List<int>(54);
                for (int b = 0; b < 216; b++)
                    if (Array.IndexOf(BlockCoords216[b][a], c) >= 0)
                        list.Add(b);
                res[h] = [.. list];
            }
            return res;
        }

        private static byte[][] BuildCoordBlockLookup216()
        {
            var res = new byte[Width][];
            for (int h = 0; h < Width; h++)
            {
                // Zero means absent. Otherwise index the coordinate's 54 incident blocks
                // with a one-based byte so one ulong can hold a subset of them.
                var map = new byte[216];
                int[] blocks = CoordToBlocks216[h];
                for (int i = 0; i < blocks.Length; i++)
                    map[blocks[i]] = (byte)(i + 1);
                res[h] = map;
            }
            return res;
        }

        // The score adds activity shortfall (weight 4), local rank-sum shortfall,
        // span shortfall (weight 3) and paired rank shortfall. Callers that need
        // only feasibility can stop on the first failed condition.
        internal static int BlockNeed4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv) =>
            ScoreBlock(x, p, blockId, inv, stopOnDeficit: false);

        internal static bool IsBlockClean4Law(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv) =>
            ScoreBlock(x, p, blockId, inv, stopOnDeficit: true) == 0;

        [SkipLocalsInit]
        private static int ScoreBlock(ReadOnlySpan<int> x, int p, int blockId, ReadOnlySpan<int> inv, bool stopOnDeficit)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((uint)blockId, 216u, nameof(blockId));
            ArgumentOutOfRangeException.ThrowIfNotEqual(x.Length % Width, 0, nameof(x));
            int n = x.Length / Width;
            if (PrimeFieldSimd.IsSmallPrime(p) && n <= 64)
                return ScoreBlockSmall(x, PrimeFieldSimd.GetSmallTable(p), blockId, stopOnDeficit);

            // Store the twelve restricted entries once per active product. A partially
            // filled inactive slot is overwritten by the next product.
            var block = BlockCoords216[blockId];
            Span<int> active = n <= 64 ? stackalloc int[12 * 64] : new int[12 * n];

            // Distinct leading coordinates give independent columns. For a paired
            // column, its leading coordinate comes from the two leading leg entries.
            uint lead0 = 0, lead1 = 0, lead2 = 0;
            uint pair0 = 0, pair1 = 0, pair2 = 0;
            int count = 0;
            for (int start = 0; start < x.Length; start += Width)
            {
                int offset = 12 * count;
                int a = ReadRestrictedLeg(x, start, block[0], p, active, offset);
                if (a < 0)
                    continue;
                int b = ReadRestrictedLeg(x, start + 16, block[1], p, active, offset + 4);
                if (b < 0)
                    continue;
                int c = ReadRestrictedLeg(x, start + 32, block[2], p, active, offset + 8);
                if (c < 0)
                    continue;
                count++;
                lead0 |= 1u << a;
                lead1 |= 1u << b;
                lead2 |= 1u << c;
                pair0 |= 1u << (4 * b + c);
                pair1 |= 1u << (4 * c + a);
                pair2 |= 1u << (4 * a + b);
            }
            active = active[..(12 * count)];
            int need = 4 * Math.Max(0, 7 - count);
            if (stopOnDeficit && need > 0)
                return need;

            Span<uint> leading = [lead0, lead1, lead2];
            Span<uint> paired = [pair0, pair1, pair2];
            for (int axis = 0; axis < 3; axis++)
            {
                int rankSum = count;
                for (int i = 4 * axis; rankSum < 8 && i < active.Length; i += 12)
                    if ((active[i] * active[i + 3] - active[i + 1] * active[i + 2]) % p != 0)
                        rankSum++;
                need += Math.Max(0, 8 - rankSum);
                if (stopOnDeficit && need > 0)
                    return need;
                if (leading[axis] != 0b1111)
                    need += 3 * (4 - RestrictedRank(active, axis, paired: false, p, inv));
                if (stopOnDeficit && need > 0)
                    return need;
            }

            for (int axis = 0; axis < 3; axis++)
            {
                if (BitOperations.PopCount(paired[axis]) >= 7)
                    continue;
                need += 7 - RestrictedRank(active, axis, paired: true, p, inv);
                if (stopOnDeficit && need > 0)
                    return need;
            }
            return need;
        }

        [SkipLocalsInit]
        private static int ScoreBlockSmall(ReadOnlySpan<int> x, PrimeFieldSimd.SmallModTable tbl, int blockId, bool stopOnDeficit)
        {
            int p = tbl.P;
            ref byte bc = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(BlockCoordsFlat216), blockId * 12);
            int a0 = bc, a1 = Unsafe.Add(ref bc, 1), a2 = Unsafe.Add(ref bc, 2), a3 = Unsafe.Add(ref bc, 3);
            int b0 = Unsafe.Add(ref bc, 4), b1 = Unsafe.Add(ref bc, 5), b2 = Unsafe.Add(ref bc, 6), b3 = Unsafe.Add(ref bc, 7);
            int c0 = Unsafe.Add(ref bc, 8), c1 = Unsafe.Add(ref bc, 9), c2 = Unsafe.Add(ref bc, 10), c3 = Unsafe.Add(ref bc, 11);

            Span<byte> active = stackalloc byte[12 * 64];
            ref byte actRef = ref MemoryMarshal.GetReference(active);
            ref int xRef = ref MemoryMarshal.GetReference(x);
            int xLen = x.Length;

            uint lead0 = 0, lead1 = 0, lead2 = 0;
            uint pair0 = 0, pair1 = 0, pair2 = 0;
            int count = 0;
            for (int start = 0; start < xLen; start += Width)
            {
                int offset = 12 * count;
                int la = ReadRestrictedLegSmall(ref Unsafe.Add(ref xRef, start), a0, a1, a2, a3, p, ref Unsafe.Add(ref actRef, offset));
                if (la < 0)
                    continue;
                int lb = ReadRestrictedLegSmall(ref Unsafe.Add(ref xRef, start + 16), b0, b1, b2, b3, p, ref Unsafe.Add(ref actRef, offset + 4));
                if (lb < 0)
                    continue;
                int lc = ReadRestrictedLegSmall(ref Unsafe.Add(ref xRef, start + 32), c0, c1, c2, c3, p, ref Unsafe.Add(ref actRef, offset + 8));
                if (lc < 0)
                    continue;
                count++;
                lead0 |= 1u << la;
                lead1 |= 1u << lb;
                lead2 |= 1u << lc;
                pair0 |= 1u << (4 * lb + lc);
                pair1 |= 1u << (4 * lc + la);
                pair2 |= 1u << (4 * la + lb);
            }

            int need = 4 * Math.Max(0, 7 - count);
            if (stopOnDeficit && need > 0)
                return need;

            int actLen = 12 * count;
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            for (int axis = 0; axis < 3; axis++)
            {
                int rankSum = count;
                for (int i = 4 * axis; rankSum < 8 && i < actLen; i += 12)
                {
                    int p0 = Unsafe.Add(ref mulModRef, (Unsafe.Add(ref actRef, i) << 4) | Unsafe.Add(ref actRef, i + 3));
                    int p1 = Unsafe.Add(ref mulModRef, (Unsafe.Add(ref actRef, i + 1) << 4) | Unsafe.Add(ref actRef, i + 2));
                    if (p0 != p1)
                        rankSum++;
                }
                need += Math.Max(0, 8 - rankSum);
                if (stopOnDeficit && need > 0)
                    return need;
                uint lead = axis == 0 ? lead0 : axis == 1 ? lead1 : lead2;
                if (lead != 0b1111)
                    need += 3 * (4 - RestrictedLegRankBytesSmall(ref actRef, actLen, 4 * axis, tbl));
                if (stopOnDeficit && need > 0)
                    return need;
            }

            for (int axis = 0; axis < 3; axis++)
            {
                uint pm = axis == 0 ? pair0 : axis == 1 ? pair1 : pair2;
                if (BitOperations.PopCount(pm) >= 7)
                    continue;
                need += 7 - RestrictedPairedRankBytesSmall(ref actRef, actLen, axis, tbl);
                if (stopOnDeficit && need > 0)
                    return need;
            }
            return need;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int ReadRestrictedLegSmall(ref int legRef, int c0, int c1, int c2, int c3, int p, ref byte dst)
        {
            int a = Unsafe.Add(ref legRef, c0), b = Unsafe.Add(ref legRef, c1);
            int c = Unsafe.Add(ref legRef, c2), d = Unsafe.Add(ref legRef, c3);
            if ((a | b | c | d) == 0)
                return -1;
            if (((uint)a | (uint)b | (uint)c | (uint)d) >= (uint)p)
            {
                a = Mod(a, p);
                b = Mod(b, p);
                c = Mod(c, p);
                d = Mod(d, p);
            }
            dst = (byte)a;
            Unsafe.Add(ref dst, 1) = (byte)b;
            Unsafe.Add(ref dst, 2) = (byte)c;
            Unsafe.Add(ref dst, 3) = (byte)d;
            return a != 0 ? 0 : b != 0 ? 1 : c != 0 ? 2 : d != 0 ? 3 : -1;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int RestrictedLegRankBytesSmall(ref byte actRef, int actLen, int axisOff, PrimeFieldSimd.SmallModTable tbl)
        {
            ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte negRef = ref MemoryMarshal.GetArrayDataReference(tbl.Neg);
            ref byte modPRef = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);

            uint mask = 0;
            int rank = 0;
            int b01 = 0, b02 = 0, b03 = 0, b12 = 0, b13 = 0, b23 = 0;
            for (int i = axisOff; i < actLen; i += 12)
            {
                int v0 = Unsafe.Add(ref actRef, i);
                int v1 = Unsafe.Add(ref actRef, i + 1);
                int v2 = Unsafe.Add(ref actRef, i + 2);
                int v3 = Unsafe.Add(ref actRef, i + 3);
                if (v0 != 0)
                {
                    if ((mask & 1u) == 0)
                    {
                        if (++rank == 4)
                            return 4;
                        mask |= 1u;
                        int s = Unsafe.Add(ref invRef, v0) << 4;
                        b01 = Unsafe.Add(ref mulModRef, s | v1);
                        b02 = Unsafe.Add(ref mulModRef, s | v2);
                        b03 = Unsafe.Add(ref mulModRef, s | v3);
                        continue;
                    }
                    int f = Unsafe.Add(ref negRef, v0);
                    v1 = Unsafe.Add(ref modPRef, v1 + f * b01);
                    v2 = Unsafe.Add(ref modPRef, v2 + f * b02);
                    v3 = Unsafe.Add(ref modPRef, v3 + f * b03);
                }
                if (v1 != 0)
                {
                    if ((mask & 2u) == 0)
                    {
                        if (++rank == 4)
                            return 4;
                        mask |= 2u;
                        int s = Unsafe.Add(ref invRef, v1) << 4;
                        b12 = Unsafe.Add(ref mulModRef, s | v2);
                        b13 = Unsafe.Add(ref mulModRef, s | v3);
                        continue;
                    }
                    int f = Unsafe.Add(ref negRef, v1);
                    v2 = Unsafe.Add(ref modPRef, v2 + f * b12);
                    v3 = Unsafe.Add(ref modPRef, v3 + f * b13);
                }
                if (v2 != 0)
                {
                    if ((mask & 4u) == 0)
                    {
                        if (++rank == 4)
                            return 4;
                        mask |= 4u;
                        b23 = Unsafe.Add(ref mulModRef, (Unsafe.Add(ref invRef, v2) << 4) | v3);
                        continue;
                    }
                    v3 = Unsafe.Add(ref modPRef, v3 + Unsafe.Add(ref negRef, v2) * b23);
                }
                if (v3 != 0 && (mask & 8u) == 0)
                {
                    if (++rank == 4)
                        return 4;
                    mask |= 8u;
                }
            }
            return rank;
        }

        [SkipLocalsInit]
        private static int RestrictedPairedRankBytesSmall(ref byte actRef, int actLen, int axis, PrimeFieldSimd.SmallModTable tbl)
        {
            Span<byte> basis = stackalloc byte[16 * 16];
            ref byte basisRef = ref MemoryMarshal.GetReference(basis);
            uint basisMask = 0;
            int rank = 0;
            int u = 4 * ((axis + 1) % 3);
            int v = 4 * ((axis + 2) % 3);

            if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
            {
                var shufB = Vector128.Create((byte)0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
                var mod128 = tbl.Mod128;
                ref var mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
                ref var negMulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.NegMulLut128);
                ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
                for (int start = 0; start < actLen; start += 12)
                {
                    uint bPacked = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref actRef, start + u));
                    uint cPacked = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref actRef, start + v));
                    var vB = PrimeFieldSimd.ShuffleBytes16(Vector128.CreateScalar(bPacked).AsByte(), shufB);
                    var vC = Vector128.Create(cPacked).AsByte();
                    var col = PrimeFieldSimd.MultiplyBytes16ModSmall(vB, vC, tbl);
                    if (PrimeFieldSimd.TryInsertColumn16ModSmall(col, ref basisRef, ref basisMask,
                            mod128, ref mulLutRef, ref negMulLutRef, ref invRef,
                            skipStoreOnLast: true, rank, 7) && ++rank == 7)
                        return 7;
                }
                return rank;
            }

            Span<byte> colBuf = stackalloc byte[16];
            ref byte colRef = ref MemoryMarshal.GetReference(colBuf);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            for (int start = 0; start < actLen; start += 12)
            {
                int su = start + u, sv = start + v;
                uint nz = BuildPairedCol16Scalar(
                    Unsafe.Add(ref actRef, su), Unsafe.Add(ref actRef, su + 1), Unsafe.Add(ref actRef, su + 2), Unsafe.Add(ref actRef, su + 3),
                    Unsafe.Add(ref actRef, sv), Unsafe.Add(ref actRef, sv + 1), Unsafe.Add(ref actRef, sv + 2), Unsafe.Add(ref actRef, sv + 3),
                    ref colRef, ref mulModRef);
                if (PrimeFieldSimd.TryInsertColumn16ModSmallScalar(ref colRef, nz, ref basisRef, ref basisMask, tbl,
                        skipStoreOnLast: true, rank, 7) && ++rank == 7)
                    return 7;
            }
            return rank;
        }

        // A negative result means the restricted leg vanishes over the field.
        private static int ReadRestrictedLeg(ReadOnlySpan<int> x, int start, int[] coords, int p, Span<int> active, int offset)
        {
            int a = x[start + coords[0]], b = x[start + coords[1]];
            int c = x[start + coords[2]], d = x[start + coords[3]];
            if ((a | b | c | d) == 0)
                return -1;
            if ((uint)a >= (uint)p)
                a = Mod(a, p);
            if ((uint)b >= (uint)p)
                b = Mod(b, p);
            if ((uint)c >= (uint)p)
                c = Mod(c, p);
            if ((uint)d >= (uint)p)
                d = Mod(d, p);
            active[offset] = a;
            active[offset + 1] = b;
            active[offset + 2] = c;
            active[offset + 3] = d;
            return a != 0 ? 0 : b != 0 ? 1 : c != 0 ? 2 : d != 0 ? 3 : -1;
        }

        // Form columns only until the required rank is reached.
        [SkipLocalsInit]
        private static int RestrictedRank(ReadOnlySpan<int> active, int axis, bool paired, int p, ReadOnlySpan<int> inverse)
        {
            int required = paired ? 7 : 4;
            Span<int> column = stackalloc int[16];
            Span<int> basis = stackalloc int[16 * 16];
            Span<uint> supports = stackalloc uint[16];
            supports.Clear();
            int rank = 0;
            int u = 4 * ((axis + 1) % 3), v = 4 * ((axis + 2) % 3);
            for (int start = 0; start < active.Length; start += 12)
            {
                uint support = 0;
                if (paired)
                {
                    column.Clear();
                    for (int i = 0; i < 4; i++)
                    {
                        int left = active[start + u + i];
                        if (left == 0)
                            continue;
                        for (int j = 0; j < 4; j++)
                        {
                            int value = left * active[start + v + j];
                            if (value == 0)
                                continue;
                            int pos = 4 * i + j;
                            column[pos] = value % p;
                            support |= 1u << pos;
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < 4; i++)
                    {
                        column[i] = active[start + 4 * axis + i];
                        if (column[i] != 0)
                            support |= 1u << i;
                    }
                }
                if (!AddBlockColumn(column, support, basis, supports, p, inverse))
                    continue;
                if (++rank == required)
                    return rank;
            }
            return rank;
        }

        // Recruitment already has the paired columns in a dense row-major matrix.
        [SkipLocalsInit]
        private static int CappedBlockRank(Span<int> matrix, int columns, int rows, int required,
            int p, ReadOnlySpan<int> inverse)
        {
            if (required <= 0)
                return 0;
            if (PrimeFieldSimd.IsSmallPrime(p) && rows <= 16)
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                Span<byte> basisB = stackalloc byte[16 * 16];
                Span<byte> colBuf = stackalloc byte[16];
                ref byte basisRef = ref MemoryMarshal.GetReference(basisB);
                ref byte colRef = ref MemoryMarshal.GetReference(colBuf);
                ref int matRef = ref MemoryMarshal.GetReference(matrix);
                var mod128 = tbl.Mod128;
                ref var mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
                ref var negMulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.NegMulLut128);
                ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
                uint basisMask = 0;
                int rankB = 0;
                for (int col = 0; col < columns; col++)
                {
                    colBuf.Clear();
                    uint nz = 0;
                    for (int row = 0; row < rows; row++)
                    {
                        int raw = Unsafe.Add(ref matRef, row * columns + col);
                        int val = (uint)raw < (uint)p ? raw : Mod(raw, p);
                        if (val != 0)
                        {
                            Unsafe.Add(ref colRef, row) = (byte)val;
                            nz |= 1u << row;
                        }
                    }
                    if (nz == 0)
                        continue;
                    bool added = (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
                        ? PrimeFieldSimd.TryInsertColumn16ModSmall(Vector128.LoadUnsafe(ref colRef),
                            ref basisRef, ref basisMask, mod128, ref mulLutRef, ref negMulLutRef, ref invRef,
                            skipStoreOnLast: true, rankB, required)
                        : PrimeFieldSimd.TryInsertColumn16ModSmallScalar(ref colRef, nz,
                            ref basisRef, ref basisMask, tbl, skipStoreOnLast: true, rankB, required);
                    if (added && ++rankB == required)
                        return rankB;
                }
                return rankB;
            }

            Span<int> column = stackalloc int[16];
            Span<int> basis = stackalloc int[16 * 16];
            Span<uint> supports = stackalloc uint[16];
            supports.Clear();
            int rank = 0;
            for (int col = 0; col < columns; col++)
            {
                uint support = 0;
                for (int row = 0; row < rows; row++)
                {
                    column[row] = matrix[row * columns + col];
                    if (column[row] != 0)
                        support |= 1u << row;
                }
                if (!AddBlockColumn(column, support, basis, supports, p, inverse))
                    continue;
                if (++rank == required)
                    return rank;
            }
            return rank;
        }

        // Pivot columns have an implicit leading one. Only entries in their
        // support masks participate, including after cancellation modulo p.
        private static bool AddBlockColumn(Span<int> column, uint support, Span<int> basis, Span<uint> supports,
            int p, ReadOnlySpan<int> inverse)
        {
            while (support != 0)
            {
                int pivot = BitOperations.TrailingZeroCount(support);
                int offset = pivot * 16;
                uint previous = supports[pivot];
                if (previous == 0)
                {
                    supports[pivot] = support;
                    int scale = inverse[column[pivot]];
                    for (uint tail = support & (support - 1); tail != 0; tail &= tail - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(tail);
                        basis[offset + j] = column[j] * scale % p;
                    }
                    return true;
                }

                support &= support - 1;
                int factor = p - column[pivot];
                for (uint tail = previous & (previous - 1); tail != 0; tail &= tail - 1)
                {
                    int j = BitOperations.TrailingZeroCount(tail);
                    column[j] = (column[j] + factor * basis[offset + j]) % p;
                    if (column[j] == 0)
                        support &= ~(1u << j);
                    else
                        support |= 1u << j;
                }
            }
            return false;
        }

        [SkipLocalsInit]
        private static bool IsDualFrameClean4Law(int[] x, int p, int[]? evalBasis)
        {
            if (evalBasis is not { Length: 48 } || IsIdentityFrame48(evalBasis))
                return true;
            int[]? cachedInv = PrimeFieldSimd.TryGetInverseTable(p);
            Span<int> invBuf = cachedInv is null ? (p <= 512 ? stackalloc int[p] : new int[p]) : default;
            if (cachedInv is null)
            {
                invBuf[0] = 0;
                for (int v = 1; v < p; v++)
                    invBuf[v] = Reciprocal(v, p);
            }
            ReadOnlySpan<int> inv = cachedInv is not null ? cachedInv : invBuf;
            Span<int> orig = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
            RestoreOriginalFrame(x, evalBasis, p, orig);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(orig, p, b, inv))
                    return false;
            return true;
        }
    }
}
