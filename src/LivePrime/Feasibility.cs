using System.Buffers;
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
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int MatrixRank4x4CanonicalInline(ref int mRef, uint nz, PrimeFieldSimd.SmallModTable tbl)
        {
            if (nz == 0)
                return 0;
            uint r0 = nz & 0xFu;
            uint r1 = (nz >> 4) & 0xFu;
            uint r2 = (nz >> 8) & 0xFu;
            uint r3 = (nz >> 12) & 0xFu;
            uint colUnion = r0 | r1 | r2 | r3;
            int nc = BitOperations.PopCount(colUnion);
            if (nc == 1)
                return 1;
            int nr = (r0 != 0 ? 1 : 0) + (r1 != 0 ? 1 : 0) + (r2 != 0 ? 1 : 0) + (r3 != 0 ? 1 : 0);
            if (nr == 1)
                return 1;

            if (nr == 2)
            {
                int rowA = r0 != 0 ? 0 : (r1 != 0 ? 4 : 8);
                int rowB = r3 != 0 ? 12 : (r2 != 0 ? 8 : 4);
                uint mA = (nz >> rowA) & 0xFu;
                uint mB = (nz >> rowB) & 0xFu;
                if (mA != mB)
                    return 2;
                int c0 = BitOperations.TrailingZeroCount(mA);
                int a0 = Unsafe.Add(ref mRef, rowA + c0) << 4;
                int b0 = Unsafe.Add(ref mRef, rowB + c0) << 4;
                ref byte mulMod = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
                for (uint rest = mA & (mA - 1); rest != 0; rest &= rest - 1)
                {
                    int c = BitOperations.TrailingZeroCount(rest);
                    if (Unsafe.Add(ref mulMod, a0 | Unsafe.Add(ref mRef, rowB + c)) !=
                        Unsafe.Add(ref mulMod, b0 | Unsafe.Add(ref mRef, rowA + c)))
                        return 2;
                }
                return 1;
            }

            uint dupCols = (r0 & r1) | (r0 & r2) | (r0 & r3) | (r1 & r2) | (r1 & r3) | (r2 & r3);
            uint uniqueCols = colUnion & ~dupCols;
            if ((r0 == 0 || (r0 & uniqueCols) != 0) &&
                (r1 == 0 || (r1 & uniqueCols) != 0) &&
                (r2 == 0 || (r2 & uniqueCols) != 0) &&
                (r3 == 0 || (r3 & uniqueCols) != 0))
                return nr;

            return MatrixRank4x4SmallCanonical(ref mRef, tbl);
        }

        [SkipLocalsInit]
        internal static int MatrixRank4x4(ReadOnlySpan<int> m16, int p)
        {
            ref int mRef = ref MemoryMarshal.GetReference(m16);
            if (PrimeFieldSimd.IsSmallPrime(p) && IsCanonical16(ref mRef, p, out uint nz))
                return MatrixRank4x4CanonicalInline(ref mRef, nz, PrimeFieldSimd.GetSmallTable(p));
            return MatrixRank4x4General(m16, p);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsCanonical16(ref int mRef, int p, out uint nzMask)
        {
            uint uLim = (uint)p;
            if (Vector512.IsHardwareAccelerated)
            {
                var v = Vector512.LoadUnsafe(ref mRef);
                if (Vector512.GreaterThanOrEqualAny(v.AsUInt32(), Vector512.Create(uLim)))
                {
                    nzMask = 0;
                    return false;
                }
                nzMask = (uint)Vector512.GreaterThan(v, Vector512<int>.Zero).ExtractMostSignificantBits();
                return true;
            }
            if (Vector256.IsHardwareAccelerated)
            {
                var lo = Vector256.LoadUnsafe(ref mRef);
                var hi = Vector256.LoadUnsafe(ref mRef, 8);
                if (Vector256.GreaterThanOrEqualAny(Vector256.Max(lo.AsUInt32(), hi.AsUInt32()), Vector256.Create(uLim)))
                {
                    nzMask = 0;
                    return false;
                }
                var zero = Vector256<int>.Zero;
                uint mLo = Vector256.GreaterThan(lo, zero).ExtractMostSignificantBits();
                uint mHi = Vector256.GreaterThan(hi, zero).ExtractMostSignificantBits();
                nzMask = mLo | (mHi << 8);
                return true;
            }
            if (Vector128.IsHardwareAccelerated)
            {
                var v0 = Vector128.LoadUnsafe(ref mRef);
                var v1 = Vector128.LoadUnsafe(ref mRef, 4);
                var v2 = Vector128.LoadUnsafe(ref mRef, 8);
                var v3 = Vector128.LoadUnsafe(ref mRef, 12);
                var mx = Vector128.Max(Vector128.Max(v0.AsUInt32(), v1.AsUInt32()), Vector128.Max(v2.AsUInt32(), v3.AsUInt32()));
                if (Vector128.GreaterThanOrEqualAny(mx, Vector128.Create(uLim)))
                {
                    nzMask = 0;
                    return false;
                }
                var zero = Vector128<int>.Zero;
                uint m0 = Vector128.GreaterThan(v0, zero).ExtractMostSignificantBits();
                uint m1 = Vector128.GreaterThan(v1, zero).ExtractMostSignificantBits();
                uint m2 = Vector128.GreaterThan(v2, zero).ExtractMostSignificantBits();
                uint m3 = Vector128.GreaterThan(v3, zero).ExtractMostSignificantBits();
                nzMask = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
                return true;
            }
            uint mask = 0;
            for (int i = 0; i < 16; i++)
            {
                uint v = (uint)Unsafe.Add(ref mRef, i);
                if (v >= uLim)
                {
                    nzMask = 0;
                    return false;
                }
                if (v != 0)
                    mask |= 1u << i;
            }
            nzMask = mask;
            return true;
        }

        [SkipLocalsInit]
        private static int MatrixRank4x4SmallCanonical(ref int mRef, PrimeFieldSimd.SmallModTable tbl)
        {
            Span<byte> m = stackalloc byte[16];
            PrimeFieldSimd.PackLeg16ToBytes(ref mRef).StoreUnsafe(ref MemoryMarshal.GetReference(m));
            int p = tbl.P;
            ref byte inv = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte modP = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
            ref byte mulMod = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            int rk = 0;
            for (int c = 0; c < 4 && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && m[4 * piv + c] == 0)
                    piv++;
                if (piv == 4)
                    continue;
                int rkOff = 4 * rk;
                if (piv != rk)
                {
                    int pivOff = 4 * piv;
                    for (int j = c; j < 4; j++)
                        (m[rkOff + j], m[pivOff + j]) = (m[pivOff + j], m[rkOff + j]);
                }
                int scale = Unsafe.Add(ref inv, m[rkOff + c]);
                if (scale != 1)
                {
                    int sShift = scale << 4;
                    for (int j = c + 1; j < 4; j++)
                        m[rkOff + j] = Unsafe.Add(ref mulMod, sShift | m[rkOff + j]);
                }
                for (int i = rk + 1; i < 4; i++)
                {
                    int iOff = 4 * i;
                    int v = m[iOff + c];
                    if (v == 0)
                        continue;
                    int mult = p - v;
                    for (int j = c + 1; j < 4; j++)
                        m[iOff + j] = Unsafe.Add(ref modP, m[iOff + j] + mult * m[rkOff + j]);
                }
                rk++;
            }
            return rk;
        }

        [SkipLocalsInit]
        private static int MatrixRank4x4General(ReadOnlySpan<int> m16, int p)
        {
            Span<int> m = stackalloc int[16];
            m16.CopyTo(m);
            int rk = 0;
            for (int c = 0; c < 4 && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && Mod(m[4 * piv + c], p) == 0)
                    piv++;
                if (piv == 4)
                    continue;
                if (piv != rk)
                    for (int j = c; j < 4; j++)
                        (m[4 * rk + j], m[4 * piv + j]) = (m[4 * piv + j], m[4 * rk + j]);
                int pivotVal = Mod(m[4 * rk + c], p);
                m[4 * rk + c] = pivotVal;
                for (int i = rk + 1; i < 4; i++)
                {
                    int v = Mod(m[4 * i + c], p);
                    if (v == 0)
                        continue;
                    for (int j = c + 1; j < 4; j++)
                        m[4 * i + j] = Mod((long)m[4 * i + j] * pivotVal - (long)v * m[4 * rk + j], p);
                    m[4 * i + c] = 0;
                }
                rk++;
            }
            return rk;
        }

        internal static int AxisMatrixRankSum(ReadOnlySpan<int> x, int axis, int p)
        {
            int sum = 0;
            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                ref int xRef = ref MemoryMarshal.GetReference(x);
                for (int off = 16 * axis; off < x.Length; off += Width)
                {
                    ref int mRef = ref Unsafe.Add(ref xRef, off);
                    sum += IsCanonical16(ref mRef, p, out uint nz)
                        ? MatrixRank4x4CanonicalInline(ref mRef, nz, tbl)
                        : MatrixRank4x4General(x.Slice(off, 16), p);
                }
                return sum;
            }
            for (int off = 16 * axis; off < x.Length; off += Width)
                sum += MatrixRank4x4General(x.Slice(off, 16), p);
            return sum;
        }

        internal static int[] MatrixRankSums(int[] x, int p) =>
            [AxisMatrixRankSum(x, 0, p), AxisMatrixRankSum(x, 1, p), AxisMatrixRankSum(x, 2, p)];

        internal static int MinMatrixRankSum(int[] x, int p) =>
            Math.Min(AxisMatrixRankSum(x, 0, p), Math.Min(AxisMatrixRankSum(x, 1, p), AxisMatrixRankSum(x, 2, p)));

        private static readonly (ushort[][] Forward, ushort[][] Inverse) CrossMaps4096 = BuildCrossMap4096();
        internal static readonly ushort[][] CrossMap4096 = CrossMaps4096.Forward;
        internal static readonly ushort[][] CrossInvMap4096 = CrossMaps4096.Inverse;

        private static (ushort[][] Forward, ushort[][] Inverse) BuildCrossMap4096()
        {
            var maps = new ushort[3][];
            var invMaps = new ushort[3][];
            Span<int> coords = stackalloc int[3];
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                var map = new ushort[4096];
                var invMap = new ushort[4096];
                for (int u = 0; u < 4096; u++)
                {
                    coords[0] = u >> 8;
                    coords[1] = (u >> 4) & 15;
                    coords[2] = u & 15;
                    int ia = coords[a], ib = coords[b], ic = coords[c];
                    int row64 = 16 * (ia >> 2) + ib;
                    int col64 = 16 * (ic & 3) + 4 * (ia & 3) + (ic >> 2);
                    ushort flat = (ushort)(row64 * 64 + col64);
                    map[u] = flat;
                    invMap[flat] = (ushort)u;
                }
                maps[a] = map;
                invMaps[a] = invMap;
            }
            return (maps, invMaps);
        }

        [ThreadStatic]
        private static byte[]? tlsCrossByteMat;

        [ThreadStatic]
        private static int tlsCrossByteMatOffset;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Span<byte> GetAlignedCrossMat()
        {
            byte[]? buf = tlsCrossByteMat;
            if (buf is null)
                return InitAlignedCrossMat();
            return buf.AsSpan(tlsCrossByteMatOffset, 4096);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe Span<byte> InitAlignedCrossMat()
        {
            byte[] buf = GC.AllocateArray<byte>(4096 + 64, pinned: true);
            nuint addr = (nuint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(buf));
            int offset = (int)((64 - (addr & 63)) & 63);
            tlsCrossByteMat = buf;
            tlsCrossByteMatOffset = offset;
            return buf.AsSpan(offset, 4096);
        }

        // Exact 64x64 Strassen cross-flattenings Psi_a(P): T_4 maps to I_64 and
        // each rank-1 product maps to a 64x64 matrix of rank rk_{4x4}(L_r^{(a)}),
        // yielding ||R||_0 >= 64 - min_a rk_{64x64}(Psi_a(P)) >= 64 - min_a sum_r rk(L_r^{(a)}).
        [SkipLocalsInit]
        internal static int[] CrossFlatteningRanks(int[] x, int p, int[]? residual = null)
        {
            int[] res = residual ?? FieldResidual(x, p);
            int[] ranks = new int[3];
            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                Span<byte> bMat = GetAlignedCrossMat();
                ref byte matRef = ref MemoryMarshal.GetReference(bMat);
                ref byte inv = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
                ref byte modP = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
                bool canonicalRes = PrimeFieldSimd.AllInCanonicalRange(res, p);
                ref int resRef = ref MemoryMarshal.GetArrayDataReference(res);

                // Collect nonzero residual entries once so all three modes scatter only nnz cells.
                Span<ushort> nzIdx = stackalloc ushort[4096];
                Span<byte> nzVal = stackalloc byte[4096];
                ref ushort nzIdxRef = ref MemoryMarshal.GetReference(nzIdx);
                ref byte nzValRef = ref MemoryMarshal.GetReference(nzVal);
                int nnz = 0;
                if (canonicalRes)
                {
                    for (int u = 0; u < 4096; u += 16)
                    {
                        uint m = PrimeFieldSimd.NonZeroMask16(ref Unsafe.Add(ref resRef, u));
                        for (; m != 0; m &= m - 1)
                        {
                            int k = u + BitOperations.TrailingZeroCount(m);
                            Unsafe.Add(ref nzIdxRef, nnz) = (ushort)k;
                            Unsafe.Add(ref nzValRef, nnz) = (byte)Unsafe.Add(ref resRef, k);
                            nnz++;
                        }
                    }
                }
                else
                {
                    for (int u = 0; u < 4096; u++)
                    {
                        int ru = Mod(Unsafe.Add(ref resRef, u), p);
                        if (ru == 0)
                            continue;
                        Unsafe.Add(ref nzIdxRef, nnz) = (ushort)u;
                        Unsafe.Add(ref nzValRef, nnz) = (byte)ru;
                        nnz++;
                    }
                }

                for (int a = 0; a < 3; a++)
                {
                    bMat.Clear();
                    for (int d = 0; d < 64; d++)
                        Unsafe.Add(ref matRef, d * 65) = 1;
                    ref ushort mapRef = ref MemoryMarshal.GetArrayDataReference(CrossMap4096[a]);
                    for (int q = 0; q < nnz; q++)
                    {
                        int u = Unsafe.Add(ref nzIdxRef, q);
                        int ru = Unsafe.Add(ref nzValRef, q);
                        ref byte cell = ref Unsafe.Add(ref matRef, Unsafe.Add(ref mapRef, u));
                        int diff = cell - ru;
                        cell = (byte)(diff < 0 ? diff + p : diff);
                    }

                    int rk = 0;
                    for (int col = 0; col < 64 && rk < 64; col++)
                    {
                        int piv = rk;
                        while (piv < 64 && Unsafe.Add(ref matRef, (piv << 6) + col) == 0)
                            piv++;
                        if (piv == 64)
                            continue;
                        int rkOff = rk << 6;
                        ref byte pivRowRef = ref Unsafe.Add(ref matRef, rkOff);
                        if (piv != rk)
                        {
                            ref byte srcRowRef = ref Unsafe.Add(ref matRef, piv << 6);
                            if (Vector512.IsHardwareAccelerated)
                            {
                                var tmp = Vector512.LoadUnsafe(ref pivRowRef);
                                Vector512.LoadUnsafe(ref srcRowRef).StoreUnsafe(ref pivRowRef);
                                tmp.StoreUnsafe(ref srcRowRef);
                            }
                            else if (Vector256.IsHardwareAccelerated)
                            {
                                var t0 = Vector256.LoadUnsafe(ref pivRowRef);
                                var t1 = Vector256.LoadUnsafe(ref pivRowRef, 32);
                                Vector256.LoadUnsafe(ref srcRowRef).StoreUnsafe(ref pivRowRef);
                                Vector256.LoadUnsafe(ref srcRowRef, 32).StoreUnsafe(ref pivRowRef, 32);
                                t0.StoreUnsafe(ref srcRowRef);
                                t1.StoreUnsafe(ref srcRowRef, 32);
                            }
                            else
                            {
                                for (int j = col; j < 64; j++)
                                    (Unsafe.Add(ref pivRowRef, j), Unsafe.Add(ref srcRowRef, j)) =
                                        (Unsafe.Add(ref srcRowRef, j), Unsafe.Add(ref pivRowRef, j));
                            }
                        }

                        int scale = Unsafe.Add(ref inv, Unsafe.Add(ref pivRowRef, col));
                        if (Avx512BW.IsSupported)
                        {
                            var pv = Vector512.LoadUnsafe(ref pivRowRef);
                            ref Vector512<byte> lut512Ref = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut512);
                            if (scale != 1)
                            {
                                pv = Avx512BW.Shuffle(Unsafe.Add(ref lut512Ref, scale), pv);
                                pv.StoreUnsafe(ref pivRowRef);
                            }
                            var mod512 = tbl.Mod512;
                            for (int i = rk + 1; i < 64; i++)
                            {
                                ref byte rowRef = ref Unsafe.Add(ref matRef, i << 6);
                                byte f = Unsafe.Add(ref rowRef, col);
                                if (f == 0)
                                    continue;
                                var prod = Avx512BW.Shuffle(Unsafe.Add(ref lut512Ref, p - f), pv);
                                var sum = Vector512.LoadUnsafe(ref rowRef) + prod;
                                Vector512.Min(sum, sum - mod512).StoreUnsafe(ref rowRef);
                            }
                        }
                        else if (Avx2.IsSupported)
                        {
                            int start = col & ~31;
                            int tailLen = 64 - start;
                            PrimeFieldSimd.RowScaleModSmall(ref Unsafe.Add(ref pivRowRef, start), tailLen, scale, tbl);
                            for (int i = rk + 1; i < 64; i++)
                            {
                                ref byte rowRef = ref Unsafe.Add(ref matRef, i << 6);
                                byte f = Unsafe.Add(ref rowRef, col);
                                if (f == 0)
                                    continue;
                                PrimeFieldSimd.RowAddMulModSmall(
                                    ref Unsafe.Add(ref rowRef, start),
                                    ref Unsafe.Add(ref pivRowRef, start),
                                    tailLen, p - f, tbl);
                            }
                        }
                        else if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
                        {
                            int start = col & ~15;
                            int tailLen = 64 - start;
                            PrimeFieldSimd.RowScaleModSmall(ref Unsafe.Add(ref pivRowRef, start), tailLen, scale, tbl);
                            for (int i = rk + 1; i < 64; i++)
                            {
                                ref byte rowRef = ref Unsafe.Add(ref matRef, i << 6);
                                byte f = Unsafe.Add(ref rowRef, col);
                                if (f == 0)
                                    continue;
                                PrimeFieldSimd.RowAddMulModSmall(
                                    ref Unsafe.Add(ref rowRef, start),
                                    ref Unsafe.Add(ref pivRowRef, start),
                                    tailLen, p - f, tbl);
                            }
                        }
                        else
                        {
                            Unsafe.Add(ref pivRowRef, col) = 1;
                            if (scale != 1)
                            {
                                ref byte mulRow = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(tbl.MulMod), scale << 4);
                                for (int j = col + 1; j < 64; j++)
                                    Unsafe.Add(ref pivRowRef, j) = Unsafe.Add(ref mulRow, Unsafe.Add(ref pivRowRef, j));
                            }
                            for (int i = rk + 1; i < 64; i++)
                            {
                                ref byte rowRef = ref Unsafe.Add(ref matRef, i << 6);
                                byte f = Unsafe.Add(ref rowRef, col);
                                if (f == 0)
                                    continue;
                                Unsafe.Add(ref rowRef, col) = 0;
                                int mult = p - f;
                                for (int j = col + 1; j < 64; j++)
                                    Unsafe.Add(ref rowRef, j) = Unsafe.Add(ref modP,
                                        Unsafe.Add(ref rowRef, j) + mult * Unsafe.Add(ref pivRowRef, j));
                            }
                        }
                        rk++;
                    }
                    ranks[a] = rk;
                }
                return ranks;
            }

            int[] mat = new int[64 * 64];
            for (int a = 0; a < 3; a++)
            {
                Array.Clear(mat);
                for (int d = 0; d < 64; d++)
                    mat[d * 65] = 1;
                var map = CrossMap4096[a];
                for (int u = 0; u < 4096; u++)
                {
                    int ru = res[u];
                    if (ru == 0)
                        continue;
                    int pos = map[u];
                    mat[pos] = Mod(mat[pos] - ru, p);
                }
                int rk = 0;
                for (int col = 0; col < 64 && rk < 64; col++)
                {
                    int piv = rk;
                    while (piv < 64 && mat[piv * 64 + col] == 0)
                        piv++;
                    if (piv == 64)
                        continue;
                    if (piv != rk)
                        for (int j = col; j < 64; j++)
                            (mat[rk * 64 + j], mat[piv * 64 + j]) = (mat[piv * 64 + j], mat[rk * 64 + j]);
                    int inv = Reciprocal(mat[rk * 64 + col], p);
                    for (int j = col; j < 64; j++)
                        mat[rk * 64 + j] = mat[rk * 64 + j] * inv % p;
                    for (int i = rk + 1; i < 64; i++)
                    {
                        int f = mat[i * 64 + col];
                        if (f == 0)
                            continue;
                        for (int j = col; j < 64; j++)
                            mat[i * 64 + j] = Mod(mat[i * 64 + j] - f * mat[rk * 64 + j], p);
                    }
                    rk++;
                }
                ranks[a] = rk;
            }
            return ranks;
        }

        // Computes exact 64x64 cross-flattening ranks rk(Psi_a(P)) together with the exact coordinate
        // support unions of the left nullspace ker(Psi_a(P)^T) (leftRowMasks3[a]) and right nullspace
        // ker(Psi_a(P)) (rightColMasks3[a]) via full Gauss-Jordan RREF over F_p.
        // Any rank-1 cross-flattening perturbation Delta Psi_a = x y^T with supp(x) \cap leftRowMasks3[a] == empty
        // or supp(y) \cap rightColMasks3[a] == empty leaves im(Psi_a) or im(Psi_a^T) unchanged and cannot raise rk(Psi_a).
        [SkipLocalsInit]
        internal static void ComputeCrossFlatteningNullspaceMasks(
            int[] x, int p, int[]? residual,
            Span<int> ranks3, Span<ulong> leftRowMasks3, Span<ulong> rightColMasks3)
        {
            int[] res = residual ?? FieldResidual(x, p);
            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                byte[] rented = ArrayPool<byte>.Shared.Rent(8192);
                Span<byte> mat = rented.AsSpan(0, 4096);
                Span<byte> matT = rented.AsSpan(4096, 4096);

                for (int a = 0; a < 3; a++)
                {
                    mat.Clear();
                    for (int d = 0; d < 64; d++)
                        mat[d * 65] = 1;
                    var map = CrossMap4096[a];
                    for (int u = 0; u < 4096; u++)
                    {
                        int ru = res[u];
                        if (ru == 0)
                            continue;
                        int v = (uint)ru < (uint)p ? ru : Mod(ru, p);
                        if (v == 0)
                            continue;
                        int pos = map[u];
                        int diff = mat[pos] - v;
                        mat[pos] = (byte)(diff < 0 ? diff + p : diff);
                    }

                    for (int r = 0; r < 64; r++)
                    {
                        int rOff = r << 6;
                        for (int c = 0; c < 64; c++)
                            matT[(c << 6) + r] = mat[rOff + c];
                    }

                    ranks3[a] = RrefNullspaceSupport64Small(mat, tbl, out rightColMasks3[a]);
                    _ = RrefNullspaceSupport64Small(matT, tbl, out leftRowMasks3[a]);
                }

                ArrayPool<byte>.Shared.Return(rented);
                return;
            }

            ComputeCrossFlatteningNullspaceMasksGeneral(res, p, ranks3, leftRowMasks3, rightColMasks3);
        }

        [SkipLocalsInit]
        private static int RrefNullspaceSupport64Small(
            Span<byte> m, PrimeFieldSimd.SmallModTable tbl, out ulong nullSupportMask)
        {
            int p = tbl.P;
            byte[] inv = tbl.Inv;
            byte[] modP = tbl.ModP;
            byte[] mulMod = tbl.MulMod;
            InlineBuf64<int> pivCols = default;
            ulong pivColBits = 0;
            int rk = 0;

            for (int col = 0; col < 64 && rk < 64; col++)
            {
                int piv = rk;
                while (piv < 64 && m[(piv << 6) + col] == 0)
                    piv++;
                if (piv == 64)
                    continue;
                int rkOff = rk << 6;
                if (piv != rk)
                {
                    int pivOff = piv << 6;
                    for (int j = col; j < 64; j++)
                        (m[rkOff + j], m[pivOff + j]) = (m[pivOff + j], m[rkOff + j]);
                }
                int scale = inv[m[rkOff + col]];
                m[rkOff + col] = 1;
                if (scale != 1)
                {
                    int sRow = scale << 4;
                    for (int j = col + 1; j < 64; j++)
                        m[rkOff + j] = mulMod[sRow | m[rkOff + j]];
                }
                for (int i = 0; i < 64; i++)
                {
                    if (i == rk)
                        continue;
                    int iOff = i << 6;
                    byte f = m[iOff + col];
                    if (f == 0)
                        continue;
                    m[iOff + col] = 0;
                    int mult = p - f;
                    for (int j = col + 1; j < 64; j++)
                        m[iOff + j] = modP[m[iOff + j] + mult * m[rkOff + j]];
                }
                pivCols[rk] = col;
                pivColBits |= 1UL << col;
                rk++;
            }

            ulong freeBits = ~pivColBits;
            ulong supp = freeBits;
            if (freeBits != 0)
            {
                for (int r = 0; r < rk; r++)
                {
                    int rOff = r << 6;
                    for (ulong fb = freeBits; fb != 0; fb &= fb - 1)
                    {
                        int fCol = BitOperations.TrailingZeroCount(fb);
                        if (m[rOff + fCol] != 0)
                        {
                            supp |= 1UL << pivCols[r];
                            break;
                        }
                    }
                }
            }
            nullSupportMask = supp;
            return rk;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ComputeCrossFlatteningNullspaceMasksGeneral(
            int[] res, int p, Span<int> ranks3, Span<ulong> leftRowMasks3, Span<ulong> rightColMasks3)
        {
            int[] mat = new int[4096];
            int[] matT = new int[4096];
            for (int a = 0; a < 3; a++)
            {
                Array.Clear(mat);
                for (int d = 0; d < 64; d++)
                    mat[d * 65] = 1;
                var map = CrossMap4096[a];
                for (int u = 0; u < 4096; u++)
                {
                    int ru = res[u];
                    if (ru == 0)
                        continue;
                    int pos = map[u];
                    mat[pos] = Mod(mat[pos] - ru, p);
                }
                for (int r = 0; r < 64; r++)
                    for (int c = 0; c < 64; c++)
                        matT[(c << 6) + r] = mat[(r << 6) + c];

                ranks3[a] = RrefNullspaceSupport64General(mat, p, out rightColMasks3[a]);
                _ = RrefNullspaceSupport64General(matT, p, out leftRowMasks3[a]);
            }
        }

        private static int RrefNullspaceSupport64General(int[] m, int p, out ulong nullSupportMask)
        {
            InlineBuf64<int> pivCols = default;
            ulong pivColBits = 0;
            int rk = 0;
            for (int col = 0; col < 64 && rk < 64; col++)
            {
                int piv = rk;
                while (piv < 64 && m[(piv << 6) + col] == 0)
                    piv++;
                if (piv == 64)
                    continue;
                int rkOff = rk << 6;
                if (piv != rk)
                {
                    int pivOff = piv << 6;
                    for (int j = col; j < 64; j++)
                        (m[rkOff + j], m[pivOff + j]) = (m[pivOff + j], m[rkOff + j]);
                }
                int inv = Reciprocal(m[rkOff + col], p);
                m[rkOff + col] = 1;
                if (inv != 1)
                {
                    for (int j = col + 1; j < 64; j++)
                        m[rkOff + j] = (int)((long)m[rkOff + j] * inv % p);
                }
                for (int i = 0; i < 64; i++)
                {
                    if (i == rk)
                        continue;
                    int iOff = i << 6;
                    int f = m[iOff + col];
                    if (f == 0)
                        continue;
                    m[iOff + col] = 0;
                    for (int j = col + 1; j < 64; j++)
                        m[iOff + j] = Mod(m[iOff + j] - (long)f * m[rkOff + j], p);
                }
                pivCols[rk] = col;
                pivColBits |= 1UL << col;
                rk++;
            }

            ulong freeBits = ~pivColBits;
            ulong supp = freeBits;
            if (freeBits != 0)
            {
                for (int r = 0; r < rk; r++)
                {
                    int rOff = r << 6;
                    for (ulong fb = freeBits; fb != 0; fb &= fb - 1)
                    {
                        int fCol = BitOperations.TrailingZeroCount(fb);
                        if (m[rOff + fCol] != 0)
                        {
                            supp |= 1UL << pivCols[r];
                            break;
                        }
                    }
                }
            }
            nullSupportMask = supp;
            return rk;
        }

        // Check cheap 4x4 matrix-rank sums and 47x16 leg spans before
        // running pivot-indexed 256xR paired-rank elimination.
        internal static bool FullFeasible(int[] x, int p) =>
            x.Length >= 40 * Width && x.Length % Width == 0 && HasProducts(x) &&
            MinMatrixRankSum(x, p) >= 64 &&
            LegRank(x, 0, p) == 16 && LegRank(x, 1, p) == 16 && LegRank(x, 2, p) == 16 &&
            FullPairedRanks(x, p);

        [SkipLocalsInit]
        internal static int LegColumnPivots(ReadOnlySpan<int> x, int axis, int p, Span<bool> hasCol)
        {
            if (PrimeFieldSimd.IsSmallPrime(p))
                return LegColumnPivotsSmall(x, axis, PrimeFieldSimd.GetSmallTable(p), hasCol);

            int n = x.Length / Width;
            Span<int> a = n <= 64 ? stackalloc int[n * 16] : new int[n * 16];
            for (int t = 0; t < n; t++)
                x.Slice(Width * t + 16 * axis, 16).CopyTo(a[(16 * t)..]);
            int rk = 0;
            for (int c = 0; c < 16 && rk < n; c++)
            {
                int piv = rk;
                while (piv < n && Mod(a[16 * piv + c], p) == 0)
                    piv++;
                if (piv == n)
                    continue;
                if (piv != rk)
                    for (int j = c; j < 16; j++)
                        (a[16 * rk + j], a[16 * piv + j]) = (a[16 * piv + j], a[16 * rk + j]);
                int inv = Reciprocal(a[16 * rk + c], p);
                // We only need pivot positions. Earlier pivot rows cannot affect future pivots.
                if (inv != 1)
                    for (int j = c + 1; j < 16; j++)
                        a[16 * rk + j] = Mod((long)a[16 * rk + j] * inv, p);
                for (int i = rk + 1; i < n; i++)
                {
                    int f = Mod(a[16 * i + c], p);
                    if (f == 0)
                        continue;
                    for (int j = c + 1; j < 16; j++)
                        a[16 * i + j] = Mod(a[16 * i + j] - (long)f * a[16 * rk + j], p);
                }
                hasCol[c] = true;
                rk++;
            }
            return rk;
        }

        // Incremental pivot-indexed row-echelon basis over F_p^{16}. The set of RREF pivot
        // columns is uniquely determined by the row space and exits immediately at rank 16.
        [SkipLocalsInit]
        private static int LegColumnPivotsSmall(ReadOnlySpan<int> x, int axis, PrimeFieldSimd.SmallModTable tbl, Span<bool> hasCol)
        {
            int p = tbl.P;
            ref int xRef = ref MemoryMarshal.GetReference(x);
            ref byte inv = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            uint pivMask = 0;
            int rk = 0;

            if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
            {
                Span<Vector128<byte>> basis = stackalloc Vector128<byte>[16];
                ref Vector128<byte> basisVecRef = ref MemoryMarshal.GetReference(basis);
                Span<byte> scratch = stackalloc byte[16];
                ref byte scratchRef = ref MemoryMarshal.GetReference(scratch);
                ref bool hasColRef = ref MemoryMarshal.GetReference(hasCol);
                var mod128 = tbl.Mod128;
                var zero = Vector128<byte>.Zero;
                ref Vector128<byte> mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);

                for (int off = 16 * axis; off < x.Length; off += Width)
                {
                    ref int legRef = ref Unsafe.Add(ref xRef, off);
                    Vector128<byte> v;
                    if (IsCanonical16(ref legRef, p, out uint nz))
                    {
                        if (nz == 0)
                            continue;
                        v = PrimeFieldSimd.PackLeg16ToBytes(ref legRef);
                    }
                    else
                    {
                        for (int j = 0; j < 16; j++)
                            Unsafe.Add(ref scratchRef, j) = (byte)Mod(Unsafe.Add(ref legRef, j), p);
                        v = Vector128.LoadUnsafe(ref scratchRef);
                        nz = Vector128.GreaterThan(v, zero).ExtractMostSignificantBits();
                        if (nz == 0)
                            continue;
                    }

                    while (nz != 0)
                    {
                        int c = BitOperations.TrailingZeroCount(nz);
                        byte vc = PrimeFieldSimd.ShuffleBytes16(v, Vector128.Create((byte)c)).ToScalar();
                        uint bit = 1u << c;
                        if ((pivMask & bit) == 0)
                        {
                            int scale = Unsafe.Add(ref inv, vc);
                            if (scale != 1)
                                v = PrimeFieldSimd.ShuffleBytes16(Unsafe.Add(ref mulLutRef, scale), v);
                            Unsafe.Add(ref basisVecRef, c) = v;
                            pivMask |= bit;
                            Unsafe.Add(ref hasColRef, c) = true;
                            if (++rk == 16)
                                return 16;
                            break;
                        }
                        var prod = PrimeFieldSimd.ShuffleBytes16(Unsafe.Add(ref mulLutRef, p - vc), Unsafe.Add(ref basisVecRef, c));
                        var sum = v + prod;
                        v = Vector128.Min(sum, sum - mod128);
                        nz = Vector128.GreaterThan(v, zero).ExtractMostSignificantBits();
                    }
                }
                return rk;
            }

            Span<byte> basisFlat = stackalloc byte[16 * 16];
            Span<byte> row = stackalloc byte[16];
            ref byte basisRef = ref MemoryMarshal.GetReference(basisFlat);
            ref byte rowRef = ref MemoryMarshal.GetReference(row);
            ref byte modP = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
            ref byte mulMod = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);

            for (int off = 16 * axis; off < x.Length; off += Width)
            {
                ref int legRef = ref Unsafe.Add(ref xRef, off);
                int first = -1;
                for (int j = 0; j < 16; j++)
                {
                    int val = Unsafe.Add(ref legRef, j);
                    byte b = (uint)val < (uint)p ? (byte)val : (byte)Mod(val, p);
                    Unsafe.Add(ref rowRef, j) = b;
                    if (b != 0 && first < 0)
                        first = j;
                }
                if (first < 0)
                    continue;

                for (int c = first; c < 16; c++)
                {
                    byte vc = Unsafe.Add(ref rowRef, c);
                    if (vc == 0)
                        continue;
                    uint bit = 1u << c;
                    ref byte bRow = ref Unsafe.Add(ref basisRef, c << 4);
                    if ((pivMask & bit) == 0)
                    {
                        int scale = Unsafe.Add(ref inv, vc);
                        Unsafe.Add(ref bRow, c) = 1;
                        if (scale == 1)
                        {
                            for (int j = c + 1; j < 16; j++)
                                Unsafe.Add(ref bRow, j) = Unsafe.Add(ref rowRef, j);
                        }
                        else
                        {
                            ref byte mulRow = ref Unsafe.Add(ref mulMod, scale << 4);
                            for (int j = c + 1; j < 16; j++)
                                Unsafe.Add(ref bRow, j) = Unsafe.Add(ref mulRow, Unsafe.Add(ref rowRef, j));
                        }
                        pivMask |= bit;
                        hasCol[c] = true;
                        if (++rk == 16)
                            return 16;
                        break;
                    }
                    int mult = p - vc;
                    for (int j = c + 1; j < 16; j++)
                        Unsafe.Add(ref rowRef, j) = Unsafe.Add(ref modP,
                            Unsafe.Add(ref rowRef, j) + mult * Unsafe.Add(ref bRow, j));
                }
            }
            return rk;
        }

        internal static int LegRank(ReadOnlySpan<int> x, int axis, int p)
        {
            Span<bool> cols = stackalloc bool[16];
            return LegColumnPivots(x, axis, p, cols);
        }

        internal static int[] LegSpans(int[] x, int p) =>
            [LegRank(x, 0, p), LegRank(x, 1, p), LegRank(x, 2, p)];

        internal static int[] PairedRanks(int[] x, int p)
        {
            int[] ranks = new int[3];
            MeasurePairedRanks(x, p, ranks, skipMode: -1, requireFull: false);
            return ranks;
        }

        private static bool MeasurePairedRanks(ReadOnlySpan<int> factors, int p, Span<int> ranks,
            int skipMode, bool requireFull, int onlyAxis = -1)
        {
            int n = factors.Length / Width;
            int startAxis = onlyAxis >= 0 ? onlyAxis : 0;
            int endAxis = onlyAxis >= 0 ? onlyAxis + 1 : 3;
            int[] rented = ArrayPool<int>.Shared.Rent(256 * n);
            try
            {
                Span<int> matrix = rented.AsSpan(0, 256 * n);
                for (int a = startAxis; a < endAxis; a++)
                {
                    if (a == skipMode)
                        continue;
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    matrix.Clear();
                    for (int t = 0; t < n; t++)
                        WritePairColumn(factors, t, b, c, p, matrix, n, t);
                    int rank = ReducePairs(matrix, n, n, p, pivots: default);
                    if (requireFull && rank != n)
                        return false;
                    if (!ranks.IsEmpty)
                        ranks[a] = rank;
                }
                return true;
            }
            finally
            {
                ArrayPool<int>.Shared.Return(rented);
            }
        }

        // 65 * 256 bytes, 64-byte aligned: slots 0..63 store echelon basis rows, slot 64 is scratch row.
        [ThreadStatic]
        private static byte[]? tlsPairedBasis;

        [ThreadStatic]
        private static int tlsPairedBasisOffset;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Span<byte> GetAlignedPairedBasis()
        {
            byte[]? buf = tlsPairedBasis;
            if (buf is null)
                return InitAlignedPairedBasis();
            return buf.AsSpan(tlsPairedBasisOffset, 65 * 256);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static unsafe Span<byte> InitAlignedPairedBasis()
        {
            byte[] buf = GC.AllocateArray<byte>(65 * 256 + 64, pinned: true);
            nuint addr = (nuint)Unsafe.AsPointer(ref MemoryMarshal.GetArrayDataReference(buf));
            int offset = (int)((64 - (addr & 63)) & 63);
            tlsPairedBasis = buf;
            tlsPairedBasisOffset = offset;
            return buf.AsSpan(offset, 65 * 256);
        }

        internal static bool HasProductsOnAxis(ReadOnlySpan<int> x, int axis, int p)
        {
            ref int xRef = ref MemoryMarshal.GetReference(x);
            for (int off = 16 * axis; off < x.Length; off += Width)
            {
                ref int legRef = ref Unsafe.Add(ref xRef, off);
                if (IsCanonical16(ref legRef, p, out uint nz))
                {
                    if (nz == 0)
                        return false;
                    continue;
                }
                bool any = false;
                for (int c = 0; c < 16; c++)
                    if (Mod(Unsafe.Add(ref legRef, c), p) != 0)
                    {
                        any = true;
                        break;
                    }
                if (!any)
                    return false;
            }
            return true;
        }

        internal static bool FullPairedRanks(int[] x, int p) =>
            FullPairedRanksCore(x, p, skipMode: -1);

        internal static bool FullPairedRanksSkippingMode(int[] x, int skipMode, int p) =>
            FullPairedRanksCore(x, p, skipMode);

        internal static bool IsAxisPairedFullRank(int[] x, int axis, int p) =>
            FullPairedRanksCore(x, p, skipMode: -1, onlyAxis: axis);

        // Pivot-column-indexed upper-triangular elimination over F_p^{256}:
        // each basis row b at pivot column pc has b[0..pc-1] == 0 and b[pc] == 1.
        // A new outer product b_t (x) c_t reduces only against occupied pivots
        // strictly ahead of its first unoccupied leading column, stopping immediately
        // upon hitting any free pivot column and preserving row sparsity.
        [SkipLocalsInit]
        private static bool FullPairedRanksCore(int[] x, int p, int skipMode, int onlyAxis = -1)
        {
            int n = x.Length / Width;
            if (n > 64 || !PrimeFieldSimd.IsSmallPrime(p) || !PrimeFieldSimd.AllInCanonicalRange(x, p))
                return MeasurePairedRanks(x, p, default, skipMode, requireFull: true, onlyAxis: onlyAxis);

            int startAxis = onlyAxis >= 0 ? onlyAxis : 0;
            int endAxis = onlyAxis >= 0 ? onlyAxis + 1 : 3;

            var tbl = PrimeFieldSimd.GetSmallTable(p);
            Span<byte> storage = GetAlignedPairedBasis();
            ref byte basisRef = ref MemoryMarshal.GetReference(storage);
            ref byte rowRef = ref Unsafe.Add(ref basisRef, 64 * 256);
            Span<byte> rowSpan = storage.Slice(64 * 256, 256);
            InlineBuf256<sbyte> slotOfColBuf = default;
            InlineBuf64<byte> maxColBuf = default;
            Span<sbyte> slotOfCol = slotOfColBuf;
            Span<byte> maxCol = maxColBuf;
            ref sbyte slotRef = ref MemoryMarshal.GetReference(slotOfCol);
            ref byte maxRef = ref MemoryMarshal.GetReference(maxCol);
            ref int xRef = ref MemoryMarshal.GetArrayDataReference(x);
            ref byte inv = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);

            if (Avx512BW.IsSupported)
            {
                var mod512 = tbl.Mod512;
                var zero512 = Vector512<byte>.Zero;
                ref Vector128<byte> lut128Ref = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
                ref Vector512<byte> lut512Ref = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut512);

                for (int a = startAxis; a < endAxis; a++)
                {
                    if (a == skipMode)
                        continue;
                    slotOfCol.Fill(-1);
                    int bOffAxis = 16 * ((a + 1) % 3);
                    int cOffAxis = 16 * ((a + 2) % 3);

                    for (int t = 0; t < n; t++)
                    {
                        int baseT = Width * t;
                        ref int bLeg = ref Unsafe.Add(ref xRef, baseT + bOffAxis);
                        uint maskB = PrimeFieldSimd.NonZeroMask16(ref bLeg);
                        if (maskB == 0)
                            return false;
                        var cVec = PrimeFieldSimd.PackLeg16ToBytes(ref Unsafe.Add(ref xRef, baseT + cOffAxis));
                        if (cVec == Vector128<byte>.Zero)
                            return false;

                        zero512.StoreUnsafe(ref rowRef, 0);
                        zero512.StoreUnsafe(ref rowRef, 64);
                        zero512.StoreUnsafe(ref rowRef, 128);
                        zero512.StoreUnsafe(ref rowRef, 192);
                        for (uint mb = maskB; mb != 0; mb &= mb - 1)
                        {
                            int j = BitOperations.TrailingZeroCount(mb);
                            int bj = Unsafe.Add(ref bLeg, j);
                            PrimeFieldSimd.ShuffleBytes16(Unsafe.Add(ref lut128Ref, bj), cVec).StoreUnsafe(ref rowRef, (nuint)(j << 4));
                        }

                        var r0 = Vector512.LoadUnsafe(ref rowRef, 0);
                        var r1 = Vector512.LoadUnsafe(ref rowRef, 64);
                        var r2 = Vector512.LoadUnsafe(ref rowRef, 128);
                        var r3 = Vector512.LoadUnsafe(ref rowRef, 192);
                        int curChunk = BitOperations.TrailingZeroCount(maskB) >> 2;

                        while (true)
                        {
                            int pc = FindFirstNonZero256Avx512(r0, r1, r2, r3, curChunk, zero512);
                            if (pc < 0)
                                return false;
                            curChunk = pc >> 6;
                            int slot = Unsafe.Add(ref slotRef, pc);
                            byte pv = Unsafe.Add(ref rowRef, pc);
                            if (slot < 0)
                            {
                                Unsafe.Add(ref slotRef, pc) = (sbyte)t;
                                if (t + 1 < n)
                                {
                                    int lastChunk = FindLastNonZeroChunk256Avx512(r0, r1, r2, r3, curChunk, zero512);
                                    Unsafe.Add(ref maxRef, t) = (byte)lastChunk;
                                    int scale = Unsafe.Add(ref inv, pv);
                                    ref byte dstRef = ref Unsafe.Add(ref basisRef, t << 8);
                                    if (scale != 1)
                                    {
                                        var sLut = Unsafe.Add(ref lut512Ref, scale);
                                        if (curChunk == 0)
                                            Avx512BW.Shuffle(sLut, r0).StoreUnsafe(ref dstRef, 0);
                                        if (curChunk <= 1 && lastChunk >= 1)
                                            Avx512BW.Shuffle(sLut, r1).StoreUnsafe(ref dstRef, 64);
                                        if (curChunk <= 2 && lastChunk >= 2)
                                            Avx512BW.Shuffle(sLut, r2).StoreUnsafe(ref dstRef, 128);
                                        if (lastChunk >= 3)
                                            Avx512BW.Shuffle(sLut, r3).StoreUnsafe(ref dstRef, 192);
                                    }
                                    else
                                    {
                                        if (curChunk == 0)
                                            r0.StoreUnsafe(ref dstRef, 0);
                                        if (curChunk <= 1 && lastChunk >= 1)
                                            r1.StoreUnsafe(ref dstRef, 64);
                                        if (curChunk <= 2 && lastChunk >= 2)
                                            r2.StoreUnsafe(ref dstRef, 128);
                                        if (lastChunk >= 3)
                                            r3.StoreUnsafe(ref dstRef, 192);
                                    }
                                }
                                break;
                            }

                            var mLut = Unsafe.Add(ref lut512Ref, p - pv);
                            int hiChunk = Unsafe.Add(ref maxRef, slot);
                            ref byte bRowRef = ref Unsafe.Add(ref basisRef, slot << 8);
                            if (curChunk == 0)
                            {
                                var sum = r0 + Avx512BW.Shuffle(mLut, Vector512.LoadUnsafe(ref bRowRef, 0));
                                r0 = Vector512.Min(sum, sum - mod512);
                                r0.StoreUnsafe(ref rowRef, 0);
                            }
                            if (curChunk <= 1 && hiChunk >= 1)
                            {
                                var sum = r1 + Avx512BW.Shuffle(mLut, Vector512.LoadUnsafe(ref bRowRef, 64));
                                r1 = Vector512.Min(sum, sum - mod512);
                                r1.StoreUnsafe(ref rowRef, 64);
                            }
                            if (curChunk <= 2 && hiChunk >= 2)
                            {
                                var sum = r2 + Avx512BW.Shuffle(mLut, Vector512.LoadUnsafe(ref bRowRef, 128));
                                r2 = Vector512.Min(sum, sum - mod512);
                                r2.StoreUnsafe(ref rowRef, 128);
                            }
                            if (hiChunk >= 3)
                            {
                                var sum = r3 + Avx512BW.Shuffle(mLut, Vector512.LoadUnsafe(ref bRowRef, 192));
                                r3 = Vector512.Min(sum, sum - mod512);
                                r3.StoreUnsafe(ref rowRef, 192);
                            }
                        }
                    }
                }
                return true;
            }

            if (Avx2.IsSupported || Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
            {
                var lut128 = tbl.MulLut128;
                int chunkShift = Avx2.IsSupported ? 5 : 4;
                int chunkMask = ~((1 << chunkShift) - 1);

                for (int a = startAxis; a < endAxis; a++)
                {
                    if (a == skipMode)
                        continue;
                    slotOfCol.Fill(-1);
                    int bOffAxis = 16 * ((a + 1) % 3);
                    int cOffAxis = 16 * ((a + 2) % 3);

                    for (int t = 0; t < n; t++)
                    {
                        int baseT = Width * t;
                        ref int bLeg = ref Unsafe.Add(ref xRef, baseT + bOffAxis);
                        uint maskB = PrimeFieldSimd.NonZeroMask16(ref bLeg);
                        if (maskB == 0)
                            return false;
                        var cVec = PrimeFieldSimd.PackLeg16ToBytes(ref Unsafe.Add(ref xRef, baseT + cOffAxis));
                        if (cVec == Vector128<byte>.Zero)
                            return false;

                        rowSpan.Clear();
                        for (uint mb = maskB; mb != 0; mb &= mb - 1)
                        {
                            int j = BitOperations.TrailingZeroCount(mb);
                            int bj = Unsafe.Add(ref bLeg, j);
                            PrimeFieldSimd.ShuffleBytes16(lut128[bj], cVec).StoreUnsafe(ref rowRef, (nuint)(j << 4));
                        }

                        int searchFrom = BitOperations.TrailingZeroCount(maskB) << 4;
                        while (true)
                        {
                            int rel = rowSpan[searchFrom..].IndexOfAnyExcept((byte)0);
                            if (rel < 0)
                                return false;
                            int pc = searchFrom + rel;
                            int slot = Unsafe.Add(ref slotRef, pc);
                            byte pv = Unsafe.Add(ref rowRef, pc);
                            if (slot < 0)
                            {
                                Unsafe.Add(ref slotRef, pc) = (sbyte)t;
                                if (t + 1 < n)
                                {
                                    int last = rowSpan.LastIndexOfAnyExcept((byte)0);
                                    int start = pc & chunkMask;
                                    int endAligned = (last + (1 << chunkShift)) & chunkMask;
                                    Unsafe.Add(ref maxRef, t) = (byte)(endAligned - 1);
                                    ref byte dstRef = ref Unsafe.Add(ref basisRef, t << 8);
                                    int scale = Unsafe.Add(ref inv, pv);
                                    PrimeFieldSimd.RowCopyScaleModSmall(
                                        ref Unsafe.Add(ref dstRef, start),
                                        ref Unsafe.Add(ref rowRef, start),
                                        endAligned - start, scale, tbl);
                                }
                                break;
                            }

                            int elimStart = pc & chunkMask;
                            int elimEnd = Unsafe.Add(ref maxRef, slot) + 1;
                            PrimeFieldSimd.RowAddMulModSmall(
                                ref Unsafe.Add(ref rowRef, elimStart),
                                ref Unsafe.Add(ref basisRef, (slot << 8) + elimStart),
                                elimEnd - elimStart, p - pv, tbl);
                            searchFrom = pc + 1;
                        }
                    }
                }
                return true;
            }

            // Scalar pivot-indexed path (zero divisions, sparse support iteration).
            ref byte modP = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
            ref byte mulMod = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            for (int a = startAxis; a < endAxis; a++)
            {
                if (a == skipMode)
                    continue;
                slotOfCol.Fill(-1);
                int bOffAxis = 16 * ((a + 1) % 3);
                int cOffAxis = 16 * ((a + 2) % 3);

                for (int t = 0; t < n; t++)
                {
                    int baseT = Width * t;
                    ref int bLeg = ref Unsafe.Add(ref xRef, baseT + bOffAxis);
                    ref int cLeg = ref Unsafe.Add(ref xRef, baseT + cOffAxis);
                    uint maskB = PrimeFieldSimd.NonZeroMask16(ref bLeg);
                    uint maskC = PrimeFieldSimd.NonZeroMask16(ref cLeg);
                    if (maskB == 0 || maskC == 0)
                        return false;
                    rowSpan.Clear();
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        int bjShift = Unsafe.Add(ref bLeg, j) << 4;
                        int rowOff = j << 4;
                        for (uint mc = maskC; mc != 0; mc &= mc - 1)
                        {
                            int k = BitOperations.TrailingZeroCount(mc);
                            Unsafe.Add(ref rowRef, rowOff | k) = Unsafe.Add(ref mulMod, bjShift | Unsafe.Add(ref cLeg, k));
                        }
                    }

                    int searchFrom = BitOperations.TrailingZeroCount(maskB) << 4;
                    while (true)
                    {
                        int rel = rowSpan[searchFrom..].IndexOfAnyExcept((byte)0);
                        if (rel < 0)
                            return false;
                        int pc = searchFrom + rel;
                        int slot = Unsafe.Add(ref slotRef, pc);
                        byte pv = Unsafe.Add(ref rowRef, pc);
                        if (slot < 0)
                        {
                            Unsafe.Add(ref slotRef, pc) = (sbyte)t;
                            if (t + 1 < n)
                            {
                                int last = rowSpan.LastIndexOfAnyExcept((byte)0);
                                Unsafe.Add(ref maxRef, t) = (byte)last;
                                int scale = Unsafe.Add(ref inv, pv);
                                ref byte dstRef = ref Unsafe.Add(ref basisRef, t << 8);
                                Unsafe.Add(ref dstRef, pc) = 1;
                                if (scale == 1)
                                {
                                    for (int col = pc + 1; col <= last; col++)
                                        Unsafe.Add(ref dstRef, col) = Unsafe.Add(ref rowRef, col);
                                }
                                else
                                {
                                    ref byte mulRow = ref Unsafe.Add(ref mulMod, scale << 4);
                                    for (int col = pc + 1; col <= last; col++)
                                        Unsafe.Add(ref dstRef, col) = Unsafe.Add(ref mulRow, Unsafe.Add(ref rowRef, col));
                                }
                            }
                            break;
                        }

                        int hi = Unsafe.Add(ref maxRef, slot);
                        int mult = p - pv;
                        ref byte bRow = ref Unsafe.Add(ref basisRef, slot << 8);
                        Unsafe.Add(ref rowRef, pc) = 0;
                        for (int col = pc + 1; col <= hi; col++)
                            Unsafe.Add(ref rowRef, col) = Unsafe.Add(ref modP,
                                Unsafe.Add(ref rowRef, col) + mult * Unsafe.Add(ref bRow, col));
                        searchFrom = pc + 1;
                    }
                }
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int FindFirstNonZero256Avx512(
            Vector512<byte> r0, Vector512<byte> r1, Vector512<byte> r2, Vector512<byte> r3,
            int startChunk, Vector512<byte> zero)
        {
            if (startChunk == 0)
            {
                ulong m0 = Vector512.GreaterThan(r0, zero).ExtractMostSignificantBits();
                if (m0 != 0)
                    return BitOperations.TrailingZeroCount(m0);
            }
            if (startChunk <= 1)
            {
                ulong m1 = Vector512.GreaterThan(r1, zero).ExtractMostSignificantBits();
                if (m1 != 0)
                    return 64 + BitOperations.TrailingZeroCount(m1);
            }
            if (startChunk <= 2)
            {
                ulong m2 = Vector512.GreaterThan(r2, zero).ExtractMostSignificantBits();
                if (m2 != 0)
                    return 128 + BitOperations.TrailingZeroCount(m2);
            }
            ulong m3 = Vector512.GreaterThan(r3, zero).ExtractMostSignificantBits();
            return m3 != 0 ? 192 + BitOperations.TrailingZeroCount(m3) : -1;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int FindLastNonZeroChunk256Avx512(
            Vector512<byte> r0, Vector512<byte> r1, Vector512<byte> r2, Vector512<byte> r3,
            int minChunk, Vector512<byte> zero)
        {
            if (r3 != zero)
                return 3;
            if (minChunk <= 2 && r2 != zero)
                return 2;
            if (minChunk <= 1 && r1 != zero)
                return 1;
            return 0;
        }

        internal static bool FullStructure(int[] x, int p)
        {
            if (x.Length < 40 * Width || x.Length % Width != 0 || !HasProducts(x))
                return false;
            if (LegRank(x, 0, p) != 16 || LegRank(x, 1, p) != 16 || LegRank(x, 2, p) != 16)
                return false;
            return FullPairedRanks(x, p);
        }
    }
}
