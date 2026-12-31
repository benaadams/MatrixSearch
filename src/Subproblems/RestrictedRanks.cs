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
        // Fast 4-row RREF over F_p returning rank in [0, 4] and co-loop product bitmask.
        private static int Rank4WithCoLoops(Span<int> mat, int cols, int p, ReadOnlySpan<int> inv, ReadOnlySpan<int> colProds, out ulong coLoops)
        {
            coLoops = 0;
            if (cols == 0)
                return 0;
            Span<int> pivCol = stackalloc int[4];
            int rk = 0;
            for (int c = 0; c < cols && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && mat[piv * cols + c] == 0)
                    piv++;
                if (piv == 4)
                    continue;
                if (piv != rk)
                    for (int j = c; j < cols; j++)
                        (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
                int scale = inv[mat[rk * cols + c]];
                mat[rk * cols + c] = 1;
                for (int j = c + 1; j < cols; j++)
                    mat[rk * cols + j] = mat[rk * cols + j] * scale % p;
                for (int i = 0; i < 4; i++)
                {
                    if (i == rk)
                        continue;
                    int f = mat[i * cols + c];
                    if (f == 0)
                        continue;
                    mat[i * cols + c] = 0;
                    int mult = p - f;
                    for (int j = c + 1; j < cols; j++)
                        mat[i * cols + j] = (mat[i * cols + j] + mult * mat[rk * cols + j]) % p;
                }
                pivCol[rk++] = c;
            }
            for (int r = 0; r < rk; r++)
            {
                int w = 0;
                int rowOff = r * cols;
                for (int j = pivCol[r]; j < cols; j++)
                    if (mat[rowOff + j] != 0 && ++w > 1)
                        break;
                if (w == 1)
                    coLoops |= 1UL << colProds[pivCol[r]];
            }
            return rk;
        }

        // Fast 16-row paired-slice RREF over F_p with early stop once rank reaches 7 (Winograd threshold).
        // Whenever rank < 7, completes full RREF back-substitution on the <=6 pivot rows to extract exact co-loops.
        private static int PairedRankCap7WithCoLoops(Span<int> mat, int cols, int p, ReadOnlySpan<int> inv, ReadOnlySpan<int> colProds, out ulong coLoops)
        {
            coLoops = 0;
            if (cols == 0)
                return 0;
            Span<int> pivCol = stackalloc int[7];
            int rk = 0;
            for (int c = 0; c < cols; c++)
            {
                int piv = rk;
                while (piv < 16 && mat[piv * cols + c] == 0)
                    piv++;
                if (piv == 16)
                    continue;
                if (rk == 6)
                    return 7; // Guaranteed >= 7; not paired-deficient and emits no cover constraint.
                if (piv != rk)
                    for (int j = c; j < cols; j++)
                        (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
                int scale = inv[mat[rk * cols + c]];
                mat[rk * cols + c] = 1;
                for (int j = c + 1; j < cols; j++)
                    mat[rk * cols + j] = mat[rk * cols + j] * scale % p;
                for (int i = rk + 1; i < 16; i++)
                {
                    int f = mat[i * cols + c];
                    if (f == 0)
                        continue;
                    mat[i * cols + c] = 0;
                    int mult = p - f;
                    for (int j = c + 1; j < cols; j++)
                        mat[i * cols + j] = (mat[i * cols + j] + mult * mat[rk * cols + j]) % p;
                }
                pivCol[rk++] = c;
            }
            // Rank is < 7: back-substitute upper triangle on the <=6 pivot rows to identify weight-1 co-loops.
            for (int r = rk - 1; r > 0; r--)
            {
                int pc = pivCol[r];
                for (int i = 0; i < r; i++)
                {
                    int f = mat[i * cols + pc];
                    if (f == 0)
                        continue;
                    mat[i * cols + pc] = 0;
                    int mult = p - f;
                    for (int j = pc + 1; j < cols; j++)
                        mat[i * cols + j] = (mat[i * cols + j] + mult * mat[r * cols + j]) % p;
                }
            }
            for (int r = 0; r < rk; r++)
            {
                int w = 0;
                int rowOff = r * cols;
                for (int j = pivCol[r]; j < cols; j++)
                    if (mat[rowOff + j] != 0 && ++w > 1)
                        break;
                if (w == 1)
                    coLoops |= 1UL << colProds[pivCol[r]];
            }
            return rk;
        }

        // SIMD byte RREF for 4-row span-deficient blocks over F_p (p <= 15).
        // Each row is padded to 64 bytes so every scale/eliminate/co-loop step is a single ZMM/2xYMM/4xXMM op.
        [MethodImpl(MethodImplOptions.NoInlining)]
        [SkipLocalsInit]
        private static int Rank4WithCoLoopsSmall(ref byte xAxisBytes, ref byte coords, ulong active,
            PrimeFieldSimd.SmallModTable tbl, out ulong coLoops)
        {
            coLoops = 0;
            if (active == 0)
                return 0;
            Span<byte> mat = stackalloc byte[4 * 64];
            mat.Clear();
            Span<byte> colProds = stackalloc byte[64];
            ref byte matRef = ref MemoryMarshal.GetReference(mat);
            int c0 = coords, c1 = Unsafe.Add(ref coords, 1), c2 = Unsafe.Add(ref coords, 2), c3 = Unsafe.Add(ref coords, 3);
            int cols = 0;
            for (ulong bits = active; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                colProds[cols] = (byte)t;
                ref byte leg = ref Unsafe.Add(ref xAxisBytes, t << 4);
                Unsafe.Add(ref matRef, cols) = Unsafe.Add(ref leg, c0);
                Unsafe.Add(ref matRef, 64 + cols) = Unsafe.Add(ref leg, c1);
                Unsafe.Add(ref matRef, 128 + cols) = Unsafe.Add(ref leg, c2);
                Unsafe.Add(ref matRef, 192 + cols) = Unsafe.Add(ref leg, c3);
                cols++;
            }

            int rowLen = Vector512.IsHardwareAccelerated ? 64 : ((cols + 15) & ~15);
            ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte negRef = ref MemoryMarshal.GetArrayDataReference(tbl.Neg);
            Span<int> pivCol = stackalloc int[4];
            int rk = 0;
            for (int c = 0; c < cols && rk < 4; c++)
            {
                int piv = rk;
                while (piv < 4 && Unsafe.Add(ref matRef, (piv << 6) + c) == 0)
                    piv++;
                if (piv == 4)
                    continue;
                ref byte rkRow = ref Unsafe.Add(ref matRef, rk << 6);
                if (piv != rk)
                    SwapRow64(ref rkRow, ref Unsafe.Add(ref matRef, piv << 6));
                int scale = Unsafe.Add(ref invRef, Unsafe.Add(ref rkRow, c));
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref rkRow, rowLen, scale, tbl);
                for (int i = 0; i < 4; i++)
                {
                    if (i == rk)
                        continue;
                    ref byte iRow = ref Unsafe.Add(ref matRef, i << 6);
                    int f = Unsafe.Add(ref iRow, c);
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref iRow, ref rkRow, rowLen, Unsafe.Add(ref negRef, f), tbl);
                }
                pivCol[rk++] = c;
            }
            for (int r = 0; r < rk; r++)
            {
                ulong nz = PrimeFieldSimd.NonZeroMaskBytes64(ref Unsafe.Add(ref matRef, r << 6));
                if (BitOperations.PopCount(nz) == 1)
                    coLoops |= 1UL << colProds[pivCol[r]];
            }
            return rk;
        }

        // SIMD byte RREF for 16-row paired-deficient blocks over F_p (p <= 15).
        // Invoked only when rank is already known to be < 7 (or activeCount < 7).
        [MethodImpl(MethodImplOptions.NoInlining)]
        [SkipLocalsInit]
        private static int PairedRankCap7WithCoLoopsSmall(ref byte xBytesB, ref byte xBytesC, int mB, int mC,
            ulong active, PrimeFieldSimd.SmallModTable tbl, out ulong coLoops)
        {
            coLoops = 0;
            if (active == 0)
                return 0;
            Span<byte> mat = stackalloc byte[16 * 64];
            mat.Clear();
            Span<byte> colProds = stackalloc byte[64];
            ref byte matRef = ref MemoryMarshal.GetReference(mat);
            ref byte subCoords = ref MemoryMarshal.GetArrayDataReference(SubmatrixCoords36);
            ref byte leftRef = ref Unsafe.Add(ref subCoords, mB << 2);
            ref byte rightRef = ref Unsafe.Add(ref subCoords, mC << 2);
            int lb0 = leftRef, lb1 = Unsafe.Add(ref leftRef, 1), lb2 = Unsafe.Add(ref leftRef, 2), lb3 = Unsafe.Add(ref leftRef, 3);
            int rc0 = rightRef, rc1 = Unsafe.Add(ref rightRef, 1), rc2 = Unsafe.Add(ref rightRef, 2), rc3 = Unsafe.Add(ref rightRef, 3);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);

            int cols = 0;
            for (ulong bits = active; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                colProds[cols] = (byte)t;
                ref byte bLeg = ref Unsafe.Add(ref xBytesB, t << 4);
                ref byte cLeg = ref Unsafe.Add(ref xBytesC, t << 4);
                int c0 = Unsafe.Add(ref cLeg, rc0), c1 = Unsafe.Add(ref cLeg, rc1), c2 = Unsafe.Add(ref cLeg, rc2), c3 = Unsafe.Add(ref cLeg, rc3);

                WritePairGroup(Unsafe.Add(ref bLeg, lb0), 0, cols, c0, c1, c2, c3, ref matRef, ref mulModRef);
                WritePairGroup(Unsafe.Add(ref bLeg, lb1), 4, cols, c0, c1, c2, c3, ref matRef, ref mulModRef);
                WritePairGroup(Unsafe.Add(ref bLeg, lb2), 8, cols, c0, c1, c2, c3, ref matRef, ref mulModRef);
                WritePairGroup(Unsafe.Add(ref bLeg, lb3), 12, cols, c0, c1, c2, c3, ref matRef, ref mulModRef);
                cols++;
            }

            int rowLen = Vector512.IsHardwareAccelerated ? 64 : ((cols + 15) & ~15);
            ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte negRef = ref MemoryMarshal.GetArrayDataReference(tbl.Neg);
            Span<int> pivCol = stackalloc int[7];
            int rk = 0;
            for (int c = 0; c < cols; c++)
            {
                int piv = rk;
                while (piv < 16 && Unsafe.Add(ref matRef, (piv << 6) + c) == 0)
                    piv++;
                if (piv == 16)
                    continue;
                if (rk == 6)
                    return 7;
                ref byte rkRow = ref Unsafe.Add(ref matRef, rk << 6);
                if (piv != rk)
                    SwapRow64(ref rkRow, ref Unsafe.Add(ref matRef, piv << 6));
                int scale = Unsafe.Add(ref invRef, Unsafe.Add(ref rkRow, c));
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref rkRow, rowLen, scale, tbl);
                for (int i = rk + 1; i < 16; i++)
                {
                    ref byte iRow = ref Unsafe.Add(ref matRef, i << 6);
                    int f = Unsafe.Add(ref iRow, c);
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref iRow, ref rkRow, rowLen, Unsafe.Add(ref negRef, f), tbl);
                }
                pivCol[rk++] = c;
            }
            for (int r = rk - 1; r > 0; r--)
            {
                int pc = pivCol[r];
                ref byte rRow = ref Unsafe.Add(ref matRef, r << 6);
                for (int i = 0; i < r; i++)
                {
                    ref byte iRow = ref Unsafe.Add(ref matRef, i << 6);
                    int f = Unsafe.Add(ref iRow, pc);
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref iRow, ref rRow, rowLen, Unsafe.Add(ref negRef, f), tbl);
                }
            }
            for (int r = 0; r < rk; r++)
            {
                ulong nz = PrimeFieldSimd.NonZeroMaskBytes64(ref Unsafe.Add(ref matRef, r << 6));
                if (BitOperations.PopCount(nz) == 1)
                    coLoops |= 1UL << colProds[pivCol[r]];
            }
            return rk;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static void WritePairGroup(int bv, int baseRow, int col, int c0, int c1, int c2, int c3,
                ref byte matRef, ref byte mulModRef)
            {
                if (bv == 0)
                    return;
                ref byte mulRow = ref Unsafe.Add(ref mulModRef, bv << 4);
                Unsafe.Add(ref matRef, (baseRow << 6) + col) = Unsafe.Add(ref mulRow, c0);
                Unsafe.Add(ref matRef, ((baseRow + 1) << 6) + col) = Unsafe.Add(ref mulRow, c1);
                Unsafe.Add(ref matRef, ((baseRow + 2) << 6) + col) = Unsafe.Add(ref mulRow, c2);
                Unsafe.Add(ref matRef, ((baseRow + 3) << 6) + col) = Unsafe.Add(ref mulRow, c3);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void SwapRow64(ref byte a, ref byte b)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                var va = Vector512.LoadUnsafe(ref a);
                Vector512.LoadUnsafe(ref b).StoreUnsafe(ref a);
                va.StoreUnsafe(ref b);
                return;
            }
            if (Vector256.IsHardwareAccelerated)
            {
                var a0 = Vector256.LoadUnsafe(ref a);
                var a1 = Vector256.LoadUnsafe(ref a, 32);
                Vector256.LoadUnsafe(ref b).StoreUnsafe(ref a);
                Vector256.LoadUnsafe(ref b, 32).StoreUnsafe(ref a, 32);
                a0.StoreUnsafe(ref b);
                a1.StoreUnsafe(ref b, 32);
                return;
            }
            for (nuint o = 0; o < 64; o += 16)
            {
                var va = Vector128.LoadUnsafe(ref a, o);
                Vector128.LoadUnsafe(ref b, o).StoreUnsafe(ref a, o);
                va.StoreUnsafe(ref b, o);
            }
        }

        // Each row with a new nonzero column extends a triangular minor. This only
        // certifies independence. Inconclusive masks fall back to field elimination.
        private static bool HasFourIndependentRows(ReadOnlySpan<ulong> support, int[] coords, ulong active)
        {
            ulong available = active;
            foreach (int c in coords)
            {
                ulong row = support[c];
                if ((row & available) == 0)
                    return false;
                available &= ~row;
            }
            return true;
        }

        // Branchless SIMD check for 4 distinct leading (or trailing) nonzero row buckets.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool HasFourBucketCertificate(ref ulong bucketRef, ulong active)
        {
            if (Vector256.IsHardwareAccelerated)
                return !Vector256.EqualsAny(Vector256.LoadUnsafe(ref bucketRef) & Vector256.Create(active), Vector256<ulong>.Zero);
            if (Vector128.IsHardwareAccelerated)
            {
                var vAct = Vector128.Create(active);
                var z = Vector128<ulong>.Zero;
                var lo = Vector128.Equals(Vector128.LoadUnsafe(ref bucketRef) & vAct, z);
                var hi = Vector128.Equals(Vector128.LoadUnsafe(ref bucketRef, 2) & vAct, z);
                return Vector128.EqualsAll(lo | hi, z);
            }
            return (bucketRef & active) != 0 &&
                (Unsafe.Add(ref bucketRef, 1) & active) != 0 &&
                (Unsafe.Add(ref bucketRef, 2) & active) != 0 &&
                (Unsafe.Add(ref bucketRef, 3) & active) != 0;
        }

        // Branchless SIMD check for >= 7 distinct paired buckets given already-masked 4-ulong vectors.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool HasSevenBucketPairsVec256(Vector256<ulong> vL, Vector256<ulong> vR)
        {
            if (Avx512F.IsSupported)
            {
                var lDup = Vector512.Create(vL, vL);
                var rDup = Vector512.Create(vR, vR);
                var l01 = Avx512F.PermuteVar8x64(lDup, Vector512.Create(0UL, 0, 0, 0, 1, 1, 1, 1));
                var l23 = Avx512F.PermuteVar8x64(lDup, Vector512.Create(2UL, 2, 2, 2, 3, 3, 3, 3));
                uint k01 = (~(uint)Vector512.Equals(l01 & rDup, Vector512<ulong>.Zero).ExtractMostSignificantBits()) & 0xFFu;
                uint k23 = (~(uint)Vector512.Equals(l23 & rDup, Vector512<ulong>.Zero).ExtractMostSignificantBits()) & 0xFFu;
                return BitOperations.PopCount((k01 << 8) | k23) >= 7;
            }
            if (Avx2.IsSupported)
            {
                var z = Vector256<ulong>.Zero;
                uint m0 = Vector256.Equals(Avx2.Permute4x64(vL, 0x00) & vR, z).ExtractMostSignificantBits();
                uint m1 = Vector256.Equals(Avx2.Permute4x64(vL, 0x55) & vR, z).ExtractMostSignificantBits();
                uint m2 = Vector256.Equals(Avx2.Permute4x64(vL, 0xAA) & vR, z).ExtractMostSignificantBits();
                uint m3 = Vector256.Equals(Avx2.Permute4x64(vL, 0xFF) & vR, z).ExtractMostSignificantBits();
                uint nz = (~(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12))) & 0xFFFFu;
                return BitOperations.PopCount(nz) >= 7;
            }
            return false;
        }

        // Branchless SIMD check for >= 7 distinct (firstLeft, firstRight) or (lastLeft, lastRight) paired buckets.
        // Because the 4 buckets per side partition active products by their first (or last) nonzero coordinate,
        // the 16 pairwise intersections are disjoint and yield strictly monotone echelon pivots.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool HasSevenBucketPairs(ref ulong leftBucketRef, ref ulong rightBucketRef, ulong active)
        {
            if (Avx2.IsSupported)
                return HasSevenBucketPairsVec256(
                    Vector256.LoadUnsafe(ref leftBucketRef) & Vector256.Create(active),
                    Vector256.LoadUnsafe(ref rightBucketRef));
            if (Vector128.IsHardwareAccelerated)
            {
                var vAct = Vector128.Create(active);
                var lLo = Vector128.LoadUnsafe(ref leftBucketRef) & vAct;
                var lHi = Vector128.LoadUnsafe(ref leftBucketRef, 2) & vAct;
                var rLo = Vector128.LoadUnsafe(ref rightBucketRef);
                var rHi = Vector128.LoadUnsafe(ref rightBucketRef, 2);
                var z = Vector128<ulong>.Zero;
                uint zeros =
                    Vector128.Equals(Vector128.Create(lLo.GetElement(0)) & rLo, z).ExtractMostSignificantBits() |
                    (Vector128.Equals(Vector128.Create(lLo.GetElement(0)) & rHi, z).ExtractMostSignificantBits() << 2) |
                    (Vector128.Equals(Vector128.Create(lLo.GetElement(1)) & rLo, z).ExtractMostSignificantBits() << 4) |
                    (Vector128.Equals(Vector128.Create(lLo.GetElement(1)) & rHi, z).ExtractMostSignificantBits() << 6) |
                    (Vector128.Equals(Vector128.Create(lHi.GetElement(0)) & rLo, z).ExtractMostSignificantBits() << 8) |
                    (Vector128.Equals(Vector128.Create(lHi.GetElement(0)) & rHi, z).ExtractMostSignificantBits() << 10) |
                    (Vector128.Equals(Vector128.Create(lHi.GetElement(1)) & rLo, z).ExtractMostSignificantBits() << 12) |
                    (Vector128.Equals(Vector128.Create(lHi.GetElement(1)) & rHi, z).ExtractMostSignificantBits() << 14);
                return BitOperations.PopCount((~zeros) & 0xFFFFu) >= 7;
            }
            ulong r0 = rightBucketRef, r1 = Unsafe.Add(ref rightBucketRef, 1);
            ulong r2 = Unsafe.Add(ref rightBucketRef, 2), r3 = Unsafe.Add(ref rightBucketRef, 3);
            int hits = 0;
            for (int i = 0; i < 4; i++)
            {
                ulong li = Unsafe.Add(ref leftBucketRef, i) & active;
                if (li == 0)
                    continue;
                if ((li & r0) != 0)
                    hits++;
                if ((li & r1) != 0)
                    hits++;
                if ((li & r2) != 0)
                    hits++;
                if ((li & r3) != 0)
                    hits++;
                if (hits >= 7)
                    return true;
            }
            return false;
        }

        // Tests the remaining 3 triangular bucket orders ((last, last), (first, last), (last, first))
        // and falls directly through into Vector128<byte> column-by-column echelon elimination
        // with caller-owned 256B basis (zero stackalloc, zero GS cookie, single call boundary).
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int RestrictedPairedRankAfterFirst(
            ref ulong fbB, ref ulong fbC, ref ulong lbB, ref ulong lbC,
            ref byte xBytesB, ref byte xBytesC, int mB, int mC,
            ulong active, PrimeFieldSimd.SmallModTable tbl, ref byte basisRef, out ulong coLoops)
        {
            coLoops = 0;
            if (Avx2.IsSupported)
            {
                var vAct = Vector256.Create(active);
                var vLB = Vector256.LoadUnsafe(ref lbB) & vAct;
                var vLC = Vector256.LoadUnsafe(ref lbC);
                if (HasSevenBucketPairsVec256(vLB, vLC))
                    return 7;
                var vFB = Vector256.LoadUnsafe(ref fbB) & vAct;
                if (HasSevenBucketPairsVec256(vFB, vLC))
                    return 7;
                var vFC = Vector256.LoadUnsafe(ref fbC);
                if (HasSevenBucketPairsVec256(vLB, vFC))
                    return 7;
            }
            else if (HasSevenBucketPairs(ref lbB, ref lbC, active) ||
                     HasSevenBucketPairs(ref fbB, ref lbC, active) ||
                     HasSevenBucketPairs(ref lbB, ref fbC, active))
            {
                return 7;
            }

            uint basisMask = 0;
            int rank = 0;
            if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
            {
                var shufB = Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(SubmatrixBroadcastShuf36), mB);
                var shufC = Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(SubmatrixRepeatShuf36), mC);
                var mod128 = tbl.Mod128;
                ref var mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
                ref var negMulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.NegMulLut128);
                ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);

                for (ulong bits = active; bits != 0; bits &= bits - 1)
                {
                    int t = BitOperations.TrailingZeroCount(bits);
                    nuint tOff = (nuint)(t << 4);
                    var vB = PrimeFieldSimd.ShuffleBytes16(Vector128.LoadUnsafe(ref xBytesB, tOff), shufB);
                    var vC = PrimeFieldSimd.ShuffleBytes16(Vector128.LoadUnsafe(ref xBytesC, tOff), shufC);
                    var col = PrimeFieldSimd.MultiplyBytes16ModSmall(vB, vC, tbl);
                    if (PrimeFieldSimd.TryInsertColumn16ModSmall(col, ref basisRef, ref basisMask,
                            mod128, ref mulLutRef, ref negMulLutRef, ref invRef,
                            skipStoreOnLast: true, rank, 7) && ++rank == 7)
                        return 7;
                }
            }
            else
            {
                return RestrictedPairedRankScalarFallback(ref xBytesB, ref xBytesC, mB, mC, active, tbl, ref basisRef, out coLoops);
            }

            return PairedRankCap7WithCoLoopsSmall(ref xBytesB, ref xBytesC, mB, mC, active, tbl, out coLoops);
        }

        // 6-byte register upper-triangular 4x4 basis check (zero stack, zero idiv, stops immediately at rank 4).
        [MethodImpl(MethodImplOptions.NoInlining)]
        private static bool HasLegRank4Small(ref byte xAxisBytes, ref byte coords, ulong active, PrimeFieldSimd.SmallModTable tbl)
        {
            int c0 = coords, c1 = Unsafe.Add(ref coords, 1), c2 = Unsafe.Add(ref coords, 2), c3 = Unsafe.Add(ref coords, 3);
            ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte negRef = ref MemoryMarshal.GetArrayDataReference(tbl.Neg);
            ref byte modPRef = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);

            uint mask = 0;
            int rank = 0;
            int b01 = 0, b02 = 0, b03 = 0, b12 = 0, b13 = 0, b23 = 0;
            for (ulong bits = active; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                ref byte leg = ref Unsafe.Add(ref xAxisBytes, t << 4);
                int v0 = Unsafe.Add(ref leg, c0);
                int v1 = Unsafe.Add(ref leg, c1);
                int v2 = Unsafe.Add(ref leg, c2);
                int v3 = Unsafe.Add(ref leg, c3);

                if (v0 != 0)
                {
                    if ((mask & 1u) == 0)
                    {
                        if (++rank == 4)
                            return true;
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
                            return true;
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
                            return true;
                        mask |= 4u;
                        b23 = Unsafe.Add(ref mulModRef, (Unsafe.Add(ref invRef, v2) << 4) | v3);
                        continue;
                    }
                    v3 = Unsafe.Add(ref modPRef, v3 + Unsafe.Add(ref negRef, v2) * b23);
                }
                if (v3 != 0 && (mask & 8u) == 0)
                {
                    if (++rank == 4)
                        return true;
                    mask |= 8u;
                }
            }
            return false;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        [SkipLocalsInit]
        private static int RestrictedPairedRankScalarFallback(ref byte xBytesB, ref byte xBytesC, int mB, int mC,
            ulong active, PrimeFieldSimd.SmallModTable tbl, ref byte basisRef, out ulong coLoops)
        {
            coLoops = 0;
            uint basisMask = 0;
            int rank = 0;
            Span<byte> colBuf = stackalloc byte[16];
            ref byte colRef = ref MemoryMarshal.GetReference(colBuf);
            ref byte subCoords = ref MemoryMarshal.GetArrayDataReference(SubmatrixCoords36);
            ref byte lCoords = ref Unsafe.Add(ref subCoords, mB << 2);
            ref byte rCoords = ref Unsafe.Add(ref subCoords, mC << 2);
            int lb0 = lCoords, lb1 = Unsafe.Add(ref lCoords, 1), lb2 = Unsafe.Add(ref lCoords, 2), lb3 = Unsafe.Add(ref lCoords, 3);
            int rc0 = rCoords, rc1 = Unsafe.Add(ref rCoords, 1), rc2 = Unsafe.Add(ref rCoords, 2), rc3 = Unsafe.Add(ref rCoords, 3);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);

            for (ulong bits = active; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                ref byte bLeg = ref Unsafe.Add(ref xBytesB, t << 4);
                ref byte cLeg = ref Unsafe.Add(ref xBytesC, t << 4);
                int c0 = Unsafe.Add(ref cLeg, rc0), c1 = Unsafe.Add(ref cLeg, rc1), c2 = Unsafe.Add(ref cLeg, rc2), c3 = Unsafe.Add(ref cLeg, rc3);
                uint nz = BuildPairedCol16Scalar(
                    Unsafe.Add(ref bLeg, lb0), Unsafe.Add(ref bLeg, lb1), Unsafe.Add(ref bLeg, lb2), Unsafe.Add(ref bLeg, lb3),
                    c0, c1, c2, c3, ref colRef, ref mulModRef);
                if (PrimeFieldSimd.TryInsertColumn16ModSmallScalar(ref colRef, nz, ref basisRef, ref basisMask, tbl,
                        skipStoreOnLast: true, rank, 7) && ++rank == 7)
                    return 7;
            }
            return PairedRankCap7WithCoLoopsSmall(ref xBytesB, ref xBytesC, mB, mC, active, tbl, out coLoops);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint BuildPairedCol16Scalar(int b0, int b1, int b2, int b3, int c0, int c1, int c2, int c3,
            ref byte colRef, ref byte mulModRef)
        {
            uint nz = 0;
            WriteRow(b0, 0, c0, c1, c2, c3, ref colRef, ref mulModRef, ref nz);
            WriteRow(b1, 4, c0, c1, c2, c3, ref colRef, ref mulModRef, ref nz);
            WriteRow(b2, 8, c0, c1, c2, c3, ref colRef, ref mulModRef, ref nz);
            WriteRow(b3, 12, c0, c1, c2, c3, ref colRef, ref mulModRef, ref nz);
            return nz;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static void WriteRow(int bv, int dst, int c0, int c1, int c2, int c3, ref byte colRef, ref byte mulModRef, ref uint mask)
            {
                if (bv == 0)
                {
                    Unsafe.Add(ref colRef, dst) = 0;
                    Unsafe.Add(ref colRef, dst + 1) = 0;
                    Unsafe.Add(ref colRef, dst + 2) = 0;
                    Unsafe.Add(ref colRef, dst + 3) = 0;
                    return;
                }
                ref byte mRow = ref Unsafe.Add(ref mulModRef, bv << 4);
                byte v0 = Unsafe.Add(ref mRow, c0);
                byte v1 = Unsafe.Add(ref mRow, c1);
                byte v2 = Unsafe.Add(ref mRow, c2);
                byte v3 = Unsafe.Add(ref mRow, c3);
                Unsafe.Add(ref colRef, dst) = v0;
                Unsafe.Add(ref colRef, dst + 1) = v1;
                Unsafe.Add(ref colRef, dst + 2) = v2;
                Unsafe.Add(ref colRef, dst + 3) = v3;
                if (v0 != 0)
                    mask |= 1u << dst;
                if (v1 != 0)
                    mask |= 1u << (dst + 1);
                if (v2 != 0)
                    mask |= 1u << (dst + 2);
                if (v3 != 0)
                    mask |= 1u << (dst + 3);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong RestrictedRankTwoMaskSmall(ref byte xAxisBytes, ref byte coords, ulong active,
            PrimeFieldSimd.SmallModTable tbl)
        {
            int c0 = coords, c1 = Unsafe.Add(ref coords, 1), c2 = Unsafe.Add(ref coords, 2), c3 = Unsafe.Add(ref coords, 3);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            ulong result = 0;
            for (ulong bits = active; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                ref byte leg = ref Unsafe.Add(ref xAxisBytes, t << 4);
                int p0 = Unsafe.Add(ref mulModRef, (Unsafe.Add(ref leg, c0) << 4) | Unsafe.Add(ref leg, c3));
                int p1 = Unsafe.Add(ref mulModRef, (Unsafe.Add(ref leg, c1) << 4) | Unsafe.Add(ref leg, c2));
                if (p0 != p1)
                    result |= 1UL << t;
            }
            return result;
        }

        private static int RestrictedLegRank(ReadOnlySpan<int> x, int p, int axis, int[] coords,
            ulong active, ReadOnlySpan<int> products, ReadOnlySpan<ulong> support, ReadOnlySpan<int> inv,
            Span<int> matrix, out ulong coLoops)
        {
            coLoops = 0;
            if (HasFourIndependentRows(support[(16 * axis)..], coords, active))
                return 4;
            int n = products.Length;
            for (int i = 0; i < n; i++)
            {
                int off = Width * products[i] + 16 * axis;
                matrix[i] = x[off + coords[0]];
                matrix[n + i] = x[off + coords[1]];
                matrix[2 * n + i] = x[off + coords[2]];
                matrix[3 * n + i] = x[off + coords[3]];
            }
            return Rank4WithCoLoops(matrix[..(4 * n)], n, p, inv, products, out coLoops);
        }

        private static bool HasSevenIndependentPairs(ReadOnlySpan<ulong> left, ReadOnlySpan<ulong> right,
            int[] leftCoords, int[] rightCoords, ulong available)
        {
            int rank = 0;
            foreach (int i in leftCoords)
            {
                ulong row = left[i] & available;
                if (row == 0)
                    continue;
                foreach (int j in rightCoords)
                {
                    ulong fresh = row & right[j];
                    if (fresh == 0)
                        continue;
                    if (++rank == 7)
                        return true;
                    available &= ~fresh;
                    row &= ~fresh;
                }
            }
            return false;
        }

        private static int RestrictedPairedRank(ReadOnlySpan<int> x, int p, int axis, int[][] coords,
            ulong active, ReadOnlySpan<int> products, ReadOnlySpan<ulong> support, ReadOnlySpan<int> inv,
            Span<int> matrix, out ulong coLoops)
        {
            int b = (axis + 1) % 3, c = (axis + 2) % 3;
            int[] left = coords[b], right = coords[c];
            coLoops = 0;
            if (products.Length >= 7 &&
                HasSevenIndependentPairs(support[(16 * b)..], support[(16 * c)..], left, right, active))
                return 7;

            // Nine columns usually settle a dense block. A deficient prefix needs
            // the complete matrix to get both the true rank and all co-loops.
            int n = products.Length > 12 ? 9 : products.Length;
            while (true)
            {
                for (int i = 0; i < n; i++)
                {
                    int offB = Width * products[i] + 16 * b;
                    int offC = Width * products[i] + 16 * c;
                    for (int j = 0; j < 4; j++)
                    {
                        int v = x[offB + left[j]];
                        int row = 4 * j * n + i;
                        matrix[row] = v * x[offC + right[0]] % p;
                        matrix[row + n] = v * x[offC + right[1]] % p;
                        matrix[row + 2 * n] = v * x[offC + right[2]] % p;
                        matrix[row + 3 * n] = v * x[offC + right[3]] % p;
                    }
                }
                int rank = PairedRankCap7WithCoLoops(matrix[..(16 * n)], n, p, inv, products[..n], out coLoops);
                if (rank == 7 || n == products.Length)
                    return rank;
                n = products.Length;
            }
        }

        // Every active term contributes at least one. Only smaller supports
        // can miss the local rank-sum threshold of eight.
        private static ulong RestrictedRankTwoMask(ReadOnlySpan<int> x, int p, int axis, int[] coords,
            ReadOnlySpan<int> products)
        {
            ulong result = 0;
            foreach (int t in products)
            {
                int off = Width * t + axis * 16;
                int det = x[off + coords[0]] * x[off + coords[3]] - x[off + coords[1]] * x[off + coords[2]];
                if (det % p != 0)
                    result |= 1UL << t;
            }
            return result;
        }

        // Zero-allocation fast gate for hot JointBatchStep / BlockRecruit candidate acceptance checks.
        [SkipLocalsInit]
        internal static void Evaluate216FastGate(ReadOnlySpan<int> x, int p, int[]? basisInv48,
            out int defBlocks, out int spanDefBlocks)
        {
            Evaluate216FastSingle(x, p, out defBlocks, out spanDefBlocks);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                Span<int> orig = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
                RestoreOriginalFrame(x, basisInv48, p, orig);
                Evaluate216FastSingle(orig, p, out int origDef, out int origSpanDef);
                if (origDef > defBlocks)
                    defBlocks = origDef;
                if (origSpanDef > spanDefBlocks)
                    spanDefBlocks = origSpanDef;
            }

            [SkipLocalsInit]
            static void Evaluate216FastSingle(ReadOnlySpan<int> cand, int mod, out int actDefOut, out int spanDefOut)
            {
                int n = cand.Length / Width;
                Span<ulong> legSubActive = stackalloc ulong[3 * 36];
                Span<ulong> support = stackalloc ulong[Width];
                cand = ReducedCoordinates(cand, mod);
                if (PrimeFieldSimd.IsSmallPrime(mod))
                {
                    Span<byte> xBytes = stackalloc byte[3 * 64 * 16];
                    Span<ulong> firstBuckets = stackalloc ulong[3 * 36 * 4];
                    Span<ulong> lastBuckets = stackalloc ulong[3 * 36 * 4];
                    PackCanonicalBytesAndSupport(cand, n, xBytes, support);
                    FillSubmatrixActivityAndBuckets(support, legSubActive, firstBuckets, lastBuckets);
                    var tbl = PrimeFieldSimd.GetSmallTable(mod);
                    ref byte xb0 = ref MemoryMarshal.GetReference(xBytes);
                    ref byte xb1 = ref Unsafe.Add(ref xb0, 1024);
                    ref byte xb2 = ref Unsafe.Add(ref xb0, 2048);
                    ref byte subCoords = ref MemoryMarshal.GetArrayDataReference(SubmatrixCoords36);
                    ref ulong fRef = ref MemoryMarshal.GetReference(firstBuckets);
                    ref ulong lRef = ref MemoryMarshal.GetReference(lastBuckets);
                    int actDef = 0, spanDef = 0;
                    for (int b = 0; b < 216; b++)
                    {
                        var (m0, m1, m2) = BlockMaskTriples216[b];
                        ulong active = legSubActive[m0] & legSubActive[36 + m1] & legSubActive[72 + m2];
                        int count = BitOperations.PopCount(active);
                        if (count < 7)
                            actDef++;
                        if (count < 4)
                        {
                            spanDef++;
                            continue;
                        }
                        if (!HasLegRank4Fast(ref xb0, ref Unsafe.Add(ref subCoords, m0 << 2), ref Unsafe.Add(ref fRef, m0 << 2), ref Unsafe.Add(ref lRef, m0 << 2), active, tbl) ||
                            !HasLegRank4Fast(ref xb1, ref Unsafe.Add(ref subCoords, m1 << 2), ref Unsafe.Add(ref fRef, 144 + (m1 << 2)), ref Unsafe.Add(ref lRef, 144 + (m1 << 2)), active, tbl) ||
                            !HasLegRank4Fast(ref xb2, ref Unsafe.Add(ref subCoords, m2 << 2), ref Unsafe.Add(ref fRef, 288 + (m2 << 2)), ref Unsafe.Add(ref lRef, 288 + (m2 << 2)), active, tbl))
                            spanDef++;
                    }
                    actDefOut = actDef;
                    spanDefOut = spanDef;
                    return;
                }

                FillSubmatrixActivity(cand, legSubActive, support);
                int[]? cachedInv = mod >= 2 ? PrimeFieldSimd.TryGetInverseTable(mod) : null;
                Span<int> invBuf = mod >= 2 && cachedInv is null ? (mod <= 512 ? stackalloc int[mod] : new int[mod]) : default;
                if (mod >= 2 && cachedInv is null)
                {
                    invBuf[0] = 0;
                    for (int v = 1; v < mod; v++)
                        invBuf[v] = Reciprocal(v, mod);
                }
                ReadOnlySpan<int> inv = cachedInv is not null ? cachedInv : invBuf;

                Span<int> actProds = stackalloc int[64];
                Span<int> legMat = stackalloc int[4 * 64];
                int actDefL = 0, spanDefL = 0;
                for (int b = 0; b < 216; b++)
                {
                    var (m0, m1, m2) = BlockMaskTriples216[b];
                    ulong active = legSubActive[m0] & legSubActive[36 + m1] & legSubActive[72 + m2];
                    int count = BitOperations.PopCount(active);
                    if (count < 7)
                        actDefL++;
                    if (mod < 2)
                        continue;
                    if (count < 4)
                    {
                        spanDefL++;
                        continue;
                    }
                    int ac = 0;
                    for (ulong bits = active; bits != 0; bits &= bits - 1)
                        actProds[ac++] = BitOperations.TrailingZeroCount(bits);
                    var bc = BlockCoords216[b];
                    bool blockSpanFail = false;
                    for (int a = 0; a < 3; a++)
                    {
                        if (RestrictedLegRank(cand, mod, a, bc[a], active, actProds[..ac], support, inv, legMat, out _) < 4)
                        {
                            blockSpanFail = true;
                            break;
                        }
                    }
                    if (blockSpanFail)
                        spanDefL++;
                }
                actDefOut = actDefL;
                spanDefOut = spanDefL;
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static bool HasLegRank4Fast(ref byte xAxisBytes, ref byte coords, ref ulong firstBkt, ref ulong lastBkt,
                ulong active, PrimeFieldSimd.SmallModTable tbl)
            {
                if (HasFourBucketCertificate(ref firstBkt, active) || HasFourBucketCertificate(ref lastBkt, active))
                    return true;
                return HasLegRank4Small(ref xAxisBytes, ref coords, active, tbl);
            }
        }
    }
}
