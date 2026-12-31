using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        internal static (int[] X, int Errors, int Absorbed) AbsorbAndRefill(int[] x, int p)
        {
            var (y, errors, absorbed, _) = AbsorbAndRefillCore(x, p, knownErrors: -1, ownsFactors: false);
            return (y, errors, absorbed);
        }

        // A mode step owns its output. Archive callers must keep the original factors intact.
        private static (int[] X, int Errors, int Absorbed, bool PrecheckedFeasible) AbsorbAndRefillCore(
            int[] x, int p, int knownErrors, bool ownsFactors)
        {
            if (FullFeasible(x, p))
                return (x, knownErrors >= 0 ? knownErrors : CountFieldErrors(x, p), 0, true);

            int[] y = ownsFactors ? x : (int[])x.Clone();
            int rank = y.Length / Width;
            if (PrimeFieldSimd.IsSmallPrime(p) && rank + 16 <= 64 && PrimeFieldSimd.AllInCanonicalRange(y, p))
            {
                byte[] rentedB = ArrayPool<byte>.Shared.Rent(256 * 64);
                int[] rentedRes = ArrayPool<int>.Shared.Rent(4096);
                int errors = RefillInPlaceSmall(y, PrimeFieldSimd.GetSmallTable(p),
                    rentedB.AsSpan(0, 256 * 64), rentedRes.AsSpan(0, 4096), out int absorbed);
                ArrayPool<int>.Shared.Return(rentedRes);
                ArrayPool<byte>.Shared.Return(rentedB);
                return (y, errors, absorbed, false);
            }

            int cells = 256 * (rank + 16);
            int[] rented = ArrayPool<int>.Shared.Rent(cells);
            int errorsGeneral = RefillInPlace(y, p, rented.AsSpan(0, cells), out int absorbedGeneral);
            ArrayPool<int>.Shared.Return(rented);
            return (y, errorsGeneral, absorbedGeneral, false);
        }

        [SkipLocalsInit]
        private static int RefillInPlaceSmall(int[] y, PrimeFieldSimd.SmallModTable tbl, Span<byte> matrix,
            Span<int> residual, out int absorbed)
        {
            int p = tbl.P;
            ReadOnlySpan<int> inverse = tbl.InvInt;

            absorbed = 0;
            for (int pass = 0; pass < 6; pass++)
            {
                int before = absorbed;
                for (int axis = 0; axis < 3; axis++)
                    if (AbsorbAxisSmall(y, tbl, axis, matrix, residual, ref absorbed))
                        return 0;

                // Restoring a missing coordinate can introduce dependencies on other axes.
                bool changed = before != absorbed;
                for (int axis = 0; axis < 3; axis++)
                    changed |= RestoreLegSpan(y, p, axis, residual, inverse);

                // Leave one pass to restore paired ranks after a matrix-rank lift.
                if (pass < 5)
                    for (int axis = 0; axis < 3; axis++)
                        changed |= RestoreRankSum(y, p, axis, residual, inverse);
                if (!changed)
                    break;
            }

            for (int offset = 0; offset < y.Length; offset += 16)
                if (!y.AsSpan(offset, 16).ContainsAnyExcept(0))
                    y[offset + offset / Width % 16] = 1;
            return CountFieldErrors(y, p);
        }

        [SkipLocalsInit]
        private static bool AbsorbAxisSmall(int[] y, PrimeFieldSimd.SmallModTable tbl, int a,
            Span<byte> matrix, Span<int> residual, ref int absorbed)
        {
            int p = tbl.P;
            // Fast sparse full-rank screen (0.4 us): skips dense 256 x n build and RREF on full-rank axes.
            if (IsAxisPairedFullRank(y, a, p))
                return false;

            int n = y.Length / Width;
            int b = (a + 1) % 3, c = (a + 2) % 3;
            InlineBuf64<int> pivotsBuf = default;
            InlineBuf64<bool> activeBuf = default;
            Span<int> pivots = pivotsBuf;
            Span<bool> active = activeBuf;
            active[..n].Clear();
            matrix.Clear();

            byte[] mulMod = tbl.MulMod;
            for (int t = 0; t < n; t++)
                WritePairColumnSmall(y, t, b, c, mulMod, matrix, 64, t);

            int rank = ReducePairsSmall(matrix, n, n, tbl, pivots);
            if (rank == n)
                return false;

            FieldResidual(y, p, residual);
            if (!residual.ContainsAnyExcept(0))
                return true;

            for (int i = 0; i < rank; i++)
                active[pivots[i]] = true;

            byte[] modP = tbl.ModP;
            for (int t = 0; t < n; t++)
            {
                if (active[t])
                    continue;
                int source = Width * t + (a << 4);
                for (int i = 0; i < rank; i++)
                {
                    int scale = matrix[(i << 6) + t];
                    if (scale == 0)
                        continue;
                    int dest = Width * pivots[i] + (a << 4);
                    for (int h = 0; h < 16; h++)
                        y[dest + h] = modP[y[dest + h] + scale * y[source + h]];
                }
                y.AsSpan(Width * t, Width).Clear();
            }

            int count = 0;
            for (int i = 0; i < rank; i++)
            {
                int t = pivots[i];
                if (PrimeFieldSimd.AnyNonZeroMask16(y.AsSpan(Width * t + (a << 4), 16)) != 0)
                    pivots[count++] = t;
                else
                {
                    y.AsSpan(Width * t, Width).Clear();
                    active[t] = false;
                }
            }
            absorbed += n - count;

            // Keep the original residual for the exact test. A change here is a solver error.
            VerifyResidualUnchanged(y, p, residual);

            if (count > 0 && TryCloseReducedSpanSmall(y, tbl, a, pivots[..count], matrix, residual))
                return true;

            RefillAxisSmall(y, tbl, a, active[..n], matrix, residual);
            return false;
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void VerifyResidualUnchanged(int[] y, int p, ReadOnlySpan<int> expected)
        {
            int[] afterArr = ArrayPool<int>.Shared.Rent(4096);
            Span<int> after = afterArr.AsSpan(0, 4096);
            FieldResidual(y, p, after);
            bool equal = after.SequenceEqual(expected);
            ArrayPool<int>.Shared.Return(afterArr);
            if (!equal)
                throw new InvalidDataException("Paired absorption changed the tensor.");
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void WritePairColumnSmall(ReadOnlySpan<int> y, int term, int b, int c,
            ReadOnlySpan<byte> mulMod, Span<byte> matrix, int stride, int column)
        {
            var left = y.Slice(Width * term + (b << 4), 16);
            var right = y.Slice(Width * term + (c << 4), 16);
            uint maskB = PrimeFieldSimd.NonZeroMask16(left);
            if (maskB == 0)
                return;
            uint maskC = PrimeFieldSimd.NonZeroMask16(right);
            if (maskC == 0)
                return;
            for (uint mb = maskB; mb != 0; mb &= mb - 1)
            {
                int j = BitOperations.TrailingZeroCount(mb);
                int bRow = left[j] << 4;
                int jBase = j << 4;
                for (uint mc = maskC; mc != 0; mc &= mc - 1)
                {
                    int k = BitOperations.TrailingZeroCount(mc);
                    matrix[(jBase | k) * stride + column] = mulMod[bRow | right[k]];
                }
            }
        }

        // SIMD byte RREF on a 256 x 64 matrix over F_p (p <= 15).
        // Each 64-byte row fits in one Vector512<byte> / two Vector256<byte> / four Vector128<byte>.
        [SkipLocalsInit]
        private static int ReducePairsSmall(Span<byte> matrix, int columns, int activeWidth,
            PrimeFieldSimd.SmallModTable tbl, Span<int> pivots, bool requireZeroTail = false)
        {
            byte[] inv = tbl.Inv;

            if (Avx512BW.IsSupported)
            {
                var mod512 = tbl.Mod512;
                var mulLut512 = tbl.MulLut512;
                var negLut512 = tbl.NegMulLut512;

                int rank = 0;
                for (int column = 0; column < columns && rank < 256; column++)
                {
                    int pivot = rank;
                    while (pivot < 256 && matrix[(pivot << 6) + column] == 0)
                        pivot++;
                    if (pivot == 256)
                        continue;

                    int pv = matrix[(pivot << 6) + column];
                    var vRk = Vector512.Create<byte>(matrix.Slice(pivot << 6, 64));
                    if (pivot != rank)
                        Vector512.Create<byte>(matrix.Slice(rank << 6, 64)).CopyTo(matrix.Slice(pivot << 6, 64));
                    int scale = inv[pv];
                    if (scale != 1)
                        vRk = Avx512BW.Shuffle(mulLut512[scale], vRk);
                    vRk.CopyTo(matrix.Slice(rank << 6, 64));

                    for (int i = rank + 1; i < 256; i++)
                    {
                        int iOff = i << 6;
                        int f = matrix[iOff + column];
                        if (f == 0)
                            continue;
                        var dstSpan = matrix.Slice(iOff, 64);
                        var sum = Vector512.Create<byte>(dstSpan) + Avx512BW.Shuffle(negLut512[f], vRk);
                        Vector512.Min(sum, sum - mod512).CopyTo(dstSpan);
                    }
                    if (!pivots.IsEmpty)
                        pivots[rank] = column;
                    rank++;
                }

                if (requireZeroTail)
                {
                    if (rank != columns || matrix[(rank << 6)..].ContainsAnyExcept((byte)0))
                        return -1;
                }
                if (!pivots.IsEmpty && rank != activeWidth)
                {
                    for (int i = rank - 1; i > 0; i--)
                    {
                        int pc = pivots[i];
                        var vR = Vector512.Create<byte>(matrix.Slice(i << 6, 64));
                        for (int j = 0; j < i; j++)
                        {
                            int jOff = j << 6;
                            int f = matrix[jOff + pc];
                            if (f == 0)
                                continue;
                            var dstSpan = matrix.Slice(jOff, 64);
                            var sum = Vector512.Create<byte>(dstSpan) + Avx512BW.Shuffle(negLut512[f], vR);
                            Vector512.Min(sum, sum - mod512).CopyTo(dstSpan);
                        }
                    }
                }
                return rank;
            }

            byte[] neg = tbl.Neg;
            int rowLen = (activeWidth + 15) & ~15;
            if (rowLen > 64)
                rowLen = 64;

            int rk = 0;
            for (int column = 0; column < columns && rk < 256; column++)
            {
                int pivot = rk;
                while (pivot < 256 && matrix[(pivot << 6) + column] == 0)
                    pivot++;
                if (pivot == 256)
                    continue;

                var rkSpan = matrix.Slice(rk << 6, 64);
                if (pivot != rk)
                    SwapRow64(ref MemoryMarshal.GetReference(rkSpan), ref MemoryMarshal.GetReference(matrix.Slice(pivot << 6, 64)));

                int scale = inv[rkSpan[column]];
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref MemoryMarshal.GetReference(rkSpan), rowLen, scale, tbl);

                for (int i = rk + 1; i < 256; i++)
                {
                    var iSpan = matrix.Slice(i << 6, 64);
                    int f = iSpan[column];
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref MemoryMarshal.GetReference(iSpan), ref MemoryMarshal.GetReference(rkSpan), rowLen, neg[f], tbl);
                }
                if (!pivots.IsEmpty)
                    pivots[rk] = column;
                rk++;
            }

            if (requireZeroTail)
            {
                if (rk != columns || matrix[(rk << 6)..].ContainsAnyExcept((byte)0))
                    return -1;
            }
            if (!pivots.IsEmpty && rk != activeWidth)
            {
                for (int i = rk - 1; i > 0; i--)
                {
                    int pc = pivots[i];
                    var rSpan = matrix.Slice(i << 6, 64);
                    for (int j = 0; j < i; j++)
                    {
                        var jSpan = matrix.Slice(j << 6, 64);
                        int f = jSpan[pc];
                        if (f == 0)
                            continue;
                        PrimeFieldSimd.RowAddMulModSmall(ref MemoryMarshal.GetReference(jSpan), ref MemoryMarshal.GetReference(rSpan), rowLen, neg[f], tbl);
                    }
                }
            }
            return rk;
        }

        [SkipLocalsInit]
        private static bool TryCloseReducedSpanSmall(int[] y, PrimeFieldSimd.SmallModTable tbl, int a,
            ReadOnlySpan<int> slots, Span<byte> matrix, ReadOnlySpan<int> residual)
        {
            int p = tbl.P;
            int n = slots.Length;
            int activeWidth = n + 16;
            matrix.Clear();
            byte[] mulMod = tbl.MulMod;

            int b = (a + 1) % 3, c = (a + 2) % 3;
            for (int i = 0; i < n; i++)
                WritePairColumnSmall(y, slots[i], b, c, mulMod, matrix, 64, i);

            int shiftA = 8 - 4 * a;
            int shiftB = 8 - 4 * b;
            int shiftC = 8 - 4 * c;
            for (int pair = 0; pair < 256; pair++)
            {
                int rowOff = pair << 6;
                int pairOff = ((pair >> 4) << shiftB) | ((pair & 15) << shiftC);
                bool anyRhs = false;
                for (int i = 0; i < 16; i++)
                {
                    int rv = residual[(i << shiftA) | pairOff];
                    if (rv != 0)
                    {
                        matrix[rowOff + n + i] = (byte)rv;
                        anyRhs = true;
                    }
                }
                if (anyRhs && !matrix.Slice(rowOff, n).ContainsAnyExcept((byte)0))
                    return false;
            }

            InlineBuf64<int> pivotsBuf = default;
            if (ReducePairsSmall(matrix, n, activeWidth, tbl, pivotsBuf, requireZeroTail: true) != n)
                return false;

            byte[] modP = tbl.ModP;
            for (int i = 0; i < n; i++)
            {
                int offset = Width * slots[i] + (a << 4);
                int solOff = (i << 6) + n;
                for (int j = 0; j < 16; j++)
                    y[offset + j] = modP[y[offset + j] + matrix[solOff + j]];
            }
            if (CountFieldErrors(y, p) != 0)
                throw new InvalidDataException("Exact paired solve failed tensor replay.");
            return true;
        }

        [SkipLocalsInit]
        private static int RefillInPlace(int[] y, int p, Span<int> matrix, out int absorbed)
        {
            Span<int> residual = stackalloc int[4096];
            int[]? cachedInv = PrimeFieldSimd.TryGetInverseTable(p);
            Span<int> invBuf = cachedInv is null ? (p <= 512 ? stackalloc int[p] : new int[p]) : default;
            if (cachedInv is null)
            {
                invBuf[0] = 0;
                for (int i = 1; i < p; ++i)
                    invBuf[i] = Reciprocal(i, p);
            }
            ReadOnlySpan<int> inverse = cachedInv is not null ? cachedInv : invBuf;

            absorbed = 0;
            for (int pass = 0; pass < 6; pass++)
            {
                int before = absorbed;
                for (int axis = 0; axis < 3; axis++)
                    if (AbsorbAxis(y, p, axis, matrix, residual, ref absorbed))
                        return 0;

                // Restoring a missing coordinate can introduce dependencies on other axes.
                bool changed = before != absorbed;
                for (int axis = 0; axis < 3; axis++)
                    changed |= RestoreLegSpan(y, p, axis, residual, inverse);

                // Leave one pass to restore paired ranks after a matrix-rank lift.
                if (pass < 5)
                    for (int axis = 0; axis < 3; axis++)
                        changed |= RestoreRankSum(y, p, axis, residual, inverse);
                if (!changed)
                    break;
            }

            for (int offset = 0; offset < y.Length; offset += 16)
                if (!y.AsSpan(offset, 16).ContainsAnyExcept(0))
                    y[offset + offset / Width % 16] = 1;
            return CountFieldErrors(y, p);
        }

        // Absorb each dependent B ⊗ C column into the A legs at the pivots. This
        // preserves all tensor entries, even if the resulting A leg vanishes.
        // A true return signals an exact solution at or below the requested rank.
        private static bool AbsorbAxis(int[] y, int p, int a, Span<int> matrix, Span<int> residual, ref int absorbed)
        {
            int n = y.Length / Width;
            int b = (a + 1) % 3, c = (a + 2) % 3;
            Span<int> pivots = n <= 64 ? stackalloc int[n] : new int[n];
            Span<bool> active = n <= 64 ? stackalloc bool[n] : new bool[n];
            active.Clear();
            Span<int> paired = matrix[..(256 * n)];
            paired.Clear();
            for (int t = 0; t < n; t++)
                WritePairColumn(y, t, b, c, p, paired, n, t);

            int rank = ReducePairs(paired, n, n, p, pivots);
            if (rank == n)
                return false;

            FieldResidual(y, p, residual);
            if (!residual.ContainsAnyExcept(0))
                return true;

            foreach (int slot in pivots[..rank])
                active[slot] = true;

            for (int t = 0; t < n; t++)
            {
                if (active[t])
                    continue;

                for (int i = 0; i < rank; i++)
                {
                    int scale = paired[i * n + t];
                    if (scale == 0)
                        continue;
                    int dest = Width * pivots[i] + 16 * a;
                    int source = Width * t + 16 * a;
                    for (int h = 0; h < 16; h++)
                        y[dest + h] = (y[dest + h] + scale * y[source + h]) % p;
                }
                y.AsSpan(Width * t, Width).Clear();
            }

            int count = 0;
            foreach (int t in pivots[..rank])
            {
                if (y.AsSpan(Width * t + 16 * a, 16).ContainsAnyExcept(0))
                    pivots[count++] = t;
                else
                {
                    y.AsSpan(Width * t, Width).Clear();
                    active[t] = false;
                }
            }
            absorbed += n - count;

            // Keep the original residual for the exact test. A change here is a solver error.
            Span<int> after = stackalloc int[4096];
            FieldResidual(y, p, after);
            if (!after.SequenceEqual(residual))
                throw new InvalidDataException("Paired absorption changed the tensor.");

            if (count > 0 && TryCloseReducedSpan(y, p, a, pivots[..count], matrix, residual))
                return true;

            RefillAxis(y, p, a, active, matrix, residual);
            return false;
        }

        private static void WritePairColumn(ReadOnlySpan<int> y, int term, int b, int c, int p,
            Span<int> matrix, int stride, int column)
        {
            var left = y.Slice(Width * term + 16 * b, 16);
            var right = y.Slice(Width * term + 16 * c, 16);
            for (int j = 0; j < 16; j++)
            {
                int factor = left[j];
                if (factor == 0)
                    continue;
                for (int k = 0; k < 16; k++)
                    matrix[(16 * j + k) * stride + column] = factor * right[k] % p;
            }
        }

        // Row reduce [B ⊙ C | R] in place. Full-rank, unaugmented inputs need only
        // forward elimination. In all other cases the top rows give the coefficients.
        private static int ReducePairs(Span<int> matrix, int columns, int stride, int p, Span<int> pivots)
        {
            int rank = 0;
            for (int column = 0; column < columns && rank < 256; column++)
            {
                int pivot = rank;
                while (pivot < 256 && matrix[pivot * stride + column] == 0)
                    pivot++;
                if (pivot == 256)
                    continue;

                var row = matrix.Slice(rank * stride, stride);
                if (pivot != rank)
                {
                    var other = matrix.Slice(pivot * stride, stride);
                    for (int j = column; j < stride; j++)
                        (row[j], other[j]) = (other[j], row[j]);
                }
                int inv = Reciprocal(row[column], p);
                if (inv != 1)
                    for (int j = column; j < stride; j++)
                        row[j] = row[j] * inv % p;

                for (int i = rank + 1; i < 256; i++)
                    EliminatePair(matrix.Slice(i * stride, stride), row, column, p);
                if (!pivots.IsEmpty)
                    pivots[rank] = column;
                rank++;
            }

            if (!pivots.IsEmpty && rank != stride)
                for (int i = rank - 1; i > 0; i--)
                {
                    var row = matrix.Slice(i * stride, stride);
                    for (int j = 0; j < i; j++)
                        EliminatePair(matrix.Slice(j * stride, stride), row, pivots[i], p);
                }
            return rank;
        }

        private static void EliminatePair(Span<int> destination, ReadOnlySpan<int> row, int pivot, int p)
        {
            int f = destination[pivot];
            if (f == 0)
                return;
            destination[pivot] = 0;
            for (int j = pivot + 1; j < destination.Length; j++)
                destination[j] = Mod(destination[j] - f * row[j], p);
        }

        private static bool TryCloseReducedSpan(int[] y, int p, int a, ReadOnlySpan<int> slots,
            Span<int> matrix, ReadOnlySpan<int> residual)
        {
            int n = slots.Length;
            int stride = n + 16;
            var aug = matrix[..(256 * stride)];
            aug.Clear();
            for (int i = 0; i < n; i++)
                WritePairColumn(y, slots[i], (a + 1) % 3, (a + 2) % 3, p, aug, stride, i);
            for (int pair = 0; pair < 256; pair++)
            {
                var row = aug.Slice(pair * stride, stride);
                for (int i = 0; i < 16; i++)
                    row[n + i] = residual[Index47(a, i, pair)];
                // A zero row on the left cannot produce a nonzero residual.
                if (row[n..].ContainsAnyExcept(0) && !row[..n].ContainsAnyExcept(0))
                    return false;
            }

            Span<int> pivots = stackalloc int[256];
            if (ReducePairs(aug, n, stride, p, pivots) != n || aug[(n * stride)..].ContainsAnyExcept(0))
                return false;

            for (int i = 0; i < n; i++)
            {
                int offset = Width * slots[i] + 16 * a;
                for (int j = 0; j < 16; j++)
                    y[offset + j] = (y[offset + j] + aug[i * stride + n + j]) % p;
            }
            if (CountFieldErrors(y, p) != 0)
                throw new InvalidDataException("Exact paired solve failed tensor replay.");
            return true;
        }
    }
}
