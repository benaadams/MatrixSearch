using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Select the first independent legs in the requested order. The remaining
        // products can be edited without disturbing the current span.
        [SkipLocalsInit]
        private static void SelectLegPivots(ReadOnlySpan<int> factors, int p, int axis,
            ReadOnlySpan<int> order, Span<bool> isPivot)
        {
            isPivot.Clear();
            if (PrimeFieldSimd.IsSmallPrime(p) && PrimeFieldSimd.AllInCanonicalRange(factors, p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                InlineBuf256<byte> basisBuf = default;
                Span<byte> basisB = basisBuf;
                ref byte basisRef = ref MemoryMarshal.GetReference(basisB);
                int axisOff = axis << 4;
                uint basisMask = 0;
                int rankB = 0;
                if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
                {
                    var mod128 = tbl.Mod128;
                    ref var mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
                    ref var negMulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.NegMulLut128);
                    ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
                    for (int i = 0; i < order.Length; i++)
                    {
                        int term = order[i];
                        var col = PrimeFieldSimd.PackLeg16ToBytes(ref MemoryMarshal.GetReference(factors.Slice(Width * term + axisOff, 16)));
                        if (!PrimeFieldSimd.TryInsertColumn16ModSmall(col, ref basisRef, ref basisMask,
                                mod128, ref mulLutRef, ref negMulLutRef, ref invRef,
                                skipStoreOnLast: true, rankB, 16))
                            continue;
                        isPivot[term] = true;
                        if (++rankB == 16)
                            return;
                    }
                    return;
                }
                InlineBuf16<byte> colBufInline = default;
                Span<byte> colBuf = colBufInline;
                ref byte colRef = ref MemoryMarshal.GetReference(colBuf);
                for (int i = 0; i < order.Length; i++)
                {
                    int term = order[i];
                    var src = factors.Slice(Width * term + axisOff, 16);
                    uint nz = 0;
                    for (int j = 0; j < 16; j++)
                    {
                        byte v = (byte)src[j];
                        colBuf[j] = v;
                        if (v != 0)
                            nz |= 1u << j;
                    }
                    if (!PrimeFieldSimd.TryInsertColumn16ModSmallScalar(ref colRef, nz, ref basisRef, ref basisMask, tbl,
                            skipStoreOnLast: true, rankB, 16))
                        continue;
                    isPivot[term] = true;
                    if (++rankB == 16)
                        return;
                }
                return;
            }

            Span<int> basis = stackalloc int[16 * 16];
            Span<int> pivots = stackalloc int[16];
            Span<int> row = stackalloc int[16];
            int rank = 0;
            foreach (int term in order)
            {
                var src = factors.Slice(Width * term + 16 * axis, 16);
                for (int j = 0; j < 16; j++)
                    row[j] = Mod(src[j], p);
                for (int j = 0; j < rank; j++)
                    EliminatePair(row, basis.Slice(j * 16, 16), pivots[j], p);
                int pivot = row.IndexOfAnyExcept(0);
                if (pivot < 0)
                    continue;
                isPivot[term] = true;
                pivots[rank] = pivot;
                int inv = Reciprocal(row[pivot], p);
                for (int j = pivot; j < 16; j++)
                    basis[16 * rank + j] = (int)((long)row[j] * inv % p);
                if (++rank == 16)
                    return;
            }
        }

        [SkipLocalsInit]
        private static bool RestoreLegSpan(int[] y, int p, int axis, Span<int> residual, ReadOnlySpan<int> inverse)
        {
            Span<bool> occupied = stackalloc bool[16];
            occupied.Clear();
            if (LegColumnPivots(y, axis, p, occupied) == 16)
                return false;

            int n = y.Length / Width;
            int b = (axis + 1) % 3, c = (axis + 2) % 3;
            InlineBuf64<int> orderBuf = default;
            InlineBuf64<bool> pivotBuf = default;
            Span<int> order = n <= 64 ? ((Span<int>)orderBuf)[..n] : new int[n];
            Span<bool> pivot = n <= 64 ? ((Span<bool>)pivotBuf)[..n] : new bool[n];
            ReadOnlySpan<int> ySpan = y;
            for (int t = 0; t < n; t++)
            {
                int row = Width * t;
                int left = BitOperations.PopCount(PrimeFieldSimd.AnyNonZeroMask16(ySpan.Slice(row + (b << 4), 16)));
                int right = BitOperations.PopCount(PrimeFieldSimd.AnyNonZeroMask16(ySpan.Slice(row + (c << 4), 16)));
                // Include the term index to preserve the ordering of equal weights.
                order[t] = (256 - left * right) * n + t;
            }
            SortLegWeights(order, n);
            SelectLegPivots(y, p, axis, order, pivot);

            FieldResidual(y, p, residual);
            Span<int> deltas = p <= 256 ? stackalloc int[p] : new int[p];
            int cursor = n;
            bool changed = false;
            for (int column = 0; column < 16; column++)
            {
                if (occupied[column])
                    continue;
                while (cursor > 0 && pivot[order[cursor - 1]])
                    cursor--;
                if (cursor == 0)
                    break;

                int index = Width * order[--cursor] + 16 * axis + column;
                ScoreCoordinateValues(y, p, residual, index, inverse, deltas);
                int old = y[index];
                int best = (old + 1) % p;
                for (int d = 2; d < p; d++)
                {
                    int value = (old + d) % p;
                    if (deltas[value] < deltas[best])
                        best = value;
                }
                ApplySingleCoordResidualDelta(y, p, residual, index, old, best);
                y[index] = best;
                changed = true;
            }
            return changed;
        }

        private static void SortLegWeights(Span<int> order, int n)
        {
            order.Sort();
            foreach (ref int key in order)
                key %= n;
        }

        [SkipLocalsInit]
        private static bool RestoreRankSum(int[] y, int p, int axis, Span<int> residual, ReadOnlySpan<int> inverse)
        {
            int need = 64 - AxisMatrixRankSum(y, axis, p);
            if (need <= 0)
                return false;

            int n = y.Length / Width;
            int b = (axis + 1) % 3, c = (axis + 2) % 3;
            Span<int> order = n <= 64 ? stackalloc int[n] : new int[n];
            Span<bool> pivot = n <= 64 ? stackalloc bool[n] : new bool[n];
            Span<int> ranks = n <= 64 ? stackalloc int[n] : new int[n];
            Span<int> otherRanks = n <= 64 ? stackalloc int[n] : new int[n];

            // Prefer rank >= 2 in the basis. Keep rank-1 terms with large
            // complementary ranks available for the targeted lifts.
            for (int t = 0; t < n; t++)
            {
                int offset = Width * t;
                ranks[t] = MatrixRank4x4(y.AsSpan(offset + 16 * axis, 16), p);
                otherRanks[t] = MatrixRank4x4(y.AsSpan(offset + 16 * b, 16), p)
                    + MatrixRank4x4(y.AsSpan(offset + 16 * c, 16), p);
                order[t] = (otherRanks[t] + (ranks[t] >= 2 ? 0 : 9)) * n + t;
            }
            SortLegWeights(order, n);
            SelectLegPivots(y, p, axis, order, pivot);
            int count = 0;
            for (int t = 0; t < n; t++)
                if (!pivot[t] && ranks[t] <= 1)
                    order[count++] = (8 - otherRanks[t]) * n + t;
            if (count == 0)
                return false;
            order = order[..count];
            SortLegWeights(order, n);

            FieldResidual(y, p, residual);
            Span<int> votes = p <= 256 ? stackalloc int[p] : new int[p];
            Span<(int Cell, int Inverse)> coefficients = stackalloc (int, int)[256];
            for (int step = 0; step < need && !order.IsEmpty; step++)
            {
                int winner = 0, bestColumn = 0, bestDelta = 1, bestScore = int.MaxValue;
                int scan = Math.Min(order.Length, 24);
                for (int i = 0; i < scan; i++)
                {
                    int t = order[i];
                    int offset = Width * t + 16 * axis;
                    int first = y.AsSpan(offset, 16).IndexOfAnyExcept(0);
                    if (first < 0)
                    {
                        winner = i;
                        break;
                    }

                    int nz = CollectPairCoefficients(y.AsSpan(Width * t, Width), b, c, p, inverse, coefficients);
                    int bonus = otherRanks[t] >= 3 ? -2 : 0;
                    for (int column = 0; column < 16; column++)
                    {
                        if (column / 4 == first / 4 || column % 4 == first % 4)
                            continue;
                        var (score, delta) = ScoreRankLift(residual, coefficients[..nz], votes, axis, column, p);
                        if (score + bonus < bestScore)
                        {
                            bestScore = score + bonus;
                            bestColumn = column;
                            bestDelta = delta;
                            winner = i;
                        }
                    }
                }

                int term = order[winner];
                int start = Width * term + 16 * axis;
                if (ranks[term] == 0)
                {
                    y[start] = y[start + 5] = 1;
                    step++;
                }
                else
                {
                    int index = start + bestColumn;
                    int old = y[index], value = (old + bestDelta) % p;
                    ApplySingleCoordResidualDelta(y, p, residual, index, old, value);
                    y[index] = value;
                }
                order[(winner + 1)..].CopyTo(order[winner..]);
                order = order[..^1];
            }
            return true;
        }

        private static int CollectPairCoefficients(ReadOnlySpan<int> term, int b, int c, int p,
            ReadOnlySpan<int> inverse, Span<(int Cell, int Inverse)> coefficients)
        {
            int count = 0;
            int a = 3 - b - c;
            int shiftB = 8 - 4 * ((a + 1) % 3);
            int shiftC = 8 - 4 * ((a + 2) % 3);
            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var left = term.Slice(b << 4, 16);
                var right = term.Slice(c << 4, 16);
                if (PrimeFieldSimd.AllInCanonicalRange(left, p) && PrimeFieldSimd.AllInCanonicalRange(right, p))
                {
                    var tbl = PrimeFieldSimd.GetSmallTable(p);
                    byte[] mulMod = tbl.MulMod;
                    byte[] inv = tbl.Inv;
                    uint maskB = PrimeFieldSimd.NonZeroMask16(left);
                    uint maskC = PrimeFieldSimd.NonZeroMask16(right);
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        int bRow = left[j] << 4;
                        int jOff = j << shiftB;
                        for (uint mc = maskC; mc != 0; mc &= mc - 1)
                        {
                            int k = BitOperations.TrailingZeroCount(mc);
                            int prod = mulMod[bRow | right[k]];
                            if (prod != 0)
                                coefficients[count++] = (jOff | (k << shiftC), inv[prod]);
                        }
                    }
                    return count;
                }
            }
            for (int j = 0; j < 16; j++)
            {
                int left = term[16 * b + j];
                if (left == 0)
                    continue;
                int jOff = j << shiftB;
                for (int k = 0; k < 16; k++)
                {
                    int product = left * term[16 * c + k] % p;
                    if (product != 0)
                        coefficients[count++] = (jOff | (k << shiftC), inverse[product]);
                }
            }
            return count;
        }

        // Each nonzero coefficient has exactly one increment that clears a
        // nonzero residual. Count its benefit once across all possible increments.
        // An ordinary error costs 4, breaking a target costs 4+12+6 and
        // recovering a target earns 4+12.
        private static (int Score, int Delta) ScoreRankLift(ReadOnlySpan<int> residual,
            ReadOnlySpan<(int Cell, int Inverse)> coefficients, Span<int> votes, int axis, int column, int p)
        {
            int offset = column << (8 - 4 * axis);
            votes.Clear();
            int lost = 0;
            if (p >= 2 && p <= PrimeFieldSimd.MaxSmallModulus)
            {
                byte[] mulMod = PrimeFieldSimd.GetSmallTable(p).MulMod;
                int[] tgt = TargetTensor4;
                for (int idx = 0; idx < coefficients.Length; idx++)
                {
                    var (cell, inv) = coefficients[idx];
                    int id = offset + cell;
                    int error = residual[id];
                    bool target = tgt[id] != 0;
                    if (error == 0)
                        lost += target ? 22 : 4;
                    else
                        votes[mulMod[(error << 4) | inv]] += target ? 16 : 4;
                }
            }
            else
            {
                foreach (var (cell, inverse) in coefficients)
                {
                    int id = offset + cell;
                    int error = residual[id];
                    bool target = TargetTensor4[id] != 0;
                    if (error == 0)
                        lost += target ? 22 : 4;
                    else
                        votes[error * inverse % p] += target ? 16 : 4;
                }
            }
            int best = 1;
            for (int i = 2; i < votes.Length; i++)
                if (votes[i] > votes[best])
                    best = i;
            return (lost - votes[best], best);
        }
    }
}
