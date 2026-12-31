using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // RREF 256-byte row basis for p <= 15: supports O(1) unit-vector independence checks
        // via unitDependentMask and O(k) sparse k-entry independence checks (k <= 4).
        private ref struct PairBasisSmall
        {
            private readonly Span<byte> _rows;
            private readonly Span<int> _pivots;
            private readonly Span<sbyte> _pivotToRow;
            private readonly Span<ulong> _unitDependentMask;
            private readonly PrimeFieldSimd.SmallModTable _tbl;
            private int _count;

            internal PairBasisSmall(Span<byte> rows, Span<int> pivots, Span<sbyte> pivotToRow,
                Span<ulong> unitDependentMask, PrimeFieldSimd.SmallModTable tbl)
            {
                _rows = rows;
                _pivots = pivots;
                _pivotToRow = pivotToRow;
                _unitDependentMask = unitDependentMask;
                _tbl = tbl;
                _count = 0;
                _pivotToRow.Fill(-1);
                _unitDependentMask.Clear();
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal bool CanInsertUnit(int pair) =>
                (_unitDependentMask[pair >> 6] & (1UL << (pair & 63))) == 0;

            [SkipLocalsInit]
            internal bool CanInsertSparse4(int p0, int p1, int p2, int p3)
            {
                // In an RREF basis, the unique combination matching a vector w on all pivot
                // columns is sum_{m : p_m is pivot} w[p_m] * row[pivotToRow[p_m]].
                // w is independent iff w - that sum is nonzero.
                InlineBuf256<byte> accBuf = default;
                Span<byte> acc = accBuf;
                acc.Clear();
                ref byte accRef = ref MemoryMarshal.GetReference(acc);
                ref byte rowsRef = ref MemoryMarshal.GetReference(_rows);
                int neg1 = _tbl.Neg[1];

                acc[p0] = 1;
                if (p1 >= 0)
                    acc[p1] = 1;
                if (p2 >= 0)
                    acc[p2] = 1;
                if (p3 >= 0)
                    acc[p3] = 1;

                int r0 = _pivotToRow[p0];
                if (r0 >= 0)
                    PrimeFieldSimd.RowAddMulModSmall(ref accRef, ref Unsafe.Add(ref rowsRef, r0 << 8), 256, neg1, _tbl);
                if (p1 >= 0)
                {
                    int r1 = _pivotToRow[p1];
                    if (r1 >= 0)
                        PrimeFieldSimd.RowAddMulModSmall(ref accRef, ref Unsafe.Add(ref rowsRef, r1 << 8), 256, neg1, _tbl);
                }
                if (p2 >= 0)
                {
                    int r2 = _pivotToRow[p2];
                    if (r2 >= 0)
                        PrimeFieldSimd.RowAddMulModSmall(ref accRef, ref Unsafe.Add(ref rowsRef, r2 << 8), 256, neg1, _tbl);
                }
                if (p3 >= 0)
                {
                    int r3 = _pivotToRow[p3];
                    if (r3 >= 0)
                        PrimeFieldSimd.RowAddMulModSmall(ref accRef, ref Unsafe.Add(ref rowsRef, r3 << 8), 256, neg1, _tbl);
                }
                return !PrimeFieldSimd.IsZeroBytes256(ref accRef);
            }

            // Forward-only insert for bulk initial basis construction (avoids O(n^2) eager RREF work per row).
            [SkipLocalsInit]
            internal bool CommitForward(scoped ReadOnlySpan<byte> pair)
            {
                InlineBuf256<byte> rowBuf = default;
                Span<byte> row = rowBuf;
                pair.CopyTo(row);
                ref byte rowRef = ref MemoryMarshal.GetReference(row);
                ref byte rowsRef = ref MemoryMarshal.GetReference(_rows);
                ref byte negRef = ref MemoryMarshal.GetArrayDataReference(_tbl.Neg);

                for (int i = 0; i < _count; i++)
                {
                    int pc = _pivots[i];
                    int f = Unsafe.Add(ref rowRef, pc);
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref rowRef, ref Unsafe.Add(ref rowsRef, i << 8), 256, Unsafe.Add(ref negRef, f), _tbl);
                }

                int pivot = PrimeFieldSimd.FirstNonZeroByte256(ref rowRef);
                if (pivot < 0)
                    return false;

                int scale = _tbl.Inv[Unsafe.Add(ref rowRef, pivot)];
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref rowRef, 256, scale, _tbl);

                int idx = _count++;
                row.CopyTo(_rows.Slice(idx << 8, 256));
                _pivots[idx] = pivot;
                _pivotToRow[pivot] = (sbyte)idx;
                return true;
            }

            // Single pass to finish RREF back-substitution and build unitDependentMask after bulk CommitForward calls.
            internal void FinalizeRref()
            {
                ref byte rowsRef = ref MemoryMarshal.GetReference(_rows);
                ref byte negRef = ref MemoryMarshal.GetArrayDataReference(_tbl.Neg);
                for (int idx = _count - 1; idx > 0; idx--)
                {
                    int pivot = _pivots[idx];
                    ref byte srcRow = ref Unsafe.Add(ref rowsRef, idx << 8);
                    for (int i = 0; i < idx; i++)
                    {
                        ref byte iRow = ref Unsafe.Add(ref rowsRef, i << 8);
                        int f = Unsafe.Add(ref iRow, pivot);
                        if (f == 0)
                            continue;
                        PrimeFieldSimd.RowAddMulModSmall(ref iRow, ref srcRow, 256, Unsafe.Add(ref negRef, f), _tbl);
                    }
                }
                _unitDependentMask.Clear();
                for (int i = 0; i < _count; i++)
                {
                    if (PrimeFieldSimd.CountNonZeroBytes256(ref Unsafe.Add(ref rowsRef, i << 8)) == 1)
                    {
                        int pCol = _pivots[i];
                        _unitDependentMask[pCol >> 6] |= 1UL << (pCol & 63);
                    }
                }
            }

            [SkipLocalsInit]
            internal bool Commit(scoped ReadOnlySpan<byte> pair)
            {
                InlineBuf256<byte> rowBuf = default;
                Span<byte> row = rowBuf;
                pair.CopyTo(row);
                ref byte rowRef = ref MemoryMarshal.GetReference(row);
                ref byte rowsRef = ref MemoryMarshal.GetReference(_rows);
                ref byte negRef = ref MemoryMarshal.GetArrayDataReference(_tbl.Neg);

                for (int i = 0; i < _count; i++)
                {
                    int pc = _pivots[i];
                    int f = Unsafe.Add(ref rowRef, pc);
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref rowRef, ref Unsafe.Add(ref rowsRef, i << 8), 256, Unsafe.Add(ref negRef, f), _tbl);
                }

                int pivot = PrimeFieldSimd.FirstNonZeroByte256(ref rowRef);
                if (pivot < 0)
                    return false;

                int scale = _tbl.Inv[Unsafe.Add(ref rowRef, pivot)];
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref rowRef, 256, scale, _tbl);

                int idx = _count++;
                ref byte dstRef = ref Unsafe.Add(ref rowsRef, idx << 8);
                row.CopyTo(_rows.Slice(idx << 8, 256));
                _pivots[idx] = pivot;
                _pivotToRow[pivot] = (sbyte)idx;

                // Back-substitute into all prior rows to preserve RREF invariant.
                for (int i = 0; i < idx; i++)
                {
                    ref byte iRow = ref Unsafe.Add(ref rowsRef, i << 8);
                    int f = Unsafe.Add(ref iRow, pivot);
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref iRow, ref dstRef, 256, Unsafe.Add(ref negRef, f), _tbl);
                    int iPiv = _pivots[i];
                    if (PrimeFieldSimd.CountNonZeroBytes256(ref iRow) == 1)
                        _unitDependentMask[iPiv >> 6] |= 1UL << (iPiv & 63);
                    else
                        _unitDependentMask[iPiv >> 6] &= ~(1UL << (iPiv & 63));
                }
                if (PrimeFieldSimd.CountNonZeroBytes256(ref dstRef) == 1)
                    _unitDependentMask[pivot >> 6] |= 1UL << (pivot & 63);
                return true;
            }
        }

        [SkipLocalsInit]
        private static void RefillAxisSmall(int[] y, PrimeFieldSimd.SmallModTable tbl, int a,
            ReadOnlySpan<bool> active, Span<byte> matrix, Span<int> res)
        {
            int p = tbl.P;
            int b = (a + 1) % 3, c = (a + 2) % 3;
            int n = active.Length;
            InlineBuf64<int> pivotsBuf = default;
            InlineBuf256<sbyte> pivotToRowBuf = default;
            InlineBuf16<ulong> unitDepMaskBuf = default;
            InlineBuf256<byte> tmpPairBuf = default;
            Span<byte> tmpPair = tmpPairBuf;
            var basis = new PairBasisSmall(matrix, pivotsBuf, pivotToRowBuf, ((Span<ulong>)unitDepMaskBuf)[..4], tbl);

            byte[] mulMod = tbl.MulMod;
            for (int t = 0; t < n; t++)
            {
                if (!active[t])
                    continue;
                tmpPair.Clear();
                WritePairColumnSmall(y, t, b, c, mulMod, tmpPair, 1, 0);
                basis.CommitForward(tmpPair);
            }
            basis.FinalizeRref();

            InlineBuf16<bool> hasBBuf = default, hasCBuf = default;
            Span<bool> hasB = hasBBuf, hasC = hasCBuf;
            hasB.Clear();
            hasC.Clear();
            LegColumnPivots(y, b, p, hasB);
            LegColumnPivots(y, c, p, hasC);
            int curSumB = AxisMatrixRankSum(y, b, p);
            int curSumC = AxisMatrixRankSum(y, c, p);
            int curSumA = AxisMatrixRankSum(y, a, p);

            int shiftA = 8 - 4 * a;
            int shiftB = 8 - 4 * b;
            int shiftC = 8 - 4 * c;
            byte[] neg = tbl.Neg;
            byte[] modP = tbl.ModP;

            // Count per-pair residual hits in one linear SIMD pass (avoids 4,096 stride-256 reads per slot).
            InlineBuf256<byte> pairGainsBuf = default;
            Span<byte> pairGains = pairGainsBuf;
            pairGains.Clear();
            for (int chunk = 0; chunk < 256; chunk++)
            {
                uint nz = PrimeFieldSimd.AnyNonZeroMask16(res.Slice(chunk << 4, 16));
                if (nz == 0)
                    continue;
                int c0 = chunk >> 4;
                int c1 = chunk & 15;
                if (a == 0)
                {
                    int jBase = c1 << 4;
                    for (; nz != 0; nz &= nz - 1)
                        pairGains[jBase | BitOperations.TrailingZeroCount(nz)]++;
                }
                else if (a == 1)
                {
                    for (; nz != 0; nz &= nz - 1)
                        pairGains[(BitOperations.TrailingZeroCount(nz) << 4) | c0]++;
                }
                else
                {
                    pairGains[(c0 << 4) | c1] += (byte)BitOperations.PopCount(nz);
                }
            }

            for (int r = 0; r < n; r++)
            {
                if (active[r])
                    continue;
                int bestPair = -1, bestScore = int.MinValue, bestGain = 0;
                for (int pair = 0; pair < 256; pair++)
                {
                    int missBonus = (!hasB[pair >> 4] ? 1 : 0) + (!hasC[pair & 15] ? 1 : 0);
                    int gain = pairGains[pair];
                    int score = gain > 0 ? 1024 * missBonus + gain : -100 + missBonus;
                    if (score <= bestScore)
                        continue;
                    if (!basis.CanInsertUnit(pair))
                        continue;
                    bestScore = score;
                    bestPair = pair;
                    bestGain = gain;
                }
                if (bestPair >= 0)
                {
                    int j0 = bestPair >> 4, k0 = bestPair & 15;
                    int j1 = -1, k1 = -1;
                    bool wantB2 = curSumB < 64, wantC2 = curSumC < 64;
                    if (wantB2 || wantC2)
                    {
                        for (int jj = 0; jj < 16 && (!wantB2 || j1 < 0); jj++)
                        {
                            int candJ = wantB2 ? jj : j0;
                            if (wantB2 && ((candJ >> 2) == (j0 >> 2) || (candJ & 3) == (j0 & 3)))
                                continue;
                            for (int kk = 0; kk < 16; kk++)
                            {
                                int candK = wantC2 ? kk : k0;
                                if (wantC2 && ((candK >> 2) == (k0 >> 2) || (candK & 3) == (k0 & 3)))
                                    continue;
                                int p0 = (j0 << 4) | k0;
                                int p1 = wantB2 ? ((candJ << 4) | k0) : -1;
                                int p2 = wantC2 ? ((j0 << 4) | candK) : -1;
                                int p3 = (wantB2 && wantC2) ? ((candJ << 4) | candK) : -1;
                                if (basis.CanInsertSparse4(p0, p1, p2, p3))
                                {
                                    if (wantB2)
                                        j1 = candJ;
                                    if (wantC2)
                                        k1 = candK;
                                    break;
                                }
                                if (!wantC2)
                                    break;
                            }
                            if ((!wantB2 || j1 >= 0) && (!wantC2 || k1 >= 0))
                                break;
                            if (!wantB2)
                                break;
                        }
                    }
                    tmpPair.Clear();
                    tmpPair[(j0 << 4) | k0] = 1;
                    if (j1 >= 0)
                        tmpPair[(j1 << 4) | k0] = 1;
                    if (k1 >= 0)
                        tmpPair[(j0 << 4) | k1] = 1;
                    if (j1 >= 0 && k1 >= 0)
                        tmpPair[(j1 << 4) | k1] = 1;
                    basis.Commit(tmpPair);
                    hasB[j0] = true;
                    hasC[k0] = true;
                    int rBase = Width * r;
                    y[rBase + (b << 4) + j0] = 1;
                    y[rBase + (c << 4) + k0] = 1;
                    if (j1 >= 0)
                    {
                        y[rBase + (b << 4) + j1] = 1;
                        hasB[j1] = true;
                        curSumB += 2;
                    }
                    else
                        curSumB++;
                    if (k1 >= 0)
                    {
                        y[rBase + (c << 4) + k1] = 1;
                        hasC[k1] = true;
                        curSumC += 2;
                    }
                    else
                        curSumC++;
                    if (bestGain > 0 && j1 < 0 && k1 < 0)
                    {
                        int pairOff = (j0 << shiftB) | (k0 << shiftC);
                        int aBase = rBase + (a << 4);
                        for (int i = 0; i < 16; i++)
                        {
                            int id = (i << shiftA) | pairOff;
                            y[aBase + i] = res[id];
                            res[id] = 0;
                        }
                        pairGains[bestPair] = 0;
                        if (curSumA < 64 && MatrixRank4x4(y.AsSpan(aBase, 16), p) == 1)
                        {
                            int nzIdx = y.AsSpan(aBase, 16).IndexOfAnyExcept(0);
                            int offIdx = 4 * ((nzIdx / 4 + 1) % 4) + ((nzIdx % 4 + 1) % 4);
                            y[aBase + offIdx] = 1;
                        }
                    }
                    else
                    {
                        int i0 = r & 15;
                        int aBase = rBase + (a << 4);
                        y[aBase + i0] = 1;
                        if (curSumA < 64)
                        {
                            int i1 = 4 * ((i0 / 4 + 1) % 4) + ((i0 % 4 + 1) % 4);
                            y[aBase + i1] = 1;
                        }
                        uint mb = PrimeFieldSimd.NonZeroMask16(y.AsSpan(rBase + (b << 4), 16));
                        uint mc = PrimeFieldSimd.NonZeroMask16(y.AsSpan(rBase + (c << 4), 16));
                        uint ma = PrimeFieldSimd.NonZeroMask16(y.AsSpan(aBase, 16));
                        for (uint mbb = mb; mbb != 0; mbb &= mbb - 1)
                        {
                            int jj = BitOperations.TrailingZeroCount(mbb);
                            int bj = y[rBase + (b << 4) + jj];
                            int jOff = jj << shiftB;
                            for (uint mcc = mc; mcc != 0; mcc &= mcc - 1)
                            {
                                int kk = BitOperations.TrailingZeroCount(mcc);
                                int bc = mulMod[(bj << 4) | y[rBase + (c << 4) + kk]];
                                int jkOff = jOff | (kk << shiftC);
                                int negBcRow = neg[bc] << 4;
                                int pairIdx = (jj << 4) | kk;
                                for (uint maa = ma; maa != 0; maa &= maa - 1)
                                {
                                    int ii = BitOperations.TrailingZeroCount(maa);
                                    int id = (ii << shiftA) | jkOff;
                                    int oldR = res[id];
                                    int delta = mulMod[negBcRow | y[aBase + ii]];
                                    int newR = modP[oldR + delta];
                                    res[id] = newR;
                                    if (oldR == 0 && newR != 0)
                                        pairGains[pairIdx]++;
                                    else if (oldR != 0 && newR == 0)
                                        pairGains[pairIdx]--;
                                }
                            }
                        }
                    }
                    curSumA += MatrixRank4x4(y.AsSpan(rBase + (a << 4), 16), p);
                }
            }
        }

        // The 256-coordinate rows reuse the reduction workspace. A pivot row
        // becomes visible only after all its entries have been overwritten.
        private ref struct PairBasis(Span<int> rows, Span<int> pivots, int p)
        {
            private readonly Span<int> _rows = rows;
            private readonly Span<int> _pivots = pivots;
            private int _count;

            public bool Insert(scoped ReadOnlySpan<int> pair, bool commit)
            {
                Span<int> row = stackalloc int[256];
                pair.CopyTo(row);
                for (int i = 0; i < _count; i++)
                    EliminatePair(row, _rows.Slice(i * 256, 256), _pivots[i], p);

                int pivot = row.IndexOfAnyExcept(0);
                if (pivot < 0)
                    return false;
                if (commit)
                {
                    var destination = _rows.Slice(_count * 256, 256);
                    int inv = Reciprocal(row[pivot], p);
                    destination[..pivot].Clear();
                    for (int j = pivot; j < 256; j++)
                        destination[j] = row[j] * inv % p;
                    _pivots[_count++] = pivot;
                }
                return true;
            }
        }

        // Prefer independent coordinate fibres that close the most errors and
        // supply missing coordinates in the other two modes.
        private static void RefillAxis(int[] y, int p, int a, ReadOnlySpan<bool> active, Span<int> matrix, Span<int> res)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            int n = active.Length;
            Span<int> pivots = stackalloc int[256];
            Span<int> tmpPair = stackalloc int[256];
            var basis = new PairBasis(matrix, pivots, p);
            for (int t = 0; t < n; t++)
            {
                if (!active[t])
                    continue;
                tmpPair.Clear();
                WritePairColumn(y, t, b, c, p, tmpPair, 1, 0);
                basis.Insert(tmpPair, commit: true);
            }

            Span<bool> hasB = stackalloc bool[16], hasC = stackalloc bool[16];
            hasB.Clear();
            hasC.Clear();
            LegColumnPivots(y, b, p, hasB);
            LegColumnPivots(y, c, p, hasC);
            int curSumB = AxisMatrixRankSum(y, b, p);
            int curSumC = AxisMatrixRankSum(y, c, p);
            int curSumA = AxisMatrixRankSum(y, a, p);

            for (int r = 0; r < n; r++)
            {
                if (active[r])
                    continue;
                int bestPair = -1, bestScore = int.MinValue, bestGain = 0;
                for (int pair = 0; pair < 256; pair++)
                {
                    int gain = 0;
                    for (int i = 0; i < 16; i++)
                        if (res[Index47(a, i, pair)] != 0)
                            gain++;
                    int missBonus = (!hasB[pair / 16] ? 1 : 0) + (!hasC[pair % 16] ? 1 : 0);
                    int score = gain > 0 ? 1024 * missBonus + gain : -100 + missBonus;
                    if (score <= bestScore)
                        continue;
                    tmpPair.Clear();
                    tmpPair[pair] = 1;
                    if (!basis.Insert(tmpPair, commit: false))
                        continue;
                    bestScore = score;
                    bestPair = pair;
                    bestGain = gain;
                }
                if (bestPair >= 0)
                {
                    int j0 = bestPair / 16, k0 = bestPair % 16;
                    int j1 = -1, k1 = -1;
                    bool wantB2 = curSumB < 64, wantC2 = curSumC < 64;
                    if (wantB2 || wantC2)
                    {
                        for (int jj = 0; jj < 16 && (wantB2 ? j1 < 0 : true); jj++)
                        {
                            int candJ = wantB2 ? jj : j0;
                            if (wantB2 && (candJ / 4 == j0 / 4 || candJ % 4 == j0 % 4))
                                continue;
                            for (int kk = 0; kk < 16; kk++)
                            {
                                int candK = wantC2 ? kk : k0;
                                if (wantC2 && (candK / 4 == k0 / 4 || candK % 4 == k0 % 4))
                                    continue;
                                tmpPair.Clear();
                                tmpPair[16 * j0 + k0] = 1;
                                if (wantB2)
                                    tmpPair[16 * candJ + k0] = 1;
                                if (wantC2)
                                    tmpPair[16 * j0 + candK] = 1;
                                if (wantB2 && wantC2)
                                    tmpPair[16 * candJ + candK] = 1;
                                if (basis.Insert(tmpPair, commit: false))
                                {
                                    if (wantB2)
                                        j1 = candJ;
                                    if (wantC2)
                                        k1 = candK;
                                    break;
                                }
                                if (!wantC2)
                                    break;
                            }
                            if ((wantB2 ? j1 >= 0 : true) && (wantC2 ? k1 >= 0 : true))
                                break;
                            if (!wantB2)
                                break;
                        }
                    }
                    tmpPair.Clear();
                    tmpPair[16 * j0 + k0] = 1;
                    if (j1 >= 0)
                        tmpPair[16 * j1 + k0] = 1;
                    if (k1 >= 0)
                        tmpPair[16 * j0 + k1] = 1;
                    if (j1 >= 0 && k1 >= 0)
                        tmpPair[16 * j1 + k1] = 1;
                    basis.Insert(tmpPair, commit: true);
                    hasB[j0] = true;
                    hasC[k0] = true;
                    y[Width * r + 16 * b + j0] = 1;
                    y[Width * r + 16 * c + k0] = 1;
                    if (j1 >= 0)
                    {
                        y[Width * r + 16 * b + j1] = 1;
                        hasB[j1] = true;
                        curSumB += 2;
                    }
                    else
                        curSumB++;
                    if (k1 >= 0)
                    {
                        y[Width * r + 16 * c + k1] = 1;
                        hasC[k1] = true;
                        curSumC += 2;
                    }
                    else
                        curSumC++;
                    if (bestGain > 0 && j1 < 0 && k1 < 0)
                    {
                        for (int i = 0; i < 16; i++)
                        {
                            int id = Index47(a, i, bestPair);
                            y[Width * r + 16 * a + i] = res[id];
                            res[id] = 0;
                        }
                        if (curSumA < 64 && MatrixRank4x4(y.AsSpan(Width * r + 16 * a, 16), p) == 1)
                        {
                            int nzIdx = y.AsSpan(Width * r + 16 * a, 16).IndexOfAnyExcept(0);
                            int offIdx = 4 * ((nzIdx / 4 + 1) % 4) + ((nzIdx % 4 + 1) % 4);
                            y[Width * r + 16 * a + offIdx] = 1;
                        }
                    }
                    else
                    {
                        int i0 = r % 16;
                        y[Width * r + 16 * a + i0] = 1;
                        if (curSumA < 64)
                        {
                            int i1 = 4 * ((i0 / 4 + 1) % 4) + ((i0 % 4 + 1) % 4);
                            y[Width * r + 16 * a + i1] = 1;
                        }
                        for (int jj = 0; jj < 16; jj++)
                        {
                            int bj = y[Width * r + 16 * b + jj];
                            if (bj == 0)
                                continue;
                            for (int kk = 0; kk < 16; kk++)
                            {
                                int ck = y[Width * r + 16 * c + kk];
                                if (ck == 0)
                                    continue;
                                for (int ii = 0; ii < 16; ii++)
                                {
                                    int ai = y[Width * r + 16 * a + ii];
                                    if (ai == 0)
                                        continue;
                                    int id = Index47(a, ii, 16 * jj + kk);
                                    res[id] = Mod(res[id] - ai * bj * ck, p);
                                }
                            }
                        }
                    }
                    curSumA += MatrixRank4x4(y.AsSpan(Width * r + 16 * a, 16), p);
                }
            }
        }
    }
}
