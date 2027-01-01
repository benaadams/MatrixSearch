using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        internal static int MinCrossFlatteningRank(int[] x, int p, int[]? residual = null)
        {
            var cf = CrossFlatteningRanks(x, p, residual);
            return Math.Min(cf[0], Math.Min(cf[1], cf[2]));
        }

        // Escapes partial-monomial-identity and zero-hole cross-flattening traps (where ||T_4 - P||_0 >= 64 - min_a rk(Psi_a(P)))
        // by computing the exact 64x64 left/right nullspace support masks (ker(Psi_a^T), ker(Psi_a)) via full Gauss-Jordan RREF
        // and prioritizing missing diagonal target monomials—or off-diagonal nullspace cells via CrossInvMap4096 when diagonal
        // targets stall or all 64 target monomials are already satisfied—that lie directly inside LeftRowMask[a] x RightColMask[a]
        // on bottleneck modes, followed by cross-rank-guarded single-coordinate cleanup.
        internal static bool TryLiftCrossFlatteningFloor(
            int[] baseX, int p, int targetMinCrossRank, Random rng,
            out int[] liftedX, out int liftedErrors, out int liftedMinCrossRank)
        {
            liftedX = baseX;
            liftedErrors = 4097;
            liftedMinCrossRank = 0;
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0 || targetMinCrossRank <= 0 || targetMinCrossRank > 64)
                return false;

            int rank = baseX.Length / Width;
            int[] workRes = FieldResidual(baseX, p);
            int curErr = workRes.Length - workRes.AsSpan().Count(0);
            Span<int> cfRanks = stackalloc int[3];
            Span<ulong> leftMasks = stackalloc ulong[3];
            Span<ulong> rightMasks = stackalloc ulong[3];
            ComputeCrossFlatteningNullspaceMasks(baseX, p, workRes, cfRanks, leftMasks, rightMasks);
            int curMinCf = Math.Min(cfRanks[0], Math.Min(cfRanks[1], cfRanks[2]));
            if (curMinCf >= targetMinCrossRank)
            {
                if (!FullFeasible(baseX, p))
                    return false;
                liftedX = baseX;
                liftedErrors = curErr;
                liftedMinCrossRank = curMinCf;
                return true;
            }

            InlineBuf64<int> diagTargets = default;
            int diagCount = 0;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int l = 0; l < 4; l++)
                        diagTargets[diagCount++] = ((4 * i + j) << 8) | ((4 * j + l) << 4) | (4 * l + i);

            int[] inv = new int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            int[] workX = new int[baseX.Length];
            for (int i = 0; i < baseX.Length; i++)
                workX[i] = Mod(baseX[i], p);
            InlineBuf4<int> liftedProds = default;
            int liftedProdCount = 0;
            InlineBuf16<int> candidateCells = default;

            for (int step = 0; step < 3 && curMinCf < targetMinCrossRank; step++)
            {
                if (step > 0)
                {
                    ComputeCrossFlatteningNullspaceMasks(workX, p, workRes, cfRanks, leftMasks, rightMasks);
                    curMinCf = Math.Min(cfRanks[0], Math.Min(cfRanks[1], cfRanks[2]));
                    if (curMinCf >= targetMinCrossRank)
                        break;
                }

                // Collect missing diagonal target monomials that lie inside LeftRowMask[a] x RightColMask[a]
                // on at least one bottleneck mode (cfRanks[a] == curMinCf), ranked by bottleneck hit count.
                InlineBuf64<int> nullDiag = default;
                InlineBuf64<int> nullDiagHits = default;
                int nullDiagCount = 0;
                int rotDiag = rng.Next(64);
                for (int di = 0; di < 64; di++)
                {
                    int tc = diagTargets[(rotDiag + di) & 63];
                    if (Mod(workRes[tc], p) == 0)
                        continue;
                    int bHits = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        if (cfRanks[a] != curMinCf)
                            continue;
                        int flat = CrossMap4096[a][tc];
                        int r64 = flat >> 6, c64 = flat & 63;
                        if (((leftMasks[a] >> r64) & 1UL) != 0 && ((rightMasks[a] >> c64) & 1UL) != 0)
                            bHits += 4;
                    }
                    for (int a = 0; a < 3; a++)
                    {
                        if (cfRanks[a] <= curMinCf || cfRanks[a] >= targetMinCrossRank)
                            continue;
                        int flat = CrossMap4096[a][tc];
                        int r64 = flat >> 6, c64 = flat & 63;
                        if (((leftMasks[a] >> r64) & 1UL) != 0 && ((rightMasks[a] >> c64) & 1UL) != 0)
                            bHits += 1;
                    }
                    if (bHits <= 0)
                        continue;
                    int ins = nullDiagCount++;
                    while (ins > 0 && nullDiagHits[ins - 1] < bHits)
                    {
                        nullDiag[ins] = nullDiag[ins - 1];
                        nullDiagHits[ins] = nullDiagHits[ins - 1];
                        ins--;
                    }
                    nullDiag[ins] = tc;
                    nullDiagHits[ins] = bHits;
                }

                int candCount = Math.Min(nullDiagCount, 8);
                for (int i = 0; i < candCount; i++)
                    candidateCells[i] = nullDiag[i];

                // Supplement with off-diagonal cells directly inside LeftRowMask[bMode] x RightColMask[bMode]
                // (rotating across all tied bottleneck modes and row/column supports with rng, and preferring
                // multi-mode intersections and nonzero off-target error cells first).
                if (candCount < 12)
                {
                    InlineBuf4<int> tiedModes = default;
                    int tiedCount = 0;
                    int modeStart = rng.Next(3);
                    for (int k = 0; k < 3; k++)
                    {
                        int a = (modeStart + k) % 3;
                        if (cfRanks[a] == curMinCf)
                            tiedModes[tiedCount++] = a;
                    }

                    InlineBuf64<int> rowBits = default;
                    InlineBuf64<int> colBits = default;
                    for (int pass = 0; pass < 4 && candCount < 12; pass++)
                    {
                        bool requireMultiMode = (pass & 1) == 0 && tiedCount > 1;
                        if ((pass & 1) == 0 && tiedCount <= 1)
                            continue;
                        bool wantNzRes = pass < 2;

                        for (int mi = 0; mi < tiedCount && candCount < 12; mi++)
                        {
                            int bMode = tiedModes[mi];
                            ulong lMask = leftMasks[bMode], rMask = rightMasks[bMode];
                            if (lMask == 0 || rMask == 0)
                                continue;
                            int rowCount = 0, colCount = 0;
                            for (ulong lb = lMask; lb != 0; lb &= lb - 1)
                                rowBits[rowCount++] = BitOperations.TrailingZeroCount(lb);
                            for (ulong rb = rMask; rb != 0; rb &= rb - 1)
                                colBits[colCount++] = BitOperations.TrailingZeroCount(rb);

                            var invMap = CrossInvMap4096[bMode];
                            int totalPairs = rowCount * colCount;
                            int rStart = rng.Next(rowCount), cStart = rng.Next(colCount);
                            for (int s = 0; s < totalPairs && candCount < 12; s++)
                            {
                                var (rowSlot, colSlot) = CrossNullspacePairIndices(s, rowCount, colCount, rStart, cStart);
                                int r64 = rowBits[rowSlot];
                                int c64 = colBits[colSlot];
                                int cell = invMap[(r64 << 6) | c64];
                                bool isNz = Mod(workRes[cell], p) != 0;
                                if (isNz != wantNzRes)
                                    continue;
                                if (requireMultiMode)
                                {
                                    bool hitsOther = false;
                                    for (int mj = 0; mj < tiedCount; mj++)
                                    {
                                        if (mj == mi)
                                            continue;
                                        int om = tiedModes[mj];
                                        int oflat = CrossMap4096[om][cell];
                                        if (((leftMasks[om] >> (oflat >> 6)) & 1UL) != 0 &&
                                            ((rightMasks[om] >> (oflat & 63)) & 1UL) != 0)
                                        {
                                            hitsOther = true;
                                            break;
                                        }
                                    }
                                    if (!hitsOther)
                                        continue;
                                }
                                bool dup = false;
                                for (int q = 0; q < candCount; q++)
                                    if (candidateCells[q] == cell)
                                    {
                                        dup = true;
                                        break;
                                    }
                                if (!dup)
                                    candidateCells[candCount++] = cell;
                            }
                        }
                    }
                }

                if (candCount == 0)
                    break;

                int bestT = -1, bestAfterErr = int.MaxValue, bestAfterCf = curMinCf, bestScore = int.MaxValue;
                int bestC0 = 0, bestC1 = 0, bestC2 = 0, bestN0 = 0, bestN1 = 0, bestN2 = 0;

                for (int ti = 0; ti < candCount; ti++)
                {
                    int tc = candidateCells[ti];
                    int rVal = Mod(workRes[tc], p);
                    int targetDelta = rVal != 0 ? rVal : 1;
                    int c0 = tc >> 8, c1 = (tc >> 4) & 15, c2 = tc & 15;

                    int prodOffset = rng.Next(rank);
                    for (int k = 0; k < rank; k++)
                    {
                        int t = (prodOffset + k) % rank;
                        bool alreadyUsed = false;
                        for (int u = 0; u < liftedProdCount; u++)
                            if (liftedProds[u] == t)
                            {
                                alreadyUsed = true;
                                break;
                            }
                        if (alreadyUsed)
                            continue;

                        int bt = Width * t;
                        int o0 = workX[bt + c0], o1 = workX[bt + 16 + c1], o2 = workX[bt + 32 + c2];
                        int n0 = o0 != 0 ? o0 : 1 + ((t + ti) % (p - 1));
                        int n1 = o1 != 0 ? o1 : 1;
                        int wantDelta2 = targetDelta * inv[n0 * n1 % p] % p;
                        int base2 = o0 != 0 && o1 != 0 ? o2 : 0;
                        int n2 = (base2 + wantDelta2) % p;

                        if (n0 != o0)
                        {
                            ApplySingleCoordResidualDelta(workX, p, workRes, bt + c0, o0, n0);
                            workX[bt + c0] = n0;
                        }
                        if (n1 != o1)
                        {
                            ApplySingleCoordResidualDelta(workX, p, workRes, bt + 16 + c1, o1, n1);
                            workX[bt + 16 + c1] = n1;
                        }
                        if (n2 != o2)
                        {
                            ApplySingleCoordResidualDelta(workX, p, workRes, bt + 32 + c2, o2, n2);
                            workX[bt + 32 + c2] = n2;
                        }

                        int cf = MinCrossFlatteningRank(workX, p, workRes);
                        if (cf > curMinCf && FullFeasible(workX, p))
                        {
                            int e = workRes.Length - workRes.AsSpan().Count(0);
                            int sc = e - 4 * (cf - curMinCf);
                            if (sc < bestScore || (sc == bestScore && cf > bestAfterCf))
                            {
                                bestScore = sc;
                                bestAfterErr = e;
                                bestAfterCf = cf;
                                bestT = t;
                                bestC0 = c0;
                                bestC1 = c1;
                                bestC2 = c2;
                                bestN0 = n0;
                                bestN1 = n1;
                                bestN2 = n2;
                            }
                        }

                        if (n2 != o2)
                        {
                            ApplySingleCoordResidualDelta(workX, p, workRes, bt + 32 + c2, n2, o2);
                            workX[bt + 32 + c2] = o2;
                        }
                        if (n1 != o1)
                        {
                            ApplySingleCoordResidualDelta(workX, p, workRes, bt + 16 + c1, n1, o1);
                            workX[bt + 16 + c1] = o1;
                        }
                        if (n0 != o0)
                        {
                            ApplySingleCoordResidualDelta(workX, p, workRes, bt + c0, n0, o0);
                            workX[bt + c0] = o0;
                        }
                    }
                }

                if (bestT < 0)
                    break;

                int b = Width * bestT;
                if (bestN0 != workX[b + bestC0])
                {
                    ApplySingleCoordResidualDelta(workX, p, workRes, b + bestC0, workX[b + bestC0], bestN0);
                    workX[b + bestC0] = bestN0;
                }
                if (bestN1 != workX[b + 16 + bestC1])
                {
                    ApplySingleCoordResidualDelta(workX, p, workRes, b + 16 + bestC1, workX[b + 16 + bestC1], bestN1);
                    workX[b + 16 + bestC1] = bestN1;
                }
                if (bestN2 != workX[b + 32 + bestC2])
                {
                    ApplySingleCoordResidualDelta(workX, p, workRes, b + 32 + bestC2, workX[b + 32 + bestC2], bestN2);
                    workX[b + 32 + bestC2] = bestN2;
                }
                if (liftedProdCount < 4)
                    liftedProds[liftedProdCount++] = bestT;
                curErr = bestAfterErr;
                curMinCf = bestAfterCf;
            }

            if (curMinCf < targetMinCrossRank || !FullFeasible(workX, p))
                return false;

            // Two fast cross-rank-guarded single-coordinate cleanup sweeps using sparse outer-product scoring
            // to cancel off-target spill while holding min_a rk(Psi_a) >= targetMinCrossRank and FullFeasible invariant.
            InlineBuf16<int> deltasBuf = default;
            Span<int> deltas = p <= 16 ? ((Span<int>)deltasBuf)[..p] : new int[p];
            int startProd = rng.Next(rank);
            for (int sweep = 0; sweep < 2; sweep++)
            {
                bool improved = false;
                for (int pk = 0; pk < rank; pk++)
                {
                    int t = (startProd + pk) % rank;
                    int bt = Width * t;
                    for (int c = 0; c < Width; c++)
                    {
                        int pos = bt + c;
                        int old = workX[pos];
                        ScoreCoordinateValues(workX, p, workRes, pos, inv, deltas);
                        for (int nv = 0; nv < p; nv++)
                        {
                            if (nv == old)
                                continue;
                            int de = deltas[nv];
                            if (de >= 0)
                                continue;
                            ApplySingleCoordResidualDelta(workX, p, workRes, pos, old, nv);
                            workX[pos] = nv;
                            if (MinCrossFlatteningRank(workX, p, workRes) >= targetMinCrossRank &&
                                FullFeasible(workX, p))
                            {
                                curErr += de;
                                old = nv;
                                improved = true;
                                ScoreCoordinateValues(workX, p, workRes, pos, inv, deltas);
                            }
                            else
                            {
                                ApplySingleCoordResidualDelta(workX, p, workRes, pos, nv, old);
                                workX[pos] = old;
                            }
                        }
                    }
                }
                if (!improved)
                    break;
            }

            curErr = workRes.Length - workRes.AsSpan().Count(0);
            int finalCf = MinCrossFlatteningRank(workX, p, workRes);
            if (finalCf < targetMinCrossRank || !FullFeasible(workX, p))
                return false;

            liftedX = workX;
            liftedErrors = curErr;
            liftedMinCrossRank = finalCf;
            return true;
        }

        internal static (int RowSlot, int ColSlot) CrossNullspacePairIndices(
            int step, int rowCount, int colCount, int rowStart = 0, int colStart = 0) =>
            ((rowStart + step) % rowCount,
             (colStart + (step / rowCount) + (step % rowCount) * 7) % colCount);
    }
}
