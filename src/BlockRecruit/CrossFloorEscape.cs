internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        internal static int MinCrossFlatteningRank(int[] x, int p, int[]? residual = null)
        {
            var cf = CrossFlatteningRanks(x, p, residual);
            return Math.Min(cf[0], Math.Min(cf[1], cf[2]));
        }

        // Escapes partial-monomial-identity cross-flattening traps (where ||T_4 - P||_0 == 64 - min_a rk(Psi_a(P))
        // with zero off-target errors, so every single-leg or rank-1-fixed two-leg edit either stalls min_a rk(Psi_a)
        // or adds collateral off-target terms that unguarded L_0 passes immediately collapse back).
        // Applies 1-2 minimum-spill three-leg target-monomial lifts across all three modes simultaneously to force
        // min_a rk(Psi_a) >= targetMinCrossRank, followed by cross-rank-guarded single-coordinate cleanup.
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
            int curMinCf = MinCrossFlatteningRank(baseX, p, workRes);
            if (curMinCf >= targetMinCrossRank)
            {
                if (!FullFeasible(baseX, p))
                    return false;
                liftedX = baseX;
                liftedErrors = curErr;
                liftedMinCrossRank = curMinCf;
                return true;
            }

            InlineBuf64<int> missingTargets = default;
            int missingCount = 0;
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++)
                {
                    for (int l = 0; l < 4; l++)
                    {
                        int tc = ((4 * i + j) << 8) | ((4 * j + l) << 4) | (4 * l + i);
                        if (workRes[tc] != 0)
                            missingTargets[missingCount++] = tc;
                    }
                }
            }
            if (missingCount == 0)
                return false;

            int[] inv = new int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            int[] workX = baseX.ToArray();
            InlineBuf4<int> liftedProds = default;
            int liftedProdCount = 0;

            for (int step = 0; step < 3 && curMinCf < targetMinCrossRank; step++)
            {
                int bestT = -1, bestAfterErr = int.MaxValue, bestAfterCf = curMinCf, bestScore = int.MaxValue;
                int bestC0 = 0, bestC1 = 0, bestC2 = 0, bestN0 = 0, bestN1 = 0, bestN2 = 0;

                int sampleTargets = Math.Min(missingCount, 8);
                int startIdx = rng.Next(missingCount);
                for (int ti = 0; ti < sampleTargets; ti++)
                {
                    int tc = missingTargets[(startIdx + ti * 5) % missingCount];
                    int rVal = Mod(workRes[tc], p);
                    if (rVal == 0)
                        continue;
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
                        int wantDelta2 = rVal * inv[n0 * n1 % p] % p;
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
                        if (cf > curMinCf)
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
    }
}
