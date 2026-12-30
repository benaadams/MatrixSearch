using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static int[] ProjectLinearHelpers(int[] bestCand, int[] bestRes, int p, int[]? evalBasis,
            int bestErr, ulong nonlinearMask, ReadOnlySpan<bool> lockedCol48, SubproblemSummary initSub,
            bool initClean, bool checkFullSub, bool strictSingleLegHelpers, Random rng, out int[] helperWindowIds)
        {
            int n = bestCand.Length / Width;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            // Helpers change products outside the nonlinear support.
            int maxDisjointHelpers = n - BitOperations.PopCount(nonlinearMask);
            int helperW = Math.Min(maxDisjointHelpers, TargetLinearHelperWidth(n, rng));
            int[] quotHelpers = SelectQuotientWindow(bestCand, bestRes, p, Math.Min(n, helperW + BitOperations.PopCount(nonlinearMask)), rng, out _);
            var hList = new List<int>(helperW);
            foreach (int t in quotHelpers)
            {
                if (((nonlinearMask >> t) & 1UL) == 0 && !hList.Contains(t))
                {
                    hList.Add(t);
                    if (hList.Count >= helperW)
                        break;
                }
            }
            for (int t = 0; t < n && hList.Count < helperW; t++)
            {
                if (((nonlinearMask >> t) & 1UL) == 0 && !hList.Contains(t))
                    hList.Add(t);
            }
            int[] helperIds = [.. hList];
            helperWindowIds = helperIds;

            // In strict mode a helper can edit only one leg. Reuse that axis in
            // CUDA pass zero so these edits preserve each cleared witness.
            int[] lockedHelperAxis = new int[helperIds.Length];
            Array.Fill(lockedHelperAxis, -1);

            int maxSteps = Math.Clamp(helperIds.Length * 2, 16, 36);
            RunSingleCoordHelperDescent(bestCand, bestRes, p, evalBasis, ref bestErr, helperIds, lockedHelperAxis,
                lockedCol48, inv, in initSub, initClean, checkFullSub, strictSingleLegHelpers, maxSteps);

            // Witness-preserving coupled two-helper spill cancellation and same-leg multi-coordinate rank compensation:
            // every helper t still modifies at most one leg lockedHelperAxis[hi], so Delta P remains strictly inside im J(P)
            // and every annihilated witness w^T (T - P) == 0 is preserved identically.
            if (bestErr > 0 && helperWindowIds.Length >= 2)
            {
                Span<int> legDeltas = stackalloc int[16 * p];
                Span<int> secondDeltas = stackalloc int[p];

                // Pass A: Same-helper same-leg 2-coordinate compensation when a steep 1-coord drop was blocked by rank/span.
                for (int hi = 0; hi < helperWindowIds.Length && bestErr > 0; hi++)
                {
                    int t = helperWindowIds[hi];
                    int fixedAx = strictSingleLegHelpers ? lockedHelperAxis[hi] : -1;
                    for (int ax = 0; ax < 3; ax++)
                    {
                        if (fixedAx >= 0 && ax != fixedAx)
                            continue;
                        int legOff = Width * t + 16 * ax;
                        int steepC = -1, steepV = -1, steepDe = 0;
                        for (int c = 0; c < 16; c++)
                        {
                            var dSlice = legDeltas.Slice(c * p, p);
                            if (lockedCol48[16 * ax + c])
                            {
                                dSlice.Clear();
                                continue;
                            }
                            ScoreCoordinateValues(bestCand, p, bestRes, legOff + c, inv, dSlice);
                            int curV = Mod(bestCand[legOff + c], p);
                            for (int nv = 0; nv < p; nv++)
                            {
                                if (nv == curV || (initClean && nv == 0 && curV != 0))
                                    continue;
                                if (dSlice[nv] < steepDe)
                                {
                                    steepDe = dSlice[nv];
                                    steepC = c;
                                    steepV = nv;
                                }
                            }
                        }
                        if (steepDe > -2)
                            continue;

                        int pos1 = legOff + steepC, orig1 = bestCand[pos1];
                        bestCand[pos1] = steepV;
                        int bestC2 = -1, bestV2 = -1, bestPairDe = 0;
                        for (int c2 = 0; c2 < 16; c2++)
                        {
                            if (c2 == steepC || lockedCol48[16 * ax + c2])
                                continue;
                            int pos2 = legOff + c2, orig2 = bestCand[pos2];
                            int cur2 = Mod(orig2, p);
                            var dSlice2 = legDeltas.Slice(c2 * p, p);
                            for (int nv2 = 0; nv2 < p; nv2++)
                            {
                                if (nv2 == cur2 || (initClean && nv2 == 0 && cur2 != 0))
                                    continue;
                                int pairDe = steepDe + dSlice2[nv2];
                                if (pairDe >= bestPairDe)
                                    continue;
                                bestCand[pos2] = nv2;
                                if (HelperCandidateValid(bestCand, p, evalBasis, in initSub, initClean, checkFullSub))
                                {
                                    bestPairDe = pairDe;
                                    bestC2 = c2;
                                    bestV2 = nv2;
                                }
                                bestCand[pos2] = orig2;
                            }
                        }
                        if (bestC2 >= 0)
                        {
                            int pos2 = legOff + bestC2, orig2 = bestCand[pos2];
                            bestCand[pos2] = bestV2;
                            ApplySingleCoordResidualDelta(bestCand, p, bestRes, pos1, orig1, steepV);
                            ApplySingleCoordResidualDelta(bestCand, p, bestRes, pos2, orig2, bestV2);
                            bestErr += bestPairDe;
                            if (strictSingleLegHelpers && lockedHelperAxis[hi] < 0)
                                lockedHelperAxis[hi] = ax;
                            break;
                        }
                        bestCand[pos1] = orig1;
                    }
                }

                // Pass B: Coupled two-helper de1 <= 1 bridge moves cancelling spill across distinct helpers hi1 != hi2.
                var errCells = new List<int>(bestErr);
                for (int round = 0; round < 6 && bestErr > 0; round++)
                {
                    errCells.Clear();
                    for (int u = 0; u < 4096; u++)
                        if (bestRes[u] != 0)
                            errCells.Add(u);
                    if (errCells.Count == 0)
                        break;
                    bool coupledAccepted = false;
                    int cellCap = Math.Min(errCells.Count, 14);
                    int cellOff = rng.Next(errCells.Count);
                    for (int ei = 0; ei < cellCap && !coupledAccepted; ei++)
                    {
                        int cell = errCells[(cellOff + ei) % errCells.Count];
                        int errVal = Mod(bestRes[cell], p);
                        if (errVal == 0)
                            continue;
                        int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                        for (int hi1 = 0; hi1 < helperWindowIds.Length && !coupledAccepted; hi1++)
                        {
                            int t1 = helperWindowIds[hi1];
                            int base1 = Width * t1;
                            int fixed1 = strictSingleLegHelpers ? lockedHelperAxis[hi1] : -1;
                            for (int ax1 = 0; ax1 < 3 && !coupledAccepted; ax1++)
                            {
                                if (fixed1 >= 0 && ax1 != fixed1)
                                    continue;
                                int ca1 = ax1 == 0 ? i0 : ax1 == 1 ? i1 : i2;
                                if (lockedCol48[16 * ax1 + ca1])
                                    continue;
                                int b1 = (ax1 + 1) % 3, c1 = (ax1 + 2) % 3;
                                int cb1 = b1 == 0 ? i0 : b1 == 1 ? i1 : i2;
                                int cc1 = c1 == 0 ? i0 : c1 == 1 ? i1 : i2;
                                int bv1 = Mod(bestCand[base1 + 16 * b1 + cb1], p);
                                int cv1 = Mod(bestCand[base1 + 16 * c1 + cc1], p);
                                if (bv1 == 0 || cv1 == 0)
                                    continue;
                                int pos1 = base1 + 16 * ax1 + ca1;
                                int orig1 = bestCand[pos1];
                                int cur1 = Mod(orig1, p);
                                int v1 = (cur1 + errVal * inv[bv1 * cv1 % p]) % p;
                                if (initClean && v1 == 0 && cur1 != 0)
                                    continue;
                                int de1 = SingleCoordErrorDelta(bestCand, p, bestRes, pos1, v1);
                                if (de1 > 1)
                                    continue;

                                bestCand[pos1] = v1;
                                ApplySingleCoordResidualDelta(bestCand, p, bestRes, pos1, orig1, v1);

                                int bestHi2 = -1, bestAx2 = -1, bestPos2 = -1, bestVal2 = -1, bestDeTot = 0;
                                int offB1 = base1 + 16 * b1, offC1 = base1 + 16 * c1;
                                for (int jb = 0; jb < 16; jb++)
                                {
                                    if (Mod(bestCand[offB1 + jb], p) == 0)
                                        continue;
                                    for (int kc = 0; kc < 16; kc++)
                                    {
                                        if (Mod(bestCand[offC1 + kc], p) == 0)
                                            continue;
                                        int uPrime = Index47(ax1, ca1, (jb << 4) | kc);
                                        if (bestRes[uPrime] == 0)
                                            continue;
                                        int j0 = uPrime >> 8, j1 = (uPrime >> 4) & 15, j2 = uPrime & 15;
                                        for (int hi2 = 0; hi2 < helperWindowIds.Length; hi2++)
                                        {
                                            if (hi2 == hi1)
                                                continue;
                                            int t2 = helperWindowIds[hi2];
                                            int base2 = Width * t2;
                                            int fixed2 = strictSingleLegHelpers ? lockedHelperAxis[hi2] : -1;
                                            for (int ax2 = 0; ax2 < 3; ax2++)
                                            {
                                                if (fixed2 >= 0 && ax2 != fixed2)
                                                    continue;
                                                int ca2 = ax2 == 0 ? j0 : ax2 == 1 ? j1 : j2;
                                                if (lockedCol48[16 * ax2 + ca2])
                                                    continue;
                                                int b2 = (ax2 + 1) % 3, c2 = (ax2 + 2) % 3;
                                                int cb2 = b2 == 0 ? j0 : b2 == 1 ? j1 : j2;
                                                int cc2 = c2 == 0 ? j0 : c2 == 1 ? j1 : j2;
                                                if (Mod(bestCand[base2 + 16 * b2 + cb2], p) == 0 ||
                                                    Mod(bestCand[base2 + 16 * c2 + cc2], p) == 0)
                                                    continue;
                                                int pos2 = base2 + 16 * ax2 + ca2;
                                                int orig2 = bestCand[pos2];
                                                int cur2 = Mod(orig2, p);
                                                ScoreCoordinateValues(bestCand, p, bestRes, pos2, inv, secondDeltas);
                                                for (int v2 = 0; v2 < p; v2++)
                                                {
                                                    if (v2 == cur2 || (initClean && v2 == 0 && cur2 != 0))
                                                        continue;
                                                    int deTot = de1 + secondDeltas[v2];
                                                    if (deTot >= bestDeTot)
                                                        continue;
                                                    bestCand[pos2] = v2;
                                                    if (HelperCandidateValid(bestCand, p, evalBasis, in initSub, initClean, checkFullSub))
                                                    {
                                                        bestDeTot = deTot;
                                                        bestHi2 = hi2;
                                                        bestAx2 = ax2;
                                                        bestPos2 = pos2;
                                                        bestVal2 = v2;
                                                    }
                                                    bestCand[pos2] = orig2;
                                                }
                                            }
                                        }
                                    }
                                }

                                if (bestPos2 >= 0)
                                {
                                    int prev2 = bestCand[bestPos2];
                                    bestCand[bestPos2] = bestVal2;
                                    ApplySingleCoordResidualDelta(bestCand, p, bestRes, bestPos2, prev2, bestVal2);
                                    bestErr += bestDeTot;
                                    if (strictSingleLegHelpers)
                                    {
                                        if (lockedHelperAxis[hi1] < 0)
                                            lockedHelperAxis[hi1] = ax1;
                                        if (lockedHelperAxis[bestHi2] < 0)
                                            lockedHelperAxis[bestHi2] = bestAx2;
                                    }
                                    coupledAccepted = true;
                                    RunSingleCoordHelperDescent(bestCand, bestRes, p, evalBasis, ref bestErr, helperIds,
                                        lockedHelperAxis, lockedCol48, inv, in initSub, initClean, checkFullSub,
                                        strictSingleLegHelpers, 8);
                                }
                                else
                                {
                                    ApplySingleCoordResidualDelta(bestCand, p, bestRes, pos1, v1, orig1);
                                    bestCand[pos1] = orig1;
                                }
                            }
                        }
                    }
                    if (!coupledAccepted)
                        break;
                }
            }
            return lockedHelperAxis;
        }

        private static bool HelperCandidateValid(int[] bestCand, int p, int[]? evalBasis,
            in SubproblemSummary initSub, bool initClean, bool checkFullSub)
        {
            if (!FullFeasible(bestCand, p))
                return false;
            Evaluate216FastGate(bestCand, p, evalBasis, out int dP, out int sP);
            if (dP > initSub.DeficientBlocks || sP > initSub.SpanDeficientBlocks)
                return false;
            if (checkFullSub)
            {
                var pSub = Evaluate216(bestCand, p, evalBasis);
                if (pSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks ||
                    (initClean && pSub.LocalRankSumDeficientBlocks > 0))
                    return false;
            }
            return true;
        }

        private static void RunSingleCoordHelperDescent(int[] bestCand, int[] bestRes, int p, int[]? evalBasis,
            ref int bestErr, ReadOnlySpan<int> helperIds, int[] lockedHelperAxis, ReadOnlySpan<bool> lockedCol48,
            ReadOnlySpan<int> inv, in SubproblemSummary initSub, bool initClean, bool checkFullSub,
            bool strictSingleLegHelpers, int steps)
        {
            Span<int> deltas = stackalloc int[p];
            var rejected = new HashSet<int>();
            for (int step = 0; step < steps && bestErr > 0; step++)
            {
                int bestHi = -1, bestId = -1, bestVal = -1, bestDe = 0;
                for (int hi = 0; hi < helperIds.Length; hi++)
                {
                    int t = helperIds[hi];
                    int baseT = Width * t;
                    int fixedAx = strictSingleLegHelpers ? lockedHelperAxis[hi] : -1;
                    int hStart = fixedAx >= 0 ? 16 * fixedAx : 0;
                    int hEnd = fixedAx >= 0 ? 16 * fixedAx + 16 : Width;
                    for (int h = hStart; h < hEnd; h++)
                    {
                        if (lockedCol48[h])
                            continue;
                        int coordId = baseT + h;
                        int curV = Mod(bestCand[coordId], p);
                        ScoreCoordinateValues(bestCand, p, bestRes, coordId, inv, deltas);
                        for (int nv = 0; nv < p; nv++)
                        {
                            if (nv == curV || (initClean && nv == 0 && curV != 0))
                                continue;
                            int de = deltas[nv];
                            if (de < bestDe && !rejected.Contains((coordId << 4) | nv))
                            {
                                bestDe = de;
                                bestHi = hi;
                                bestId = coordId;
                                bestVal = nv;
                            }
                        }
                    }
                }
                if (bestId < 0)
                    break;
                int prevV = bestCand[bestId];
                bestCand[bestId] = bestVal;
                if (!HelperCandidateValid(bestCand, p, evalBasis, in initSub, initClean, checkFullSub))
                {
                    bestCand[bestId] = prevV;
                    rejected.Add((bestId << 4) | bestVal);
                    if (rejected.Count >= 16)
                        break;
                    step--;
                    continue;
                }
                rejected.Clear();
                ApplySingleCoordResidualDelta(bestCand, p, bestRes, bestId, prevV, bestVal);
                bestErr += bestDe;
                if (strictSingleLegHelpers && lockedHelperAxis[bestHi] < 0)
                    lockedHelperAxis[bestHi] = bestId % Width / 16;
            }
        }
    }
}
