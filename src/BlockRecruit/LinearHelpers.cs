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
            helperWindowIds = [.. hList];

            // In strict mode a helper can edit only one leg. Reuse that axis in
            // CUDA pass zero so these edits preserve each cleared witness.
            Span<int> deltas = stackalloc int[p];
            int[] lockedHelperAxis = new int[helperWindowIds.Length];
            Array.Fill(lockedHelperAxis, -1);
            var rejected = new HashSet<int>();
            int maxSteps = Math.Clamp(helperWindowIds.Length * 2, 16, 36);
            for (int step = 0; step < maxSteps && bestErr > 0; step++)
            {
                int bestHi = -1, bestId = -1, bestVal = -1, bestDe = 0;
                for (int hi = 0; hi < helperWindowIds.Length; hi++)
                {
                    int t = helperWindowIds[hi];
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
                            if (nv == curV)
                                continue;
                            if (initClean && nv == 0 && curV != 0)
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
                bool okProj = FullFeasible(bestCand, p);
                if (okProj)
                {
                    Evaluate216FastGate(bestCand, p, evalBasis, out int dP, out int sP);
                    if (dP > initSub.DeficientBlocks || sP > initSub.SpanDeficientBlocks)
                        okProj = false;
                }
                if (okProj && checkFullSub)
                {
                    var pSub = Evaluate216(bestCand, p, evalBasis);
                    if (pSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks ||
                        (initClean && pSub.LocalRankSumDeficientBlocks > 0))
                        okProj = false;
                }
                if (!okProj)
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
            return lockedHelperAxis;
        }
    }
}
