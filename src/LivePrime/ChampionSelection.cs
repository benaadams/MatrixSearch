internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static readonly int[] TargetTensor4 = Formulas.Target(4);
        private static readonly int[] TargetMonomialIds = Enumerable.Range(0, 4096).Where(u => TargetTensor4[u] != 0).ToArray();

        internal static int CountTargetHoles(ReadOnlySpan<int> res)
        {
            int holes = 0;
            foreach (int u in TargetMonomialIds)
                if (res[u] != 0)
                    holes++;
            return holes;
        }

        // SelectExactWidthIndex saturates at widthIdx = 3 (24 products) for all repair bounds >= 21.
        // Capping Pareto-only repair bounds at 22 (with maxUseful = 21) preserves monotone, insertion-order-independent
        // Pareto dominance while avoiding expensive three-mode flat walks past width 21 on non-RepairBest probes.
        internal const int MaxParetoUsefulRepairBound = 21;
        internal const int ParetoRepairBoundCap = 22;

        internal static int CleanErrorCeiling(int rank) => rank >= 47 ? 96 : 112 + 12 * (47 - rank);
        internal static int BlockErrorCeiling(int rank) => rank >= 47 ? 72 : 72 + 10 * (47 - rank);
        internal static int CrossErrorCeiling(int rank) => rank >= 47 ? 36 : 44 + 8 * (47 - rank);
        internal static int RepairErrorCeiling(int rank) => rank >= 47 ? 40 : 40 + 6 * (47 - rank);

        internal static bool IsBetterBlockChampion(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            if (errors > BlockErrorCeiling(lane.Rank))
                return false;
            if (lane.BlockBest.Length != lane.Rank * Width)
                return true;
            return sub.DeficientBlocks < lane.BlockBestDeficient ||
                (sub.DeficientBlocks == lane.BlockBestDeficient && (sub.TotalDeficit < lane.BlockBestDeficit ||
                    (sub.TotalDeficit == lane.BlockBestDeficit && (sub.SpanDeficientBlocks < lane.BlockBestSpanDeficient ||
                        (sub.SpanDeficientBlocks == lane.BlockBestSpanDeficient && (sub.SpanTotalDeficit < lane.BlockBestSpanDeficit ||
                            (sub.SpanTotalDeficit == lane.BlockBestSpanDeficit && (sub.PairedDeficientBlocks < lane.BlockBestPairedDeficient ||
                                (sub.PairedDeficientBlocks == lane.BlockBestPairedDeficient && (sub.LocalRankSumDeficientBlocks < lane.BlockBestLocalRankSumDeficient ||
                                    (sub.LocalRankSumDeficientBlocks == lane.BlockBestLocalRankSumDeficient && (sub.ExactBlocks > lane.BlockBestExactBlocks ||
                                        (sub.ExactBlocks == lane.BlockBestExactBlocks && (sub.MinActive > lane.BlockBestMinActive ||
                                            (sub.MinActive == lane.BlockBestMinActive && errors < lane.BlockBestErrors)))))))))))))));
        }

        internal static bool IsBetterExactBlockChampion(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            if (errors > BlockErrorCeiling(lane.Rank) || sub.ExactBlocks <= 0)
                return false;
            if (lane.ExactBlockBest.Length != lane.Rank * Width)
                return true;
            return sub.ExactBlocks > lane.ExactBlockBestCount ||
                (sub.ExactBlocks == lane.ExactBlockBestCount && (sub.DeficientBlocks < lane.ExactBlockBestDeficient ||
                    (sub.DeficientBlocks == lane.ExactBlockBestDeficient && (sub.SpanDeficientBlocks < lane.ExactBlockBestSpanDeficient ||
                        (sub.SpanDeficientBlocks == lane.ExactBlockBestSpanDeficient && (sub.PairedDeficientBlocks < lane.ExactBlockBestPairedDeficient ||
                            (sub.PairedDeficientBlocks == lane.ExactBlockBestPairedDeficient && (sub.LocalRankSumDeficientBlocks < lane.ExactBlockBestLocalRankSumDeficient ||
                                (sub.LocalRankSumDeficientBlocks == lane.ExactBlockBestLocalRankSumDeficient && errors < lane.ExactBlockBestErrors)))))))));
        }

        internal static bool IsParetoEligible(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            int paretoBase = Math.Max(48, CrossErrorCeiling(lane.Rank));
            if (errors <= paretoBase)
                return true;
            return errors <= BlockErrorCeiling(lane.Rank) &&
                (sub.DeficientBlocks < lane.FeasibleDeficientBlocks ||
                 sub.SpanDeficientBlocks < lane.FeasibleSpanDeficient ||
                 sub.PairedDeficientBlocks < lane.FeasiblePairedDeficient ||
                 sub.LocalRankSumDeficientBlocks < lane.FeasibleLocalRankSumDeficient ||
                 sub.ExactBlocks > lane.FeasibleExactBlocks);
        }

        internal static bool MayImproveAnyChampionOrPareto(PrimeLane lane, in SubproblemSummary sub, int errors)
        {
            int w = lane.Rank * Width;
            if (lane.FeasibleBest.Length != w || errors <= lane.FeasibleErrors)
                return true;
            if (errors <= CrossErrorCeiling(lane.Rank) || errors <= RepairErrorCeiling(lane.Rank))
                return true;
            if (lane.FeasibleCrossFloor > 0 && lane.FeasibleErrors <= lane.FeasibleCrossFloor + 2 &&
                errors <= lane.FeasibleErrors + 16)
            {
                return true;
            }
            return IsBetterBlockChampion(lane, in sub, errors) ||
                IsBetterExactBlockChampion(lane, in sub, errors) ||
                IsParetoEligible(lane, in sub, errors);
        }

        // Freeze all baseline measurements atomically once initialized consistently.
        internal static void EnsureBaselineSupport(PrimeLane lane)
        {
            if (lane.Best.Length != lane.Rank * Width)
                return;
            if (lane.BaselineSupport.Length > 0 &&
                lane.BaselineErrors == lane.BaselineSupport.Length &&
                lane.BaselineMinCrossRank > 0 &&
                lane.BaselineTargetHoles <= lane.BaselineErrors &&
                lane.BaselineTargetHoles < 64)
                return;
            int[] res = FieldResidual(lane.Best, lane.P);
            lane.BaselineSupport = Enumerable.Range(0, 4096).Where(u => res[u] != 0).ToArray();
            lane.BaselineErrors = lane.BaselineSupport.Length;
            lane.BaselineTargetHoles = CountTargetHoles(res);
            lane.BaselineMinCrossRank = CrossFlatteningRanks(lane.Best, lane.P, res).Min();
        }

        internal static int CountInheritedErrors(PrimeLane lane, ReadOnlySpan<int> res)
        {
            if (lane.BaselineSupport.Length == 0)
                return 0;
            int count = 0;
            foreach (int u in lane.BaselineSupport)
                if (res[u] != 0)
                    count++;
            return count;
        }

        internal static bool ParetoWeakDominates(in PrimeLane.ParetoPoint a, in PrimeLane.ParetoPoint b) =>
            a.Errors <= b.Errors &&
            a.MinCrossRank >= b.MinCrossRank &&
            Math.Min(a.RepairBound, ParetoRepairBoundCap) <= Math.Min(b.RepairBound, ParetoRepairBoundCap) &&
            a.DeficientBlocks <= b.DeficientBlocks &&
            a.BlockDeficit <= b.BlockDeficit &&
            a.SpanDeficientBlocks <= b.SpanDeficientBlocks &&
            a.PairedDeficientBlocks <= b.PairedDeficientBlocks &&
            a.LocalRankSumDeficientBlocks <= b.LocalRankSumDeficientBlocks &&
            a.ExactBlocks >= b.ExactBlocks &&
            a.TargetHoles <= b.TargetHoles;

        // Single shared antisymmetric, transitive dominance partial order across all 10 Pareto objectives
        // (breaking complete objective-tuple ties deterministically by lexicographic Factors order).
        internal static bool ParetoDominates(in PrimeLane.ParetoPoint a, in PrimeLane.ParetoPoint b)
        {
            if (!ParetoWeakDominates(in a, in b))
                return false;
            if (!ParetoWeakDominates(in b, in a))
                return true;
            return a.Factors.AsSpan().SequenceCompareTo(b.Factors) <= 0;
        }

        private static bool TryInsertParetoPoint(PrimeLane lane, PrimeLane.ParetoPoint cand)
        {
            if (cand.RepairBound > ParetoRepairBoundCap)
                cand = cand with { RepairBound = ParetoRepairBoundCap };
            lock (lane.windowGate)
            {
                var frontier = lane.ParetoFrontier;
                for (int i = 0; i < frontier.Count; i++)
                {
                    var pt = frontier[i];
                    if (ParetoDominates(in pt, in cand))
                        return false;
                }
                for (int i = frontier.Count - 1; i >= 0; i--)
                {
                    var pt = frontier[i];
                    if (ParetoDominates(in cand, in pt))
                        frontier.RemoveAt(i);
                }
                frontier.Add(cand);
                if (frontier.Count > 8)
                {
                    // Preserve the minimum-deficient-block, maximum-exact-block, maximum-cross-rank, and minimum-error extremes.
                    var minDef = frontier.MinBy(p => (p.DeficientBlocks, p.SpanDeficientBlocks, p.PairedDeficientBlocks,
                        p.LocalRankSumDeficientBlocks, p.BlockDeficit, p.Errors))!;
                    var maxExact = frontier.MaxBy(p => (p.ExactBlocks, -p.DeficientBlocks, -p.SpanDeficientBlocks,
                        -p.PairedDeficientBlocks, -p.LocalRankSumDeficientBlocks, -p.Errors))!;
                    var minErr = frontier.MinBy(p => (p.Errors, p.DeficientBlocks, -p.MinCrossRank))!;
                    var maxCf = frontier.MaxBy(p => (p.MinCrossRank, -p.TargetHoles, -p.Errors))!;
                    var worst = frontier
                        .Where(p => !ReferenceEquals(p, minDef) && !ReferenceEquals(p, maxExact) &&
                            !ReferenceEquals(p, minErr) && !ReferenceEquals(p, maxCf))
                        .MaxBy(p => p.Errors + 4 * p.DeficientBlocks + 2 * p.SpanDeficientBlocks +
                            p.PairedDeficientBlocks + p.LocalRankSumDeficientBlocks +
                            p.BlockDeficit + 2 * (64 - p.MinCrossRank) + p.TargetHoles - p.ExactBlocks);
                    if (worst != null)
                    {
                        frontier.Remove(worst);
                        if (ReferenceEquals(worst, cand))
                            return false;
                    }
                    else
                    {
                        var removed = frontier[^1];
                        frontier.RemoveAt(frontier.Count - 1);
                        if (ReferenceEquals(removed, cand))
                            return false;
                    }
                }
                return true;
            }
        }

        // Update all feasible champion slots (FeasibleBest, RepairBest, CrossBest, BlockBest, ExactBlockBest)
        // plus the non-dominated ParetoFrontier and Protected Clean Archive independently, rewarding error reduction,
        // local repair-bound reduction, nonlinear support-cover reduction, aggressive cross-flattening super-rank recovery,
        // elimination of activity/4D-span/paired-rank/local-rank-sum subproblem deficits, and exact 2x2x2 blocks.
        internal static double UpdateFeasibleChampions(PrimeLane lane, int[] y, int errors, out bool anyRecord,
            int[]? residual = null, bool? precheckedFeasible = null, int[]? precomputedCfRanks = null,
            int? precomputedRepBound = null, SubproblemSummary? precomputedSub216 = null, bool isRefresh = false,
            PrecomputedCleanInfo? precomputedClean = null, bool allowCrossPrimeTransfer = true,
            int precomputedRepBoundCheckedMax = 64)
        {
            anyRecord = false;
            int blockCeil = BlockErrorCeiling(lane.Rank);
            int crossCeil = CrossErrorCeiling(lane.Rank);
            int repCeil = RepairErrorCeiling(lane.Rank);
            int maxCeil = Math.Max(blockCeil, Math.Max(crossCeil, Math.Max(repCeil, 48)));
            int cleanCeil = CleanErrorCeiling(lane.Rank);
            int p = lane.P;
            if (lane.FeasibleBest.Length == lane.Rank * Width && errors > lane.FeasibleErrors && errors > maxCeil)
            {
                if (errors > cleanCeil)
                    return 0;
                Evaluate216FastGate(y, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !(precheckedFeasible ?? FullFeasible(y, p)))
                    return 0;
                int[] cleanRes = residual ?? FieldResidual(y, p);
                long tClean = Phases.Mark();
                var cleanSub = precomputedSub216 ?? Evaluate216(y, p, lane.BasisInv, cleanRes);
                Phases.Named("champ.evaluate216", tClean);
                long tC = Phases.Mark();
                double cleanRew = UpdateProtectedCleanArchive(lane, y, errors, cleanRes, in cleanSub, isRefresh, out bool cRec,
                    allowCrossPrimeTransfer: allowCrossPrimeTransfer, precomputedClean: precomputedClean);
                Phases.Named("champ.cleanArchive", tC);
                if (cRec)
                {
                    anyRecord = true;
                    if (!isRefresh)
                    {
                        lane.LastGain = lane.Visits;
                        lane.StagnantJointStreak = 0;
                    }
                }
                return cleanRew;
            }
            if (!(precheckedFeasible ?? FullFeasible(y, p)))
                return 0;
            EnsureBaselineSupport(lane);
            int[] res = residual ?? FieldResidual(y, p);
            long tE = Phases.Mark();
            var sub216 = precomputedSub216 ?? Evaluate216(y, p, lane.BasisInv, res);
            Phases.Named("champ.evaluate216", tE);
            double cleanRewardBelow = 0;
            if (sub216.DeficientBlocks == 0 && sub216.SpanDeficientBlocks == 0 &&
                sub216.PairedDeficientBlocks == 0 && sub216.LocalRankSumDeficientBlocks == 0)
            {
                long tC = Phases.Mark();
                cleanRewardBelow = UpdateProtectedCleanArchive(lane, y, errors, res, in sub216, isRefresh, out bool cBelow,
                    allowCrossPrimeTransfer: allowCrossPrimeTransfer, precomputedClean: precomputedClean);
                Phases.Named("champ.cleanArchive", tC);
                if (cBelow)
                    anyRecord = true;
            }
            if (!MayImproveAnyChampionOrPareto(lane, in sub216, errors))
            {
                if (anyRecord && !isRefresh)
                {
                    lane.LastGain = lane.Visits;
                    lane.StagnantJointStreak = 0;
                }
                return cleanRewardBelow;
            }

            int defBlocks = sub216.DeficientBlocks;
            int blockDeficit = sub216.TotalDeficit;
            int minBlockActive = sub216.MinActive;
            int spanDefBlocks = sub216.SpanDeficientBlocks;
            int spanDeficit = sub216.SpanTotalDeficit;
            int pairedDefBlocks = sub216.PairedDeficientBlocks;
            int rankSumDefBlocks = sub216.LocalRankSumDeficientBlocks;
            int exactBlocks = sub216.ExactBlocks;

            long tF = Phases.Mark();
            int[] cfRanks = precomputedCfRanks ?? CrossFlatteningRanks(y, p, res);
            Phases.Named("champ.crossFlattening", tF);
            int cfMin = cfRanks.Min();
            int cfFloor = Math.Max(0, 64 - cfMin);
            int inherited = lane.BaselineSupport.Length > 0 ? CountInheritedErrors(lane, res) : errors;
            int targetHoles = CountTargetHoles(res);
            double reward = cleanRewardBelow;
            long tN = Phases.Mark();
            var feasCover = errors <= lane.FeasibleErrors + 4 ? ComputeNonlinearSupportCover(y, p, res) : default;
            Phases.Named("champ.nonlinearCover", tN);
            int candNlCover = errors <= lane.FeasibleErrors + 4 ? feasCover.TwoLegCoverSize + feasCover.ColdErrors : 99;

            // (1) Independent minimum feasible tensor-error champion (tie-breaking on cross-flattening floor, nonlinear support cover, local 2x2x2 laws, and exact blocks).
            if (lane.FeasibleBest.Length != lane.Rank * Width ||
                errors < lane.FeasibleErrors ||
                (errors == lane.FeasibleErrors && (cfFloor < lane.FeasibleCrossFloor ||
                    (cfFloor == lane.FeasibleCrossFloor && (candNlCover < lane.FeasibleNonlinearCover ||
                        (candNlCover == lane.FeasibleNonlinearCover && (defBlocks < lane.FeasibleDeficientBlocks ||
                            (defBlocks == lane.FeasibleDeficientBlocks && (spanDefBlocks < lane.FeasibleSpanDeficient ||
                                (spanDefBlocks == lane.FeasibleSpanDeficient && (pairedDefBlocks < lane.FeasiblePairedDeficient ||
                                    (pairedDefBlocks == lane.FeasiblePairedDeficient && (rankSumDefBlocks < lane.FeasibleLocalRankSumDeficient ||
                                        (rankSumDefBlocks == lane.FeasibleLocalRankSumDeficient && (exactBlocks > lane.FeasibleExactBlocks ||
                                            (exactBlocks == lane.FeasibleExactBlocks && (targetHoles < lane.FeasibleTargetHoles ||
                                                (targetHoles == lane.FeasibleTargetHoles && inherited < lane.FeasibleInherited))))))))))))))))))
            {
                if (lane.FeasibleErrors < 4097 && errors < lane.FeasibleErrors)
                    reward = Math.Max(reward, Math.Log((lane.FeasibleErrors + 1.0) / (errors + 1)));
                if (lane.FeasibleBest.Length > 0 && cfFloor < lane.FeasibleCrossFloor)
                    reward += 0.8 * (lane.FeasibleCrossFloor - cfFloor);
                if (lane.FeasibleBest.Length > 0 && lane.FeasibleTargetHoles < 64 && targetHoles < lane.FeasibleTargetHoles)
                    reward += 0.5 * (lane.FeasibleTargetHoles - targetHoles);
                if (lane.FeasibleBest.Length > 0 && lane.FeasibleNonlinearCover < 99 && candNlCover < lane.FeasibleNonlinearCover)
                    reward += 0.35 * (lane.FeasibleNonlinearCover - candNlCover);
                if (!isRefresh && !lane.FeasibleBest.AsSpan().SequenceEqual(y))
                    lane.ResetWindowStats();
                if (errors > lane.FeasibleErrors + 4)
                {
                    long tN2 = Phases.Mark();
                    feasCover = ComputeNonlinearSupportCover(y, p, res);
                    Phases.Named("champ.nonlinearCover", tN2);
                    candNlCover = feasCover.TwoLegCoverSize + feasCover.ColdErrors;
                }
                lane.FeasibleBest = y;
                lane.FeasibleCrossRanks = cfRanks;
                lane.FeasibleErrors = errors;
                lane.FeasibleCrossFloor = cfFloor;
                lane.FeasibleInherited = inherited;
                lane.FeasibleTargetHoles = targetHoles;
                lane.FeasibleDeficientBlocks = defBlocks;
                lane.FeasibleBlockDeficit = blockDeficit;
                lane.FeasibleMinBlockActive = minBlockActive;
                lane.FeasibleSpanDeficient = spanDefBlocks;
                lane.FeasiblePairedDeficient = pairedDefBlocks;
                lane.FeasibleLocalRankSumDeficient = rankSumDefBlocks;
                lane.FeasibleExactBlocks = exactBlocks;
                lane.FeasibleInvisibleErrors = feasCover.InvisibleErrors;
                lane.FeasibleNonlinearCover = candNlCover;
                if (lane.FloorBest.Length == lane.Rank * Width &&
                    (lane.FloorBestCrossFloor >= Math.Min(errors, cfFloor) || lane.FloorBestErrors > errors + 16))
                {
                    lane.FloorBest = [];
                    lane.FloorBestErrors = 4097;
                    lane.FloorBestCrossFloor = 64;
                    lane.FloorBestMinCrossRank = 0;
                }
                if (!isRefresh)
                    lane.FeasibleGains++;
                anyRecord = true;
            }
            else if (lane.FeasibleBest.Length == lane.Rank * Width &&
                lane.FeasibleErrors <= lane.FeasibleCrossFloor + 2 &&
                cfFloor < Math.Min(lane.FeasibleCrossFloor, lane.FeasibleErrors) &&
                errors <= lane.FeasibleErrors + 16)
            {
                // (1b) Cross-flattening floor-escape stepping stone: preserves the lowest-error FullFeasible
                // candidate whose cross-flattening floor strictly beats both FeasibleCrossFloor and FeasibleErrors.
                int targetFloorCap = Math.Min(lane.FeasibleCrossFloor, lane.FeasibleErrors);
                bool betterFloor = lane.FloorBest.Length != lane.Rank * Width ||
                    lane.FloorBestCrossFloor >= targetFloorCap ||
                    lane.FloorBestErrors > lane.FeasibleErrors + 16 ||
                    errors < lane.FloorBestErrors ||
                    (errors == lane.FloorBestErrors && cfFloor < lane.FloorBestCrossFloor);
                if (betterFloor)
                {
                    if (lane.FloorBestErrors < 4097 && errors < lane.FloorBestErrors)
                        reward = Math.Max(reward, 0.25 * Math.Log((lane.FloorBestErrors + 1.0) / (errors + 1)));
                    else if (lane.FloorBest.Length != lane.Rank * Width)
                        reward = Math.Max(reward, 0.3);
                    lane.FloorBest = y;
                    lane.FloorBestErrors = errors;
                    lane.FloorBestCrossFloor = cfFloor;
                    lane.FloorBestMinCrossRank = cfMin;
                    if (!isRefresh)
                        lane.FloorEscapeGains++;
                    anyRecord = true;
                }
            }

            // (2) Independent minimum replacement-bound champion (never gated by FeasibleBest).
            int? computedRep = precomputedRepBound;
            int computedRepCheckedMax = precomputedRepBound.HasValue ? precomputedRepBoundCheckedMax : 0;
            if (errors <= repCeil)
            {
                int maxUseful = lane.ComputeMaxUsefulRepairBound(errors, cfMin, in sub216, targetHoles);
                long tR = Phases.Mark();
                int repBound;
                if (computedRep is { } cRep && (cRep <= computedRepCheckedMax || computedRepCheckedMax >= maxUseful))
                {
                    repBound = cRep;
                }
                else if (maxUseful > 0)
                {
                    repBound = MinReplacementBoundBounded(y, p, res, cfMin, maxUseful, lane.BasisInv, sub216, flatInlineBudgetMs: 0.75);
                    computedRep = repBound;
                    computedRepCheckedMax = repBound <= maxUseful ? 64 : maxUseful;
                }
                else
                {
                    repBound = lane.MinRepairBound + 1;
                }
                Phases.Named("champ.replacementBound", tR);
                if (lane.RepairBest.Length != lane.Rank * Width ||
                    repBound < lane.MinRepairBound ||
                    (repBound == lane.MinRepairBound && errors < lane.RepairErrors))
                {
                    if (lane.MinRepairBound < 48 && repBound < lane.MinRepairBound && errors <= crossCeil)
                        reward += 0.3 * Math.Log((lane.MinRepairBound + 1.0) / (repBound + 1));
                    lane.RepairBest = y;
                    lane.RepairErrors = errors;
                    lane.MinRepairBound = repBound;
                    anyRecord = true;
                }
            }

            // (3) Independent cross-flattening rank & super-rank escape champion (aggressive reward for lifting min_a rk(Psi_a)).
            if (errors <= crossCeil)
            {
                bool hadCross = lane.CrossBest.Length > 0;
                int prevTargetRef = hadCross && lane.CrossBestTargetHoles < 64
                    ? Math.Min(lane.CrossBestTargetHoles, lane.BaselineTargetHoles)
                    : lane.BaselineTargetHoles;
                bool betterCross = !hadCross ||
                    cfMin > lane.CrossBestMinRank ||
                    (cfMin == lane.CrossBestMinRank && (targetHoles < lane.CrossBestTargetHoles ||
                        (targetHoles == lane.CrossBestTargetHoles && (inherited < lane.CrossBestInherited ||
                            (inherited == lane.CrossBestInherited && errors < lane.CrossBestErrors)))));
                if (betterCross)
                {
                    if (hadCross && cfMin > lane.CrossBestMinRank)
                    {
                        int deltaRk = cfMin - lane.CrossBestMinRank;
                        int superSurplus = Math.Max(0, cfMin - lane.Rank);
                        reward += 1.2 * deltaRk + (superSurplus > 0 ? 0.25 * Math.Min(8, superSurplus) : 0);
                    }
                    if ((!hadCross || cfMin >= lane.CrossBestMinRank) && prevTargetRef < 64 && targetHoles < prevTargetRef)
                    {
                        int netRecovered = prevTargetRef - targetHoles;
                        reward += 0.75 * netRecovered;
                        lane.TargetRecoveryGains += netRecovered;
                    }
                    else if (hadCross && cfMin >= lane.CrossBestMinRank && targetHoles < lane.CrossBestTargetHoles && lane.CrossBestTargetHoles < 64)
                    {
                        int netRecovered = lane.CrossBestTargetHoles - targetHoles;
                        reward += 0.5 * netRecovered;
                        lane.TargetRecoveryGains += netRecovered;
                    }
                    else if (hadCross && cfMin >= lane.CrossBestMinRank &&
                        targetHoles <= lane.BaselineTargetHoles && targetHoles == lane.CrossBestTargetHoles &&
                        inherited < lane.CrossBestInherited && lane.CrossBestInherited < 4097)
                    {
                        reward += 0.15 * Math.Log((lane.CrossBestInherited + 1.0) / (inherited + 1));
                    }
                    lane.CrossBest = y;
                    lane.CrossBestMinRank = cfMin;
                    lane.CrossBestTargetHoles = targetHoles;
                    lane.CrossBestInherited = inherited;
                    lane.CrossBestErrors = errors;
                    lane.CrossRankGains++;
                    anyRecord = true;
                }
            }

            // (4) Independent 216-subproblem <2, 2, 2> block activity + 4D local span + 16D paired-rank champion.
            if (IsBetterBlockChampion(lane, in sub216, errors))
            {
                bool hadBlock = lane.BlockBest.Length == lane.Rank * Width;
                if (hadBlock && (defBlocks < lane.BlockBestDeficient || blockDeficit < lane.BlockBestDeficit))
                    reward += 1.2 * Math.Max(1, lane.BlockBestDeficit - blockDeficit);
                else if (hadBlock && defBlocks == lane.BlockBestDeficient && spanDefBlocks < lane.BlockBestSpanDeficient)
                    reward += 0.8 * Math.Min(8, lane.BlockBestSpanDeficient - spanDefBlocks);
                else if (hadBlock && defBlocks == lane.BlockBestDeficient && spanDefBlocks == lane.BlockBestSpanDeficient &&
                    pairedDefBlocks < lane.BlockBestPairedDeficient)
                    reward += 0.4 * Math.Min(8, lane.BlockBestPairedDeficient - pairedDefBlocks);
                else if (hadBlock && defBlocks == 0 && errors < lane.BlockBestErrors)
                    reward += 0.4 * Math.Log((lane.BlockBestErrors + 1.0) / (errors + 1));
                lane.BlockBest = y;
                lane.BlockBestDeficient = defBlocks;
                lane.BlockBestDeficit = blockDeficit;
                lane.BlockBestMinActive = minBlockActive;
                lane.BlockBestSpanDeficient = spanDefBlocks;
                lane.BlockBestSpanDeficit = spanDeficit;
                lane.BlockBestPairedDeficient = pairedDefBlocks;
                lane.BlockBestLocalRankSumDeficient = rankSumDefBlocks;
                lane.BlockBestExactBlocks = exactBlocks;
                lane.BlockBestErrors = errors;
                if (!isRefresh)
                    lane.BlockGains++;
                anyRecord = true;
            }

            // (5) Independent exact <2, 2, 2> restricted-identity preservation champion.
            if (IsBetterExactBlockChampion(lane, in sub216, errors))
            {
                bool hadExact = lane.ExactBlockBest.Length == lane.Rank * Width;
                if (hadExact && exactBlocks > lane.ExactBlockBestCount)
                    reward += 0.35 * Math.Min(10, exactBlocks - lane.ExactBlockBestCount);
                lane.ExactBlockBest = y;
                lane.ExactBlockBestCount = exactBlocks;
                lane.ExactBlockBestDeficient = defBlocks;
                lane.ExactBlockBestSpanDeficient = spanDefBlocks;
                lane.ExactBlockBestPairedDeficient = pairedDefBlocks;
                lane.ExactBlockBestLocalRankSumDeficient = rankSumDefBlocks;
                lane.ExactBlockBestErrors = errors;
                if (!isRefresh)
                    lane.ExactBlockGains++;
                anyRecord = true;
            }

            // (6) Non-dominated Pareto frontier across all 10 structural and error dimensions.
            if (IsParetoEligible(lane, in sub216, errors))
            {
                int maxUseful = lane.ComputeMaxUsefulRepairBound(errors, cfMin, in sub216, targetHoles);
                if (maxUseful > 0)
                {
                    long tR2 = Phases.Mark();
                    int paretoScreenCap = errors <= lane.RepairErrors || errors <= lane.FeasibleErrors + 2 ? 256 : 64;
                    int repForPareto = computedRep is { } cRep2 && (cRep2 <= computedRepCheckedMax || computedRepCheckedMax >= maxUseful)
                        ? cRep2
                        : MinReplacementBoundBounded(y, p, res, cfMin, maxUseful, lane.BasisInv, sub216,
                            flatInlineBudgetMs: 0.75, screenMaxSets: paretoScreenCap);
                    Phases.Named("champ.replacementBound", tR2);
                    long tP = Phases.Mark();
                    bool inserted = TryInsertParetoPoint(lane, new(y, errors, cfMin, repForPareto, defBlocks, blockDeficit, targetHoles, spanDefBlocks, exactBlocks, pairedDefBlocks, rankSumDefBlocks));
                    Phases.Named("champ.pareto", tP);
                    if (inserted)
                        anyRecord = true;
                }
            }

            if (anyRecord && !isRefresh)
            {
                lane.LastGain = lane.Visits;
                lane.StagnantJointStreak = 0;
            }
            return reward;
        }

        internal static void AcceptJointFeasible(PrimeLane lane, int[] winner, int errors, out bool anyRecord,
            int[]? residual = null, bool? precheckedFeasible = null, SubproblemSummary? precomputedSub216 = null,
            PrecomputedCleanInfo? precomputedClean = null)
        {
            UpdateFeasibleChampions(lane, winner, errors, out anyRecord, residual: residual,
                precheckedFeasible: precheckedFeasible, precomputedSub216: precomputedSub216,
                precomputedClean: precomputedClean);
            if (anyRecord)
                lane.Current = winner;
            if (errors < lane.Errors && FullStructure(winner, lane.P))
            {
                lane.Best = winner;
                lane.Errors = errors;
                EnsureBaselineSupport(lane);
                lane.Gains++;
                lane.LastGain = lane.Visits;
                anyRecord = true;
            }
        }

        internal static void AcceptJointFeasible(PrimeLane lane, int[] winner, int errors) =>
            AcceptJointFeasible(lane, winner, errors, out _);
    }
}
