using static RankGpu;
using PrimeLane = RankGpu.LiveState.PrimeLane;

internal static partial class DefectChecks
{
    private static void CheckLowerChampions(int[] baseline)
    {
        var candidates = new List<(int[] X, int Err)>();
        for (int ci = 0; ci < baseline.Length && candidates.Count < 12; ci++)
        {
            if (baseline[ci] == 0)
                continue;
            int[] perturbed = baseline.ToArray();
            perturbed[ci] = 0;
            if (!LiveState.FullFeasible(perturbed, 7))
                continue;
            int[] residual = FieldResidual(perturbed, 7);
            int errors = residual.Count(v => v != 0);
            if (errors <= LiveState.BlockErrorCeiling(46))
                candidates.Add((perturbed, errors));
        }
        // Include candidates between the cross and block error ceilings when possible.
        for (int ci = 0; ci < baseline.Length - Width && candidates.Count(c => c.Err > LiveState.CrossErrorCeiling(46)) < 2; ci += 17)
        {
            int[] perturbed = baseline.ToArray();
            perturbed[ci] = (perturbed[ci] + 1) % 7;
            perturbed[ci + 16] = (perturbed[ci + 16] + 2) % 7;
            perturbed[ci + 32] = (perturbed[ci + 32] + 3) % 7;
            if (!LiveState.FullFeasible(perturbed, 7))
                continue;
            int[] residual = FieldResidual(perturbed, 7);
            int errors = residual.Count(v => v != 0);
            if (errors > LiveState.CrossErrorCeiling(46) && errors <= LiveState.BlockErrorCeiling(46))
                candidates.Add((perturbed, errors));
        }
        var trio = new List<(int[] X, int Err)> { (baseline, FieldResidual(baseline, 7).Count(v => v != 0)) };
        trio.AddRange(candidates.OrderByDescending(c => c.Err).Take(2));
        Require(trio.Count == 3, "expected 3 feasible R46 test candidates");

        CheckChampionPermutations(trio);
        CheckParetoEviction(baseline, candidates);
        CheckRank42RepairBound();
        CheckParetoOrdering(baseline);
    }

    private static void CheckChampionPermutations(List<(int[] X, int Err)> trio)
    {
        int[][] orders = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        (int FeasErr, int BlockDef, int BlockSpan, int BlockPair, int BlockErr, int ExactCnt, int ExactErr)? expected = null;
        foreach (var order in orders)
        {
            var testLane = new PrimeLane { P = 7, Rank = 46, Origin = "order-indep" };
            foreach (int idx in order)
                LiveState.UpdateFeasibleChampions(testLane, trio[idx].X, trio[idx].Err, out _);
            var actual = (testLane.FeasibleErrors, testLane.BlockBestDeficient, testLane.BlockBestSpanDeficient,
                testLane.BlockBestPairedDeficient, testLane.BlockBestErrors, testLane.ExactBlockBestCount, testLane.ExactBlockBestErrors);
            if (expected == null)
                expected = actual;
            else
                Require(actual == expected.Value, $"champion insertion-order dependence: {actual} vs {expected.Value}");
        }
    }

    private static void CheckParetoEviction(int[] baseline, List<(int[] X, int Err)> candidates)
    {
        // Keep all other champions out of reach, so only a retained Pareto point can yield a gain.
        var lane = new PrimeLane
        {
            P = 7,
            Rank = 46,
            Origin = "pareto-evict-control",
            Best = baseline,
            Errors = 4,
            FeasibleBest = baseline,
            FeasibleErrors = 4,
            FeasibleCrossFloor = 0,
            FeasibleDeficientBlocks = 0,
            FeasibleBlockDeficit = 0,
            FeasibleSpanDeficient = 0,
            FeasiblePairedDeficient = 0,
            FeasibleExactBlocks = 210,
            FeasibleTargetHoles = 0,
            FeasibleInherited = 0,
            RepairBest = baseline,
            RepairErrors = 4,
            MinRepairBound = 1,
            CrossBest = baseline,
            CrossBestMinRank = 64,
            CrossBestTargetHoles = 0,
            CrossBestInherited = 0,
            CrossBestErrors = 4,
            BlockBest = baseline,
            BlockBestDeficient = 0,
            BlockBestDeficit = 0,
            BlockBestMinActive = 10,
            BlockBestSpanDeficient = 0,
            BlockBestSpanDeficit = 0,
            BlockBestPairedDeficient = 0,
            BlockBestLocalRankSumDeficient = 0,
            BlockBestExactBlocks = 210,
            BlockBestErrors = 4,
            ExactBlockBest = baseline,
            ExactBlockBestCount = 210,
            ExactBlockBestDeficient = 0,
            ExactBlockBestSpanDeficient = 0,
            ExactBlockBestPairedDeficient = 0,
            ExactBlockBestLocalRankSumDeficient = 0,
            ExactBlockBestErrors = 4,
            FeasibleLocalRankSumDeficient = 0,
        };
        // Populate 8 strong non-dominated frontier points with TargetHoles = 40 + i so a <=52-error candidate
        // with <40 target holes enters as a 9th non-dominated point yet has worst eviction penalty and is evicted.
        for (int i = 0; i < 8; i++)
        {
            lane.ParetoFrontier.Add(new(
                Factors: baseline,
                Errors: 5 + i,
                MinCrossRank: 64 - (i % 2),
                RepairBound: 2 + (i % 2),
                DeficientBlocks: 0,
                BlockDeficit: 0,
                TargetHoles: 40 + i,
                SpanDeficientBlocks: i,
                ExactBlocks: 210 - i,
                PairedDeficientBlocks: 0,
                LocalRankSumDeficientBlocks: 0));
        }
        var offered = candidates.Where(c => c.Err is > 15 and <= 52).OrderByDescending(c => c.Err).FirstOrDefault();
        if (offered.X == null)
            offered = (baseline, FieldResidual(baseline, 7).Count(v => v != 0));
        var beforeFrontier = lane.ParetoFrontier.ToArray();
        LiveState.UpdateFeasibleChampions(lane, offered.X, offered.Err, out bool firstGain);
        Require(beforeFrontier.SequenceEqual(lane.ParetoFrontier) && !firstGain,
            "UpdateFeasibleChampions reported a ghost gain when 9th Pareto point was immediately evicted");
        LiveState.UpdateFeasibleChampions(lane, offered.X, offered.Err, out bool secondGain);
        Require(beforeFrontier.SequenceEqual(lane.ParetoFrontier) && !secondGain,
            "UpdateFeasibleChampions reported a repeated ghost gain on second offer");
    }

    private static void CheckRank42RepairBound()
    {
        var lane = new PrimeLane
        {
            P = 7,
            Rank = 42,
            Origin = "rep-ceil-control",
            RepairBest = new int[42 * Width],
            RepairErrors = 68,
            MinRepairBound = 15,
        };
        var summary = new LiveState.SubproblemSummary(7, 0, 0, 0, false, 0, 0, 0, 216, [], []);
        // Above old hardcoded 72 Pareto cutoff, rank-scaled CrossErrorCeiling(42)=84 keeps open frontier at MaxParetoUsefulRepairBound (21).
        Require(LiveState.RepairErrorCeiling(42) == 70 &&
            lane.ComputeMaxUsefulRepairBound(76, 50, in summary, 10) == LiveState.MaxParetoUsefulRepairBound,
            "rank-scaled ComputeMaxUsefulRepairBound suppressed open lower-rank Pareto bound above 72 errors");
        for (int i = 0; i < 8; i++)
            lane.ParetoFrontier.Add(new(new int[42 * Width], 10 + i, 64, 1, 0, 0, 0, 0, 216, 0, 0));
        // With full dominating frontier, rank-scaled RepairErrorCeiling(42)=70 still preserves MinRepairBound=15 above 40 errors.
        Require(lane.ComputeMaxUsefulRepairBound(62, 50, in summary, 10) == 15,
            "rank-scaled ComputeMaxUsefulRepairBound suppressed lower-rank repair bound above 40 errors");
    }

    private static void CheckParetoOrdering(int[] baseline)
    {
        int[] alternative = baseline.ToArray();
        alternative[0] = (alternative[0] + 1) % 7;
        var pairA = new PrimeLane.ParetoPoint(baseline, 87, 46, 16, 0, 0, 23, 29, 1, 60, 40);
        var pairB = new PrimeLane.ParetoPoint(alternative, 90, 46, 16, 0, 0, 23, 29, 1, 54, 40);
        var tieB = new PrimeLane.ParetoPoint(alternative, 87, 46, 16, 0, 0, 23, 29, 1, 60, 40);
        Require(!LiveState.ParetoDominates(in pairA, in pairB) && !LiveState.ParetoDominates(in pairB, in pairA),
            "incomparable error and paired-rank scores must retain both points");
        bool first = baseline.AsSpan().SequenceCompareTo(alternative) < 0;
        Require(LiveState.ParetoDominates(in pairA, in tieB) == first &&
            LiveState.ParetoDominates(in tieB, in pairA) != first, "Pareto ties must prefer lexicographically smaller factors");
    }
}
