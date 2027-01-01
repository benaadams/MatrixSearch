using static RankGpu;
using PrimeLane = RankGpu.LiveState.PrimeLane;

internal static partial class DefectChecks
{
    private static void LowerControls(bool includeCuda)
    {
        LowerSchedulingControls();
        LowerGpuControls();
        CheckHomogeneousFeedback();
        using var state = new LiveState();
        state.Allocation.Exclude47();
        state.UpgradeScheduler();
        CheckLowerImports(state);
        if (includeCuda)
            CheckLowerTiedKernels(state);

        var seed44 = LowerRank44Seed(state);
        CheckRecruitParentRotation(seed44);
        CheckSpanRecruitment(seed44);
        CheckOnePassDonors();

        int[] deletion = LowerPartialDeletion();
        CheckProtectedBlockLocks(deletion);
        CheckLowerChampions(deletion);
        CheckLowerObstruction(deletion);

        CheckLowerDispatch(state, includeCuda);
        using var saved = state.Freeze();
        saved.UpgradeScheduler();
        CheckLowerRestore(state, saved, includeCuda);

        CheckImportedCleanSeeds(saved);
        CheckRank42Repair(saved);
        CheckLinearClosure();
        CheckNonlinearFixtures();
        CheckWideCover();
        CheckRank41Descent(saved);
        if (includeCuda)
            CheckLowerBacklogKernels(saved);
        var seed46 = CleanSeed(saved, 46);
        CheckHomogeneousGuards(seed46);
        CheckDualFrameGuard(seed46);
        CheckProportionalShear(seed46);
        CheckLowerPolish(saved);

        Console.WriteLine(includeCuda
            ? "Lower controls passed for ranks 40 through 46"
            : "Lower CPU controls passed for ranks 40 through 46");
    }

    private static PrimeLane LowerRank44Seed(LiveState state) =>
        state.PrimeLanes.First(l => l.Rank == 44 && l.P == 7 && l.FeasibleBest.Length == 44 * Width);

    private static PrimeLane CleanSeed(LiveState state, int rank) =>
        state.PrimeLanes.FirstOrDefault(l => l.Rank == rank && l.CleanBest.Length == rank * Width)
        ?? throw new InvalidDataException($"Missing imported clean seed at rank {rank}.");

    private static void CheckLowerImports(LiveState state)
    {
        var lanes = state.PrimeLanes;
        Require(!state.Allocation.Promoted && state.NextSlot(null) == 1 &&
            state.Allocation.Targets[0] == 0 && state.Allocation.ReadyAlternative() != 0, "skip is not promotion");
        Require(lanes.All(l => l.Rank <= 46) && state.Defect.Targets.Length == 0, "fresh lower imports");
        Require(state.TiedLanes.Count == 15 &&
            state.TiedLanes.Any(l => l.Rank == 44 && l.Origin == "H8") &&
            state.TiedLanes.Any(l => l.Rank == 40 && l.Origin == "H8") &&
            state.TiedLanes.Any(l => l.Rank == 40 && l.Origin == "H4"), "lower GPU tied symmetry lanes");
        foreach (int rank in Enumerable.Range(40, 7))
            Require(lanes.Any(l => l.Rank == rank && l.Origin.StartsWith("orbit/", StringComparison.Ordinal)),
                $"missing orbit seeds at {rank}");
    }

    private static void CheckLowerTiedKernels(LiveState state)
    {
        for (int i = 0; i < state.TiedLanes.Count; i++)
        {
            var step = state.TiedStep(901 + i, 64);
            Require(step.Ms > 0, "lower GPU tied CUDA timing");
        }
        foreach (var tl in state.TiedLanes)
        {
            var tPlan = new LiveModularOrbit.TiedPlan(tl.Origin, tl.P, tl.Rank);
            Require(tl.Visits == 1 && tl.Best.Length == tl.Rank * Width && tPlan.Eligible(tl.Best),
                $"lower tied replay {tl.Origin}@{tl.Rank}");
        }
    }

    private static void CheckLowerDispatch(LiveState state, bool includeCuda)
    {
        var lanes = state.PrimeLanes;
        // A resumed campaign can have an urgent 47-product lane. It must
        // never enter any GPU batch or SAT request, even as a fallback.
        var excluded = new PrimeLane
        {
            Rank = 47,
            P = 7,
            Origin = "excluded",
            PendingBurst = 6,
            FeasibleErrors = 1,
            FeasibleBest = new int[47 * Width]
        };
        lanes.Add(excluded);
        if (includeCuda)
        {
            for (int i = 0; i < 25; i++)
                state.PrimeBatchStep(46, 73 + i, 16, 64);
        }
        for (int i = 0; i < 100; i++)
        {
            var pick = state.NextExtra(true);
            Require(pick.HasValue && pick.Value.X.Length == LiveState.LowerRank(i) * Width, "lower SAT rotation");
            if (includeCuda)
                state.Defect.JointRepairBatch(46, 100 + i, 6, 64, lanes);
        }
        foreach (int rank in Enumerable.Range(40, 7))
        {
            var atRank = lanes.Where(l => l.Rank == rank).ToArray();
            int weight = rank switch
            {
                46 => 28,
                45 => 22,
                44 => 23,
                42 => 15,
                43 or 41 => 5,
                _ => 2,
            };
            Require(atRank.Sum(l => l.SatRequests) == weight, $"lower SAT dispatch at {rank}");
            if (includeCuda)
                Require(atRank.Sum(l => l.Visits) == 4 * weight && atRank.Sum(l => l.JointVisits) > 0,
                    $"lower GPU dispatch at {rank}");
        }
        Require(excluded.Visits + excluded.JointVisits + excluded.SatRequests == 0 &&
            state.Defect.Joint47 == 0, "inactive rank 47");
        Require(includeCuda ? state.Defect.JointSolves > 0 : state.Defect.JointSolves == 0,
            "unexpected joint solver activity");

        var lane = LowerRank44Seed(state);
        lane.StagnantJointStreak = 15;
        lane.RecruitParentCursor = 3;
    }

    private static void CheckLowerRestore(LiveState original, LiveState saved, bool includeCuda)
    {
        var stagLane = LowerRank44Seed(original);
        Require(ReferenceEquals(saved.LowerGpu, saved.Defect.LowerGpu), "lower checkpoint lost the shared budget");
        if (includeCuda)
            Require(saved.LowerGpu.PrimeSlots == 400 && saved.LowerGpu.PrimeMs.All(ms => ms > 0) &&
                saved.LowerGpu.JointMs.All(ms => ms > 0), "lower GPU charges lost on restore");
        var restoredStag = saved.PrimeLanes.First(l => l.Rank == 44 && l.P == 7 && l.Origin == stagLane.Origin);
        Require(restoredStag.StagnantJointStreak == 15 && restoredStag.RecruitParentCursor == 3,
            "checkpoint UpgradeScheduler reset StagnantJointStreak or RecruitParentCursor");
        Require(saved.Skip47 && !saved.Allocation.Promoted && saved.NextSlot(null) == 1 &&
            saved.Defect.LowerRankRotation, "lower checkpoint restore");
    }

    private static void CheckLowerBacklogKernels(LiveState saved)
    {
        using var skewState = saved.Freeze();
        skewState.UpgradeScheduler();
        var lowerLanes = skewState.PrimeLanes.Where(l => l.Rank is >= 40 and <= 46).ToArray();
        for (int idx = 0; idx < lowerLanes.Length; idx++)
        {
            lowerLanes[idx].Visits = idx % 7 == 0 ? 100 : 20000 + 500 * idx;
            lowerLanes[idx].BaselinePrimeVisits = -1;
        }
        long[] startVis = lowerLanes.Select(l => l.Visits).ToArray();
        for (int b = 0; b < 200; b++)
            skewState.PrimeBatchStep(46, 8000 + b, 16, 32);
        for (int idx = 0; idx < lowerLanes.Length; idx++)
            Require(lowerLanes[idx].Visits > startVis[idx],
                $"skewed historical backlog starved R{lowerLanes[idx].Rank} F{lowerLanes[idx].P} {lowerLanes[idx].Origin}");
        Require(skewState.PrimeStaleContinuations == 0, "unexpected stale continuation");
    }
}
