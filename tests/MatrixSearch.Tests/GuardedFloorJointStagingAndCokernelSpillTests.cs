using System.Diagnostics;
using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>
/// Regression tests for cross-flattening-rank-guarded Prime fibre post-processing on FloorBest stepping stones,
/// out-of-order staged Joint batch readiness and consumption, full-cokernel minimum-spill second-leg nonlinear
/// repair, and ParetoRepairBoundCap = 22 order-independence and 128-bit replacement-bound memoization.
/// </summary>
[Collection("LiveStateWorkers")]
public sealed class GuardedFloorJointStagingAndCokernelSpillTests
{
    private static string FindRepoPath(string relativePath)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MatrixSearch.slnx")))
                return Path.Combine(dir.FullName, relativePath);
        }
        return Path.GetFullPath(relativePath);
    }

    private static int[] LoadCleanFixture(int rank, int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/clean_lower40_45.json")));
        var laneJson = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p);
        return laneJson.GetProperty("FeasibleBest").Deserialize<int[]>()!;
    }

    private const string R45F7PinnedFloorBase64 =
        "AAAAAAMAAQAAAAAAAAAAAAAAAAEAAAAAAAAABQAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAABAAAAAAAAAAAAAAAAAAACAAAB" +
        "AAAAAAAAAAYAAAAAAAAAAAAAAAAAAQEAAAIAAAAAAAAABgQAAAMAAAAAAAAAAgAAAQUAAAAAAAAAAAMAAAYGAAAAAAAAAAAA" +
        "AAAAAAMGAQAABAYAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAEABgAAAAAAAAAAAAYAAAAAAAAAAAAAAAEAAAAAAAAAAQAA" +
        "AAAAAAAAAAAAAAUBAAMDAQAAAAAAAAAAAAAAAAQAAAYAAAAAAAAAAAABAAAGAwAAAAAAAAADAAAAAAAAAAEAAAAAAAAAAAAA" +
        "AAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAYAAAQAAAAGAQAA" +
        "AAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAABQAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAEAAQGAAAAAAAAAAAAAAAGAAAD" +
        "AAAAAAAAAAAABgAAAAAAAAAAAAABAwAAAAAAAAAAAAAAAAYAAAYAAAAAAAAAAAAAAAUAAAAAAAAAAAAAAAAAAAEFAAQFAAMB" +
        "AAAEAAMAAAQBAAIFBQQDBgYAAAACAAAAAAAAAAIAAAABAAAABQYAAAUAAAAAAAAAAAAAAAAAAAAAAwMDAAAAAAAGAAAAAAAA" +
        "AwAABgEAAAAAAAAABgMAAAIAAAIAAAAAAAAAAAUAAAIBAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAADAAAAAQAC" +
        "AAAAAAAAAAABAAIFBQQAAgYAAAACAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAGAAAAAQAAAAAAAAAGAAAD" +
        "AAUAAAUDBAAAAgMAAQAEAAAGAAAAAAAAAAAAAAAAAAAAAAAAAAAABgAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAMA" +
        "AAAAAAAABAAAAAAAAAAAAAAEBAAAAAAAAAAAAAIEAwAABQQAAAADAAADAAAAAAAAAAEAAAAAAAAAAAAAAAAABQAAAAAAAAAA" +
        "AAQAAAAAAAAABQIAAAYAAAAAAAAAAQAAAQUAAAAAAAAAAAIAAAQEAAAAAAAAAAAAAAAAAAUDAAAAAgAAAAAAAAAGAAAAAAAA" +
        "AAMAAAADAAAAAAAAAAQAAAAAAAAAAAAAAQAABgAAAAAAAAAAAgAABQAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAAMAAAAD" +
        "AAAAAAAAAAAAAQABAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAYAAgAABQAAAAAAAAAAAAAAAAAAAAIAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAIAAAYCAAAGAAEAAAAAAAAAAAAAAAAAAAAAAAAABAAEAAAAAAAAAAAAAAUCAgMCAwUAAAAAAAAA" +
        "AAAAAAAAAAAAAAIAAAAAAAAAAAAAAAAABgQAAAAAAAAAAAQAAAICAAAAAAAAAAAAAAYAAAAAAAADAAAAAAAAAAABAAAAAAAA" +
        "AAAAAAAAAAAAAAAAAAAFAAAAAAAAAAAABAAAAAAAAAAAAAAAAQAAAAAABgAAAAAAAAAAAAAABgAAAAAAAAAAAAYAAAMAAAAA" +
        "BAAABgAAAAAAAAAAAQAAAAAAAAEAAAAAAAAAAAAAAQAAAAAAAAAAAAYAAAQAAAABAAAAAAQAAAYAAAABAAAAAAUAAQAAAAAA" +
        "AAAAAAAAAwMAAAAAAAAAAAABAAAAAAAAAAAAAAYDAAIAAgAAAAAAAAADAAAEAgAAAAAAAAAFAAAAAAAAAAYAAAAAAAAAAAAA" +
        "AAEBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAUAAAAGAAAAAwUAAAIAAAAAAAAA" +
        "AAAAAAAAAAADAgQEAAAAAAAEAAAAAAAAAAAAAAABAAAAAAABAAAAAAAAAAAAAAEAAAAAAAAAAAEAAAAAAAAAAAABAAAAAAEA" +
        "AAAABQAAAAAAAAAAAAAFBAAAAAAAAAAAAAAABgAAAQYAAAAAAAAAAAAAAAAAAAADAAIAAAAAAAAAAAAAAAAAAAIAAAEDBgYE" +
        "AAABAAYAAAECAAEGBgIFAwAAAAABAAAAAAAAAAEAAAIAAAAFAAAAAAQABQAAAAAAAAAAAAAABgYAAAAAAAAAAAAFAAAAAAAA" +
        "AAAAAAAAAAAGAAAAAQQAAAEAAAAAAAAAAAAAAAAAAAABBAYAAAAAAAABAAAAAAAAAQIAAQUAAAAAAAAAAgEAAAIAAAEAAAAA" +
        "AAAAAAYAAAEBAAAAAAAAAAAAAAAAAAAAAAAAAAEABAAAAAAAAAAAAAAAAAMAAAAAAAAABQAAAAAAAAAAAAAAAAAAAAAABAAA" +
        "AAAAAAADAAAABAAAAAAAAAAAAAAAAAUFAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAYABAAAAAAAAAAAAAAABgAAAAAABgEAAAAA" +
        "AAAAAAAAAAAAAAAAAAAAAAYAAAQAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAQAAAAUAAAAAAAAABQUA" +
        "AAAAAAABAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAGAAAAAQAAAAAABgAAAAAAAAAAAAAFAgAAAAAAAAAA" +
        "AAAABgAABAMAAAAAAAAAAAAAAAAAAAABAAEAAAAAAAAAAAAAAAAAAAQAAAIGAwMFAAAEAAUAAAIBAAAAAAAAAAMAAAAAAAAA";

    private static (int[] Factors, int Errors) LoadFrontierFeasibleFixture(int rank, int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/lower_frontier40_46.json")));
        var laneJson = doc.RootElement.GetProperty("FrontierLanes")
            .EnumerateArray()
            .Where(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p &&
                l.TryGetProperty("FeasibleBest", out var fb) && fb.GetArrayLength() == rank * Width)
            .First();
        int[] feas = laneJson.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        return (feas, CountFieldErrors(feas, p));
    }

    /// <summary>
    /// PostProcessModeSystemTop enforces MinCrossRankGuard across top-k fibre proposals when descending FloorBest
    /// stepping stones, and Prime batch planning maintains FloorGuard across all six visits of a FloorBest cycle.
    /// </summary>
    [Fact]
    public void FloorGuardPreservesCrossFlatteningRankAcrossFibreDescentAndSixVisitSweep()
    {
        const int rank = 45;
        const int p = 7;
        int[] pinned = Array.ConvertAll(Convert.FromBase64String(R45F7PinnedFloorBase64), static b => (int)b);
        int pinnedErr = CountFieldErrors(pinned, p);
        int pinnedMinRk = LiveState.MinCrossFlatteningRank(pinned, p);
        int pinnedFloor = 64 - pinnedMinRk;
        Assert.Equal(18, pinnedErr);
        Assert.Equal(18, pinnedFloor);

        bool lifted = LiveState.TryLiftCrossFlatteningFloor(
            pinned, p, pinnedMinRk + 1, new Random(20261231),
            out int[] floorBest, out int floorErr, out int floorMinRk);
        Assert.True(lifted);
        Assert.True(floorMinRk > pinnedMinRk);
        Assert.True(LiveState.FullFeasible(floorBest, p));

        // Walk one coordinate at a time from floorBest toward pinned to locate the exact discrete boundary
        // where a single coordinate flip on (bAxis, bFibre, bProd) collapses MinCrossFlatteningRank below floorMinRk.
        int[] boundaryX = floorBest.ToArray();
        int bAxis = -1, bFibre = -1, bProd = -1, collapseVal = -1;
        for (int idx = 0; idx < boundaryX.Length; idx++)
        {
            if (boundaryX[idx] == pinned[idx])
                continue;
            int prev = boundaryX[idx];
            boundaryX[idx] = pinned[idx];
            if (!LiveState.FullFeasible(boundaryX, p))
            {
                boundaryX[idx] = prev;
                continue;
            }
            if (LiveState.MinCrossFlatteningRank(boundaryX, p) < floorMinRk)
            {
                boundaryX[idx] = prev;
                bProd = idx / Width;
                int rem = idx % Width;
                bAxis = rem / 16;
                bFibre = rem % 16;
                collapseVal = pinned[idx];
                break;
            }
        }
        Assert.True(bAxis >= 0);
        int boundaryErr = CountFieldErrors(boundaryX, p);

        // Verify that flipping bProd -> collapseVal reduces or changes error while collapsing cross-rank;
        // find a bystander perturbation on the same (bAxis, bFibre) fibre so q = 0 (collapse) beats q = 1 (runner-up)
        // or, if flipping bProd increases score slightly, perturb two bystanders so restoring both + flipping bProd
        // still strictly improves startX while restoring one bystander is a valid guarded runner-up.
        int[] collapseFromBoundary = boundaryX.ToArray();
        collapseFromBoundary[Width * bProd + 16 * bAxis + bFibre] = collapseVal;
        Assert.True(LiveState.MinCrossFlatteningRank(collapseFromBoundary, p) < floorMinRk);
        int collapseBoundaryErr = CountFieldErrors(collapseFromBoundary, p);

        // Construct startX by perturbing a bystander product tB != bProd on (bAxis, bFibre) that raises fibre errors
        // while keeping startX FullFeasible and MinCrossFlatteningRank >= floorMinRk.
        int[] startX = boundaryX.ToArray();
        int tBystander = -1;
        for (int t = 0; t < rank; t++)
        {
            if (t == bProd)
                continue;
            int pos = Width * t + 16 * bAxis + bFibre;
            int origV = boundaryX[pos];
            for (int dv = 1; dv < p; dv++)
            {
                startX[pos] = (origV + dv) % p;
                int sErr = CountFieldErrors(startX, p);
                if (sErr >= Math.Max(boundaryErr, collapseBoundaryErr) + 3 &&
                    LiveState.FullFeasible(startX, p) &&
                    LiveState.MinCrossFlatteningRank(startX, p) >= floorMinRk)
                {
                    tBystander = t;
                    break;
                }
            }
            if (tBystander >= 0)
                break;
            startX[pos] = origV;
        }
        Assert.True(tBystander >= 0);
        int startErr = CountFieldErrors(startX, p);

        var prepUnguarded = LiveState.PrepareModeSystem(startX, p, bAxis, 707, 64,
            inputKnownFeasible: true, minCrossRankGuard: 0);
        var prepGuarded = LiveState.PrepareModeSystem(startX, p, bAxis, 707, 64,
            inputKnownFeasible: true, minCrossRankGuard: floorMinRk);
        int keep = prepGuarded.Keep;

        byte[] topDelta = new byte[16 * keep * rank];
        int[] topScores = new int[16 * keep];
        int[] topCounts = new int[16];
        Array.Fill(topScores, int.MaxValue);

        // Build two genuine fibre proposals on bFibre:
        //   collapseDelta -> moves startX to collapseFromBoundary (collapses MinCrossFlatteningRank < floorMinRk)
        //   guardedDelta  -> moves startX to boundaryX (preserves MinCrossRankGuard >= floorMinRk and reduces errors)
        // Ensure collapseDelta has the strictly lower fibre score (q = 0) if collapseBoundaryErr < boundaryErr,
        // or find a 1-coord supplement on collapseFromBoundary's fibre so q = 0 is strictly lowest score AND < floorMinRk!
        int[] bestCollapseCand = collapseFromBoundary.ToArray();
        int bestCollapseErr = collapseBoundaryErr;
        if (bestCollapseErr >= boundaryErr)
        {
            for (int t = 0; t < rank && bestCollapseErr >= boundaryErr; t++)
            {
                if (t == bProd)
                    continue;
                int pos = Width * t + 16 * bAxis + bFibre;
                int sv = bestCollapseCand[pos];
                for (int nv = 0; nv < p; nv++)
                {
                    if (nv == sv)
                        continue;
                    bestCollapseCand[pos] = nv;
                    int ce = CountFieldErrors(bestCollapseCand, p);
                    if (ce < boundaryErr && LiveState.MinCrossFlatteningRank(bestCollapseCand, p) < floorMinRk &&
                        LiveState.FullFeasible(bestCollapseCand, p))
                    {
                        bestCollapseErr = ce;
                        break;
                    }
                }
                if (bestCollapseErr >= boundaryErr)
                    bestCollapseCand[pos] = sv;
            }
        }
        // If boundaryX itself has fewer errors than every collapsing neighbor on that single fibre, swap roles:
        // perturb boundaryX on a second bystander tB2 != tBystander so q = 0 restores BOTH bystanders + flips bProd
        // (giving collapseBoundaryErr < partialRestoreErr < startErr), while q = 1 restores only tBystander (partialRestoreErr < startErr, >= floorMinRk)!
        int[] runnerUpCand = boundaryX;
        int runnerUpErr = boundaryErr;
        if (bestCollapseErr >= runnerUpErr)
        {
            int targetNeed = bestCollapseErr - boundaryErr + 2;
            int[] partialCand = boundaryX.ToArray();
            for (int t = 0; t < rank; t++)
            {
                if (t == bProd || t == tBystander)
                    continue;
                int pos = Width * t + 16 * bAxis + bFibre;
                int origV = boundaryX[pos];
                for (int dv = 1; dv < p; dv++)
                {
                    partialCand[pos] = (origV + dv) % p;
                    int pe = CountFieldErrors(partialCand, p);
                    if (pe >= bestCollapseErr + 1 &&
                        LiveState.FullFeasible(partialCand, p) &&
                        LiveState.MinCrossFlatteningRank(partialCand, p) >= floorMinRk)
                    {
                        // Also apply this second bystander perturbation to startX so startErr > pe > bestCollapseErr!
                        int[] twoPertStart = partialCand.ToArray();
                        int pos1 = Width * tBystander + 16 * bAxis + bFibre;
                        twoPertStart[pos1] = startX[pos1];
                        int twoErr = CountFieldErrors(twoPertStart, p);
                        if (twoErr > pe && targetNeed > 0 &&
                            LiveState.FullFeasible(twoPertStart, p) &&
                            LiveState.MinCrossFlatteningRank(twoPertStart, p) >= floorMinRk)
                        {
                            startX = twoPertStart;
                            startErr = twoErr;
                            runnerUpCand = partialCand;
                            runnerUpErr = pe;
                            prepUnguarded = LiveState.PrepareModeSystem(startX, p, bAxis, 707, 64,
                                inputKnownFeasible: true, minCrossRankGuard: 0);
                            prepGuarded = LiveState.PrepareModeSystem(startX, p, bAxis, 707, 64,
                                inputKnownFeasible: true, minCrossRankGuard: floorMinRk);
                            break;
                        }
                    }
                }
                if (bestCollapseErr < runnerUpErr)
                    break;
                partialCand[pos] = origV;
            }
        }
        Assert.True(bestCollapseErr < runnerUpErr && runnerUpErr < startErr);

        int otherFibresErr = startErr - prepGuarded.OrigFibreScore[bFibre];
        topCounts[bFibre] = 2;
        topScores[bFibre * keep + 0] = bestCollapseErr - otherFibresErr;
        topScores[bFibre * keep + 1] = runnerUpErr - otherFibresErr;
        for (int t = 0; t < rank; t++)
        {
            int pos = Width * t + 16 * bAxis + bFibre;
            topDelta[(bFibre * keep + 0) * rank + t] = (byte)Mod(bestCollapseCand[pos] - startX[pos], p);
            topDelta[(bFibre * keep + 1) * rank + t] = (byte)Mod(runnerUpCand[pos] - startX[pos], p);
        }

        var (yUng, errUng, _, _) = LiveState.PostProcessModeSystemTop(prepUnguarded, topDelta, topScores, topCounts, absorb: true);
        Assert.Equal(bestCollapseErr, errUng);
        Assert.True(LiveState.MinCrossFlatteningRank(yUng, p) < floorMinRk);

        var (yGrd, errGrd, _, feasGrd) = LiveState.PostProcessModeSystemTop(prepGuarded, topDelta, topScores, topCounts, absorb: true);
        Assert.True(feasGrd);
        Assert.True(LiveState.FullFeasible(yGrd, p));
        Assert.Equal(runnerUpErr, errGrd);
        Assert.Equal(CountFieldErrors(yGrd, p), errGrd);
        Assert.True(LiveState.MinCrossFlatteningRank(yGrd, p) >= floorMinRk);
        Assert.True(errGrd < startErr);

        // Verify Prime batch planning guards all six visits (UseAnchor, continuations, PerturbAnchor) of cycle % 8 == 1.
        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        int effPinnedErr = Math.Min(pinnedErr, pinnedFloor + 1);
        var lane = new LiveState.PrimeLane
        {
            Rank = rank,
            P = p,
            Origin = "test/floor",
            Best = pinned,
            Current = pinned,
            Errors = effPinnedErr,
            FeasibleBest = pinned,
            FeasibleErrors = effPinnedErr,
            FeasibleCrossFloor = pinnedFloor,
            FloorBest = floorBest,
            FloorBestErrors = Math.Min(floorErr, effPinnedErr + 12),
            FloorBestCrossFloor = 64 - floorMinRk,
            FloorBestMinCrossRank = floorMinRk,
            Visits = 6, // cycle = 1 -> cycle % 8 == 1
        };
        Assert.True(lane.HasActiveFloorEscape);
        state.PrimeLanes.Add(lane);

        for (int step = 0; step < 6; step++)
        {
            state.SetInFlightLanesForTest();
            state.PrimeDispatches = 1; // LowerCycle[1] == 45
            var planStep = state.ProbePrimeFloorGuardStepForTest(rank, 500 + step);
            Assert.True(planStep.FloorGuard);
            Assert.Equal(floorMinRk, planStep.MinCrossRankGuard);
            if (step == 0)
            {
                Assert.True(planStep.UseAnchor);
                Assert.True(planStep.Input.AsSpan().SequenceEqual(floorBest));
                lane.Current = floorBest.ToArray();
            }
            else if (step == 3)
            {
                Assert.True(planStep.PerturbAnchor);
                Assert.True(planStep.Input.AsSpan().SequenceEqual(floorBest));
            }
            else
            {
                Assert.True(planStep.IsContinuation);
            }
        }
    }

    /// <summary>
    /// Out-of-order stagedJoint readiness reports ready as soon as any later batch completes while an earlier
    /// task is still running, dequeues the completed batch without head-of-line blocking, and generates distinct monotonic stage seeds.
    /// </summary>
    [Fact]
    public void OutOfOrderJointStagingServesReadyBatchWithoutHeadOfLineBlockingAndAdvancesSeeds()
    {
        using var state = new LiveState();
        int s0 = state.NextJointStageSeed(campaignSeed: 20261231, slot: 1);
        int s1 = state.NextJointStageSeed(campaignSeed: 20261231, slot: 1);
        int s2 = state.NextJointStageSeed(campaignSeed: 20261231, slot: 1);
        int slot0Seed = state.NextJointStageSeed(campaignSeed: 20261231, slot: 0);
        Assert.NotEqual(s0, s1);
        Assert.NotEqual(s1, s2);
        Assert.NotEqual(s0, s2);
        Assert.NotEqual(s0, slot0Seed);

        var defect = new LiveDefect { LowerRankRotation = true };
        var blockedHead = new TaskCompletionSource();
        defect.StageSyntheticJointTaskForTest(slot: 1, rank: 46, seed: s0, blockedHead.Task);
        Assert.Equal(1, defect.StagedJointCount(1));
        Assert.True(defect.JointPreparing(1));

        var readySecond = new TaskCompletionSource();
        defect.StageSyntheticJointTaskForTest(slot: 1, rank: 46, seed: s1, readySecond.Task);
        Assert.Equal(2, defect.StagedJointCount(1));
        Assert.True(defect.JointPreparing(1));

        readySecond.SetResult();
        var swWait = Stopwatch.StartNew();
        while (defect.JointPreparing(1) && swWait.ElapsedMilliseconds < 1000)
            Thread.Sleep(5);
        Assert.False(defect.JointPreparing(1));

        var swConsume = Stopwatch.StartNew();
        _ = defect.ConsumeOrRunJointBatch(slot: 1, rank: 46, seed: 9999, batchSize: 1, trials: 16);
        swConsume.Stop();
        Assert.False(blockedHead.Task.IsCompleted);
        Assert.True(swConsume.ElapsedMilliseconds < 5000);
        Assert.Equal(1, defect.StagedJointCount(1));
        Assert.True(defect.JointPreparing(1));

        blockedHead.SetResult();
        defect.DrainStagedJoint();
        Assert.Equal(0, defect.StagedJointCount(1));
        Assert.False(defect.JointPreparing(1));
    }

    /// <summary>
    /// When two prepared Joint batches target the same PrimeLane from the same staged snapshot and commit
    /// in reverse order, champion retention, WidthAnchor window-stat resets, and scheduling counters remain consistent.
    /// </summary>
    [Fact]
    public void OutOfOrderJointStagingSameLaneReverseCommitUpdatesChampionsAndCountersConsistently()
    {
        const int rank = 46;
        const int p = 7;
        int[] strongCand = LoadFrontierCleanFixture(rank, p);
        int strongErr = CountFieldErrors(strongCand, p);
        Assert.True(LiveState.FullFeasible(strongCand, p));

        // Construct two progressively higher-error FullFeasible ancestors (midCand, baseParent) strictly dominated
        // by strongCand across every champion, CleanArchive, and Pareto objective (verified directly via !anyRec).
        static (int[] Cand, int Errors) PerturbDominatedFeasible(int[] superior, int superiorErr, int minTargetErr, int skipPos)
        {
            int[] work = superior.ToArray();
            for (int idx = 0; idx < work.Length; idx++)
            {
                if (idx == skipPos)
                    continue;
                int orig = work[idx];
                for (int dv = 1; dv < p; dv++)
                {
                    work[idx] = (orig + dv) % p;
                    if (!LiveState.FullFeasible(work, p))
                        continue;
                    int err = CountFieldErrors(work, p);
                    if (err < minTargetErr || err > LiveState.BlockErrorCeiling(rank))
                        continue;
                    var probe = new LiveState.PrimeLane
                    {
                        Rank = rank,
                        P = p,
                        Origin = "test/dom-probe",
                        Best = superior,
                        Current = superior,
                        Errors = superiorErr,
                    };
                    LiveState.UpdateFeasibleChampions(probe, superior, superiorErr, out _,
                        isRefresh: true, allowCrossPrimeTransfer: false);
                    LiveState.AcceptJointFeasible(probe, work, err, out bool anyRec);
                    if (!anyRec)
                        return (work.ToArray(), err);
                }
                work[idx] = orig;
            }
            throw new InvalidOperationException("Failed to construct dominated FullFeasible perturbation.");
        }

        var (midCand, midErr) = PerturbDominatedFeasible(strongCand, strongErr, strongErr + 2, skipPos: -1);
        int changedPos = Enumerable.Range(0, strongCand.Length).First(i => midCand[i] != strongCand[i]);
        var (baseParent, baseErr) = PerturbDominatedFeasible(midCand, midErr, midErr + 2, skipPos: changedPos);
        Assert.True(strongErr < midErr && midErr < baseErr);

        static LiveState.PrimeLane CreateSeededLane(int[] startFactors, int startErr)
        {
            var lane = new LiveState.PrimeLane
            {
                Rank = rank,
                P = p,
                Origin = "test/reverse-joint",
                Best = startFactors.ToArray(),
                Current = startFactors.ToArray(),
                Errors = startErr,
            };
            LiveState.UpdateFeasibleChampions(lane, startFactors.ToArray(), startErr, out _,
                isRefresh: true, allowCrossPrimeTransfer: false);
            lane.StagnantJointStreak = 3;
            return lane;
        }

        // Case 1: Batch 1 (staged first, midCand) is still preparing when Batch 2 (staged second, strongCand) finishes.
        // Batch 2 commits first and promotes strongCand; Batch 1 then commits second against the already-upgraded lane.
        {
            var lane = CreateSeededLane(baseParent, baseErr);
            var defect = new LiveDefect { LowerRankRotation = true };
            var holdFirst = new TaskCompletionSource();
            var holdSecond = new TaskCompletionSource();

            defect.StagePreparedLaneJointBatchForTest(
                slot: 1, rank: 46, seed: 101, lane, midCand,
                screenWidthIdx: 1, screenExcluded: true, screenViable: false, holdFirst.Task);
            defect.StagePreparedLaneJointBatchForTest(
                slot: 1, rank: 46, seed: 202, lane, strongCand,
                screenWidthIdx: 2, screenExcluded: false, screenViable: true, holdSecond.Task);
            Assert.Equal(2, defect.StagedJointCount(1));

            holdSecond.SetResult();
            var wait2 = Stopwatch.StartNew();
            while (defect.JointPreparing(1) && wait2.ElapsedMilliseconds < 2000)
                Thread.Sleep(5);
            Assert.False(defect.JointPreparing(1));

            _ = defect.ConsumeOrRunJointBatch(slot: 1, rank: 46, seed: 9001, batchSize: 1, trials: 16, feasibleLanes: [lane]);
            Assert.Equal(0, defect.JointTrialsRun);
            Assert.False(holdFirst.Task.IsCompleted);
            Assert.Equal(1, defect.StagedJointCount(1));
            Assert.Equal(strongErr, lane.FeasibleErrors);
            Assert.True(lane.FeasibleBest.AsSpan().SequenceEqual(strongCand));
            Assert.Equal(1, lane.FeasibleGains);
            Assert.Equal(1, defect.JointTried);
            Assert.Equal(1, defect.JointPrimeSelected);
            Assert.Equal(1, defect.RankJointJobs[rank - 40]);
            Assert.Equal(1, defect.JointParentErrorDrops);
            Assert.Equal(1, defect.JointRetainedArchiveGains);
            Assert.Equal(1, lane.JointVisits);
            Assert.Equal(1, lane.RecentJointVisits);
            Assert.Equal(1, lane.RecentJointGains);
            Assert.Equal(0, lane.StagnantJointStreak);
            Assert.All(lane.WidthTested, static w => Assert.Equal(0, w));

            // Release Batch 1 (midCand): beats its snapshot parent (baseParent) on JointParentErrorDrops,
            // skips committing its stale WidthAnchor screen onto strongCand, does not regress FeasibleBest,
            // and leaves StagnantJointStreak = 1 without crediting a dominated RetainedGain.
            holdFirst.SetResult();
            var wait1 = Stopwatch.StartNew();
            while (defect.JointPreparing(1) && wait1.ElapsedMilliseconds < 2000)
                Thread.Sleep(5);
            Assert.False(defect.JointPreparing(1));

            _ = defect.ConsumeOrRunJointBatch(slot: 1, rank: 46, seed: 9002, batchSize: 1, trials: 16, feasibleLanes: [lane]);
            Assert.Equal(0, defect.StagedJointCount(1));
            Assert.Equal(strongErr, lane.FeasibleErrors);
            Assert.True(lane.FeasibleBest.AsSpan().SequenceEqual(strongCand));
            Assert.Equal(1, lane.FeasibleGains);
            Assert.Equal(2, defect.JointTried);
            Assert.Equal(2, defect.JointPrimeSelected);
            Assert.Equal(2, defect.RankJointJobs[rank - 40]);
            Assert.Equal(2, defect.JointParentErrorDrops);
            Assert.Equal(2, defect.RankJointParentDrops[rank - 40]);
            Assert.Equal(1, defect.JointRetainedArchiveGains);
            Assert.Equal(1, defect.RankJointRetainedGains[rank - 40]);
            Assert.Equal(2, lane.JointVisits);
            Assert.Equal(2, lane.RecentJointVisits);
            Assert.Equal(1, lane.RecentJointGains);
            Assert.Equal(1, lane.StagnantJointStreak);
            Assert.All(lane.WidthTested, static w => Assert.Equal(0, w));
        }

        // Case 2: Batch 1 (staged first, strongCand) is blocked while Batch 2 (staged second, midCand) commits first.
        // Batch 2 advances baseParent -> midCand, and Batch 1 subsequently advances midCand -> strongCand.
        {
            var lane = CreateSeededLane(baseParent, baseErr);
            var defect = new LiveDefect { LowerRankRotation = true };
            var holdFirst = new TaskCompletionSource();
            var holdSecond = new TaskCompletionSource();

            defect.StagePreparedLaneJointBatchForTest(
                slot: 1, rank: 46, seed: 303, lane, strongCand,
                screenWidthIdx: 1, screenExcluded: true, screenViable: false, holdFirst.Task);
            defect.StagePreparedLaneJointBatchForTest(
                slot: 1, rank: 46, seed: 404, lane, midCand,
                screenWidthIdx: 2, screenExcluded: false, screenViable: true, holdSecond.Task);

            holdSecond.SetResult();
            var wait2 = Stopwatch.StartNew();
            while (defect.JointPreparing(1) && wait2.ElapsedMilliseconds < 2000)
                Thread.Sleep(5);
            _ = defect.ConsumeOrRunJointBatch(slot: 1, rank: 46, seed: 9003, batchSize: 1, trials: 16, feasibleLanes: [lane]);
            Assert.Equal(midErr, lane.FeasibleErrors);
            Assert.Equal(1, lane.FeasibleGains);

            holdFirst.SetResult();
            var wait1 = Stopwatch.StartNew();
            while (defect.JointPreparing(1) && wait1.ElapsedMilliseconds < 2000)
                Thread.Sleep(5);
            _ = defect.ConsumeOrRunJointBatch(slot: 1, rank: 46, seed: 9004, batchSize: 1, trials: 16, feasibleLanes: [lane]);
            Assert.Equal(0, defect.StagedJointCount(1));
            Assert.Equal(strongErr, lane.FeasibleErrors);
            Assert.True(lane.FeasibleBest.AsSpan().SequenceEqual(strongCand));
            Assert.Equal(2, lane.FeasibleGains);
            Assert.Equal(2, defect.JointTried);
            Assert.Equal(2, defect.JointPrimeSelected);
            Assert.Equal(2, defect.JointParentErrorDrops);
            Assert.Equal(2, defect.JointRetainedArchiveGains);
            Assert.Equal(2, lane.JointVisits);
            Assert.Equal(2, lane.RecentJointVisits);
            Assert.Equal(2, lane.RecentJointGains);
            Assert.Equal(0, lane.StagnantJointStreak);
            Assert.All(lane.WidthTested, static w => Assert.Equal(0, w));
        }
    }

    /// <summary>
    /// Background cross-prime transfer and clean-polish workers preserve and surface faulted tasks during both
    /// single-item null retirement and multi-item continuation replacement without losing completed sibling results.
    /// </summary>
    [Fact]
    public void BackgroundCrossPrimeWorkerPreservesAndSurfacesFaultedTaskAcrossNullAndReplacementDrain()
    {
        const int rank = 45;
        int[] src7 = LoadFrontierCleanFixture(rank, 7);
        int[] src11 = LoadFrontierCleanFixture(rank, 11);

        // Case 1: Single queued item throws -> finally sets crossTransferWorker = null,
        // HasPendingBackgroundCpuWork stays true, and final drain surfaces the original exception.
        {
            using var state = new LiveState { directory = "test-live-fault-null" };
            state.Allocation.Skip47 = true;
            var lane7 = new LiveState.PrimeLane
            {
                Rank = rank,
                P = 7,
                Origin = "test/fault-null",
                Best = src7,
                Current = src7,
                Errors = CountFieldErrors(src7, 7),
                CleanBest = src7,
                CleanBestErrors = CountFieldErrors(src7, 7),
            };
            state.PrimeLanes.Add(lane7);
            state.beforeCrossTransferItemForTest = static (pSrc, _) =>
                throw new InvalidOperationException($"Injected cross-prime fault on F_{pSrc}");

            state.ScheduleOrRunCrossPrimeCleanTransfer(lane7, src7);
            Assert.True(state.HasPendingBackgroundCpuWork());
            var ex = Assert.Throws<InvalidOperationException>(() => state.CollectPrimeWorkers(finish: true));
            Assert.Contains("Injected cross-prime fault on F_7", ex.Message, StringComparison.Ordinal);
            Assert.False(state.HasPendingBackgroundCpuWork());
        }

        // Case 2: First queued item throws while a second item is already waiting in crossTransferPending ->
        // finally spawns a replacement crossTransferWorker for the second item. Final drain must commit the
        // replacement worker's valid transfer batch AND surface the preserved original failure from the first task.
        {
            using var state = new LiveState { directory = "test-live-fault-replace" };
            state.Allocation.Skip47 = true;
            var lane7 = new LiveState.PrimeLane
            {
                Rank = rank,
                P = 7,
                Origin = "test/fault-first",
                Best = src7,
                Current = src7,
                Errors = CountFieldErrors(src7, 7),
                CleanBest = src7,
                CleanBestErrors = CountFieldErrors(src7, 7),
            };
            var lane11 = new LiveState.PrimeLane
            {
                Rank = rank,
                P = 11,
                Origin = "test/succeed-second",
                Best = src11,
                Current = src11,
                Errors = CountFieldErrors(src11, 11),
                CleanBest = src11,
                CleanBestErrors = CountFieldErrors(src11, 11),
            };
            state.PrimeLanes.Add(lane7);
            state.PrimeLanes.Add(lane11);

            using var firstEntered = new ManualResetEventSlim(false);
            using var allowFirstFault = new ManualResetEventSlim(false);
            state.beforeCrossTransferItemForTest = (pSrc, _) =>
            {
                if (pSrc == 7)
                {
                    firstEntered.Set();
                    allowFirstFault.Wait(TimeSpan.FromSeconds(5));
                    throw new InvalidOperationException("Injected first-item cross-prime failure");
                }
            };

            state.ScheduleOrRunCrossPrimeCleanTransfer(lane7, src7);
            Assert.True(firstEntered.Wait(TimeSpan.FromSeconds(5)));
            // Enqueue the second item while the first worker is mid-flight so finally spawns a replacement Task.
            state.ScheduleOrRunCrossPrimeCleanTransfer(lane11, src11);
            allowFirstFault.Set();

            var ex = Assert.Throws<InvalidOperationException>(() => state.CollectPrimeWorkers(finish: true));
            Assert.Contains("Injected first-item cross-prime failure", ex.Message, StringComparison.Ordinal);
            Assert.True(state.CrossPrimeTransfersTried > 0, "Expected replacement worker's sibling transfer batch to commit before surfacing fault.");
            Assert.False(state.HasPendingBackgroundCpuWork());
        }

        // Case 3: Clean CPU polish worker also preserves and surfaces faulted tasks across replacement drain.
        {
            using var state = new LiveState { directory = "test-live-polish-fault" };
            state.Allocation.Skip47 = true;
            var lane7 = new LiveState.PrimeLane
            {
                Rank = rank,
                P = 7,
                Origin = "test/polish-fault",
                Best = src7,
                Current = src7,
                Errors = CountFieldErrors(src7, 7),
                CleanBest = src7,
                CleanBestErrors = CountFieldErrors(src7, 7),
            };
            state.PrimeLanes.Add(lane7);
            state.beforeCleanPolishItemForTest = static (pSrc, _) =>
                throw new InvalidOperationException($"Injected clean-polish fault on F_{pSrc}");

            state.EnqueueCleanCpuPolish(lane7, src7, CountFieldErrors(src7, 7));
            var ex = Assert.Throws<InvalidOperationException>(() => state.CollectCleanCpuPolish(finish: true));
            Assert.Contains("Injected clean-polish fault on F_7", ex.Message, StringComparison.Ordinal);
            Assert.False(state.HasPendingBackgroundCpuWork());
        }
    }

    /// <summary>
    /// Fresh-checkout rank-gpu --live --skip-47 startup with empty starting Candidate populations
    /// succeeds cleanly without requiring local results/discovery-audit seed files or CUDA hardware.
    /// </summary>
    [Fact]
    public async Task ColdStartSkip47InitializeSucceedsWithEmptyPopulation()
    {
        var tempDir = Directory.CreateTempSubdirectory("matrixsearch-cold-init-");
        try
        {
            var info = new ProcessStartInfo(Environment.GetEnvironmentVariable("DOTNET_HOST_PATH") ?? "dotnet")
            {
                ArgumentList =
                {
                    typeof(RankGpu).Assembly.Location,
                    "rank-gpu",
                    "--live",
                    "--skip-47",
                    "--until-utc",
                    "2000-01-01T00:00:00Z",
                    "--output",
                    tempDir.FullName,
                },
                WorkingDirectory = FindRepoPath(""),
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            };
            using var process = Process.Start(info)!;
            var stdout = process.StandardOutput.ReadToEndAsync();
            var stderr = process.StandardError.ReadToEndAsync();
            await process.WaitForExitAsync().WaitAsync(TimeSpan.FromSeconds(90));
            string errText = await stderr;
            _ = await stdout;
            Assert.True(process.ExitCode == 0, $"Cold-start --live --skip-47 failed ({process.ExitCode}): {errText}");
            Assert.True(File.Exists(Path.Combine(tempDir.FullName, "checkpoint.json")));
            using var statusDoc = JsonDocument.Parse(await File.ReadAllBytesAsync(Path.Combine(tempDir.FullName, "status.json")));
            Assert.Equal("completed", statusDoc.RootElement.GetProperty("phase").GetString());
        }
        finally
        {
            tempDir.Delete(recursive: true);
        }
    }

    private static int[] BuildStrassenSquareMod(int prime)
    {
        int[] factors = new int[49 * Width];
        for (int i = 0; i < 7; i++)
            for (int j = 0; j < 7; j++)
                for (int a = 0; a < 3; a++)
                    for (int u = 0; u < 4; u++)
                        for (int v = 0; v < 4; v++)
                        {
                            int pos = (7 * i + j) * Width + a * 16 + (u / 2 * 2 + v / 2) * 4 + u % 2 * 2 + v % 2;
                            factors[pos] = Mod(LiveState.Strassen2x2Base[i][4 * a + u] * LiveState.Strassen2x2Base[j][4 * a + v], prime);
                        }
        return factors;
    }

    /// <summary>
    /// Verified proofs produced while draining pendingSigned or pendingPrime persist across CheckpointWriter
    /// serialization in PendingWorkerHits (with P = 0) and restore once without double-lifting.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CheckpointSaveAndRestorePreservesPendingSignedAndPrimeProofsExactlyOnce(bool viaSigned)
    {
        const int prime = 7;
        const int rank = 49;
        int[] factors = BuildStrassenSquareMod(prime);
        Assert.Equal(0, CountFieldErrors(factors, prime));

        var tempDir = Directory.CreateTempSubdirectory("matrixsearch-proof-persist-");
        try
        {
            var options = new Options(7, 0, 0, [46], null, Portfolio: true);
            using var live = new LiveState { directory = tempDir.FullName, Visits = [0, 7], liveLiftCeiling = rank + 1 };
            var lane = new LiveState.PrimeLane
            {
                Rank = 46,
                P = prime,
                Origin = "H2",
                Best = factors,
                Current = factors,
                Errors = 10,
            };

            if (viaSigned)
            {
                int[] tFactors = LiveState.TraceStart(46, prime, new Random(5), true);
                int tErr = CountFieldErrors(tFactors, prime);
                var tiedLane = new LiveState.PrimeLane
                {
                    Rank = 46,
                    P = prime,
                    Origin = "Split",
                    Best = tFactors,
                    Current = tFactors,
                    Errors = 1,
                };
                live.SignedLanes.Add(lane);
                live.TiedLanes.Add(tiedLane);
                var plan = live.PlanSignedJobsReadOnly(seed: 11, pairs: 1, signedTrials: 64, tiedTrials: 64);
                live.StageSyntheticPendingSignedForTest(plan, [(factors, 0, 0.5f), (tFactors, tErr, 0.5f)], processMs: 0.2);
            }
            else
            {
                live.PrimeLanes.Add(lane);
                _ = live.EnqueueOrFinishSyntheticPrimeForTest(slot: 1, lane, factors, candidateErrors: 0, enqueuePending: true);
            }

            string cpPath = Path.Combine(tempDir.FullName, "checkpoint.json");
            using (var writer = new CheckpointWriter(cpPath, 9))
                writer.Save(new Checkpoint(options, 10, [[]], 50, Live: live), final: false);

            Assert.Equal(1, live.Lifts);
            Assert.Single(live.Attempted);
            Assert.Single(live.PendingWorkerHits);
            Assert.Equal(0, live.PendingWorkerHits.Peek().P);

            using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(cpPath))!.Live!;
            Assert.Equal(1, restored.Lifts);
            Assert.Single(restored.Attempted);
            int[]? recoveredProof = restored.TakeWorkerProof(rank + 1);
            Assert.NotNull(recoveredProof);
            Assert.True(Exact(recoveredProof!));
            Assert.Null(restored.TakeWorkerProof(rank + 1));
            Assert.Equal(1, restored.Lifts);
        }
        finally
        {
            tempDir.Delete(recursive: true);
        }
    }

    /// <summary>
    /// TryExchangeDeadJointWindowByTuckerCore excludes strictNonlinearMask from incoming outside products,
    /// and TryPrepareJointJob preserves every surviving helper's locked axis by product ID across exchanges.
    /// </summary>
    [Fact]
    public void TuckerCoreExchangeExcludesStrictNonlinearProductsAndPreservesSurvivingHelperAxes()
    {
        const int p = 7;
        using (var doc48 = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json"))))
        {
            static int ParseMod(string s, int mod)
            {
                int slash = s.IndexOf('/');
                if (slash < 0)
                    return Mod(int.Parse(s), mod);
                int num = Mod(int.Parse(s.AsSpan(0, slash)), mod);
                int den = Mod(int.Parse(s.AsSpan(slash + 1)), mod);
                return num * Reciprocal(den, mod) % mod;
            }

            int[] base48 = doc48.RootElement.GetProperty("Terms").EnumerateArray()
                .SelectMany(t => new[] { "U", "V", "W" }.SelectMany(a =>
                    t.GetProperty(a).EnumerateArray().Select(s => ParseMod(s.GetString()!, p))))
                .ToArray();

            // (a) When {0, 1, 2} are damaged and product 2 is in strictNonlinearMask, product 2 is never swapped in:
            int[] damaged3 = base48.ToArray();
            for (int t = 0; t < 3; t++)
            {
                int pos = Array.FindIndex(damaged3, t * Width, 16, static v => v != 0);
                damaged3[pos] = Math.Max(1, (damaged3[pos] + 1) % p);
            }
            for (int t = 3; t < 48; t++)
            {
                int[] dead = [0, 1, t];
                if (LiveState.CheckJointWindow(damaged3, p, Array.ConvertAll(dead, static i => i * Width)) != LiveState.FlatVerdict.Dead)
                    continue;
                if (LiveState.TryExchangeDeadJointWindowByTuckerCore(damaged3, p, dead, 1UL << 2, new Random(99), out int[] swappedIds, out _))
                    Assert.DoesNotContain(2, swappedIds);
            }

            // (b) When {0, 1, 3} are damaged and product 2 is in strictNonlinearMask, Tucker exchange swaps t -> 3
            // while excluding masked product 2 and preserving surviving helper axes by product ID:
            int[] damaged013 = base48.ToArray();
            foreach (int t in new[] { 0, 1, 3 })
            {
                int pos = Array.FindIndex(damaged013, t * Width, 16, static v => v != 0);
                damaged013[pos] = Math.Max(1, (damaged013[pos] + 1) % p);
            }
            int positiveSwaps = 0;
            for (int t = 4; t < 48; t++)
            {
                int[] dead = [0, 1, t];
                if (LiveState.CheckJointWindow(damaged013, p, Array.ConvertAll(dead, static i => i * Width)) != LiveState.FlatVerdict.Dead)
                    continue;
                if (LiveState.TryExchangeDeadJointWindowByTuckerCore(damaged013, p, dead, 1UL << 2, new Random(99), out int[] swappedIds, out _))
                {
                    Assert.DoesNotContain(2, swappedIds);
                    Assert.Contains(3, swappedIds);
                    int[] preserved = LiveDefect.PreserveStrictHelperAxesOnExchange(
                        prevIds: dead, prevAxes: [2, 0, 1], nextIds: swappedIds, candidateAxes: [1, 1, 2], strictNonlinearMask: 1UL << 2);
                    for (int i = 0; i < swappedIds.Length; i++)
                    {
                        if (swappedIds[i] == 0)
                            Assert.Equal(2, preserved[i]);
                        else if (swappedIds[i] == 1)
                            Assert.Equal(0, preserved[i]);
                    }
                    positiveSwaps++;
                }
            }
            Assert.True(positiveSwaps > 0);
        }

        // Exact reproduction on Rank 42 F_7 ExactBlockBest (seed 26, cutTurn 1):
        using var controlsDoc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/checks/nonlinear-controls.json")));
        var r42F7Json = controlsDoc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == 42 && l.GetProperty("P").GetInt32() == 7 &&
                l.TryGetProperty("ExactBlockBest", out var eb) && eb.GetArrayLength() == 42 * Width);
        int[] baseX = r42F7Json.GetProperty("ExactBlockBest").Deserialize<int[]>()!;
        int baseErr = CountFieldErrors(baseX, p);
        var lane = new LiveState.PrimeLane
        {
            Rank = 42,
            P = p,
            Origin = "orbit/Split",
            Best = baseX,
            Current = baseX,
            Errors = baseErr,
            FeasibleBest = baseX,
            FeasibleErrors = baseErr,
        };

        var probe = LiveDefect.ProbeStrictNonlinearJointWindowForTest(lane, seed: 26, cutTurn: 1);
        Assert.True(probe.Alive);
        Assert.NotEqual(0UL, probe.StrictNonlinearMask);

        int[] ids = Array.ConvertAll(probe.Starts, static s => s / Width);
        Assert.DoesNotContain(9, ids);
        foreach (int id in ids)
            Assert.Equal(0UL, probe.StrictNonlinearMask & (1UL << id));

        // No single-coordinate pass-0 edit on any window column can break any witness cleared by the nonlinear step:
        Assert.NotNull(probe.MultiBaseWitnesses);
        int[] prepRes = FieldResidual(probe.X, p);
        var clearedWits = probe.MultiBaseWitnesses!
            .Where(w => Mod(w.Sum(c => c.Weight * prepRes[c.Cell]), p) == 0)
            .ToArray();
        Assert.NotEmpty(clearedWits);
        int[] scratch = probe.X.ToArray();
        for (int i = 0; i < ids.Length; i++)
        {
            for (int c = 0; c < 16; c++)
            {
                int pos = probe.Starts[i] + 16 * probe.Axes[i] + c;
                int orig = scratch[pos];
                for (int d = 1; d < p; d++)
                {
                    scratch[pos] = (orig + d) % p;
                    int[] r = FieldResidual(scratch, p);
                    foreach (var w in clearedWits)
                        Assert.Equal(0, Mod(w.Sum(k => k.Weight * r[k.Cell]), p));
                }
                scratch[pos] = orig;
            }
        }

        // Also test unperturbed turn = 13 so non-editable legs relative to baseX are verified directly:
        var p13 = LiveDefect.ProbeStrictNonlinearJointWindowForTest(lane, seed: 1, cutTurn: 13);
        Assert.True(p13.Alive);
        Assert.False(p13.Perturb);
        if (p13.StrictNonlinearMask != 0UL && !p13.ExactSeededFirstPassViable)
        {
            int[] ids13 = Array.ConvertAll(p13.Starts, static s => s / Width);
            foreach (int id in ids13)
                Assert.Equal(0UL, p13.StrictNonlinearMask & (1UL << id));
            for (int i = 0; i < ids13.Length; i++)
            {
                for (int a = 0; a < 3; a++)
                {
                    if (a == p13.Axes[i])
                        continue;
                    int off = p13.Starts[i] + 16 * a;
                    Assert.True(baseX.AsSpan(off, 16).SequenceEqual(p13.X.AsSpan(off, 16)),
                        $"Helper product {ids13[i]} had non-editable axis {a} mutated while pass-0 free axis is {p13.Axes[i]}");
                }
            }
        }
    }

    /// <summary>
    /// Staged Prime batches reserve PendingBurst visits across consecutive StagePrimeBatch calls and revalidate
    /// both Burst/FinishBurst flags and stale Current inputs before launch.
    /// </summary>
    [Fact]
    public void PrimeBatchStagingReservesBurstVisitsAndRevalidatesStaleBurstBeforeLaunch()
    {
        // Case 1: 15 lanes per rank (105 total), one R46 lane with PendingBurst = 1 -> Stage 2 diverts to idle lanes.
        {
            using var state = new LiveState();
            state.Allocation.Skip47 = true;
            for (int r = 40; r <= 46; r++)
            {
                for (int i = 0; i < 15; i++)
                {
                    int[] terms = LiveState.TraceStart(r, 7, new Random(i + r * 100), true);
                    state.PrimeLanes.Add(new LiveState.PrimeLane
                    {
                        Rank = r,
                        P = 7,
                        Origin = $"control/{i}",
                        Best = terms,
                        Current = terms,
                        Errors = CountFieldErrors(terms, 7),
                        Visits = 0,
                        BaselinePrimeVisits = 0,
                    });
                }
            }
            var burst = state.PrimeLanes.First(l => l.Rank == 46);
            burst.PendingBurst = 1;
            burst.Visits = 10;
            burst.BaselinePrimeVisits = 8;

            state.StagePrimeBatch(slot: 1, rank: 46, seed: 153, batchCount: 16, trials: 64, maxDepth: 2);
            state.StagePrimeBatch(slot: 1, rank: 46, seed: 154, batchCount: 16, trials: 64, maxDepth: 2);

            var stage1 = state.DequeueAndValidateStagedPrimeForTest(slot: 1);
            var hit1 = stage1.Single(s => ReferenceEquals(s.Lane, burst));
            Assert.True(hit1.Burst);
            Assert.True(hit1.FinishBurst);
            Assert.Equal(10, hit1.Visit);

            burst.PendingBurst--;
            burst.Visits++;
            burst.Current = LiveState.TraceStart(46, 7, new Random(99), true);

            var stage2 = state.DequeueAndValidateStagedPrimeForTest(slot: 1);
            Assert.DoesNotContain(stage2, s => ReferenceEquals(s.Lane, burst));
        }

        // Case 2: Single lane forced into two staged batches at PendingBurst = 1 (Stage 2 avoids double FinishBurst
        // and anchors cleanly without stale continuation), and at PendingBurst = 2 where external drain drops
        // PendingBurst to 0 before Stage 2 launches (pre-launch validation clears Burst/FinishBurst and refreshes Input).
        {
            using var state = new LiveState();
            state.Allocation.Skip47 = true;
            int[] x0 = LiveState.TraceStart(46, 7, new Random(17), true);
            var onlyLane = new LiveState.PrimeLane
            {
                Rank = 46,
                P = 7,
                Origin = "control/only",
                Best = x0,
                Current = x0,
                Errors = CountFieldErrors(x0, 7),
                PendingBurst = 1,
                Visits = 10,
                BaselinePrimeVisits = 8,
            };
            state.PrimeLanes.Add(onlyLane);

            state.StagePrimeBatch(slot: 1, rank: 46, seed: 153, batchCount: 1, trials: 64, maxDepth: 2);
            state.StagePrimeBatch(slot: 1, rank: 46, seed: 154, batchCount: 1, trials: 64, maxDepth: 2);

            var s1 = state.DequeueAndValidateStagedPrimeForTest(slot: 1)[0];
            Assert.True(s1.Burst);
            Assert.True(s1.FinishBurst);
            Assert.Equal(10, s1.Visit);

            int[] x1 = LiveState.TraceStart(46, 7, new Random(99), true);
            onlyLane.PendingBurst = 0;
            onlyLane.Visits = 11;
            onlyLane.Current = x1;

            var s2 = state.DequeueAndValidateStagedPrimeForTest(slot: 1)[0];
            Assert.False(s2.Burst);
            Assert.False(s2.FinishBurst);
            Assert.Equal(11, s2.Visit);

            // Now stage with PendingBurst = 2 so Stage 2 is planned as Burst = true, FinishBurst = true,
            // then simulate PendingBurst reaching 0 and Current moving to x2 before Stage 2 launches:
            onlyLane.PendingBurst = 2;
            state.StagePrimeBatch(slot: 1, rank: 46, seed: 155, batchCount: 1, trials: 64, maxDepth: 2);
            state.StagePrimeBatch(slot: 1, rank: 46, seed: 156, batchCount: 1, trials: 64, maxDepth: 2);
            _ = state.DequeueAndValidateStagedPrimeForTest(slot: 1);

            int[] x2 = LiveState.TraceStart(46, 7, new Random(123), true);
            onlyLane.PendingBurst = 0;
            onlyLane.Visits = 13;
            onlyLane.Current = x2;

            var s2Revalidated = state.DequeueAndValidateStagedPrimeForTest(slot: 1)[0];
            Assert.False(s2Revalidated.Burst);
            Assert.False(s2Revalidated.FinishBurst);
            Assert.Same(x2, s2Revalidated.Input);
        }
    }

    /// <summary>
    /// Live CleanBest promotion evaluates newly eligible Pareto/champion records for CleanAlt identically to
    /// checkpoint restoration, and background Prime slot gating reconsiders post-promotion CleanAlt eligibility at commit.
    /// </summary>
    [Fact]
    public void CleanArchivePromotionAndBackgroundPrimeCommitMatchDirectAndRestoredSelection()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/clean_lower40_45.json")));
        int[] d = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == 7)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;

        static int[] Rescale(int[] x, int index)
        {
            int[] y = x.ToArray();
            for (int i = 0; i < 32; i++)
                y[48 * index + i] = x[48 * index + i] * (i < 16 ? 2 : 4) % 7;
            return y;
        }

        int[] a = Rescale(d, 13);
        int[] b = Rescale(a, 7);
        int[] c = d.ToArray();
        Array.Copy(d, 48, c, 0, 9 * 48);
        Array.Copy(d, 0, c, 9 * 48, 48);
        c[1] = 2;

        LiveState.PrimeLane CreateLane() => new()
        {
            Rank = 46,
            P = 7,
            Best = d,
            Current = d,
            Errors = CountFieldErrors(d, 7),
        };
        static void Offer(LiveState.PrimeLane l, int[] x) =>
            LiveState.UpdateFeasibleChampions(l, x, CountFieldErrors(x, 7), out _, allowCrossPrimeTransfer: false);

        // Part 1: Live promotion A -> D must immediately select 39-error Pareto point B for CleanAlt over 55-error C.
        var promoLane = CreateLane();
        foreach (int[] f in new[] { a, b, c, d })
            Offer(promoLane, f);
        Assert.True(promoLane.CleanBest.AsSpan().SequenceEqual(d));
        Assert.Equal(CountFieldErrors(b, 7), promoLane.CleanAltErrors);
        Assert.True(promoLane.CleanAlt.AsSpan().SequenceEqual(b));

        int[] liveAlt = promoLane.CleanAlt.ToArray();
        LiveState.RevalidateCleanAlt(promoLane);
        Assert.True(promoLane.CleanAlt.AsSpan().SequenceEqual(liveAlt));

        // Part 2: Background ProcessPrimeSlots skips BuildPrecomputedCleanInfo when Y is at Hamming distance 14 < 24
        // from A, and FinishPrimeBatch reconsiders Y after intervening promotion to D (distance 25 >= 24) and admits Y.
        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        var bgLane = CreateLane();
        state.PrimeLanes.Add(bgLane);
        int[] s = a.ToArray();
        s[46] = 1;
        int[] y = b.ToArray();
        y[0] = 1;
        int yErr = CountFieldErrors(y, 7);
        Offer(bgLane, a);
        Offer(bgLane, s);

        int[] yRes = FieldResidual(y, 7);
        var ySub = LiveState.Evaluate216(y, 7, null, yRes);
        Assert.False(LiveState.MayEnterProtectedCleanArchive(bgLane, y, yErr, yRes, in ySub));
        Assert.False(LiveState.MayImproveAnyChampionOrPareto(bgLane, in ySub, yErr));

        // Construct a higher-error FullFeasible axis-0 parent startX so PostProcessModeSystemTop descends startX -> y.
        int[] startX = y.ToArray();
        bool foundStart = false;
        for (int t = 0; t < 46 && !foundStart; t++)
        {
            for (int f = 0; f < 16 && !foundStart; f++)
            {
                int pos = Width * t + f;
                int orig = startX[pos];
                for (int dv = 1; dv < 7; dv++)
                {
                    startX[pos] = (orig + dv) % 7;
                    if (CountFieldErrors(startX, 7) > yErr && LiveState.FullFeasible(startX, 7))
                    {
                        foundStart = true;
                        break;
                    }
                }
                if (!foundStart)
                    startX[pos] = orig;
            }
        }
        Assert.True(foundStart);

        bool skippedPrecompute = state.ProbeBackgroundPrimeSlotThenCommitForTest(
            bgLane, startX: startX, candidateY: y, beforeCommit: () => Offer(bgLane, d));
        Assert.True(skippedPrecompute);
        Assert.Equal(yErr, bgLane.CleanAltErrors);
        Assert.True(bgLane.CleanAlt.AsSpan().SequenceEqual(y));
    }

    /// <summary>
    /// Cross-flattening nullspace pair enumeration visits 100% of LeftRowMask x RightColMask cells across every
    /// bottleneck mode of all shipped frontier fixtures (including R40 F11 = 936, R41 F7 = 1056, R45 F13 = 1312).
    /// </summary>
    [Fact]
    public void CrossFlatteningNullspaceEnumerationTraversesEveryCellAcrossAllFrontierFixtures()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/lower_frontier40_46.json")));
        int checkedBottlenecks = 0;
        foreach (var lane in doc.RootElement.GetProperty("FrontierLanes").EnumerateArray())
        {
            int p = lane.GetProperty("P").GetInt32();
            foreach (string prop in new[] { "CleanBest", "FeasibleBest", "ExactBlockBest" })
            {
                if (!lane.TryGetProperty(prop, out var xJson) || xJson.ValueKind != JsonValueKind.Array || xJson.GetArrayLength() == 0)
                    continue;
                int[] x = xJson.Deserialize<int[]>()!;
                int[] res = FieldResidual(x, p);
                int[] rk = new int[3];
                ulong[] left = new ulong[3], right = new ulong[3];
                LiveState.ComputeCrossFlatteningNullspaceMasks(x, p, res, rk, left, right);
                int minRk = rk.Min();
                for (int a = 0; a < 3; a++)
                {
                    if (rk[a] == 64 || rk[a] != minRk)
                        continue;
                    int rows = System.Numerics.BitOperations.PopCount(left[a]);
                    int cols = System.Numerics.BitOperations.PopCount(right[a]);
                    Assert.True(rows > 0 && cols > 0);
                    var visited = new HashSet<(int, int)>(rows * cols);
                    for (int s = 0; s < rows * cols; s++)
                        visited.Add(LiveState.CrossNullspacePairIndices(s, rows, cols, rows / 2, cols / 3));
                    Assert.Equal(rows * cols, visited.Count);
                    checkedBottlenecks++;
                }
            }
        }
        Assert.True(checkedBottlenecks >= 20);
    }

    /// <summary>
    /// Checkpoint drainage via CollectPrimeWorkers(finish: true, drainBackgroundCpu: false) flushes pendingPrime
    /// rewards into Allocation.Signal[7] and Allocation.LifetimeReward[7] identically to normal scheduling.
    /// </summary>
    [Fact]
    public void CheckpointDrainageFlushesPendingPrimeRewardsIdenticallyToNormalScheduling()
    {
        int[] x = LiveState.TraceStart(46, 13, new Random(73), true);
        int errors = CountFieldErrors(x, 13);

        double RunArm(bool viaCheckpointDrain)
        {
            using var state = new LiveState();
            var lane = new LiveState.PrimeLane { Rank = 46, P = 13, Current = x, Errors = 4097 };
            state.PrimeLanes.Add(lane);
            if (viaCheckpointDrain)
            {
                _ = state.EnqueueOrFinishSyntheticPrimeForTest(slot: 1, lane, x, errors, enqueuePending: true);
                state.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false);
            }
            else
            {
                var (_, ms, rew) = state.EnqueueOrFinishSyntheticPrimeForTest(slot: 1, lane, x, errors, enqueuePending: false);
                state.Allocation.Charge(7, ms, ms, rew);
            }
            Assert.Equal(errors, lane.Errors);
            Assert.Equal(1, lane.Gains);
            Assert.Equal(state.Allocation.LifetimeReward[7], state.Allocation.Signal[7], precision: 12);
            return state.Allocation.LifetimeReward[7];
        }

        double normalReward = RunArm(viaCheckpointDrain: false);
        double drainedReward = RunArm(viaCheckpointDrain: true);
        Assert.True(normalReward > 3.5);
        Assert.Equal(normalReward, drainedReward, precision: 12);
    }

    /// <summary>
    /// HomogeneousQuotient.ReduceSparseColumn and ScoreRemainder agree identically with full Check reductions,
    /// and the full-cokernel minimum-spill second-leg solver keeps CleanBest cokernel violations below parent NormalWeight.
    /// </summary>
    [Fact]
    public void FullCokernelMinimumSpillSolverMatchesQuotientCheckAndReducesCokernelViolations()
    {
        const int rank = 44;
        const int p = 7;
        int[] baseX = LoadCleanFixture(rank, p);
        int[] baseRes = FieldResidual(baseX, p);
        var mw = LiveState.GetMultiWitnessObstructionBasis(baseX, p, maxWitnesses: 20, baseRes);
        Assert.True(mw.NormalWeight > 0);

        var quotient = LiveState.ParentReduction(mw, baseX, baseRes);
        byte[] baseRem = new byte[4096];
        quotient.ReduceToRemainder(baseRes, baseRem);
        Assert.Equal(quotient.Check(baseRes), quotient.ScoreRemainder(baseRem));

        // Test sparse column linearity: Reduce(baseRes - v * col) == baseRem - v * ReduceSparseColumn(col) (mod p).
        ushort[] rawCol =
        [
            (ushort)((17 << 4) | 3),
            (ushort)((513 << 4) | 5),
            (ushort)((2099 << 4) | 2),
        ];
        byte[] scratch = new byte[4096];
        ushort[] qOut = new ushort[4096];
        int qLen = quotient.ReduceSparseColumn(rawCol, scratch, qOut);

        const int coeff = 4;
        int[] shiftedRes = baseRes.ToArray();
        foreach (ushort pk in rawCol)
            shiftedRes[pk >> 4] = Mod(shiftedRes[pk >> 4] - coeff * (pk & 15), p);

        byte[] combRem = baseRem.ToArray();
        for (int i = 0; i < qLen; i++)
        {
            ushort pk = qOut[i];
            int cell = pk >> 4;
            combRem[cell] = (byte)Mod(combRem[cell] - coeff * (pk & 15), p);
        }
        Assert.Equal(quotient.Check(shiftedRes), quotient.ScoreRemainder(combRem));

        int minViol = int.MaxValue;
        int okCount = 0;
        for (int s = 0; s < 4; s++)
        {
            bool ok = LiveState.TryMultiProductNonlinearRepair(
                baseX, p, null, ReadOnlySpan<int>.Empty, new Random(20261231 + 31 * s),
                out int[] escaped, out ulong nlMask, out _, out _,
                out _, out _, out _, out _, out _, out var cov,
                strictSingleLegHelpers: true, allowPartialCover: false);
            if (!ok)
                continue;
            okCount++;
            Assert.NotEqual(0UL, nlMask);
            Assert.True(LiveState.FullFeasible(escaped, p));
            var sub = LiveState.Evaluate216(escaped, p, null);
            Assert.Equal(0, sub.DeficientBlocks);
            Assert.Equal(0, sub.SpanDeficientBlocks);
            Assert.Equal(0, sub.PairedDeficientBlocks);
            Assert.Equal(0, sub.LocalRankSumDeficientBlocks);
            minViol = Math.Min(minViol, cov.FullCheck.Violations);
        }
        Assert.True(okCount >= 3);
        Assert.True(minViol < mw.NormalWeight,
            $"Expected full-cokernel min-spill solver to reduce violations below parent NormalWeight ({mw.NormalWeight}), got {minViol}");
    }

    private static int[] LoadFrontierCleanFixture(int rank, int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/lower_frontier40_46.json")));
        var laneJson = doc.RootElement.GetProperty("FrontierLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p);
        return laneJson.GetProperty("CleanBest").Deserialize<int[]>()!;
    }

    /// <summary>
    /// ParetoRepairBoundCap = 22 preserves insertion-order independence on 9-axis ties and high-bound points,
    /// protects RefreshLaneDualFrameMetrics from misreading clamped bounds as RepairBest, and memoizes exact bounds.
    /// </summary>
    [Fact]
    public void ParetoRepairBoundCapPreservesOrderIndependenceRefreshAccuracyAndMemoization()
    {
        Assert.Equal(21, LiveState.MaxParetoUsefulRepairBound);
        Assert.Equal(22, LiveState.ParetoRepairBoundCap);

        const int rank = 45;
        const int p = 7;
        int[] baseX = LoadFrontierCleanFixture(rank, p);
        int baseErr = CountFieldErrors(baseX, p);
        Assert.True(baseErr <= LiveState.CrossErrorCeiling(rank));
        int[] altX = baseX.ToArray();
        // Scale leg 0 by 2 and leg 1 by inv(2) = 4 mod 7 on product 0: identical tensor, distinct Factors!
        for (int c = 0; c < 16; c++)
        {
            altX[c] = altX[c] * 2 % p;
            altX[16 + c] = altX[16 + c] * 4 % p;
        }
        Assert.False(baseX.AsSpan().SequenceEqual(altX));
        Assert.Equal(baseErr, CountFieldErrors(altX, p));

        static List<int[]> BuildFrontierOrder(int[] first, int? firstRep, int[] second, int? secondRep)
        {
            var lane = new LiveState.PrimeLane
            {
                Rank = rank,
                P = p,
                Origin = "test/pareto-order",
                Best = first,
                Current = first,
                Errors = CountFieldErrors(first, p),
            };
            LiveState.UpdateFeasibleChampions(lane, first, CountFieldErrors(first, p), out _,
                precomputedRepBound: firstRep, allowCrossPrimeTransfer: false);
            LiveState.UpdateFeasibleChampions(lane, second, CountFieldErrors(second, p), out _,
                precomputedRepBound: secondRep, allowCrossPrimeTransfer: false);
            return lane.ParetoFrontier.Select(pt => pt.Factors).ToList();
        }

        // Case 1: 9-axis tie with one exact bound < 22 (18) and one > 18 (19) -> winner must be the 18-bound point in both orders.
        var order18First = BuildFrontierOrder(baseX, 18, altX, 19);
        var order19First = BuildFrontierOrder(altX, 19, baseX, 18);
        Assert.Single(order18First);
        Assert.Single(order19First);
        Assert.True(order18First[0].AsSpan().SequenceEqual(baseX));
        Assert.True(order19First[0].AsSpan().SequenceEqual(baseX));

        // Case 2: 9-axis tie where both bounds are >= 22 (24 vs 27) -> both clamp to 22 and tie-break identically by Factors.
        var order24First = BuildFrontierOrder(baseX, 24, altX, 27);
        var order27First = BuildFrontierOrder(altX, 27, baseX, 24);
        Assert.Single(order24First);
        Assert.Single(order27First);
        Assert.True(order24First[0].AsSpan().SequenceEqual(order27First[0]));

        // Case 3: RefreshLaneDualFrameMetrics must recompute rather than trust a clamped ParetoPoint.RepairBound == 22.
        var (lowCand, lowErr) = LoadFrontierFeasibleFixture(46, 11);
        Assert.True(lowErr <= LiveState.RepairErrorCeiling(46));
        int trueLowRep = LiveState.MinReplacementBound(lowCand, 11);
        Assert.True(trueLowRep < LiveState.ParetoRepairBoundCap);
        using var state = new LiveState();
        var refreshLane = new LiveState.PrimeLane
        {
            Rank = 46,
            P = 11,
            Origin = "test/refresh",
            Best = lowCand,
            Current = lowCand,
            Errors = lowErr,
        };
        refreshLane.ParetoFrontier.Add(new(lowCand, lowErr, 56, LiveState.ParetoRepairBoundCap, 0, 0, lowErr));
        state.PrimeLanes.Add(refreshLane);
        state.RefreshLaneDualFrameMetrics(refreshLane);
        Assert.Equal(trueLowRep, refreshLane.MinRepairBound);
        Assert.Equal(trueLowRep, refreshLane.ParetoFrontier[0].RepairBound);

        // Case 4: 128-bit replacement-bound memoization skips unsettled 0-ms evaluations, hits on settled evaluations,
        // and escalates cleanly when maxUseful rises.
        int[] res = FieldResidual(baseX, p);
        var sub = LiveState.Evaluate216(baseX, p, null, res);
        int cfMin = LiveState.CrossFlatteningRanks(baseX, p, res).Min();
        int bLow = LiveState.MinReplacementBoundBounded(baseX, p, res, cfMin, maxUsefulBound: 10,
            basisInv48: null, precomputedSub216: sub, flatInlineBudgetMs: 250.0, screenMaxSets: 61);
        long hitsBefore = Interlocked.Read(ref LiveState.RepBoundCacheHits);
        int bLowCached = LiveState.MinReplacementBoundBounded(baseX, p, res, cfMin, maxUsefulBound: 10,
            basisInv48: null, precomputedSub216: sub, flatInlineBudgetMs: 250.0, screenMaxSets: 61);
        long hitsAfter = Interlocked.Read(ref LiveState.RepBoundCacheHits);
        Assert.Equal(bLow, bLowCached);
        Assert.True(hitsAfter > hitsBefore);

        int bHigh = LiveState.MinReplacementBoundBounded(baseX, p, res, cfMin, maxUsefulBound: 21,
            basisInv48: null, precomputedSub216: sub, flatInlineBudgetMs: 250.0, screenMaxSets: 61);
        Assert.True(bHigh >= bLow);
    }

    /// <summary>An exact Joint slot survives a failing concurrent Prime launch and checkpoint reload.</summary>
    [Fact]
    public void JointReplayQueuesCompletedEndpointWhenOverlappedPrimeFails()
    {
        const int p = 13;
        using var owner = new LiveState();
        var parent = LiveState.TraceStart(46, p, new Random(12), true);
        int errors = CountFieldErrors(parent, p);
        var lane = new LiveState.PrimeLane
        {
            Rank = 46,
            P = p,
            Origin = "test/overlap",
            Best = parent,
            Current = parent,
            Errors = errors,
            FeasibleBest = parent,
            FeasibleErrors = errors
        };
        owner.Defect.StagePreparedLaneJointBatchForTest(1, 46, 19, lane, parent, 0, false, true, Task.CompletedTask);

        // A known rank-48 control supplies the exact slot independently of the search rank.
        var (exact, _) = BuildExactRank48And49ControlsMod13();
        var replay = new TaskCompletionSource();
        var pending = new JointAsyncPending(1, 0) { Work = replay.Task };
        var launchError = new InvalidOperationException("Prime launch failed");
        Assert.Same(launchError, Assert.Throws<InvalidOperationException>(() =>
            owner.Defect.CompleteStagedReplayForTest(1, pending, owner, () =>
            {
                pending.Results[0] = (exact, 0, 0);
                replay.SetResult();
                throw launchError;
            })));

        var options = new Options(7, 0, 0, [46], null, Portfolio: true);
        byte[] data = JsonSerializer.SerializeToUtf8Bytes(new Checkpoint(options, 1, [[]], 50, Live: owner));
        using var restored = JsonSerializer.Deserialize<Checkpoint>(data)!.Live!;
        var hit = Assert.Single(restored.PendingWorkerHits);
        Assert.Equal(p, hit.P);
        Assert.Equal(exact, hit.Factors);
        Assert.Equal(0, CountFieldErrors(hit.Factors, p));
    }

    private static (int[] X48, int[] X49) BuildExactRank48And49ControlsMod13()
    {
        const int p = 13;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        static int ParseMod13(string s)
        {
            string[] parts = s.Split('/');
            return Mod(int.Parse(parts[0]) * (parts.Length == 2 ? Reciprocal(int.Parse(parts[1]), p) : 1), p);
        }

        int[] x48 = doc.RootElement.GetProperty("Terms").EnumerateArray()
            .SelectMany(t => new[] { "U", "V", "W" }.SelectMany(a => t.GetProperty(a).EnumerateArray().Select(s => ParseMod13(s.GetString()!))))
            .ToArray();
        int[] x49 = new int[49 * Width];
        for (int i = 0; i < 7; i++)
        {
            for (int j = 0; j < 7; j++)
            {
                for (int a = 0; a < 3; a++)
                {
                    for (int u = 0; u < 4; u++)
                    {
                        for (int v = 0; v < 4; v++)
                        {
                            int pos = (7 * i + j) * Width + a * 16 + (u / 2 * 2 + v / 2) * 4 + u % 2 * 2 + v % 2;
                            x49[pos] = Mod(LiveState.Strassen2x2Base[i][4 * a + u] * LiveState.Strassen2x2Base[j][4 * a + v], p);
                        }
                    }
                }
            }
        }
        return (x48, x49);
    }

    /// <summary>
    /// Signed, Tied, and Prime batches with multiple successful lifts retain every verified proof across
    /// checkpoint serialization and deliver the lowest-rank proof first regardless of slot order.
    /// </summary>
    [Fact]
    public void MultiLiftBatchesRetainAllVerifiedProofsAndDeliverLowestRankFirstInBothOrders()
    {
        const int p = 13;
        var (x48, x49) = BuildExactRank48And49ControlsMod13();
        int[] filler = LiveState.TraceStart(46, p, new Random(5), true);
        int fillerErr = CountFieldErrors(filler, p);
        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-multilift-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var op = new Options(7, 0, 0, [46], null, Portfolio: true);
            foreach (bool rank49First in new[] { true, false })
            {
                int[] first = rank49First ? x49 : x48;
                int[] second = rank49First ? x48 : x49;

                // 1. Signed + Signed and Signed + Tied batches persisted through CheckpointWriter.Save:
                foreach (bool useTiedSlot in new[] { false, true })
                {
                    using var live = new LiveState { Visits = [0, 7], liveLiftCeiling = 50 };
                    live.SignedLanes.Add(new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = first, Current = first, Errors = 10 });
                    live.SignedLanes.Add(new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H8", Best = second, Current = second, Errors = 10 });
                    live.TiedLanes.Add(new LiveState.PrimeLane { Rank = 46, P = p, Origin = "Split", Best = filler, Current = filler, Errors = 10 });
                    live.TiedLanes.Add(new LiveState.PrimeLane { Rank = 46, P = p, Origin = "Skew", Best = filler, Current = filler, Errors = 10 });

                    var plan = live.PlanSignedJobsReadOnly(11, useTiedSlot ? 1 : 2, 64, 64);
                    (int[] X, int Errors, float Ms)[] results = useTiedSlot
                        ? [(first, 0, 0.5f), (second, 0, 0.5f)]
                        : [(first, 0, 0.5f), (filler, fillerErr, 0.5f), (second, 0, 0.5f), (filler, fillerErr, 0.5f)];
                    live.StageSyntheticPendingSignedForTest(plan, results, processMs: 0.2);

                    string ckptPath = Path.Combine(tempDir, $"signed-{rank49First}-{useTiedSlot}.json");
                    using (var writer = new CheckpointWriter(ckptPath, initialRound: 9))
                        writer.Save(new Checkpoint(op, 10, [[]], 50, Live: live), final: false);

                    using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckptPath))!.Live!;
                    Assert.Equal(2, restored.Lifts);
                    Assert.Equal(2, restored.Attempted.Length);
                    Assert.Equal(2, restored.PendingWorkerHits.Count);

                    int[]? delivered1 = restored.TakeWorkerProof(50);
                    int[]? delivered2 = restored.TakeWorkerProof(50);
                    Assert.NotNull(delivered1);
                    Assert.NotNull(delivered2);
                    Assert.Equal(48 * Width, delivered1.Length);
                    Assert.Equal(49 * Width, delivered2.Length);
                    Assert.True(Exact(delivered1));
                    Assert.True(Exact(delivered2));
                    Assert.Null(restored.TakeWorkerProof(50));

                    // Re-offering an already attempted endpoint after checkpoint restore does not duplicate delivery.
                    restored.PendingWorkerHits.Enqueue(new(p, x48));
                    Assert.Null(restored.TakeWorkerProof(50));
                }

                // 2. Multi-slot Prime batch (both queued checkpoint drain and direct FinishPrimeBatch):
                foreach (bool viaCheckpoint in new[] { true, false })
                {
                    using var live = new LiveState { Visits = [0, 7], liveLiftCeiling = 50 };
                    var lane1 = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "orbit/A", Best = filler, Current = filler, Errors = fillerErr };
                    var lane2 = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "orbit/B", Best = filler, Current = filler, Errors = fillerErr };
                    live.PrimeLanes.AddRange([lane1, lane2]);
                    var (directHit, _, _) = live.EnqueueOrFinishSyntheticMultiPrimeForTest(
                        slot: 1,
                        [(lane1, first, 0), (lane2, second, 0)],
                        enqueuePending: viaCheckpoint);

                    if (viaCheckpoint)
                    {
                        using var frozen = live.Freeze();
                        Assert.Equal(2, frozen.Lifts);
                        Assert.Equal(2, frozen.Attempted.Length);
                        Assert.Equal(2, frozen.PendingWorkerHits.Count);
                        int[]? p1 = frozen.TakeWorkerProof(50);
                        int[]? p2 = frozen.TakeWorkerProof(50);
                        Assert.NotNull(p1);
                        Assert.NotNull(p2);
                        Assert.Equal(48 * Width, p1.Length);
                        Assert.Equal(49 * Width, p2.Length);
                        Assert.True(Exact(p1));
                        Assert.True(Exact(p2));
                    }
                    else
                    {
                        Assert.NotNull(directHit);
                        Assert.Equal(48 * Width, directHit.Length);
                        Assert.True(Exact(directHit));
                        int[]? p2 = live.TakeWorkerProof(50);
                        Assert.NotNull(p2);
                        Assert.Equal(49 * Width, p2.Length);
                        Assert.True(Exact(p2));
                    }
                }
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Background worker faults neither block completed sibling collection nor prevent periodic/final
    /// checkpoint persistence of verified proofs before propagating the original exception.
    /// </summary>
    [Fact]
    public void WorkerFaultsStillHarvestCompletedSiblingsAndPersistVerifiedProofsToCheckpoint()
    {
        const int p = 13;
        var (_, x49) = BuildExactRank48And49ControlsMod13();
        int[] frontier45 = LoadFrontierCleanFixture(rank: 45, p: 7);
        int frontierErr = CountFieldErrors(frontier45, 7);
        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-workerfault-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            // 1. Non-blocking CollectPrimeWorkers(false) collects completed sibling cross-prime transfers even when clean polish faults.
            using (var live = new LiveState { directory = tempDir })
            {
                live.Allocation.Skip47 = true;
                var lane = new LiveState.PrimeLane
                {
                    Origin = "test/transfer",
                    Rank = 45,
                    P = 7,
                    Best = frontier45,
                    Current = frontier45,
                    CleanBest = frontier45,
                    CleanBestErrors = frontierErr,
                    Errors = frontierErr,
                };
                live.PrimeLanes.Add(lane);
                live.ScheduleOrRunCrossPrimeCleanTransfer(lane, frontier45);
                Assert.True(SpinWait.SpinUntil(() => live.crossTransferWorker == null, TimeSpan.FromSeconds(15)));

                live.beforeCleanPolishItemForTest = static (_, _) => throw new InvalidOperationException("polisher fault");
                live.EnqueueCleanCpuPolish(lane, frontier45, frontierErr);
                Assert.True(SpinWait.SpinUntil(() => live.cleanPolishWorker == null, TimeSpan.FromSeconds(5)));

                var ex = Assert.Throws<InvalidOperationException>(() => live.CollectPrimeWorkers(finish: false));
                Assert.Equal("polisher fault", ex.Message);
                Assert.True(live.CrossPrimeTransfersTried >= 4,
                    $"Expected completed sibling transfer to be collected before fault rethrow, got {live.CrossPrimeTransfersTried}");
            }

            // 2. Both periodic (final = false) and final (final = true) CheckpointWriter.Save persist verified proofs before rethrowing.
            var op = new Options(7, 0, 0, [46], null, Portfolio: true);
            foreach (bool finalSave in new[] { false, true })
            {
                using var live = new LiveState { Visits = [0, 7], liveLiftCeiling = 50, directory = tempDir };
                int[] blank = LiveState.TraceStart(46, p, new Random(5), true);
                int blankErr = CountFieldErrors(blank, p);
                var primeLane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = blank, Current = blank, Errors = blankErr };
                live.PrimeLanes.Add(primeLane);
                _ = live.EnqueueOrFinishSyntheticPrimeForTest(slot: 1, primeLane, x49, candidateErrors: 0, enqueuePending: true);

                live.beforeCleanPolishItemForTest = static (_, _) => throw new InvalidOperationException("polisher fault");
                var polishLane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H8", Best = blank, Current = blank, Errors = blankErr };
                live.EnqueueCleanCpuPolish(polishLane, blank, blankErr);
                Assert.True(SpinWait.SpinUntil(() => live.cleanPolishWorker == null, TimeSpan.FromSeconds(5)));

                string ckptPath = Path.Combine(tempDir, $"fault-{finalSave}.json");
                using (var writer = new CheckpointWriter(ckptPath, initialRound: 9))
                {
                    var ex = Assert.Throws<InvalidOperationException>(() =>
                        writer.Save(new Checkpoint(op, 10, [[]], 50, Live: live), final: finalSave));
                    Assert.Equal("polisher fault", ex.Message);
                }

                Assert.True(File.Exists(ckptPath), $"Expected checkpoint file on {(finalSave ? "final" : "periodic")} save despite polisher fault");
                using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckptPath))!.Live!;
                Assert.Equal(1, restored.Lifts);
                Assert.Single(restored.PendingWorkerHits);
                int[]? proof = restored.TakeWorkerProof(50);
                Assert.NotNull(proof);
                Assert.Equal(49 * Width, proof.Length);
                Assert.True(Exact(proof));
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Automatically enforced single-leg nonlinear repairs (at &lt;= 8 cokernel violations even when caller strict == false,
    /// such as batch slot k = 2 at CutTurn = 3) populate StrictNonlinearMask so protected products never re-enter
    /// the window and no single-coordinate pass-0 edit can break a cleared witness.
    /// </summary>
    [Fact]
    public void AutoEnforcedStrictNonlinearJointStagingPreservesAllClearedWitnessesAtNonzeroSlotIndex()
    {
        const int rank = 46;
        const int p = 11;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/checks/nonlinear-controls.json")));
        var candidates = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Where(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p &&
                l.TryGetProperty("FeasibleBest", out var fb) && fb.GetArrayLength() > 0)
            .Select(l => l.GetProperty("FeasibleBest").Deserialize<int[]>()!)
            .ToArray();
        Assert.NotEmpty(candidates);

        bool sawEightErrorControl = false;
        foreach (int[] baseX in candidates)
        {
            int err = CountFieldErrors(baseX, p);
            if (err == 8)
                sawEightErrorControl = true;

            LiveState.PrimeLane CreateLane(int jointVisits) => new()
            {
                Rank = rank,
                P = p,
                Origin = $"control/{jointVisits}",
                Best = baseX,
                Current = baseX,
                Errors = err,
                FeasibleBest = baseX,
                FeasibleErrors = err,
                JointVisits = jointVisits,
            };

            var defect = new LiveDefect { LowerRankRotation = true };
            const int batchSeed = 147483636;
            defect.StageJointBatch(1, rank, batchSeed, batchSize: 3, trials: 16, [CreateLane(0), CreateLane(1), CreateLane(3)], maxDepth: 2);
            var staged = defect.InspectStagedJointWindowForTest(slot: 1, batchIndex: 0, jobIndex: 2);
            Assert.Equal(3, staged.CutTurn);
            Assert.Equal(2, staged.Seed);
            Assert.True(staged.MultiNonlinearApplied);
            Assert.NotEqual(0UL, staged.StrictNonlinearMask);
            if (err == 8)
                Assert.Equal((1UL << 22) | (1UL << 40), staged.StrictNonlinearMask);
            Assert.NotNull(staged.MultiBaseWitnesses);
            Assert.NotNull(staged.Accept);

            int[] ids = Array.ConvertAll(staged.Starts, static s => s / Width);
            foreach (int id in ids)
                Assert.Equal(0UL, staged.StrictNonlinearMask & (1UL << id));

            int[] baseRes = FieldResidual(staged.X, p);
            var quietWitnesses = staged.MultiBaseWitnesses
                .Where(w => Mod(w.Sum(c => c.Weight * baseRes[c.Cell]), p) == 0)
                .ToArray();
            Assert.NotEmpty(quietWitnesses);

            for (int i = 0; i < staged.Starts.Length; i++)
            {
                for (int coord = 0; coord < 16; coord++)
                {
                    int off = staged.Starts[i] + staged.Axes[i] * 16 + coord;
                    for (int d = 1; d < p; d++)
                    {
                        int[] z = staged.X.ToArray();
                        z[off] = (z[off] + d) % p;
                        int[] r = FieldResidual(z, p);
                        foreach (var wit in quietWitnesses)
                            Assert.Equal(0, Mod(wit.Sum(c => c.Weight * r[c.Cell]), p));
                    }
                }
            }

            var directProbe = LiveDefect.ProbeStrictNonlinearJointWindowForTest(CreateLane(3), seed: 2, cutTurn: 3, slotIndex: 2);
            Assert.Equal(staged.StrictNonlinearMask, directProbe.StrictNonlinearMask);
            Assert.Equal(staged.Starts, directProbe.Starts);
            Assert.Equal(staged.Axes, directProbe.Axes);
        }
        Assert.True(sawEightErrorControl);
    }

    /// <summary>
    /// Multi-visit PendingBurst lanes do not launch a second dependent burst on uncommitted stale factors:
    /// multi-lane pools select another available lane, and single-lane pools drain the uncommitted predecessor first.
    /// </summary>
    [Fact]
    public void ConsecutivePrimeBurstsSelectAvailableIdleLanesOrDrainUncommittedPredecessor()
    {
        // Part 1: Multi-lane pool across PendingBurst in {1, 2, 3, 6} diverts Stage 2 to idle lanes.
        foreach (int pending in new[] { 1, 2, 3, 6 })
        {
            using var state = new LiveState();
            state.Allocation.Skip47 = true;
            for (int r = 40; r <= 46; r++)
            {
                for (int i = 0; i < 15; i++)
                {
                    int[] x = LiveState.TraceStart(r, 7, new Random(i + r * 100), true);
                    state.PrimeLanes.Add(new LiveState.PrimeLane
                    {
                        Rank = r,
                        P = 7,
                        Origin = $"control/{i}",
                        Best = x,
                        Current = x,
                        Errors = CountFieldErrors(x, 7),
                        Visits = 0,
                        BaselinePrimeVisits = 0,
                    });
                }
            }
            var burst = state.PrimeLanes.First(l => l.Rank == 46);
            burst.PendingBurst = pending;
            burst.Visits = 11;
            burst.BaselinePrimeVisits = 9;

            state.StagePrimeBatch(slot: 1, rank: 46, seed: 153, batchCount: 16, trials: 64, maxDepth: 2);
            state.StagePrimeBatch(slot: 1, rank: 46, seed: 154, batchCount: 16, trials: 64, maxDepth: 2);

            var stage1 = state.DequeueAndValidateStagedPrimeForTest(slot: 1);
            var hit1 = stage1.Single(s => ReferenceEquals(s.Lane, burst));
            Assert.True(hit1.Burst);
            Assert.Equal(pending == 1, hit1.FinishBurst);

            var stage2 = state.DequeueAndValidateStagedPrimeForTest(slot: 1);
            Assert.DoesNotContain(stage2, s => ReferenceEquals(s.Lane, burst));
        }

        // Part 2: Single-lane pool with PendingBurst = 2 drains the uncommitted predecessor before validating Stage 2.
        {
            using var state = new LiveState();
            state.Allocation.Skip47 = true;
            int[] x0 = LiveState.TraceStart(46, 7, new Random(17), true);
            int[] y1 = LiveState.TraceStart(46, 7, new Random(29), true);
            var onlyLane = new LiveState.PrimeLane
            {
                Rank = 46,
                P = 7,
                Origin = "control/only",
                Best = x0,
                Current = x0,
                Errors = CountFieldErrors(x0, 7),
                PendingBurst = 2,
                Visits = 11,
                BaselinePrimeVisits = 9,
            };
            state.PrimeLanes.Add(onlyLane);

            state.StagePrimeBatch(slot: 1, rank: 46, seed: 153, batchCount: 1, trials: 64, maxDepth: 2);
            state.StagePrimeBatch(slot: 1, rank: 46, seed: 154, batchCount: 1, trials: 64, maxDepth: 2);

            var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            state.EnqueueUncommittedStagedPrimeForTest(slot: 1, [(onlyLane, y1, CountFieldErrors(y1, 7))], tcs.Task);
            Assert.Same(x0, onlyLane.Current);
            Assert.Equal(1, onlyLane.PendingBurst);
            tcs.SetResult();

            var stage2 = state.DequeueAndValidateStagedPrimeForTest(slot: 1, drainUncommittedBurstPredecessors: true)[0];
            Assert.Same(y1, onlyLane.Current);
            Assert.True(stage2.Burst);
            Assert.True(stage2.FinishBurst);
            Assert.Same(y1, stage2.Input);
        }
    }

    /// <summary>
    /// An older in-flight Prime slot completing after an intervening basis-changing AddPrime bridge neither
    /// overwrites the newly bridged Current/PendingBurst nor drops a candidate valid in the updated BasisInv.
    /// </summary>
    [Fact]
    public void OlderPrimeCompletionPreservesBridgedCurrentAndReevaluatesCleanArchiveInUpdatedFrame()
    {
        const int rank = 42;
        const int p = 7;
        int[] orig = LoadFrontierCleanFixture(rank, p);
        int blockCeil = LiveState.BlockErrorCeiling(rank);
        int cleanCeil = LiveState.CleanErrorCeiling(rank);

        int[]? targetX = null, badBasis = null, goodBasis = null, startX = null, bridgeX = null;
        int targetErr = 0, bridgeErr = 0;
        for (int t = 0; t < orig.Length && targetX == null; t++)
        {
            int[] cand = orig.ToArray();
            cand[t] = (cand[t] + 1) % p;
            int err = CountFieldErrors(cand, p);
            if (err <= blockCeil || err > cleanCeil)
                continue;
            int[]? bad = null, good = null;
            foreach (var (a, i, j, s) in LiveState.ShearPanel8)
            {
                int[] basis = LiveState.ComposeShearBasisInv48(null, p, a, i, j, s);
                var sub = LiveState.Evaluate216(cand, p, basis);
                if (sub.DeficientBlocks + sub.SpanDeficientBlocks + sub.PairedDeficientBlocks + sub.LocalRankSumDeficientBlocks > 0)
                    bad ??= basis;
                else
                    good ??= basis;
            }
            if (bad == null || good == null)
                continue;
            int[] sCand = cand.ToArray();
            int pos = -1;
            for (int j = 0; j < sCand.Length; j++)
            {
                if (j % Width >= 16)
                    continue;
                sCand[j] = (cand[j] + 1) % p;
                if (CountFieldErrors(sCand, p) > err && LiveState.FullFeasible(sCand, p))
                {
                    pos = j;
                    break;
                }
                sCand[j] = cand[j];
            }
            if (pos < 0)
                continue;
            int[] bCand = orig.ToArray();
            int bFoundErr = -1;
            for (int j = 0; j < orig.Length; j++)
            {
                bCand[j] = (orig[j] + 1) % p;
                int bErr = CountFieldErrors(bCand, p);
                var bSub = LiveState.Evaluate216(bCand, p, good);
                if (bErr < err && LiveState.FullFeasible(bCand, p) &&
                    bSub.DeficientBlocks + bSub.SpanDeficientBlocks + bSub.PairedDeficientBlocks + bSub.LocalRankSumDeficientBlocks > 0)
                {
                    bFoundErr = bErr;
                    break;
                }
                bCand[j] = orig[j];
            }
            if (bFoundErr < 0)
                continue;
            targetX = cand;
            targetErr = err;
            badBasis = bad;
            goodBasis = good;
            startX = sCand;
            bridgeX = bCand;
            bridgeErr = bFoundErr;
        }

        Assert.NotNull(targetX);
        using var live = new LiveState();
        var lane = new LiveState.PrimeLane
        {
            Origin = "tied/SkewS3",
            Rank = rank,
            P = p,
            Current = startX!,
            Best = startX!,
            Errors = CountFieldErrors(startX!, p),
            BasisInv = badBasis!,
        };
        live.PrimeLanes.Add(lane);
        LiveState.UpdateFeasibleChampions(lane, bridgeX!, bridgeErr, out _, allowCrossPrimeTransfer: false);
        Assert.Equal(4097, lane.CleanBestErrors);

        _ = live.ProbeBackgroundPrimeSlotThenCommitForTest(lane, startX!, targetX!, () =>
            live.AddPrimeForTest(p, lane.Origin, bridgeX!, bridgeErr, goodBasis));

        Assert.True(lane.Current.AsSpan().SequenceEqual(bridgeX));
        Assert.Equal(6, lane.PendingBurst);
        Assert.Equal(bridgeErr, lane.Errors);
        Assert.Equal(targetErr, lane.CleanBestErrors);
        Assert.True(lane.CleanBest.AsSpan().SequenceEqual(targetX));
    }

    /// <summary>
    /// Live CleanBest promotion considers CrossBest, FeasibleBest, FloorBest, RepairBest, and ParetoFrontier
    /// for CleanStructBest identically to Freeze() + RefreshLaneDualFrameMetrics restoration.
    /// </summary>
    [Fact]
    public void CleanStructBestMatchesBetweenLivePromotionAndCheckpointRestoration()
    {
        const int rank = 46;
        const int p = 7;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/clean_lower40_45.json")));
        int[] baseD = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;

        using var initial = new LiveState();
        var lane = new LiveState.PrimeLane
        {
            Rank = rank,
            P = p,
            Best = baseD,
            Current = baseD,
            Errors = CountFieldErrors(baseD, p),
        };
        initial.PrimeLanes.Add(lane);

        int[] expectedStruct = [];
        foreach (var (j, v) in new[] { (145, 0), (320, 1), (510, 1), (1778, 0) })
        {
            int[] y = baseD.ToArray();
            y[j] = v;
            if (j == 510)
                expectedStruct = y;
            if (j == 145)
            {
                lane.Best = y;
                lane.Current = y;
                lane.Errors = CountFieldErrors(y, p);
            }
            LiveState.UpdateFeasibleChampions(lane, y, CountFieldErrors(y, p), out _, allowCrossPrimeTransfer: false);
        }

        Assert.NotEmpty(lane.CleanStructBest);
        Assert.True(lane.CleanStructBest.AsSpan().SequenceEqual(expectedStruct));

        using var loaded = initial.Freeze();
        var restored = loaded.PrimeLanes.Single();
        loaded.RefreshLaneDualFrameMetrics(restored);
        Assert.Equal(lane.CleanBestErrors, restored.CleanBestErrors);
        Assert.Equal(lane.CleanStructErrors, restored.CleanStructErrors);
        Assert.Equal(lane.CleanStructShearFailures, restored.CleanStructShearFailures);
        Assert.True(restored.CleanStructBest.AsSpan().SequenceEqual(lane.CleanStructBest));
    }

    /// <summary>
    /// Interrupted Lift I/O failures inside TakeWorkerProof roll back Attempted/ModularHits and re-queue both
    /// previously verified proofs and unprocessed modular endpoints so retry and Freeze() recover every proof.
    /// </summary>
    [Fact]
    public void TakeWorkerProofRollsBackInterruptedLiftAndPreservesVerifiedProofs()
    {
        const int p = 13;
        var (x48, x49) = BuildExactRank48And49ControlsMod13();
        int[] valid48 = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");
        Assert.True(Exact(valid48));

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-liftfault-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            foreach (bool seededVerified in new[] { true, false })
            {
                string caseDir = Path.Combine(tempDir, seededVerified ? "seeded" : "raw");
                Directory.CreateDirectory(caseDir);
                using var state = new LiveState { directory = caseDir, liveLiftCeiling = 50 };
                if (seededVerified)
                {
                    var lane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = x48, Current = x48, Errors = 10 };
                    state.PrimeLanes.Add(lane);
                    _ = state.EnqueueOrFinishSyntheticPrimeForTest(1, lane, x48, candidateErrors: 0, enqueuePending: true);
                    state.CollectPrimeWorkers(finish: true);
                }
                else
                {
                    state.PendingWorkerHits.Enqueue(new(p, x48));
                }
                state.PendingWorkerHits.Enqueue(new(p, x49));

                string lockedTmp = Path.Combine(caseDir, "field-13-2.json.tmp");
                using (var held = new FileStream(lockedTmp, FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    _ = Assert.Throws<IOException>(() => state.TakeWorkerProof());
                }

                Assert.Equal(2, state.PendingWorkerHits.Count);
                Assert.Single(state.Attempted);
                Assert.Equal(1, state.Lifts);

                using var restored = state.Freeze();
                Assert.Equal(2, restored.PendingWorkerHits.Count);
                int[]? first = restored.TakeWorkerProof(50);
                int[]? second = restored.TakeWorkerProof(50);
                Assert.NotNull(first);
                Assert.NotNull(second);
                Assert.Equal(48 * Width, first.Length);
                Assert.Equal(49 * Width, second.Length);
                Assert.True(Exact(first));
                Assert.True(Exact(second));
                Assert.Null(restored.TakeWorkerProof(50));

                restored.PendingWorkerHits.Enqueue(new(p, x48));
                Assert.Null(restored.TakeWorkerProof(50));
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Multiple faulted pendingPrime batches do not prevent a subsequent exact Prime batch from draining into
    /// checkpoint/emergency recovery in one pass, and a subsequent SAT exception during Drain preserves already
    /// collected proofs in PendingWorkerHits.
    /// </summary>
    [Fact]
    public void MultiFaultPendingPrimeDrainAndShutdownDrainPreserveEveryVerifiedProof()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        int[] filler = LiveState.TraceStart(46, p, new Random(5), true);
        int fillerErr = CountFieldErrors(filler, p);
        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-drainfault-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var op = new Options(7, 0, 0, [46], null, Portfolio: true);

            // 1. Two faulted pendingPrime batches ahead of one exact x48 batch must all drain in a single checkpoint save.
            foreach (int faults in new[] { 1, 2 })
            {
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = tempDir };
                state.Allocation.Skip47 = true;
                var lane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = filler, Current = filler, Errors = fillerErr };
                state.PrimeLanes.Add(lane);
                for (int j = 0; j < faults; j++)
                {
                    state.StagePrimeBatch(1, 46, j + 1, batchCount: 1, trials: 64, maxDepth: 1);
                    state.EnqueueUncommittedStagedPrimeForTest(1, [(lane, filler, 1)],
                        Task.FromException(new InvalidOperationException($"post{j}")));
                }
                _ = state.EnqueueOrFinishSyntheticPrimeForTest(1, lane, x48, candidateErrors: 0, enqueuePending: true);

                string ckptPath = Path.Combine(tempDir, $"multi-fault-{faults}.json");
                using (var writer = new CheckpointWriter(ckptPath, initialRound: 0))
                {
                    if (faults == 1)
                        _ = Assert.Throws<InvalidOperationException>(() => writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true));
                    else
                        _ = Assert.Throws<AggregateException>(() => writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true));
                }

                Assert.True(File.Exists(ckptPath));
                using var loaded = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckptPath))!.Live!;
                Assert.Single(loaded.PendingWorkerHits);
                int[]? restoredProof = loaded.TakeWorkerProof(50);
                Assert.NotNull(restoredProof);
                Assert.Equal(48 * Width, restoredProof.Length);
                Assert.True(Exact(restoredProof));

                int[]? inMemoryProof = state.TakeWorkerProof(50);
                Assert.NotNull(inMemoryProof);
                Assert.Equal(48 * Width, inMemoryProof.Length);
                Assert.True(Exact(inMemoryProof));
            }

            // 2. A subsequent SAT failure during Drain() keeps proofs collected earlier in Drain() queued in PendingWorkerHits.
            {
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = tempDir };
                state.Allocation.Skip47 = true;
                var lane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = filler, Current = filler, Errors = fillerErr };
                state.PrimeLanes.Add(lane);
                _ = state.EnqueueOrFinishSyntheticPrimeForTest(1, lane, x48, candidateErrors: 0, enqueuePending: true);
                state.InjectFaultedSatTaskForTest(0, new InvalidOperationException("SAT solve failed"));

                var ex = Assert.Throws<InvalidOperationException>(() => state.Drain([[], []], [new(), new()], round: 1));
                Assert.Equal("SAT solve failed", ex.Message);

                state.CollectPrimeWorkers(finish: true);
                Assert.Equal(1, state.Lifts);
                Assert.Single(state.Attempted);
                Assert.Single(state.PendingWorkerHits);
                int[]? recovered = state.TakeWorkerProof(50);
                Assert.NotNull(recovered);
                Assert.Equal(48 * Width, recovered.Length);
                Assert.True(Exact(recovered));
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Overlapping ordered FIFO Prime commits update lane.Current identically to sequential execution so a
    /// FloorBest-anchored visit 6 is not suppressed by visit 5's ordered Prime commit.
    /// </summary>
    [Fact]
    public void OverlappingOrderedPrimeCommitsPreserveFloorBestAnchoredCurrentForNextGuardVisit()
    {
        const int p = 7;
        int[] pinned = Array.ConvertAll(Convert.FromBase64String(R45F7PinnedFloorBase64), static b => (int)b);
        int pinnedErr = CountFieldErrors(pinned, p);
        int pinnedCf = LiveState.MinCrossFlatteningRank(pinned, p);
        Assert.True(LiveState.TryLiftCrossFlatteningFloor(pinned, p, pinnedCf + 1, new Random(20261231),
            out int[] floorBest, out int floorErr, out int floorCf));

        (int FinalCurrentCf, int Visit7InputCf, int Visit7Guard, bool Visit7Continuation) RunMode(bool sequential)
        {
            using var live = new LiveState();
            live.Allocation.Skip47 = true;
            var lane = new LiveState.PrimeLane
            {
                Rank = 45,
                P = p,
                Origin = "test/floor",
                Best = pinned,
                Current = pinned,
                Errors = pinnedErr,
                Visits = 5,
            };
            live.PrimeLanes.Add(lane);
            LiveState.UpdateFeasibleChampions(lane, pinned, pinnedErr, out _, allowCrossPrimeTransfer: false);
            LiveState.UpdateFeasibleChampions(lane, floorBest, floorErr, out _, allowCrossPrimeTransfer: false);
            Assert.True(lane.HasActiveFloorEscape);

            live.StagePrimeBatch(1, 46, 153, batchCount: 1, trials: 64, maxDepth: 2);
            live.StagePrimeBatch(1, 46, 154, batchCount: 1, trials: 64, maxDepth: 2);
            var simulated = live.SimulateZeroDeltaStagedPrimeOutputsForTest(slot: 1);
            Assert.Equal(2, simulated.Length);

            var firstWork = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            live.EnqueueUncommittedStagedPrimeForTest(1, [(simulated[0].Lane, simulated[0].OutputY, simulated[0].OutputErrors)], firstWork.Task);
            if (sequential)
            {
                firstWork.SetResult();
                live.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false);
            }
            live.EnqueueUncommittedStagedPrimeForTest(1, [(simulated[1].Lane, simulated[1].OutputY, simulated[1].OutputErrors)], Task.CompletedTask);
            firstWork.TrySetResult();
            live.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false);

            int afterCf = LiveState.MinCrossFlatteningRank(lane.Current, p);
            int[] interleaved = LiveState.TraceStart(46, p, new Random(75), true);
            live.PrimeLanes.Add(new LiveState.PrimeLane
            {
                Rank = 46,
                P = p,
                Origin = "test/other",
                Best = interleaved,
                Current = interleaved,
                Errors = CountFieldErrors(interleaved, p),
            });
            live.PrimeDispatches = 0;
            live.StagePrimeBatch(1, 46, 156, batchCount: 1, trials: 64);
            _ = live.DequeueAndValidateStagedPrimeForTest(slot: 1);
            live.PrimeDispatches = 1;
            var visit7 = live.ProbePrimeFloorGuardStepForTest(45, 155);
            return (afterCf, LiveState.MinCrossFlatteningRank(visit7.Input, p), visit7.MinCrossRankGuard, visit7.IsContinuation);
        }

        var seq = RunMode(sequential: true);
        var ovl = RunMode(sequential: false);
        Assert.Equal(floorCf, seq.FinalCurrentCf);
        Assert.Equal(seq, ovl);
        Assert.True(ovl.Visit7Continuation);
        Assert.Equal(ovl.Visit7Guard, ovl.Visit7InputCf);
    }

    /// <summary>
    /// Replacing a sheared orbit with a better explicit-identity-frame orbit resets lane.BasisInv to the
    /// identity frame, refreshes dual-frame metrics, and immediately admits four-law clean candidates.
    /// </summary>
    [Fact]
    public void ExplicitIdentityFrameOrbitReplacesStaleShearFrameAndAdmitsCleanBest()
    {
        const int rank = 42;
        const int p = 7;
        int[] orig = LoadFrontierCleanFixture(rank, p);
        var (step1, err1, _) = LiveState.SparseOrbitWithFrame(orig, p, CountFieldErrors(orig, p), maxSteps: 48);
        var (best, bestErr, finalBasis) = LiveState.SparseOrbitWithFrame(step1, p, err1, maxSteps: 48);
        Assert.True(LiveState.IsIdentityFrame48(finalBasis));
        Assert.True(LiveState.FullFeasible(best, p));
        var bestSubId = LiveState.Evaluate216(best, p, null);
        Assert.Equal(0, bestSubId.DeficientBlocks + bestSubId.SpanDeficientBlocks + bestSubId.PairedDeficientBlocks + bestSubId.LocalRankSumDeficientBlocks);

        int[]? oldOffer = null;
        for (int sIdx = 0; sIdx < LiveState.ShearPanel8.Length && oldOffer == null; sIdx++)
        {
            var (a, i, j, s) = LiveState.ShearPanel8[sIdx];
            var subShear = LiveState.Evaluate216(best, p, LiveState.ComposeShearBasisInv48(null, p, a, i, j, s));
            if (subShear.DeficientBlocks + subShear.SpanDeficientBlocks + subShear.PairedDeficientBlocks + subShear.LocalRankSumDeficientBlocks == 0)
                continue;
            for (int k = 0; k < best.Length; k++)
            {
                int[] f = best.ToArray();
                f[k] = (f[k] + 1) % p;
                int[] candidateOld = new int[f.Length];
                LiveState.ApplyElementaryShear(f, candidateOld, p, a, i, j, -s);
                if (!LiveState.FullFeasible(candidateOld, p))
                    continue;
                int rawOldErr = CountFieldErrors(candidateOld, p);
                var first = LiveState.SparseOrbitWithFrame(candidateOld, p, rawOldErr, maxSteps: rawOldErr > 64 ? 48 : 64);
                if (first.Errors <= bestErr || LiveState.IsIdentityFrame48(first.BasisInv48))
                    continue;
                var bestUnderFirst = LiveState.Evaluate216(best, p, first.BasisInv48);
                if (bestUnderFirst.DeficientBlocks + bestUnderFirst.SpanDeficientBlocks +
                    bestUnderFirst.PairedDeficientBlocks + bestUnderFirst.LocalRankSumDeficientBlocks == 0)
                {
                    continue;
                }
                oldOffer = candidateOld;
                break;
            }
        }

        Assert.NotNull(oldOffer);
        using var state = new LiveState();
        _ = state.OfferOrbitForTest(p, "tied/H8", oldOffer!, CountFieldErrors(oldOffer!, p));
        var lane = Assert.Single(state.PrimeLanes);
        Assert.False(LiveState.IsIdentityFrame48(lane.BasisInv));

        _ = state.OfferOrbitForTest(p, "tied/H8", best, CountFieldErrors(best, p));
        Assert.True(LiveState.IsIdentityFrame48(lane.BasisInv));
        Assert.Equal(bestErr, lane.CleanBestErrors);
        Assert.True(lane.CleanBest.AsSpan().SequenceEqual(best));
    }

    /// <summary>
    /// Lexical tie-breaking on CleanBest ensures equal-error, equal-height primary ties select the exact same
    /// CleanBest and preserve CleanAlt across both insertion orders and Freeze() + RefreshLaneDualFrameMetrics.
    /// </summary>
    [Fact]
    public void CleanBestLexicalTieBreakingPreservesCleanAltAcrossCheckpointRefresh()
    {
        const int rank = 46;
        const int p = 7;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/clean_lower40_45.json")));
        int[] baseD = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;

        int[] a = baseD.ToArray();
        a[147] = 1;
        int[] b = baseD.ToArray();
        b[149] = 2;
        int errA = CountFieldErrors(a, p), errB = CountFieldErrors(b, p);
        Assert.Equal(43, errA);
        Assert.Equal(errA, errB);
        Assert.Equal(LiveState.ComputeBalancedFactorHeight(a, p), LiveState.ComputeBalancedFactorHeight(b, p));

        // Build c at Hamming distance 24 from the lexically winning primary and 22 from the runner-up so flipping
        // CleanBest on restore would drop CleanAlt below the 24-coordinate threshold.
        int[] winner = a.AsSpan().SequenceCompareTo(b) < 0 ? a : b;
        int[] runnerUp = ReferenceEquals(winner, a) ? b : a;
        int[] c = runnerUp.ToArray();
        for (int prod = 0; prod < 2; prod++)
        {
            for (int i = 0; i < 32; i++)
                c[prod * Width + i] = c[prod * Width + i] * (i < 16 ? 2 : 4) % p;
        }
        static int HammingDist(int[] x, int[] y) => x.Zip(y).Count(static pair => pair.First != pair.Second);
        Assert.True(HammingDist(winner, c) >= 24);
        Assert.True(HammingDist(runnerUp, c) < 24);

        foreach (bool aFirst in new[] { true, false })
        {
            using var initial = new LiveState();
            int[] first = aFirst ? a : b;
            int[] second = aFirst ? b : a;
            var lane = new LiveState.PrimeLane { Rank = rank, P = p, Best = first, Current = first, Errors = errA };
            initial.PrimeLanes.Add(lane);
            foreach (int[] f in new[] { first, second, c })
                LiveState.UpdateFeasibleChampions(lane, f, errA, out _, allowCrossPrimeTransfer: false);

            Assert.True(lane.CleanBest.AsSpan().SequenceEqual(winner));
            Assert.True(lane.CleanAlt.AsSpan().SequenceEqual(c));
            Assert.Equal(errA, lane.CleanAltErrors);

            using var loaded = initial.Freeze();
            var restored = loaded.PrimeLanes.Single();
            loaded.RefreshLaneDualFrameMetrics(restored);
            Assert.True(restored.CleanBest.AsSpan().SequenceEqual(winner));
            Assert.True(restored.CleanAlt.AsSpan().SequenceEqual(c));
            Assert.Equal(errA, restored.CleanAltErrors);
        }
    }

    /// <summary>
    /// Both Prime and Signed/Tied batches enqueue every zero-error endpoint into PendingWorkerHits before
    /// attempting any lift, so a locked first or second field write neither drops sibling hits nor poisons Attempted.
    /// </summary>
    [Fact]
    public void MultiHitBatchLiftFailurePreservesAllSiblingEndpointsAcrossPrimeAndSigned()
    {
        const int p = 13;
        var (x48, x49) = BuildExactRank48And49ControlsMod13();
        int[] filler = LiveState.TraceStart(46, p, new Random(5), true);
        int fillerErr = CountFieldErrors(filler, p);
        var op = new Options(7, 0, 0, [46], null, Portfolio: true);

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-batchlift-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            foreach (string flavor in new[] { "prime", "signed" })
            {
                foreach (int lockIndex in new[] { 0, 1, 2 })
                {
                    string folder = Path.Combine(tempDir, $"{flavor}-{lockIndex}");
                    Directory.CreateDirectory(folder);
                    using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                    var lane1 = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = filler, Current = filler, Errors = fillerErr };
                    var lane2 = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = filler, Current = filler, Errors = fillerErr };
                    if (flavor == "prime")
                    {
                        state.PrimeLanes.Add(lane1);
                        state.PrimeLanes.Add(lane2);
                        _ = state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(lane1, x49, 0), (lane2, x48, 0)], enqueuePending: true);
                    }
                    else
                    {
                        state.SignedLanes.Add(lane1);
                        state.TiedLanes.Add(lane2);
                        var plan = state.PlanSignedJobsReadOnly(11, pairs: 1, signedTrials: 64, tiedTrials: 64);
                        state.StageSyntheticPendingSignedForTest(plan, [(x49, 0, 0.5f), (x48, 0, 0.5f)], processMs: 0.2);
                    }

                    string ckpt = Path.Combine(folder, "checkpoint.json");
                    using (var locked = File.Open(Path.Combine(folder, $"field-13-{lockIndex}.json.tmp"), FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        using var writer = new CheckpointWriter(ckpt, initialRound: 9);
                        if (lockIndex == 0)
                            writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true);
                        else
                            _ = Assert.Throws<IOException>(() => writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true));
                    }

                    Assert.True(File.Exists(ckpt));
                    Assert.Equal(2, state.PendingWorkerHits.Count);
                    using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                    state.CollectPrimeWorkers(finish: true);

                    int expectedCompletedLifts = lockIndex == 0 ? 2 : lockIndex == 1 ? 0 : 1;
                    Assert.Equal(2, restored.PendingWorkerHits.Count);
                    Assert.Equal(expectedCompletedLifts, restored.Lifts);
                    Assert.Equal(expectedCompletedLifts, restored.Attempted.Length);

                    int[]? first = restored.TakeWorkerProof(50);
                    int[]? second = restored.TakeWorkerProof(50);
                    Assert.NotNull(first);
                    Assert.NotNull(second);
                    Assert.Equal(48 * Width, first.Length);
                    Assert.Equal(49 * Width, second.Length);
                    Assert.True(Exact(first));
                    Assert.True(Exact(second));
                    Assert.Null(restored.TakeWorkerProof(50));
                }
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Shutdown Drain consumes completed refinement, GPU, and SAT collectors without fixed-cap starvation,
    /// clears faulted loop tasks before awaiting them, and runs the final raw-hit lift inside RunDrainStep
    /// so late I/O failures never discard previously verified proofs.
    /// </summary>
    [Fact]
    public async Task ShutdownDrainConsumesRefinementAndGpuProofsDespiteLoopSatOrLatePolishLiftFaults()
    {
        const int p = 13;
        var (x48, x49) = BuildExactRank48And49ControlsMod13();
        int[] proof48 = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");
        int[] proof49 = LiftField(x49, p, out _) ?? throw new InvalidOperationException("Expected rank-49 control lift");
        Assert.True(Exact(proof48));
        Assert.True(Exact(proof49));
        var op = new Options(7, 0, 0, [46], null, Portfolio: true);

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-drainall-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            // 1. Refinement task consumption across baseline, blocked raw I/O, and 16 pre-queued permutations.
            foreach (string scenario in new[] { "baseline", "io-error", "16-hits" })
            {
                string folder = Path.Combine(tempDir, scenario);
                Directory.CreateDirectory(folder);
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                state.Allocation.Skip47 = true;
                if (scenario == "io-error")
                    state.PendingWorkerHits.Enqueue(new(p, x49));
                if (scenario == "16-hits")
                {
                    for (int i = 0; i < 16; i++)
                        state.QueueVerifiedProof([.. proof49[(i * Width)..], .. proof49[..(i * Width)]]);
                }
                state.InjectCompletedRefineProofForTest(slot: 1, key: "46-1", proof: proof48);

                string ckpt = Path.Combine(folder, "checkpoint.json");
                using (var locked = File.Open(Path.Combine(folder, "field-13-1.json.tmp"), FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    if (scenario == "io-error")
                    {
                        _ = Assert.Throws<IOException>(() => state.Drain([[], []], [new(), new()], round: 1));
                    }
                    else
                    {
                        var drained = state.Drain([[], []], [new(), new()], round: 1);
                        Assert.Equal(scenario == "16-hits" ? 17 : 1, drained.Count);
                        Assert.Equal(48 * Width, drained[0].Length);
                        Assert.True(Exact(drained[0]));
                    }
                    state.CollectPrimeWorkers(finish: true);
                    using var writer = new CheckpointWriter(ckpt, initialRound: 9);
                    writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true);
                }

                Assert.False(state.HasPendingRefineForTest(slot: 1));
                using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                if (scenario == "io-error")
                {
                    Assert.Equal(2, restored.PendingWorkerHits.Count);
                    int[]? first = restored.TakeWorkerProof(50);
                    int[]? second = restored.TakeWorkerProof(50);
                    Assert.NotNull(first);
                    Assert.NotNull(second);
                    Assert.Equal(48 * Width, first.Length);
                    Assert.Equal(49 * Width, second.Length);
                }
                else
                {
                    Assert.Empty(restored.PendingWorkerHits);
                }
            }

            // 2. Faulted loopWork surfaces once and still drains gpuProofs[1] into PendingWorkerHits.
            {
                string folder = Path.Combine(tempDir, "loop-gpu");
                Directory.CreateDirectory(folder);
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                state.Allocation.Skip47 = true;
                state.EnqueueGpuProofForTest(slot: 1, proof48);
                state.InjectFaultedLoopWorkForTest(new InvalidOperationException("loop failed"));

                var ex = Assert.Throws<InvalidOperationException>(() => state.Drain([[], []], [new(), new()], round: 1));
                Assert.Equal("loop failed", ex.Message);
                Assert.False(state.HasPendingLoopWorkForTest);
                Assert.Equal(0, state.PendingGpuProofCountForTest(slot: 1));

                string ckpt = Path.Combine(folder, "loop.json");
                using (var writer = new CheckpointWriter(ckpt, initialRound: 9))
                    writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true);
                using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                Assert.Single(restored.PendingWorkerHits);
                int[]? retry = restored.TakeWorkerProof(50);
                Assert.NotNull(retry);
                Assert.Equal(48 * Width, retry.Length);
                Assert.True(Exact(retry));

                var secondDrain = state.Drain([[], []], [new(), new()], round: 1);
                Assert.Equal(48 * Width, Assert.Single(secondDrain).Length);
            }

            // 3. Late polish endpoint arriving during SAT drain with a locked field write preserves both 48 and 49.
            {
                string folder = Path.Combine(tempDir, "late-polish");
                Directory.CreateDirectory(folder);
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                state.Allocation.Skip47 = true;
                var lane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = x48, Current = x48, Errors = 10 };
                state.PrimeLanes.Add(lane);
                _ = state.EnqueueOrFinishSyntheticPrimeForTest(1, lane, x48, candidateErrors: 0, enqueuePending: true);
                state.CollectPrimeWorkers(finish: true);
                Assert.Single(state.PendingWorkerHits);
                Assert.Equal(0, state.PendingWorkerHits.Peek().P);

                Action completeSat = state.InjectDeferredNoOpSatTaskForTest(slot: 0, p, x49);
                var helper = Task.Run(() =>
                {
                    if (!SpinWait.SpinUntil(() => !state.HasPendingSatTaskForTest(slot: 0), TimeSpan.FromSeconds(8)))
                        throw new TimeoutException("Drain never cleared SAT slot 0");
                    state.EnqueueCleanPolishOutcomeForTest(lane, [], x49, 0, null, null, null, null, 0, null, null, null);
                    completeSat();
                });

                using (var locked = File.Open(Path.Combine(folder, "field-13-2.json.tmp"), FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    _ = Assert.Throws<IOException>(() => state.Drain([[], []], [new(), new()], round: 9));
                }
                await helper;

                string ckpt = Path.Combine(folder, "late-checkpoint.json");
                using (var writer = new CheckpointWriter(ckpt, initialRound: 0))
                    writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true);

                using var loaded = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                Assert.Equal(2, loaded.PendingWorkerHits.Count);
                Assert.Single(loaded.Attempted);
                int[]? first = loaded.TakeWorkerProof(50);
                int[]? second = loaded.TakeWorkerProof(50);
                Assert.NotNull(first);
                Assert.NotNull(second);
                Assert.Equal(48 * Width, first.Length);
                Assert.Equal(49 * Width, second.Length);
                loaded.PendingWorkerHits.Enqueue(new(p, x48));
                Assert.Null(loaded.TakeWorkerProof(50));
            }

            // 4. 16 queued verified permutations do not prevent Drain from surfacing a faulted SAT slot.
            {
                string folder = Path.Combine(tempDir, "sat-16");
                Directory.CreateDirectory(folder);
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                state.Allocation.Skip47 = true;
                for (int i = 0; i < 16; i++)
                    state.QueueVerifiedProof([.. proof48[(i * Width)..], .. proof48[..(i * Width)]]);
                state.InjectFaultedSatTaskForTest(slot: 0, new InvalidOperationException("sat failure"));

                var ex = Assert.Throws<InvalidOperationException>(() => state.Drain([[], []], [new(), new()], round: 9));
                Assert.Equal("sat failure", ex.Message);
                Assert.Equal(16, state.PendingWorkerHits.Count);

                // Slot 0 was cleared before awaiting, so a second Drain recovers all 16 proofs and Collect stays clean.
                var recovered = state.Drain([[], []], [new(), new()], round: 9);
                Assert.Equal(16, recovered.Count);
                Assert.Null(state.Collect(1, 9, [], finish: true));
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Offering a weaker sheared orbit after an explicit identity-frame leader (either from OfferOrbit or
    /// OfferOrbit + AcceptJointFeasible) preserves the explicit identity frame and CleanBestErrors.
    /// </summary>
    [Fact]
    public void WeakerShearedOrbitPreservesExplicitIdentityFrameAndCleanBest()
    {
        const int rank = 42;
        const int p = 7;
        const string name = "tied/H8";
        int[] orig = LoadFrontierCleanFixture(rank, p);
        var (leader, le, _) = LiveState.SparseOrbitWithFrame(orig, p, CountFieldErrors(orig, p));
        int[] sheared = leader.ToArray();
        sheared[734] = (sheared[734] + 1) % p;
        int[] inverse = LiveState.ComposeShearBasisInv48(null, p, 0, 3, 2, 1);
        int[] source = LiveState.UnapplyBasisFrame(sheared, inverse, p);
        Assert.True(LiveState.FullFeasible(source, p));

        foreach (bool streamMode in new[] { false, true })
        {
            using var live = new LiveState { SuppressNewBackgroundCpuForTest = true };
            if (streamMode)
            {
                int[] weaker = leader.ToArray();
                foreach (int index in new[] { 335, 696 })
                    weaker[index] = (weaker[index] + 1) % p;
                Assert.True(LiveState.FullFeasible(weaker, p));
                _ = live.OfferOrbitForTest(p, name, weaker, CountFieldErrors(weaker, p));
                LiveState.AcceptJointFeasible(live.PrimeLanes.Single(), leader, le);
            }
            else
            {
                _ = live.OfferOrbitForTest(p, name, source, CountFieldErrors(source, p));
                _ = live.OfferOrbitForTest(p, name, leader, le);
            }

            _ = live.OfferOrbitForTest(p, name, source, CountFieldErrors(source, p));
            var lane = live.PrimeLanes.Single();
            Assert.Equal(le, lane.Errors);
            Assert.Equal(le, lane.CleanBestErrors);
            Assert.True(lane.Best.AsSpan().SequenceEqual(leader));
            Assert.True(lane.Current.AsSpan().SequenceEqual(leader));
            Assert.True(LiveState.IsIdentityFrame48(lane.BasisInv));

            lane.BasisInv = [];
            live.RefreshLaneDualFrameMetrics(lane);
            Assert.Equal(le, lane.CleanBestErrors);
            Assert.True(LiveState.IsIdentityFrame48(lane.BasisInv));
        }
    }

    /// <summary>
    /// CheckpointWriter surfaces both causes without poisoning _pending when a worker fault and temp-file write
    /// fault coincide, and flushes earned Prime rewards into the periodic checkpoint despite sibling batch faults.
    /// </summary>
    [Fact]
    public void CheckpointWriterRecoversFromSimultaneousWorkerAndWriteFaultsAndPeriodicSaveFlushesPrimeRewards()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        var op = new Options(7, 0, 0, [46], null, Portfolio: true);

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-ckptfault-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            // 1. Simultaneous worker fault + locked checkpoint.json.tmp surfaces both causes and permits final-save retry.
            {
                string folder = Path.Combine(tempDir, "writer-retry");
                Directory.CreateDirectory(folder);
                string ckpt = Path.Combine(folder, "checkpoint.json");
                int[] filler = LiveState.TraceStart(46, p, new Random(5), true);
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                state.Allocation.Skip47 = true;
                var lane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = filler, Current = filler, Errors = CountFieldErrors(filler, p) };
                state.PrimeLanes.Add(lane);
                state.StagePrimeBatch(1, 46, 1, batchCount: 1, trials: 64, maxDepth: 1);
                state.EnqueueUncommittedStagedPrimeForTest(1, [(lane, filler, 1)],
                    Task.FromException(new InvalidOperationException("worker failed")));
                _ = state.EnqueueOrFinishSyntheticPrimeForTest(1, lane, x48, candidateErrors: 0, enqueuePending: true);

                using var writer = new CheckpointWriter(ckpt, initialRound: 9);
                var data = new Checkpoint(op, 10, [[]], 50, Live: state);
                using (var locked = File.Open(ckpt + ".tmp", FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    var agg = Assert.Throws<AggregateException>(() => writer.Save(data, final: false));
                    Assert.Equal(2, agg.InnerExceptions.Count);
                    Assert.Contains(agg.InnerExceptions, static e => e is InvalidOperationException && e.Message == "worker failed");
                    Assert.Contains(agg.InnerExceptions, static e => e is IOException);
                }

                Assert.False(File.Exists(ckpt));
                Assert.Single(state.PendingWorkerHits);
                writer.Save(data, final: true);
                Assert.True(File.Exists(ckpt));
                using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                int[]? proof = restored.TakeWorkerProof(50);
                Assert.NotNull(proof);
                Assert.Equal(48 * Width, proof.Length);
                Assert.True(Exact(proof));
            }

            // 2. Periodic save flushes accumulated Prime rewards even when a sibling pendingPrime batch threw.
            {
                string folder = Path.Combine(tempDir, "periodic-reward");
                Directory.CreateDirectory(folder);
                string ckpt = Path.Combine(folder, "fault.json");
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                state.Allocation.Skip47 = true;
                int[] t = LiveState.TraceStart(46, p, new Random(5), true);
                int[] x = LiveState.TraceStart(46, p, new Random(8), true);
                int te = CountFieldErrors(t, p), xe = CountFieldErrors(x, p);
                if (te < xe)
                    (x, t, xe, te) = (t, x, te, xe);
                Assert.True(xe < te);

                var lane = new LiveState.PrimeLane { Rank = 46, P = p, Origin = "H2", Best = t, Current = t, Errors = te };
                state.PrimeLanes.Add(lane);
                state.StagePrimeBatch(1, 46, 1, batchCount: 1, trials: 64, maxDepth: 1);
                state.EnqueueUncommittedStagedPrimeForTest(1, [(lane, t, te)],
                    Task.FromException(new InvalidOperationException("post")));
                _ = state.EnqueueOrFinishSyntheticPrimeForTest(1, lane, x, xe, enqueuePending: true);

                using (var writer = new CheckpointWriter(ckpt, initialRound: 0))
                {
                    var ex = Assert.Throws<InvalidOperationException>(() => writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: false));
                    Assert.Equal("post", ex.Message);
                }

                using var loaded = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                Assert.Equal(xe, loaded.PrimeLanes.Single().Errors);
                double expectedMinReward = Math.Log((te + 1.0) / (xe + 1.0));
                Assert.True(loaded.Allocation.Signal[7] >= expectedMinReward - 1e-12);
                Assert.Equal(loaded.Allocation.Signal[7], loaded.Allocation.LifetimeReward[7], precision: 12);

                double savedSignal = loaded.Allocation.Signal[7];
                state.CollectPrimeWorkers(finish: true);
                Assert.Equal(savedSignal, state.Allocation.Signal[7], precision: 12);
                Assert.Equal(savedSignal, state.Allocation.LifetimeReward[7], precision: 12);
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Deferring same-bucket CRT eviction until peer reconstruction finishes and snapshotting RecentModularEndpoints
    /// inside Lift preserves all four prior same-prime endpoints when a fifth endpoint faults during peer matching.
    /// </summary>
    [Fact]
    public void MultiPrimeCrtLiftFaultPreservesAllFourPriorSamePrimeEndpointsAndRollsBackAttempted()
    {
        const int p = 13;
        var (_, x49) = BuildExactRank48And49ControlsMod13();
        using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7] };
        for (int k = 2; k <= 5; k++)
        {
            int[] y = x49.ToArray();
            for (int i = 0; i < y.Length; i += Width)
            {
                for (int j = 0; j < 4; j++)
                {
                    y[i + j * 4] = Mod(y[i + j * 4] * k, p);
                    y[i + 16 + j] = Mod(y[i + 16 + j] * Reciprocal(k, p), p);
                }
            }
            Assert.All(FieldResidual(y, p), static v => Assert.Equal(0, v));
            state.RecentModularEndpoints.Add(new(49, p, LiveState.ComputeModularEndpointKey(y, p), y));
        }

        Assert.Equal(5, state.RecentModularEndpoints.Select(static e => e.Key).Append(LiveState.ComputeModularEndpointKey(x49, p)).Distinct().Count());
        state.RecentModularEndpoints.Add(new(49, 11, "bad-peer", null!));
        state.PendingWorkerHits.Enqueue(new(p, x49));

        _ = Assert.Throws<NullReferenceException>(() => state.TakeWorkerProof(50));
        Assert.Equal(4, state.RecentModularEndpoints.Count(static e => e.P == p));
        Assert.Single(state.PendingWorkerHits);
        Assert.Empty(state.Attempted);
    }

    /// <summary>
    /// Shutdown Drain routes field == 0 verified rational walk discoveries directly to QueueVerifiedProof
    /// instead of passing modulus 0 to FieldResidual.
    /// </summary>
    [Fact]
    public void RationalWalkHitSurvivesShutdownDrainWithoutZeroModulusResidualFault()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        int[] proof48 = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");
        Assert.True(Exact(proof48));

        // 1. Clean shutdown Drain returns the rational walk proof directly.
        {
            using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7] };
            state.Walk.maxPendingWalkRank = 48;
            state.Walk.Pending.Enqueue(new(0, Scale, proof48));

            var proofs = state.Drain([[], []], [new(), new()], round: 1);
            Assert.Single(proofs);
            Assert.True(proofs[0].AsSpan().SequenceEqual(proof48));
            Assert.Empty(state.Walk.Pending);
            Assert.Empty(state.PendingWorkerHits);
        }

        // 2. If a sibling collector faults during Drain, the rational walk proof remains persisted across Freeze().
        {
            using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7] };
            state.Walk.maxPendingWalkRank = 48;
            state.Walk.Pending.Enqueue(new(0, Scale, proof48));
            state.InjectFaultedSatTaskForTest(slot: 0, new InvalidOperationException("sat fault"));

            _ = Assert.Throws<InvalidOperationException>(() => state.Drain([[], []], [new(), new()], round: 1));
            Assert.Empty(state.Walk.Pending);
            Assert.Single(state.PendingWorkerHits);

            using var frozen = state.Freeze();
            int[]? recovered = frozen.TakeWorkerProof(50);
            Assert.NotNull(recovered);
            Assert.True(recovered.AsSpan().SequenceEqual(proof48));
        }
    }

    /// <summary>
    /// SearchRun.Execute emergency exception handling runs the shared DrainIntoQueue collectors so completed
    /// GPU and refinement proofs are persisted to the emergency checkpoint when an earlier collector faults.
    /// </summary>
    [Fact]
    public void SearchRunEmergencyRecoveryHarvestsAllShutdownCollectorsBeforeCheckpointing()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        int[] proof = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");
        int[] perm = [.. proof[Width..], .. proof[..Width]];
        Assert.True(Exact(proof));
        Assert.True(Exact(perm));

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-runfault-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string? prevSkipBuild = Environment.GetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD");
        Environment.SetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD", "1");
        try
        {
            string ckptPath = Path.Combine(tempDir, "checkpoint.json");
            var opts = new Options(17, 4, 1, PortfolioRanks, null, Portfolio: true);
            using var state = new LiveState
            {
                liveLiftCeiling = 50,
                Visits = [0, 7],
                directory = tempDir,
                Seeded = true,
                CatalogSeeded = true,
                SuppressNewBackgroundCpuForTest = true,
            };
            state.Allocation.Exclude47();
            state.EnqueueGpuProofForTest(slot: 1, proof);
            state.InjectCompletedRefineProofForTest(slot: 1, key: "46-1", proof: perm);
            state.InjectFaultedLoopWorkForTest(new InvalidOperationException("Loop worker fault"));

            var cp = new Checkpoint(opts, 0, Array.ConvertAll(PortfolioRanks, static _ => Array.Empty<Candidate>()), 0, Live: state);
            var req = new RunArguments(opts, tempDir, false, true, true, false, 0, 1, 5, null, [], []);

            var ex = Assert.Throws<InvalidOperationException>(() => ExecuteSearchRunForTest(req, cp, ckptPath));
            Assert.Equal("Loop worker fault", ex.Message);
            Assert.False(state.HasPendingLoopWorkForTest);
            Assert.Equal(0, state.PendingGpuProofCountForTest(slot: 1));
            Assert.False(state.HasPendingRefineForTest(slot: 1));
            Assert.Equal(2, state.PendingWorkerHits.Count);

            Assert.True(File.Exists(ckptPath));
            using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckptPath))!.Live!;
            Assert.Equal(2, restored.PendingWorkerHits.Count);
            int[]? r1 = restored.TakeWorkerProof(50);
            int[]? r2 = restored.TakeWorkerProof(50);
            Assert.NotNull(r1);
            Assert.NotNull(r2);
            Assert.False(r1.AsSpan().SequenceEqual(r2));
            Assert.True(Exact(r1));
            Assert.True(Exact(r2));
        }
        finally
        {
            Environment.SetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD", prevSkipBuild);
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Failed certificate publications from both reconstruction jobs and Walk.ShadowProofs persist in
    /// PendingCertificates across checkpoint serialization and publish cleanly on retry after restart.
    /// </summary>
    [Fact]
    public void PendingCertificatePublicationsSurviveWriteFaultsAndRetryAcrossCheckpointRestart()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        int[] proof = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");
        double[] real = Array.ConvertAll(proof, static v => v / (double)Scale);
        string cert = LiveReconstruction.Recover(real, null) ?? throw new InvalidOperationException("Expected reconstructed certificate");
        var op = new Options(7, 4, 1, [47, 46], null);

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-certpub-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            foreach (string which in new[] { "recover", "shadow" })
            {
                foreach (bool fault in new[] { false, true })
                {
                    string subFolder = Path.Combine(tempDir, $"{which}-{fault}");
                    using var st = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = subFolder };
                    st.Allocation.Skip47 = which == "recover";
                    if (which == "shadow")
                    {
                        st.Walk.ShadowProofs.Enqueue(cert);
                    }
                    else
                    {
                        st.Recovered[1] = [Fingerprint(real)];
                        st.recoverJobs[1] = Task.FromResult<string?>(cert);
                    }

                    string certPath = Path.Combine(subFolder, "certificates", "rational", "48", "improvement-48.json");
                    Directory.CreateDirectory(Path.GetDirectoryName(certPath)!);
                    using (var locked = fault ? File.Open(certPath + ".tmp", FileMode.Create, FileAccess.Write, FileShare.None) : null)
                    {
                        if (fault)
                            _ = Assert.Throws<IOException>(() => st.Drain([[], []], [new(), new()], round: 8));
                        else
                            _ = st.Drain([[], []], [new(), new()], round: 8);
                    }

                    Assert.Null(st.recoverJobs[1]);
                    Assert.Empty(st.Walk.ShadowProofs);
                    Assert.Equal(fault ? 1 : 0, st.PendingCertificates.Count);

                    string ckpt = Path.Combine(subFolder, "checkpoint.json");
                    using (var writer = new CheckpointWriter(ckpt, initialRound: 0))
                        writer.Save(new Checkpoint(op, 8, [[], []], 60, Live: st), final: true);

                    using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                    restored.directory = subFolder;
                    _ = restored.Drain([[], []], [new(), new()], round: 9);

                    Assert.True(File.Exists(certPath));
                    Assert.True(File.Exists(Path.Combine(Path.GetDirectoryName(certPath)!, "independent-verification.json")));
                    Assert.Equal(48, restored.Certificates["rational"]);
                    Assert.Empty(restored.PendingCertificates);
                    if (which == "recover")
                        Assert.Contains(Fingerprint(real), restored.Recovered[1]);
                }
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// In-process C# IndependentVerifier validates rational certificates, 512-grid dyadic witnesses, and structural
    /// seed/checkpoint bundles over exact BigInteger rationals and rejects corrupted coefficients or seed hashes.
    /// </summary>
    [Fact]
    public void InProcessCSharpIndependentVerifierValidatesDyadicWitnessesAndStructuralCheckpoints()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-csverify-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            // 1. 512-grid dyadic witness + corrupted endpoint rejection.
            string dyadicDir = Path.Combine(tempDir, "dyadic");
            Directory.CreateDirectory(dyadicDir);
            var strassenTerms = Enumerable.Range(0, 7).Select(static r => new
            {
                U = LiveState.Strassen2x2Base[r][..4].Select(static v => v * 512).ToArray(),
                V = LiveState.Strassen2x2Base[r][4..8].Select(static v => v * 512).ToArray(),
                W = LiveState.Strassen2x2Base[r][8..12].Select(static v => v * 512).ToArray(),
            }).ToArray();

            // Build a 4x4 49-term tensor-square witness on the 512 grid.
            var grid49 = new List<object>(49);
            for (int i = 0; i < 7; i++)
            {
                for (int j = 0; j < 7; j++)
                {
                    int[][] legs = [new int[16], new int[16], new int[16]];
                    for (int a = 0; a < 3; a++)
                    {
                        for (int u = 0; u < 4; u++)
                        {
                            for (int v = 0; v < 4; v++)
                                legs[a][(u / 2 * 2 + v / 2) * 4 + u % 2 * 2 + v % 2] = LiveState.Strassen2x2Base[i][4 * a + u] * LiveState.Strassen2x2Base[j][4 * a + v] * 512;
                        }
                    }
                    grid49.Add(new { U = legs[0], V = legs[1], W = legs[2] });
                }
            }
            string witnessPath = Path.Combine(dyadicDir, "best-witness.json");
            File.WriteAllText(witnessPath, JsonSerializer.Serialize(new
            {
                Grid = 512,
                Bounds = new { MaximumTerms = 49, MaximumMagnitude = 2, MaximumDenominator = 8 },
                Initial = grid49,
                Candidate = grid49,
            }));
            IndependentVerifier.VerifyDyadicGpu(dyadicDir);
            using (var vDoc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(dyadicDir, "independent-verification.json"))))
            {
                Assert.True(vDoc.RootElement.GetProperty("verified").GetBoolean());
                Assert.Equal(2, vDoc.RootElement.GetProperty("formulasChecked").GetInt32());
                Assert.True(vDoc.RootElement.GetProperty("corruptionRejected").GetBoolean());
            }

            // Exceeding MaximumTerms, MaximumMagnitude, or valid dyadic bounds must fail verification,
            // while fractional entries such as 3/2 <= 2 and 65/64 <= 64 must pass.
            foreach (var (num, magLimit, denLimit, maxTermsLimit, shouldPass) in new[]
            {
                (768, 2, 8, 50, true),      // 3/2 <= 2, den 2 | 8
                (520, 64, 512, 50, true),   // 65/64 <= 64, den 64 | 512
                (32776, 64, 512, 50, false),// 4097/64 > 64
                (512, 64, 0, 50, false),    // zero MaximumDenominator
                (512, 64, 3, 50, false),    // non-power-of-two MaximumDenominator
                (512, 0, 512, 50, false),   // zero MaximumMagnitude
                (512, 65, 512, 50, false),  // MaximumMagnitude > 64
                (512, 64, 49, 48, false),   // MaximumTerms exceeded
            })
            {
                int[][] firstU = [new int[16], new int[16], new int[16]];
                for (int a = 0; a < 3; a++)
                {
                    for (int u = 0; u < 4; u++)
                    {
                        for (int v = 0; v < 4; v++)
                            firstU[a][(u / 2 * 2 + v / 2) * 4 + u % 2 * 2 + v % 2] = LiveState.Strassen2x2Base[0][4 * a + u] * LiveState.Strassen2x2Base[0][4 * a + v] * 512;
                    }
                }
                int[] splitPart = firstU[0].Select(t => t / 512 * num).ToArray();
                int[] splitRest = firstU[0].Zip(splitPart, static (orig, part) => orig - part).ToArray();
                var candidateTerms = num == 512
                    ? grid49
                    : new List<object>(50)
                    {
                        new { U = splitPart, V = firstU[1], W = firstU[2] },
                        new { U = splitRest, V = firstU[1], W = firstU[2] },
                    }.Concat(grid49.Skip(1)).ToList();

                File.WriteAllText(witnessPath, JsonSerializer.Serialize(new
                {
                    Grid = 512,
                    Bounds = new { MaximumTerms = maxTermsLimit, MaximumMagnitude = magLimit, MaximumDenominator = denLimit },
                    Initial = candidateTerms,
                    Candidate = candidateTerms,
                }));
                if (shouldPass)
                    IndependentVerifier.VerifyDyadicGpu(dyadicDir);
                else
                    _ = Assert.Throws<InvalidDataException>(() => IndependentVerifier.VerifyDyadicGpu(dyadicDir));
            }

            // 2. Structural verifier over 2x2 Strassen seed bank + malformed improvements + bad BankHash rejection.
            string structDir = Path.Combine(tempDir, "structural");
            Directory.CreateDirectory(structDir);
            var scheme2x2 = new
            {
                Side = 2,
                Terms = Enumerable.Range(0, 7).Select(static r => new
                {
                    U = LiveState.Strassen2x2Base[r][..4],
                    V = LiveState.Strassen2x2Base[r][4..8],
                    W = LiveState.Strassen2x2Base[r][8..12],
                }).ToArray(),
            };
            byte[] seedsBytes = JsonSerializer.SerializeToUtf8Bytes(new[] { new { Family = "strassen", Scheme = scheme2x2 } });
            File.WriteAllBytes(Path.Combine(structDir, "seeds.json"), seedsBytes);
            string bankHash = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(seedsBytes));
            File.WriteAllText(Path.Combine(structDir, "checkpoint.json"), JsonSerializer.Serialize(new
            {
                BankHash = bankHash,
                LocalBest = new[] { scheme2x2 },
                RawBest = new[] { scheme2x2 },
                ScheduleBest = new[] { scheme2x2 },
            }));
            Assert.True(IndependentVerifier.VerifyStructural(structDir));
            Assert.True(File.Exists(Path.Combine(structDir, "independent-verification.json")));

            string impPath = Path.Combine(structDir, "improvement-000001.json");
            foreach (string malformed in new[]
            {
                "{}",
                "{\"initial\":null}",
                "{\"initial\":{\"Side\":\"2\"}}",
                "{\"initial\":{\"Side\":200000000000000000}}",
            })
            {
                File.WriteAllText(impPath, malformed);
                Assert.False(IndependentVerifier.VerifyStructural(structDir));
            }
            File.Delete(impPath);

            File.WriteAllText(Path.Combine(structDir, "checkpoint.json"), JsonSerializer.Serialize(new
            {
                BankHash = "0000",
                LocalBest = new[] { scheme2x2 },
                RawBest = new[] { scheme2x2 },
                ScheduleBest = new[] { scheme2x2 },
            }));
            Assert.False(IndependentVerifier.VerifyStructural(structDir));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// CollectLoops passes queueHitsOnly: true when bridging improved loop candidates through OfferOrbit so all
    /// slots and rewards in a loop batch are committed before any lift can fault on a locked field file.
    /// </summary>
    [Fact]
    public void CollectLoopsQueuesAllBridgedOrbitHitsAndRewardsBeforeAttemptingAnyLift()
    {
        using var file = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/binary47.json")));
        int[]? firstCandidate = null, secondCandidate = null;
        int firstErr = 0, secondErr = 0;
        string? firstKey = null;

        foreach (var seed in file.RootElement.GetProperty("seeds").EnumerateArray())
        {
            int[] x = seed.Deserialize<int[]>()!;
            for (int i = 0; i < 47 && secondCandidate == null; i++)
            {
                int[] y = x.ToArray();
                int j = (i + 1) % 47;
                for (int q = 0; q < 16; q++)
                    y[j * Width + q] ^= y[i * Width + q];
                x.AsSpan(j * Width + 16, 32).CopyTo(y.AsSpan(i * Width + 16));
                if (!HasProducts(y))
                    continue;
                int err = CountFieldErrors(y, 2);
                if (err is <= 0 or > 512)
                    continue;
                var (sparse, se, _) = LiveState.SparseOrbitWithFrame(y, 2, err, maxSteps: err > 64 ? 48 : 64);
                var (exact, fe, _) = LiveState.AbsorbAndRefill(sparse, 2);
                if (fe != 0)
                    continue;
                string key = LiveState.ComputeModularEndpointKey(exact, 2);
                if (firstCandidate == null)
                {
                    firstCandidate = y;
                    firstErr = err;
                    firstKey = key;
                }
                else if (key != firstKey)
                {
                    secondCandidate = y;
                    secondErr = err;
                }
            }
            if (secondCandidate != null)
                break;
        }

        Assert.NotNull(firstCandidate);
        Assert.NotNull(secondCandidate);

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-loopbridge-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            foreach (bool queueOnly in new[] { true, false })
            {
                string caseDir = Path.Combine(tempDir, queueOnly ? "queue-only" : "lift-end");
                Directory.CreateDirectory(caseDir);
                using var live = new LiveState { directory = caseDir };
                live.Loops.Add(new LiveModularOrbit.LoopLane { P = 2, Rank = 47, Name = "T0" });
                live.Loops.Add(new LiveModularOrbit.LoopLane { P = 2, Rank = 47, Name = "T1" });
                var lane0 = new LiveModularOrbit.LoopLane { P = 2, Rank = 47, Name = "T0", MinTensor = firstErr, TensorBest = firstCandidate! };
                var lane1 = new LiveModularOrbit.LoopLane { P = 2, Rank = 47, Name = "T1", MinTensor = secondErr, TensorBest = secondCandidate! };
                live.InjectCompletedLoopWorkForTest([(0, lane0, 2.0), (1, lane1, 2.0)]);

                using (var locked = File.Open(Path.Combine(caseDir, "field-2-1.json.tmp"), FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    if (queueOnly)
                        Assert.Null(live.CollectLoops(finish: true, queueHitsOnly: true));
                    else
                        _ = Assert.Throws<IOException>(() => live.CollectLoops(finish: true, queueHitsOnly: false));
                }

                Assert.Equal(2, live.LoopVisits);
                Assert.Equal(2, live.PendingWorkerHits.Count);
                Assert.False(live.HasPendingLoopWorkForTest);
                Assert.Equal(4.0, live.Allocation.Signal[8], precision: 12);
                Assert.Equal(4.0, live.Allocation.LifetimeReward[8], precision: 12);
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// A restored checkpoint with an empty legacy BasisInv ([]) and exhausted CleanExploreBudget == 0 does not
    /// backfill a sheared frame from a weaker non-matching orbit candidate, preserving CleanBestErrors.
    /// </summary>
    [Fact]
    public void LegacyEmptyBasisFrameWithExhaustedCleanBudgetRejectsUnrelatedWeakerOrbitFrame()
    {
        const int rank = 42;
        const int p = 7;
        const string name = "tied/SkewS3";
        int[] orig = LoadFrontierCleanFixture(rank, p);
        var (leader, _, _) = LiveState.SparseOrbitWithFrame(orig, p, CountFieldErrors(orig, p));
        int[] x = leader.ToArray();
        x[0] = (x[0] + 1) % p;
        int xErr = CountFieldErrors(x, p);
        int[] early = leader.ToArray();
        foreach (int idx in new[] { 335, 696 })
            early[idx] = (early[idx] + 1) % p;

        using var state = new LiveState { SuppressNewBackgroundCpuForTest = true };
        _ = state.OfferOrbitForTest(p, name, early, CountFieldErrors(early, p));
        var seedLane = state.PrimeLanes.Single();
        LiveState.AcceptJointFeasible(seedLane, x, xErr);
        // Simulate a 7e9dc16 checkpoint where explicit identity left BasisInv = [] and CleanExploreBudget = 0.
        seedLane.BasisInv = [];
        seedLane.CleanExploreBudget = 0;

        using var loaded = state.Freeze();
        loaded.SuppressNewBackgroundCpuForTest = true;
        var lane = loaded.PrimeLanes.Single();
        loaded.RefreshLaneDualFrameMetrics(lane);
        Assert.Empty(lane.BasisInv);
        Assert.Equal(xErr, lane.CleanBestErrors);
        Assert.Equal(0, lane.CleanExploreBudget);

        int[] y = x.ToArray();
        y[1] = (y[1] + 1) % p;
        int[] source = LiveState.UnapplyBasisFrame(y, LiveState.ComposeShearBasisInv48(null, p, 0, 3, 2, 1), p);
        int sourceErr = CountFieldErrors(source, p);
        _ = loaded.OfferOrbitForTest(p, name, source, sourceErr);

        Assert.True(lane.Best.AsSpan().SequenceEqual(x));
        Assert.True(lane.Current.AsSpan().SequenceEqual(x));
        Assert.True(LiveState.IsIdentityFrame48(lane.BasisInv));
        Assert.Equal(xErr, lane.CleanBestErrors);
    }

    /// <summary>
    /// Direct ConsumeOrRunPrimeBatch collection preserves committed batch rewards when TakeWorkerProof faults on I/O,
    /// and ProcessPendingWorkerHits coalesces byte-identical verified proofs while retaining distinct proofs of equal rank.
    /// </summary>
    [Fact]
    public void DirectPrimeCollectionPreservesEarnedBatchRewardsAcrossLiftFailureAndCoalescesIdenticalVerifiedProofs()
    {
        static int[] BuildX49(int prime)
        {
            int[] y = new int[49 * Width];
            for (int i = 0; i < 7; i++)
            {
                for (int j = 0; j < 7; j++)
                {
                    for (int a = 0; a < 3; a++)
                    {
                        for (int u = 0; u < 4; u++)
                        {
                            for (int v = 0; v < 4; v++)
                                y[(7 * i + j) * Width + a * 16 + (u / 2 * 2 + v / 2) * 4 + u % 2 * 2 + v % 2] = Mod(LiveState.Strassen2x2Base[i][4 * a + u] * LiveState.Strassen2x2Base[j][4 * a + v], prime);
                        }
                    }
                }
            }
            return y;
        }

        int[] a13 = BuildX49(13);
        int[] a7 = BuildX49(7);
        var op = new Options(7, 0, 0, [46], null, Portfolio: true);

        // 1. Direct, checkpoint, and unlocked Prime collection all credit identical Signal[7] and LifetimeReward[7].
        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-directrew-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            double? expectedSignal = null;
            foreach (string scenario in new[] { "direct", "checkpoint", "unlocked" })
            {
                string folder = Path.Combine(tempDir, scenario);
                Directory.CreateDirectory(folder);
                using var state = new LiveState { liveLiftCeiling = 50, Visits = [0, 7], directory = folder };
                var lane = new LiveState.PrimeLane
                {
                    Rank = 46,
                    P = 13,
                    Origin = "H2",
                    Current = LiveState.TraceStart(46, 13, new Random(5), true),
                    Errors = 4097,
                };
                state.PrimeLanes.Add(lane);
                int[] filler = LiveState.TraceStart(46, 13, new Random(73), true);
                int ce = CountFieldErrors(filler, 13);
                _ = state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(lane, filler, ce), (lane, a13, 0)], enqueuePending: true);

                string lockFile = Path.Combine(folder, $"field-13-{(scenario == "unlocked" ? "0" : "1")}.json.tmp");
                using (var locked = File.Open(lockFile, FileMode.Create, FileAccess.Write, FileShare.None))
                {
                    if (scenario == "checkpoint")
                    {
                        _ = Assert.Throws<IOException>(() => state.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false));
                    }
                    else if (scenario == "direct")
                    {
                        _ = Assert.Throws<IOException>(() => state.ConsumeOrRunPrimeBatch(1, 46, 17, batchCount: 1, trials: 64));
                    }
                    else
                    {
                        var res = state.ConsumeOrRunPrimeBatch(1, 46, 17, batchCount: 1, trials: 64);
                        Assert.NotNull(res.Hit);
                        state.Allocation.Charge(7, res.Ms, res.Ms, res.Reward);
                    }
                }

                string ckpt = Path.Combine(folder, "checkpoint.json");
                using (var writer = new CheckpointWriter(ckpt, initialRound: 9))
                    writer.Save(new Checkpoint(op, 10, [[]], 50, Live: state), final: true);

                using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckpt))!.Live!;
                Assert.Equal(1, lane.Gains);
                expectedSignal ??= restored.Allocation.Signal[7];
                Assert.True(expectedSignal.Value > 7.0);
                Assert.Equal(expectedSignal.Value, restored.Allocation.Signal[7], precision: 12);
                Assert.Equal(expectedSignal.Value, restored.Allocation.LifetimeReward[7], precision: 12);
                if (scenario != "unlocked")
                    Assert.Equal(49 * Width, restored.TakeWorkerProof(50)?.Length);
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }

        // 2. Canonical F13 + F7 endpoints lifting to the exact same integer array coalesce to 1 proof,
        //    whereas distinct two-prime lifts of equal rank retain both distinct proofs.
        {
            int[] canonical = LiveState.TryReconstructRationalMultiPrimeCrt([a13, a7], [13, 7])
                ?? throw new InvalidOperationException("Expected canonical CRT control");
            int[] x13 = canonical.Select(static n => Mod(n / Scale, 13)).ToArray();
            int[] x7 = canonical.Select(static n => Mod(n / Scale, 7)).ToArray();

            using var sameState = new LiveState { liveLiftCeiling = 50, Visits = [0, 7] };
            var l13 = new LiveState.PrimeLane { Rank = 46, P = 13, Origin = "H2", Current = LiveState.TraceStart(46, 13, new Random(5), true), Errors = 4097 };
            var l7 = new LiveState.PrimeLane { Rank = 46, P = 7, Origin = "H2", Current = LiveState.TraceStart(46, 7, new Random(5), true), Errors = 4097 };
            sameState.PrimeLanes.Add(l13);
            sameState.PrimeLanes.Add(l7);
            _ = sameState.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(l13, x13, 0), (l7, x7, 0)], enqueuePending: true);
            sameState.CollectPrimeWorkers(finish: true);

            Assert.Single(sameState.PendingWorkerHits);
            int[]? first = sameState.TakeWorkerProof(50);
            Assert.NotNull(first);
            Assert.True(Exact(first));
            Assert.Null(sameState.TakeWorkerProof(50));
        }

        {
            using var distinctState = new LiveState { liveLiftCeiling = 50, Visits = [0, 7] };
            var l13 = new LiveState.PrimeLane { Rank = 46, P = 13, Origin = "H2", Current = LiveState.TraceStart(46, 13, new Random(5), true), Errors = 4097 };
            var l7 = new LiveState.PrimeLane { Rank = 46, P = 7, Origin = "H2", Current = LiveState.TraceStart(46, 7, new Random(5), true), Errors = 4097 };
            distinctState.PrimeLanes.Add(l13);
            distinctState.PrimeLanes.Add(l7);
            _ = distinctState.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(l13, a13, 0), (l7, a7, 0)], enqueuePending: true);
            distinctState.CollectPrimeWorkers(finish: true);

            Assert.Equal(2, distinctState.PendingWorkerHits.Count);
            int[]? p1 = distinctState.TakeWorkerProof(50);
            int[]? p2 = distinctState.TakeWorkerProof(50);
            Assert.NotNull(p1);
            Assert.NotNull(p2);
            Assert.False(p1.AsSpan().SequenceEqual(p2));
            Assert.Null(distinctState.TakeWorkerProof(50));
        }
    }

    /// <summary>
    /// Isolating Walk.Graph.Survey, WideTick, BeamTick, and Walk.Pending inside DrainIntoQueue and clearing
    /// faulted graph tasks before awaiting ensures a survey or beam fault never loses pending walk discoveries.
    /// </summary>
    [Fact]
    public void GraphSurveyAndBeamFaultsNeverLosePendingExactWalkDiscoveries()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        int[] proof = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-surveyfault-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string? prevSkipBuild = Environment.GetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD");
        Environment.SetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD", "1");
        try
        {
            foreach (bool injectSurveyFault in new[] { true, false })
            {
                string output = Path.Combine(tempDir, $"run-{injectSurveyFault}");
                Directory.CreateDirectory(output);
                string ckptPath = Path.Combine(output, "checkpoint.json");
                var opts = new Options(17, 4, 1, PortfolioRanks, null, Portfolio: true);
                using var state = new LiveState
                {
                    liveLiftCeiling = 50,
                    Visits = [0, 7],
                    directory = output,
                    Seeded = true,
                    LabSeeded = true,
                    CatalogSeeded = true,
                    SuppressNewBackgroundCpuForTest = true,
                };
                state.Walk.Graph.Initialize([]);
                var cp = new Checkpoint(opts, 0, Array.ConvertAll(PortfolioRanks, static _ => Array.Empty<Candidate>()), 0, Live: state);
                using (var writer = new CheckpointWriter(ckptPath, initialRound: 0))
                    writer.Save(cp, final: true);

                state.Walk.maxPendingWalkRank = 48;
                state.Walk.Pending.Enqueue(new(0, Scale, proof));
                if (injectSurveyFault)
                    state.Walk.Graph.job = Task.FromException<LiveQuotient.SurveyBatch>(new IOException("survey fault"));

                var req = new RunArguments(opts, output, true, true, false, false, 0, 0, 5, null, [], []);
                if (injectSurveyFault)
                {
                    var ex = Assert.Throws<IOException>(() => ExecuteSearchRunForTest(req, cp, ckptPath));
                    Assert.Equal("survey fault", ex.Message);
                }
                else
                {
                    ExecuteSearchRunForTest(req, cp, ckptPath);
                }

                Assert.Null(state.Walk.Graph.job);
                Assert.Empty(state.Walk.Pending);
                Assert.Single(state.PendingWorkerHits);

                using var restored = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckptPath))!.Live!;
                Assert.Empty(restored.Walk.Pending);
                Assert.Single(restored.PendingWorkerHits);
                int[]? recovered = restored.TakeWorkerProof(50);
                Assert.NotNull(recovered);
                Assert.True(recovered.AsSpan().SequenceEqual(proof));
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD", prevSkipBuild);
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// FlushPendingCertificates validates both rational and quadratic certificates in memory before writing to disk,
    /// rejecting corrupted formulas while preserving any existing valid certificate file and publishing valid Q(i) embeds.
    /// </summary>
    [Fact]
    public void CorruptedRationalAndQuadraticPendingCertificatesAreRejectedBeforeOverwritingValidFiles()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        int[] proof = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");
        string validCert = LiveReconstruction.Recover(Array.ConvertAll(proof, static v => v / (double)Scale), null)
            ?? throw new InvalidOperationException("Expected valid rational certificate");

        static string BuildQiCertificate(int[] scaledFactors)
        {
            var terms = Enumerable.Range(0, 48).Select(t =>
            {
                string[][] Leg(int j) => Enumerable.Range(0, 16).Select(i =>
                {
                    int n = scaledFactors[t * Width + j * 16 + i];
                    return j == 2 ? new[] { $"{n}/{Scale}", "0" } : new[] { "0", $"{(j == 0 ? n : -n)}/{Scale}" };
                }).ToArray();
                return new { U = Leg(0), V = Leg(1), W = Leg(2) };
            }).ToArray();
            return JsonSerializer.Serialize(new { Side = 4, Field = "Q(i)", Radicand = -1, Terms = terms });
        }

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-certguard-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            // 1. Corrupted Q(i) certificate is rejected without creating a file or recording Certificates["quadratic--1"].
            {
                string qDir = Path.Combine(tempDir, "bad-qi");
                Directory.CreateDirectory(qDir);
                int[] broken = proof.ToArray();
                broken[0] += Scale;
                Assert.False(Exact(broken));

                using var st = new LiveState { directory = qDir };
                st.QueuePendingCertificate(BuildQiCertificate(broken));
                using var restored = st.Freeze();
                restored.directory = qDir;

                _ = Assert.Throws<InvalidDataException>(() => restored.FlushPendingCertificates());
                Assert.False(File.Exists(Path.Combine(qDir, "certificates", "quadratic--1", "48", "improvement-48.json")));
                Assert.Empty(restored.Certificates);
                Assert.Empty(restored.PendingCertificates);
            }

            // 2. Valid Q(i) certificate validates and publishes cleanly.
            {
                string goodQiDir = Path.Combine(tempDir, "good-qi");
                Directory.CreateDirectory(goodQiDir);
                using var st = new LiveState { directory = goodQiDir };
                st.QueuePendingCertificate(BuildQiCertificate(proof));
                st.FlushPendingCertificates();

                Assert.True(File.Exists(Path.Combine(goodQiDir, "certificates", "quadratic--1", "48", "improvement-48.json")));
                Assert.Equal(48, st.Certificates["quadratic--1"]);
                Assert.Empty(st.PendingCertificates);
            }

            // 3. Corrupted rational certificate never overwrites an existing verified improvement-48.json file.
            {
                string rDir = Path.Combine(tempDir, "preserve-rational");
                string existingFile = ResearchPath(rDir, 48);
                Directory.CreateDirectory(Path.GetDirectoryName(existingFile)!);
                File.WriteAllText(existingFile, validCert);
                IndependentVerifier.VerifyDyadicGpu(Path.GetDirectoryName(existingFile)!);

                var node = System.Text.Json.Nodes.JsonNode.Parse(validCert)!;
                string u0 = node["Terms"]![0]!["U"]![0]!.GetValue<string>();
                node["Terms"]![0]!["U"]![0] = u0 == "0" ? "1" : "0";
                string badCert = node.ToJsonString();

                using var st = new LiveState { directory = rDir };
                st.QueuePendingCertificate(badCert);
                using var restart = st.Freeze();
                restart.directory = rDir;

                _ = Assert.Throws<InvalidDataException>(() => restart.FlushPendingCertificates());
                Assert.Equal(validCert, File.ReadAllText(existingFile));
                Assert.Empty(restart.PendingCertificates);
                double[] recovered = RestoreIdentity(rDir, saved: null, highestRank: 48)!;
                Assert.Equal(proof.Length, recovered.Length);
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Deferred verified proofs at or above the incumbent promotion ceiling survive 0, 1, and multiple live rounds
    /// without short-circuiting rounds or being discarded when PromoteLive returns false.
    /// </summary>
    [Fact]
    public void DeferredProofAtIncumbentCeilingSurvivesZeroOneAndMultipleLiveRoundsWithoutRedispatch()
    {
        const int p = 13;
        var (x48, _) = BuildExactRank48And49ControlsMod13();
        int[] proof = LiftField(x48, p, out _) ?? throw new InvalidOperationException("Expected rank-48 control lift");

        string tempDir = Path.Combine(Path.GetTempPath(), $"ms-deferrounds-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string? prevSkipBuild = Environment.GetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD");
        Environment.SetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD", "1");
        try
        {
            foreach (int rounds in new[] { 0, 1, 4 })
            {
                string output = Path.Combine(tempDir, $"rounds-{rounds}");
                Directory.CreateDirectory(output);
                string ckptPath = Path.Combine(output, "checkpoint.json");
                var opts = new Options(17, 4, 1, PortfolioRanks, null, Portfolio: true);
                using var state = new LiveState
                {
                    liveLiftCeiling = 50,
                    Visits = [0, 7],
                    directory = output,
                    Seeded = true,
                    CatalogSeeded = true,
                    SuppressNewBackgroundCpuForTest = true,
                    SimulateCpuOnlyDispatchForTest = true,
                };
                state.Allocation.Exclude47();
                state.QueueVerifiedProof(proof);

                var cp = new Checkpoint(opts, 0, Array.ConvertAll(PortfolioRanks, static _ => Array.Empty<Candidate>()), 0, Live: state);
                var req = new RunArguments(opts, output, false, true, true, false, 0, rounds, 5, null, [], []);
                ExecuteSearchRunForTest(req, cp, ckptPath);

                var saved = JsonSerializer.Deserialize<Checkpoint>(File.ReadAllBytes(ckptPath))!;
                Assert.Equal(rounds, saved.Rounds);
                using var restored = saved.Live!;
                Assert.Single(restored.PendingWorkerHits);
                Assert.Equal(48 * Width, restored.TakeWorkerProof(50)?.Length);
                Assert.Empty(Directory.GetFiles(output, "improvement-*.json"));
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("MATRIX_SKIP_AUTO_BUILD", prevSkipBuild);
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    /// <summary>
    /// Offering a sheared source whose SparseOrbitWithFrame reduces back to the exact incumbent leader factors
    /// (rawImproved == false, sparse.SequenceEqual(lane.Best)) does not overwrite a legacy empty [] identity frame.
    /// </summary>
    [Fact]
    public void MatchingWorkingFactorsFromShearedSourcePreserveLegacyEmptyIdentityFrameAndCleanBest()
    {
        const int rank = 42;
        const int p = 7;
        const string name = "tied/SkewS3";
        int[] orig = LoadFrontierCleanFixture(rank, p);
        var (leader, le, _) = LiveState.SparseOrbitWithFrame(orig, p, CountFieldErrors(orig, p));
        int[] early = leader.ToArray();
        foreach (int idx in new[] { 335, 696 })
            early[idx] = (early[idx] + 1) % p;

        using var state = new LiveState { SuppressNewBackgroundCpuForTest = true };
        _ = state.OfferOrbitForTest(p, name, early, CountFieldErrors(early, p));
        var seedLane = state.PrimeLanes.Single();
        LiveState.AcceptJointFeasible(seedLane, leader, le);
        seedLane.BasisInv = [];
        seedLane.CleanExploreBudget = 16;

        using var loaded = state.Freeze();
        loaded.SuppressNewBackgroundCpuForTest = true;
        var lane = loaded.PrimeLanes.Single();
        loaded.RefreshLaneDualFrameMetrics(lane);
        Assert.Empty(lane.BasisInv);
        Assert.Equal(le, lane.CleanBestErrors);

        int[] source = LiveState.UnapplyBasisFrame(leader, LiveState.ComposeShearBasisInv48(null, p, 0, 3, 2, 1), p);
        int sourceErr = CountFieldErrors(source, p);
        var (sparse, se, _) = LiveState.SparseOrbitWithFrame(source, p, sourceErr);
        Assert.True(sparse.AsSpan().SequenceEqual(leader));
        Assert.Equal(le, se);

        _ = loaded.OfferOrbitForTest(p, name, source, sourceErr);
        Assert.True(lane.Best.AsSpan().SequenceEqual(leader));
        Assert.True(lane.Current.AsSpan().SequenceEqual(leader));
        Assert.True(LiveState.IsIdentityFrame48(lane.BasisInv));
        Assert.Equal(le, lane.CleanBestErrors);
    }
}
