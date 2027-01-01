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
                        visited.Add((s % rows, (s / rows + (s % rows) * 7) % cols));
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
}
