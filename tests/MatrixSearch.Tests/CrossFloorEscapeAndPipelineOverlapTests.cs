using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>
/// Regression tests for cross-flattening error-floor escape and FloorBest retention, cascaded and round-trip
/// three-phase cross-prime CRT synthesis, candidate-shared inline exact-flat budgeting, async Signed post-processing
/// pipeline drainage, and width-capped nonlinear projection stall handling.
/// </summary>
[Collection("LiveStateWorkers")]
public sealed class CrossFloorEscapeAndPipelineOverlapTests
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

    // Verified R45 F7 FullFeasible partial-monomial-identity cross-floor trap (18 errors == 18 target holes == 64 - 46).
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

    private static int[] LoadFrontierCleanFixture(int rank, int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/lower_frontier40_46.json")));
        var laneJson = doc.RootElement.GetProperty("FrontierLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p);
        return laneJson.GetProperty("CleanBest").Deserialize<int[]>()!;
    }

    /// <summary>
    /// TryLiftCrossFlatteningFloor strictly lifts min_a rk(Psi_a) out of a partial-monomial-identity cross-flattening
    /// floor trap while preserving FullFeasible; UpdateFeasibleChampions retains FloorBest, RefreshLaneDualFrameMetrics
    /// preserves it on resume, BuildWindowGuard rejects collapses back to the old floor, and reaching a FeasibleBest
    /// score at or below FloorBestCrossFloor clears FloorBest automatically.
    /// </summary>
    [Fact]
    public void CrossFlatteningFloorEscapeLiftsPinnedLeaderPopulatesFloorBestAndGuardsDescent()
    {
        const int rank = 45;
        const int p = 7;
        int[] baseX = Array.ConvertAll(Convert.FromBase64String(R45F7PinnedFloorBase64), static b => (int)b);
        Assert.Equal(rank * Width, baseX.Length);
        Assert.True(LiveState.FullFeasible(baseX, p));

        int[] baseRes = FieldResidual(baseX, p);
        int baseErr = baseRes.Length - baseRes.AsSpan().Count(0);
        int baseMinCf = LiveState.MinCrossFlatteningRank(baseX, p, baseRes);
        int baseFloor = 64 - baseMinCf;
        Assert.Equal(18, baseErr);
        Assert.Equal(18, baseFloor);
        Assert.Equal(18, LiveState.CountTargetHoles(baseRes));

        int targetMinCf = Math.Min(64, Math.Max(64 - baseFloor + 1, 64 - baseErr + 1));
        bool lifted = LiveState.TryLiftCrossFlatteningFloor(
            baseX, p, targetMinCf, new Random(20261231),
            out int[] liftedX, out int liftedErr, out int liftedMinCf);

        Assert.True(lifted);
        Assert.True(LiveState.FullFeasible(liftedX, p));
        Assert.Equal(CountFieldErrors(liftedX, p), liftedErr);
        Assert.Equal(LiveState.MinCrossFlatteningRank(liftedX, p), liftedMinCf);
        Assert.True(liftedMinCf >= targetMinCf);
        Assert.True(64 - liftedMinCf < baseErr);
        Assert.True(liftedErr <= baseErr + 16);

        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        var lane = new LiveState.PrimeLane
        {
            Rank = rank,
            P = p,
            Origin = "orbit/Split",
            OwnerState = state,
            Best = baseX,
            Current = baseX,
            Errors = baseErr,
        };
        state.PrimeLanes.Add(lane);

        LiveState.UpdateFeasibleChampions(lane, baseX, baseErr, out bool initRec, residual: baseRes, precheckedFeasible: true);
        Assert.True(initRec);
        Assert.True(lane.IsPinnedAtCrossFloor);
        Assert.False(lane.HasActiveFloorEscape);

        LiveState.UpdateFeasibleChampions(lane, liftedX, liftedErr, out bool floorRec, precheckedFeasible: true);
        Assert.True(floorRec);
        Assert.True(lane.HasActiveFloorEscape);
        Assert.Equal(liftedErr, lane.FloorBestErrors);
        Assert.Equal(64 - liftedMinCf, lane.FloorBestCrossFloor);
        Assert.Equal(liftedMinCf, lane.FloorBestMinCrossRank);
        Assert.Equal(1, lane.FloorEscapeGains);

        // Parent selection and recruitment rotation must expose FloorBest while active.
        bool sawFloorParent = false;
        for (long turn = 0; turn < 24; turn++)
        {
            if (lane.SelectFeasibleParent(turn).Factors.AsSpan().SequenceEqual(liftedX))
                sawFloorParent = true;
        }
        Assert.True(sawFloorParent);

        // Checkpoint refresh must revalidate FloorBest and preserve FloorEscapeGains.
        state.RefreshLaneDualFrameMetrics(lane);
        Assert.True(lane.HasActiveFloorEscape);
        Assert.Equal(liftedErr, lane.FloorBestErrors);
        Assert.Equal(1, lane.FloorEscapeGains);

        // BuildWindowGuard with minCrossRankGuard must accept liftedX and reject collapsing back to baseX.
        var guard = LiveDefect.BuildWindowGuardForTest(liftedX, p, lane, minCrossRankGuard: targetMinCf);
        Assert.True(guard(liftedX));
        Assert.False(guard(baseX));

        // Verify FloorBest auto-clears whenever FeasibleBest subsequently drops to <= FloorBestCrossFloor.
        lane.FloorBestCrossFloor = baseErr;
        int[] worseFeas = liftedX;
        lane.FeasibleBest = worseFeas;
        lane.FeasibleErrors = liftedErr;
        LiveState.UpdateFeasibleChampions(lane, baseX, baseErr, out bool clearedRec, residual: baseRes, precheckedFeasible: true);
        Assert.True(clearedRec);
        Assert.Empty(lane.FloorBest);
        Assert.Equal(4097, lane.FloorBestErrors);
        Assert.False(lane.HasActiveFloorEscape);
    }

    /// <summary>
    /// Three-phase cross-prime clean transfer cascades single-prime transfers into two-prime InChart CRT synthesis,
    /// triggers transfer when an equal-error CleanBest update improves transferable structural quality (shear failures
    /// or target holes), and upgrades sibling primes via shared-pivot CRT.
    /// </summary>
    [Fact]
    public void CascadedCrossPrimeCrtAndEqualErrorStructuralTriggerUpgradeSiblingCleanRecords()
    {
        const int rank = 46;
        int[] f7Clean = LoadFrontierCleanFixture(rank, 7);
        int[] f11Clean = LoadFrontierCleanFixture(rank, 11);
        int[] f13Clean = LoadFrontierCleanFixture(rank, 13);

        // Verify cascaded transfer from a single populated F7 lane into empty F11 and F13 lanes (Phase 1 -> Phase 2 CRT).
        using var cascadedState = new LiveState();
        cascadedState.Allocation.Skip47 = true;
        foreach (int p in new[] { 7, 11, 13 })
        {
            cascadedState.PrimeLanes.Add(new LiveState.PrimeLane
            {
                Rank = rank,
                P = p,
                Origin = "orbit/Split",
                OwnerState = cascadedState,
            });
        }

        int[] f7Res = FieldResidual(f7Clean, 7);
        int f7Err = f7Res.Length - f7Res.AsSpan().Count(0);
        var f7Sub = LiveState.Evaluate216(f7Clean, 7, null, f7Res);
        LiveState.UpdateProtectedCleanArchive(
            cascadedState.PrimeLanes[0], f7Clean, f7Err, f7Res, in f7Sub,
            isRefresh: false, out bool seededF7, allowCrossPrimeTransfer: true);
        Assert.True(seededF7);
        // Unedited single-prime projections share pSrc's balanced integer lift and must not burn redundant CRT calls.
        Assert.Equal(2, cascadedState.CrossPrimeTransfersTried);
        Assert.Equal(0, cascadedState.CrossPrimeCrtTried);

        // Verify equal-error structural tie-breaker (fewer shear failures / target holes at equal error) triggers
        // cross-prime transfer and exercises multi-prime InChart CRT across populated sibling lanes.
        using var tieBreakState = new LiveState();
        tieBreakState.Allocation.Skip47 = true;
        var f7Lane = new LiveState.PrimeLane { Rank = rank, P = 7, Origin = "orbit/Split", OwnerState = tieBreakState };
        var f11Lane = new LiveState.PrimeLane { Rank = rank, P = 11, Origin = "orbit/Split", OwnerState = tieBreakState };
        var f13Lane = new LiveState.PrimeLane { Rank = rank, P = 13, Origin = "orbit/Split", OwnerState = tieBreakState };
        tieBreakState.PrimeLanes.AddRange([f7Lane, f11Lane, f13Lane]);

        int[] f11Res = FieldResidual(f11Clean, 11);
        int f11Err = f11Res.Length - f11Res.AsSpan().Count(0);
        var f11Sub = LiveState.Evaluate216(f11Clean, 11, null, f11Res);
        LiveState.UpdateProtectedCleanArchive(f11Lane, f11Clean, f11Err, f11Res, in f11Sub, isRefresh: true, out _);

        int[] f13Res = FieldResidual(f13Clean, 13);
        int f13Err = f13Res.Length - f13Res.AsSpan().Count(0);
        var f13Sub = LiveState.Evaluate216(f13Clean, 13, null, f13Res);
        LiveState.UpdateProtectedCleanArchive(f13Lane, f13Clean, f13Err, f13Res, in f13Sub, isRefresh: true, out _);

        // Pre-seed f7Lane at the SAME error count f7Err with artificially worse recorded shear failures so an equal-error
        // structural upgrade exercises the new UpdateProtectedCleanArchive transfer trigger.
        var realInfo = LiveState.BuildPrecomputedCleanInfo(f7Lane, f7Clean, 7, f7Err, f7Res, in f7Sub);
        int[] dummyPrev = f7Clean.ToArray();
        var worseInfo = realInfo with
        {
            ShearFailures = Math.Min(8, (realInfo.ShearFailures ?? 0) + 2),
            TargetHoles = realInfo.TargetHoles + 2,
        };
        LiveState.UpdateProtectedCleanArchive(f7Lane, dummyPrev, f7Err, f7Res, in f7Sub,
            isRefresh: true, out _, allowCrossPrimeTransfer: false, precomputedClean: worseInfo);
        long triedBefore = tieBreakState.CrossPrimeTransfersTried;

        LiveState.UpdateProtectedCleanArchive(f7Lane, f7Clean, f7Err, f7Res, in f7Sub,
            isRefresh: false, out bool upgradedAtEqualErr, allowCrossPrimeTransfer: true, precomputedClean: realInfo);
        Assert.True(upgradedAtEqualErr);
        Assert.True(tieBreakState.CrossPrimeTransfersTried > triedBefore,
            "Equal-error structural improvement on CleanBest must trigger cross-prime transfer");
        Assert.True(tieBreakState.CrossPrimeCrtTried > 0,
            "Expected multi-prime InChart CRT attempts across populated sibling clean records");

        long triedAfterUpgrade = tieBreakState.CrossPrimeTransfersTried;
        LiveState.UpdateProtectedCleanArchive(f7Lane, f7Clean, f7Err, f7Res, in f7Sub,
            isRefresh: false, out bool duplicateOffer, allowCrossPrimeTransfer: true, precomputedClean: realInfo);
        Assert.False(duplicateOffer);
        Assert.Equal(triedAfterUpgrade, tieBreakState.CrossPrimeTransfersTried);
    }

    /// <summary>
    /// Passing a zero inline flat budget queues unresolved exact-flat drop sets onto flatWorker without blocking inline,
    /// and the async pendingSigned pipeline blocks premature StageSignedBatch prefetching until commit while flushing
    /// deferred rewards cleanly on CollectPrimeWorkers(finish: true).
    /// </summary>
    [Fact]
    public void CandidateInlineFlatBudgetAndAsyncPendingSignedPipelineDrainCleanly()
    {
        const int rank = 45;
        const int p = 7;
        int[] x = LoadCleanFixture(rank, p);
        int[] res = FieldResidual(x, p);
        var sub = LiveState.Evaluate216(x, p, null, res);
        int cfMin = LiveState.MinCrossFlatteningRank(x, p, res);

        int boundedFast = LiveState.MinReplacementBoundBounded(
            x, p, res, cfMin, maxUsefulBound: 16, basisInv48: null, precomputedSub216: sub,
            flatInlineBudgetMs: 0.0, screenMaxSets: 64);
        int boundedWide = LiveState.MinReplacementBoundBounded(
            x, p, res, cfMin, maxUsefulBound: 16, basisInv48: null, precomputedSub216: sub,
            flatInlineBudgetMs: 0.75, screenMaxSets: 256);
        Assert.InRange(boundedFast, 1, 17);
        Assert.InRange(boundedWide, 1, 17);

        using var state = new LiveState { directory = "." };
        state.Allocation.Skip47 = true;
        int sWidth = 46 * Width;
        int tWidth = 45 * Width;
        int[] sStart = LiveState.SignedStart("H2", 7, new Random(11));
        var tPlan = new LiveModularOrbit.TiedPlan("A4", 7, 45);
        int[] tStart = tPlan.Draw(new Random(13));
        Assert.Equal(sWidth, sStart.Length);
        Assert.Equal(tWidth, tStart.Length);

        int sErr = CountFieldErrors(sStart, 7);
        int tErr = CountFieldErrors(tStart, 7);
        var sLane = new LiveState.PrimeLane
        {
            Rank = 46,
            P = 7,
            Origin = "H2",
            Best = sStart,
            Current = sStart,
            Errors = sErr + 5, // Ensure commit observes an error drop and records positive reward.
        };
        var tLane = new LiveState.PrimeLane
        {
            Rank = 45,
            P = 7,
            Origin = "A4",
            Best = tStart,
            Current = tStart,
            Errors = tErr,
        };
        state.SignedLanes.Add(sLane);
        state.TiedLanes.Add(tLane);

        var plan = state.PlanSignedJobsReadOnly(seed: 101, pairs: 1, signedTrials: 64, tiedTrials: 64);
        var gate = new ManualResetEventSlim(false);
        var bgTask = Task.Run(() => gate.Wait(TimeSpan.FromSeconds(5)));
        try
        {
            state.StageSyntheticPendingSignedForTest(
                plan,
                [(sStart, sErr, 1.0f), (tStart, tErr, 1.0f)],
                processMs: 2.0,
                work: bgTask);

            Assert.True(state.HasPendingBackgroundCpuWork());

            // StageSignedBatch must refuse to prefetch stale Current while pendingSigned is still active.
            state.StageSignedBatch(seed: 202, pairs: 1, signedTrials: 64, tiedTrials: 64);
            Assert.False(state.HasStagedSignedForTest);

            // Non-blocking collection returns immediately while bgTask is still incomplete.
            state.CollectPrimeWorkers(finish: false);
            Assert.True(state.HasPendingBackgroundCpuWork());

            // Releasing bgTask and draining flushes both the lane gain and deferred SignedEngine allocation reward.
            double signalBefore = state.Allocation.Signal[8];
            gate.Set();
            state.CollectPrimeWorkers(finish: true);

            Assert.False(state.HasPendingBackgroundCpuWork());
            Assert.Equal(sErr, sLane.Errors);
            Assert.True(state.Allocation.Signal[8] > signalBefore);
        }
        finally
        {
            gate.Set();
            gate.Dispose();
        }
    }

    /// <summary>
    /// Width-capped nonlinear support projection reaches quotient compatibility on R42 clean strict covers while
    /// bounding non-improving swap churn on R43 clean covers.
    /// </summary>
    [Fact]
    public void NonlinearProjectionPreservesCleanCompatibilityWhileCappingStalledSwapChurn()
    {
        int[] r42 = LoadFrontierCleanFixture(42, 7);
        bool ok42 = LiveState.TryMultiProductNonlinearRepair(
            r42, 7, null, [], new Random(1000),
            out int[] escaped42, out ulong mask42, out _, out _,
            out _, out _, out _, out _, out _, out var cov42,
            strictSingleLegHelpers: true, allowPartialCover: false);
        Assert.True(ok42);
        Assert.NotEqual(0UL, mask42);
        Assert.True(LiveState.FullFeasible(escaped42, 7));
        Assert.True(cov42.ProjectedTested);
        Assert.True(cov42.ProjectedCompatible);

        int[] r43 = LoadFrontierCleanFixture(43, 7);
        LiveState.TryMultiProductNonlinearRepair(
            r43, 7, null, [], new Random(1000),
            out _, out _, out _, out _,
            out _, out _, out _, out _, out _, out var cov43,
            strictSingleLegHelpers: true, allowPartialCover: false);
        Assert.True(cov43.ProjectedTested);
        Assert.True(cov43.ProjectedReselections <= 32,
            $"Expected stalled width-capped projection to cap reselections <= 32, got {cov43.ProjectedReselections}");
    }
}
