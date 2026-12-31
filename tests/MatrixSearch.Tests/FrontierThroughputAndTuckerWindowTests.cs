using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>
/// Regression tests for Joint exact-block commit accounting, lower-rank F13 and pipelined merit scheduling,
/// async cross-prime/CRT clean transfers, non-blocking periodic checkpoint capture, and Tucker-core window exchanges.
/// </summary>
[Collection("LiveStateWorkers")]
public sealed class FrontierThroughputAndTuckerWindowTests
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

    private static int[] LoadExact48Mod(int p)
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

        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        int n = terms.GetArrayLength();
        int[] exact48 = new int[n * Width];
        int tIdx = 0;
        foreach (var term in terms.EnumerateArray())
        {
            var u = term.GetProperty("U");
            var v = term.GetProperty("V");
            var w = term.GetProperty("W");
            for (int c = 0; c < 16; c++)
            {
                exact48[Width * tIdx + c] = ParseMod(u[c].GetString()!, p);
                exact48[Width * tIdx + 16 + c] = ParseMod(v[c].GetString()!, p);
                exact48[Width * tIdx + 32 + c] = ParseMod(w[c].GetString()!, p);
            }
            tIdx++;
        }
        return exact48;
    }

    /// <summary>
    /// OfferJointCandidate computes and passes the candidate residual into Evaluate216 and AcceptJointFeasible
    /// so Joint-discovered champions record their true exact 2x2x2 block counts and promote ExactBlockBest.
    /// </summary>
    [Fact]
    public void JointCommitPopulatesExactBlocksAndPromotesExactBlockBest()
    {
        const int rank = 44;
        const int p = 7;
        int[] cand = LoadCleanFixture(rank, p);
        int[] candRes = FieldResidual(cand, p);
        int candErr = candRes.Length - candRes.AsSpan().Count(0);
        int expectedExact = LiveState.Evaluate216(cand, p, null, candRes).ExactBlocks;
        Assert.True(expectedExact > 0);

        // Start the lane from a worse feasible parent so the Joint commit promotes CleanBest and ExactBlockBest.
        int[] parent = cand.ToArray();
        for (int pos = 0; pos < parent.Length; pos++)
        {
            if (parent[pos] == 0)
                continue;
            int orig = parent[pos];
            parent[pos] = orig % (p - 1) + 1;
            if (LiveState.FullFeasible(parent, p) && CountFieldErrors(parent, p) > candErr)
                break;
            parent[pos] = orig;
        }
        int parentErr = CountFieldErrors(parent, p);
        Assert.True(parentErr > candErr);

        var lane = new LiveState.PrimeLane
        {
            Rank = rank,
            P = p,
            Origin = "orbit/Split",
            Best = parent,
            Current = parent,
            Errors = parentErr,
            FeasibleBest = parent,
            FeasibleErrors = parentErr,
        };
        var defect = new LiveDefect();
        defect.ProbeOfferPrimeJointCandidate(lane, cand, candErr);

        Assert.Equal(expectedExact, lane.CleanBestExactBlocks);
        Assert.Equal(expectedExact, lane.BlockBestExactBlocks);
        Assert.Equal(expectedExact, lane.ExactBlockBestCount);
        Assert.True(lane.ExactBlockBest.AsSpan().SequenceEqual(cand));
    }

    /// <summary>
    /// Lower-rank Prime scheduling grants F13 frontier parity, keeps low-shear / low-hole above-ceiling clean
    /// basins permanently active, and differentiates merit visits across 16-slot batches without stale continuations.
    /// </summary>
    [Fact]
    public void LowerPrimeSchedulerGrantsF13ParityPermanentCleanFocusAndMeritWithoutStaleContinuations()
    {
        const int rank = 45;
        int w = rank * Width;
        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        state.LowerGpu.PrimeSlots = 2_000;

        for (int i = 0; i < 18; i++)
        {
            int p = i % 3 == 0 ? 7 : i % 3 == 1 ? 11 : 13;
            bool isLeader = i is 2 or 5; // i == 2 is F13!
            var dummy = new int[w];
            dummy[0] = 1;
            var lane = new LiveState.PrimeLane
            {
                Rank = rank,
                P = p,
                Origin = $"test/{i}",
                Best = dummy,
                Current = dummy,
                Errors = isLeader ? 18 : 90,
                FeasibleBest = dummy,
                FeasibleErrors = isLeader ? 18 : 90,
                FeasibleNonlinearCover = isLeader ? 2 : 12,
                CleanBest = isLeader ? dummy : [],
                CleanBestErrors = isLeader ? 110 : 4097, // Above BlockErrorCeiling(45) = 92
                CleanBestShearFailures = isLeader ? 1 : 9,
                CleanBestTargetHoles = isLeader ? 2 : 64,
                CleanExploreBudget = 0,
            };
            state.PrimeLanes.Add(lane);
        }

        var f13Leader = state.PrimeLanes[2];
        var f13Bystander = state.PrimeLanes[8];
        Assert.Equal(13, f13Leader.P);
        Assert.True(f13Leader.HasPermanentCleanFocus);
        Assert.True(f13Leader.HasActiveProtectedClean);
        Assert.True(f13Leader.IsPriorityFrontier);
        Assert.True(f13Leader.FrontierWeight >= 4);
        Assert.Equal(1, f13Bystander.FrontierWeight);

        // Simulate 120 eight-slot waves on rank 45; in-flight overlaps must switch to UseAnchor (IsContinuation == false).
        for (int wave = 0; wave < 120; wave++)
        {
            var prev = state.PlanPrimeSlotsForTest(rank, 1000 + wave, batchCount: 8, trials: 64, advanceVisits: false);
            var inFlightSet = prev.Select(s => s.Lane).ToHashSet();
            for (int i = 0; i < prev.Length; i++)
                prev[i].Lane.Visits++;
            state.PrimeDispatches += prev.Length;

            var next = state.PlanPrimeSlotsForTest(rank, 5000 + wave, batchCount: 8, trials: 64, advanceVisits: true);
            for (int s = 0; s < next.Length; s++)
            {
                var sl = next[s];
                if (inFlightSet.Contains(sl.Lane))
                {
                    Assert.False(sl.IsContinuation, "Overlapping in-flight merit slot must anchor rather than continue stale Current");
                    long v = sl.Lane.Visits - 1;
                    int unshiftedAxis = (int)((v + v / 6) % 3);
                    Assert.NotEqual(unshiftedAxis, sl.Axis);
                }
            }
        }

        Assert.True(f13Leader.SessionPrimeVisits > f13Bystander.SessionPrimeVisits * 3 / 2,
            $"Expected F13 leader visits ({f13Leader.SessionPrimeVisits}) > 1.5x F13 bystander ({f13Bystander.SessionPrimeVisits})");
    }

    /// <summary>
    /// On turnMode == 2 in ChooseLowerPrimeFast, the unified tuple ordering prioritizes PendingBurst lanes first,
    /// then idle unvisited-in-session lanes, then in-flight unvisited-in-session lanes ahead of already-visited lanes.
    /// </summary>
    [Fact]
    public void TurnModeTwoUnifiedTupleOrdersBurstIdleUnvisitedAndInFlightUnvisitedConsistently()
    {
        const int rank = 46;
        int w = rank * Width;
        var dummy = new int[w];
        dummy[0] = 1;

        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        var highVisitedFocused = new LiveState.PrimeLane
        {
            Rank = rank,
            P = 7,
            Origin = "test/focused",
            Best = dummy,
            Current = dummy,
            FeasibleBest = dummy,
            Errors = 12,
            FeasibleErrors = 12,
            Visits = 502,
            BaselinePrimeVisits = 0, // SessionPrimeVisits = 502 -> 502 % 4 == 2 (turnMode == 2 on slot 0)
        };
        var inFlightUnvisited = new LiveState.PrimeLane
        {
            Rank = rank,
            P = 11,
            Origin = "test/inflight-unvisited",
            Best = dummy,
            Current = dummy,
            FeasibleBest = dummy,
            Errors = 90,
            FeasibleErrors = 90,
            Visits = 10,
            BaselinePrimeVisits = 10, // SessionPrimeVisits == 0
        };
        var idleUnvisited = new LiveState.PrimeLane
        {
            Rank = rank,
            P = 13,
            Origin = "test/idle-unvisited",
            Best = dummy,
            Current = dummy,
            FeasibleBest = dummy,
            Errors = 90,
            FeasibleErrors = 90,
            Visits = 10,
            BaselinePrimeVisits = 10, // SessionPrimeVisits == 0
        };
        var burstLane = new LiveState.PrimeLane
        {
            Rank = rank,
            P = 7,
            Origin = "test/burst",
            Best = dummy,
            Current = dummy,
            FeasibleBest = dummy,
            Errors = 80,
            FeasibleErrors = 80,
            Visits = 0,
            BaselinePrimeVisits = 0,
            PendingBurst = 0,
        };
        state.PrimeLanes.AddRange([highVisitedFocused, inFlightUnvisited, idleUnvisited, burstLane]);

        // Case A: When idleUnvisited & burstLane are already visited (SessionPrimeVisits > 0) and both
        // highVisitedFocused and inFlightUnvisited are in-flight, turnMode == 2 picks inFlightUnvisited ahead of highVisitedFocused.
        idleUnvisited.Visits = 12; // SessionPrimeVisits = 2
        burstLane.Visits = 2; // SessionPrimeVisits = 2
        highVisitedFocused.Visits = 498; // total SessionPrimeVisits = 498 + 0 + 2 + 2 = 502 (502 % 4 == 2)
        state.PrimeDispatches = 0; // LowerCycle[0] == 46
        state.SetInFlightLanesForTest(highVisitedFocused, inFlightUnvisited);
        var checkInFlight = state.PlanPrimeSlotsForTest(rank, 12, batchCount: 1, trials: 64, advanceVisits: false);
        Assert.Same(inFlightUnvisited, checkInFlight[0].Lane);

        // Case B: When idleUnvisited also has SessionPrimeVisits == 0 and is NOT in-flight, idleUnvisited beats inFlightUnvisited.
        idleUnvisited.BaselinePrimeVisits = idleUnvisited.Visits; // SessionPrimeVisits == 0
        highVisitedFocused.Visits = 500; // total SessionPrimeVisits = 500 + 0 + 0 + 2 = 502 (502 % 4 == 2)
        state.PrimeDispatches = 0;
        state.SetInFlightLanesForTest(highVisitedFocused, inFlightUnvisited);
        var checkIdleWins = state.PlanPrimeSlotsForTest(rank, 14, batchCount: 1, trials: 64, advanceVisits: false);
        Assert.Same(idleUnvisited, checkIdleWins[0].Lane);

        // Case C: Even when in-flight, a PendingBurst > 0 lane still beats an idle unvisited non-burst lane on turnMode == 2.
        burstLane.PendingBurst = 2;
        state.PrimeDispatches = 0;
        state.SetInFlightLanesForTest(highVisitedFocused, inFlightUnvisited, burstLane);
        var checkBurstWins = state.PlanPrimeSlotsForTest(rank, 16, batchCount: 1, trials: 64, advanceVisits: false);
        Assert.Same(burstLane, checkBurstWins[0].Lane);
    }

    /// <summary>
    /// Live async cross-prime/CRT transfer (directory.Length &gt; 0) matches synchronous transfer archive outcomes
    /// once collected, and cached promotion revalidation preserves CleanStructBest and CleanAlt invariants.
    /// </summary>
    [Fact]
    public void AsyncCrossPrimeTransferAndFastCleanPromotionMatchSynchronousArchive()
    {
        const int rank = 44;
        int[] f7Clean = LoadCleanFixture(rank, 7);
        int[] f7Res = FieldResidual(f7Clean, 7);
        int f7Err = f7Res.Length - f7Res.AsSpan().Count(0);
        var f7Sub = LiveState.Evaluate216(f7Clean, 7, null, f7Res);

        static LiveState CreateWithSeedLanes(string dir)
        {
            var s = new LiveState { directory = dir };
            s.Allocation.Skip47 = true;
            foreach (int p in new[] { 7, 11, 13 })
            {
                s.PrimeLanes.Add(new LiveState.PrimeLane
                {
                    Rank = rank,
                    P = p,
                    Origin = "orbit/Split",
                    OwnerState = s,
                });
            }
            return s;
        }

        using var syncState = CreateWithSeedLanes("");
        var syncSrc = syncState.PrimeLanes[0];
        var preSync = LiveState.BuildPrecomputedCleanInfo(syncSrc, f7Clean, 7, f7Err, f7Res, in f7Sub);
        Assert.True(preSync.NormalWeight > 0);
        LiveState.UpdateProtectedCleanArchive(syncSrc, f7Clean, f7Err, f7Res, in f7Sub, isRefresh: false, out bool syncRec,
            allowCrossPrimeTransfer: true, precomputedClean: preSync);
        Assert.True(syncRec);

        using var asyncState = CreateWithSeedLanes(".");
        var asyncSrc = asyncState.PrimeLanes[0];
        var preAsync = LiveState.BuildPrecomputedCleanInfo(asyncSrc, f7Clean, 7, f7Err, f7Res, in f7Sub);
        LiveState.UpdateProtectedCleanArchive(asyncSrc, f7Clean, f7Err, f7Res, in f7Sub, isRefresh: false, out bool asyncRec,
            allowCrossPrimeTransfer: false, precomputedClean: preAsync);
        Assert.True(asyncRec);
        // Drain initial polish before testing direct async vs sync transfer parity, then verify full iterative drain
        // leaves zero background workers running even when transferred records spawn follow-up polish waves.
        asyncState.CollectPrimeWorkers(finish: true);
        int[] baselineErrs = asyncState.PrimeLanes.Select(l => l.CleanBestErrors).ToArray();
        asyncState.ScheduleOrRunCrossPrimeCleanTransfer(asyncSrc, f7Clean);
        asyncState.CollectCrossPrimeTransfers(finish: true);

        Assert.Equal(syncState.CrossPrimeTransfersTried, asyncState.CrossPrimeTransfersTried);
        Assert.Equal(syncState.CrossPrimeFourLawPreserved, asyncState.CrossPrimeFourLawPreserved);
        Assert.Equal(syncSrc.CleanBestNormalWeight, asyncSrc.CleanBestNormalWeight);
        for (int i = 1; i < 3; i++)
        {
            Assert.Equal(syncState.PrimeLanes[i].CleanBestErrors, asyncState.PrimeLanes[i].CleanBestErrors);
            Assert.Equal(syncState.PrimeLanes[i].CleanBestExactBlocks, asyncState.PrimeLanes[i].CleanBestExactBlocks);
        }

        // Draining CollectPrimeWorkers(finish: true) must converge all follow-up polish/transfer waves cleanly to idle.
        asyncState.CollectPrimeWorkers(finish: true);
        Assert.False(asyncState.HasPendingBackgroundCpuWork());
        Assert.Null(asyncState.cleanPolishWorker);
        for (int i = 0; i < 3; i++)
            Assert.True(asyncState.PrimeLanes[i].CleanBestErrors <= Math.Min(baselineErrs[i], syncState.PrimeLanes[i].CleanBestErrors));
    }

    /// <summary>
    /// Periodic live checkpoints (final: false) do not block on an in-flight background CPU polish wave,
    /// whereas final shutdown checkpoints (final: true) drain background workers completely.
    /// </summary>
    [Fact]
    public void PeriodicCheckpointDoesNotBlockOnInFlightBackgroundPolishWhileFinalSaveDrainsIt()
    {
        var folder = Directory.CreateTempSubdirectory();
        var releaseWorker = new ManualResetEventSlim(false);
        var workerStarted = new ManualResetEventSlim(false);
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new Options(7, 0, 0, [46], null, Portfolio: true);
            using var live = new LiveState { Visits = [0, 7] };
            var syntheticWorker = Task.Run(() =>
            {
                workerStarted.Set();
                releaseWorker.Wait(TimeSpan.FromSeconds(10));
            });
            live.cleanPolishWorker = syntheticWorker;
            Assert.True(workerStarted.Wait(TimeSpan.FromSeconds(5)));

            var state = new Checkpoint(options, 10, [[]], 50, Live: live);
            using var writer = new CheckpointWriter(path, 9);

            // Periodic save (final: false) must return while cleanPolishWorker is still blocked.
            writer.Save(state, final: false);
            Assert.False(syntheticWorker.IsCompleted);

            releaseWorker.Set();
            writer.Save(state with { Rounds = 11, Seconds = 100 }, final: true);
            Assert.True(syntheticWorker.IsCompleted);
            Assert.Null(live.cleanPolishWorker);
            Assert.Equal(11, writer.Saved);
        }
        finally
        {
            releaseWorker.Set();
            releaseWorker.Dispose();
            workerStarted.Dispose();
            folder.Delete(recursive: true);
        }
    }

    /// <summary>
    /// Clean nonlinear width sizing spans [8, 12] (including 12 and small-rank clamps without throwing), and
    /// constructive Tucker-core window exchange honors acceptMask and n &lt;= 64 guards while rescuing dead windows.
    /// </summary>
    [Fact]
    public void CleanNonlinearWidthAndTuckerCoreWindowExchangeRescueDeadWindow()
    {
        bool saw12 = false;
        var widthRng = new Random(17);
        for (int i = 0; i < 64; i++)
        {
            int width = LiveState.TargetNonlinearProductWidth(
                rank: 45, coverMin: 0, widthRng, initClean: true, allowPartialCover: false, witnessCount: 20);
            Assert.InRange(width, 8, 12);
            saw12 |= width == 12;
        }
        Assert.True(saw12, "Expected TargetNonlinearProductWidth to reach upper bound 12");

        for (int smallRank = 1; smallRank < 22; smallRank++)
        {
            int smallCleanW = LiveState.TargetNonlinearProductWidth(
                rank: smallRank, coverMin: 0, widthRng, initClean: true, allowPartialCover: false, witnessCount: 10);
            Assert.InRange(smallCleanW, 1, smallRank);
            int smallPartialW = LiveState.TargetNonlinearProductWidth(
                rank: smallRank, coverMin: 3, widthRng, initClean: false, allowPartialCover: true, witnessCount: 5);
            Assert.InRange(smallPartialW, 1, smallRank);
        }

        // Guard against >64 products (ulong bitmask / InlineBuf64 capacity).
        Assert.False(LiveState.TryExchangeDeadJointWindowByTuckerCore(
            new int[65 * Width], 7, [0, 1, 2], 0UL, new Random(3), out _));

        const int p = 7;
        int[] exact48 = LoadExact48Mod(p);
        Assert.Equal(0, CountFieldErrors(exact48, p));

        // Perturb three products (0, 1, 2) so any 3-product window missing product 2 while holding an unrelated
        // product is Dead, whereas swapping product 2 back into the window makes G_S live (rank <= 3).
        int[] damaged = exact48.ToArray();
        for (int t = 0; t < 3; t++)
        {
            int pos = Array.FindIndex(damaged, Width * t, 16, v => v != 0);
            Assert.True(pos >= 0);
            damaged[pos] = (damaged[pos] + 1) % p;
            if (damaged[pos] == 0)
                damaged[pos] = 1;
        }
        Assert.True(CountFieldErrors(damaged, p) > 0);

        int unrelated = -1;
        int[] res = FieldResidual(damaged, p);
        ushort rc0 = 0, rc1 = 0, rc2 = 0;
        for (int idx = 0; idx < 4096; idx++)
        {
            if (res[idx] == 0)
                continue;
            rc0 |= (ushort)(1 << (idx >> 8));
            rc1 |= (ushort)(1 << ((idx >> 4) & 15));
            rc2 |= (ushort)(1 << (idx & 15));
        }
        for (int t = 3; t < 48; t++)
        {
            int[] deadTrialStarts = [0, Width, Width * t];
            if (LiveState.CheckJointWindow(damaged, p, deadTrialStarts) == LiveState.FlatVerdict.Dead)
            {
                bool a0 = false, a1 = false, a2 = false;
                for (int c = 0; c < 16; c++)
                {
                    if (damaged[Width * t + c] != 0 && ((rc0 >> c) & 1) != 0)
                        a0 = true;
                    if (damaged[Width * t + 16 + c] != 0 && ((rc1 >> c) & 1) != 0)
                        a1 = true;
                    if (damaged[Width * t + 32 + c] != 0 && ((rc2 >> c) & 1) != 0)
                        a2 = true;
                }
                int activeAxes = (a0 ? 1 : 0) + (a1 ? 1 : 0) + (a2 ? 1 : 0);
                if (activeAxes <= 2)
                {
                    unrelated = t;
                    break;
                }
            }
        }
        Assert.True(unrelated >= 3, "Expected a dead 3-product window missing perturbed product 2");

        int[] deadIds = [0, 1, unrelated];
        Assert.Equal(LiveState.FlatVerdict.Dead,
            LiveState.CheckJointWindow(damaged, p, Array.ConvertAll(deadIds, static id => id * Width)));

        // When acceptMask rejects all swaps, FlatWindowCoreExchanged must NOT increment.
        long beforeRejected = LiveState.FlatWindowCoreExchanged;
        Assert.False(LiveState.TryExchangeDeadJointWindowByTuckerCore(
            damaged, p, deadIds, strictNonlinearMask: 3UL, new Random(99),
            out _, out _, acceptMask: static _ => false));
        Assert.Equal(beforeRejected, LiveState.FlatWindowCoreExchanged);

        long beforeExchanged = LiveState.FlatWindowCoreExchanged;
        bool rescued = LiveState.TryExchangeDeadJointWindowByTuckerCore(
            damaged, p, deadIds, strictNonlinearMask: 3UL, new Random(99), out int[] viableIds);
        Assert.True(rescued);
        Assert.Equal(3, viableIds.Length);
        Assert.NotEqual(LiveState.FlatVerdict.Dead,
            LiveState.CheckJointWindow(damaged, p, Array.ConvertAll(viableIds, static id => id * Width)));
        Assert.True(LiveState.FlatWindowCoreExchanged > beforeExchanged);
    }

    /// <summary>
    /// CollectCleanCpuPolish reuses worker-precomputed Sub216 and PrecomputedCleanInfo on sheared BasisInv lanes
    /// (length 48) and updates lane.Best / lane.Errors when BestStructX improves raw errors, while
    /// UpdateProtectedCleanArchive gates un-precomputed non-improving candidates and promotes prevStruct to CleanAlt.
    /// </summary>
    [Fact]
    public void ShearedCleanPolishReuseEarlyCleanGateAndPrevStructToCleanAltPromotionHold()
    {
        const int rank = 44;
        const int p = 7;
        int w = rank * Width;
        int[] baseClean = LoadCleanFixture(rank, p);

        // Apply an exact tr(XYZ)-preserving unit shear on axis 0 and build its 48-int BasisInv via ComposeShearBasisInv48.
        int[] shearedClean = new int[w];
        int shearAxis = -1, shearI = -1, shearJ = -1;
        int[] basisInv = [];
        for (int i = 0; i < 4 && shearAxis < 0; i++)
        {
            for (int j = 0; j < 4 && shearAxis < 0; j++)
            {
                if (i == j)
                    continue;
                LiveState.ApplyElementaryShear(baseClean, shearedClean, p, axis: 0, i, j, scale: 1);
                int[] candidateBasis = LiveState.ComposeShearBasisInv48(null, p, axis: 0, i, j, scale: 1);
                var subTest = LiveState.Evaluate216(shearedClean, p, candidateBasis);
                if (subTest.DeficientBlocks == 0 && subTest.SpanDeficientBlocks == 0 &&
                    subTest.PairedDeficientBlocks == 0 && subTest.LocalRankSumDeficientBlocks == 0)
                {
                    shearAxis = 0;
                    shearI = i;
                    shearJ = j;
                    basisInv = candidateBasis;
                }
            }
        }
        Assert.Equal(48, basisInv.Length);
        Assert.True(shearI >= 0 && shearJ >= 0);

        int[] shRes = FieldResidual(shearedClean, p);
        int shErr = shRes.Length - shRes.AsSpan().Count(0);
        var shSub = LiveState.Evaluate216(shearedClean, p, basisInv, shRes);
        Assert.Equal(0, shSub.DeficientBlocks + shSub.SpanDeficientBlocks + shSub.PairedDeficientBlocks + shSub.LocalRankSumDeficientBlocks);

        // Build a second distinct sheared candidate via 2-torus rescaling of 13 products (>= 26 changed coords, 0 residual change!).
        int[] scaledVariant = shearedClean.ToArray();
        for (int t = 0; t < 13; t++)
        {
            for (int c = 0; c < 16; c++)
            {
                scaledVariant[Width * t + c] = scaledVariant[Width * t + c] * 2 % p;
                scaledVariant[Width * t + 16 + c] = scaledVariant[Width * t + 16 + c] * 4 % p; // 2 * 4 == 8 == 1 (mod 7)
            }
        }
        int[] scRes = FieldResidual(scaledVariant, p);
        Assert.Equal(shErr, scRes.Length - scRes.AsSpan().Count(0));

        using var state = new LiveState();
        var lane = new LiveState.PrimeLane
        {
            Rank = rank,
            P = p,
            Origin = "orbit/Sheared",
            BasisInv = basisInv,
            OwnerState = state,
            Best = shearedClean,
            Current = shearedClean,
            Errors = shErr + 10,
            FeasibleBest = shearedClean,
            FeasibleErrors = shErr + 10,
        };
        state.PrimeLanes.Add(lane);

        // Sentinel NormalWeight = 777 on the winning BestStructCleanInfo proves CollectCleanCpuPolish reused
        // worker-precomputed clean metrics on a BasisInv.Length == 48 sheared lane, while BestStructErrors < lane.Errors
        // proves BestStructX updates lane.Best and lane.Errors via AcceptJointFeasible.
        var sentinelCleanInfo = new LiveState.PrecomputedCleanInfo(
            InvisibleErrors: 0, NonlinearCover: 0, TargetHoles: 0, MaxResidualModeRank: 4,
            ShearFailures: 0, FirstFailingShear: -1, NormalWeight: 777);
        state.EnqueueCleanPolishOutcomeForTest(
            lane, basisInv.ToArray(),
            bestErrorX: shearedClean, bestErrors: shErr + 5, bestRes: shRes, bestSub: shSub, bestCleanInfo: sentinelCleanInfo,
            bestStructX: scaledVariant, bestStructErrors: shErr, bestStructRes: scRes, bestStructSub: shSub, bestStructCleanInfo: sentinelCleanInfo);
        state.CollectCleanCpuPolish(finish: true);

        Assert.Equal(777, lane.CleanBestNormalWeight);
        Assert.Equal(shErr, lane.Errors);
        Assert.True(lane.Best.AsSpan().SequenceEqual(scaledVariant));

        // Verify early MayEnterProtectedCleanArchive gate inside UpdateProtectedCleanArchive when precomputedClean == null:
        lane.CleanBest = shearedClean;
        lane.CleanBestErrors = shErr;
        lane.CleanBestTargetHoles = 0;
        lane.CleanBestExactBlocks = 216;
        lane.CleanBestShearFailures = 0;
        lane.CleanBestMaxResidualRank = 1;
        lane.CleanStructBest = [];
        lane.CleanAlt = scaledVariant;
        lane.CleanAltErrors = shErr;
        long beforeOffers = lane.CleanAboveCeilingOffers;
        double gatedReward = LiveState.UpdateProtectedCleanArchive(
            lane, shearedClean, shErr + 12, shRes, in shSub, isRefresh: false, out bool gatedRec,
            allowCrossPrimeTransfer: false, precomputedClean: null);
        Assert.False(gatedRec);
        Assert.Equal(0.0, gatedReward);
        Assert.Equal(shErr + 12 > LiveState.BlockErrorCeiling(rank) ? beforeOffers + 1 : beforeOffers, lane.CleanAboveCeilingOffers);

        // Verify RevalidateCleanAltOnPromotion considers prevStruct when prevStruct was <24 coords from old CleanBest
        // and >=24 coords from new CleanBest:
        int[] nearStruct = shearedClean.ToArray();
        // Rescale only 1 product of shearedClean -> <= 32 coords? Wait: choose 1 product with <= 6 nonzero entries on legs 0 & 1 (< 24 coords from shearedClean, >= 24 coords from scaledVariant).
        for (int t = 0; t < rank; t++)
        {
            int nz01 = 0;
            for (int c = 0; c < 32; c++)
                if (nearStruct[Width * t + c] != 0)
                    nz01++;
            if (nz01 is >= 2 and <= 12)
            {
                for (int c = 0; c < 16; c++)
                {
                    nearStruct[Width * t + c] = nearStruct[Width * t + c] * 3 % p;
                    nearStruct[Width * t + 16 + c] = nearStruct[Width * t + 16 + c] * 5 % p; // 3 * 5 = 15 == 1 (mod 7)
                }
                break;
            }
        }
        // Build newClean at >= 24 distance from nearStruct by rescaling the last 14 products of shearedClean:
        int[] newClean = shearedClean.ToArray();
        for (int t = rank - 14; t < rank; t++)
        {
            for (int c = 0; c < 16; c++)
            {
                newClean[Width * t + c] = newClean[Width * t + c] * 2 % p;
                newClean[Width * t + 16 + c] = newClean[Width * t + 16 + c] * 4 % p;
            }
        }
        lane.CleanBest = shearedClean;
        lane.CleanBestErrors = shErr + 4;
        lane.CleanBestTargetHoles = 4;
        lane.CleanBestExactBlocks = shSub.ExactBlocks;
        lane.CleanBestShearFailures = 2;
        lane.CleanBestMaxResidualRank = 8;
        lane.CleanBestNonlinearCover = 4;
        lane.CleanStructBest = nearStruct;
        lane.CleanStructErrors = shErr + 1;
        lane.CleanStructTargetHoles = 2;
        lane.CleanStructExactBlocks = shSub.ExactBlocks;
        lane.CleanStructShearFailures = 1;
        lane.CleanStructMaxResidualRank = 6;
        lane.CleanAlt = [];
        lane.CleanAltErrors = 4097;

        // Promoting newClean (which is < 24 coords from old CleanBest if <= 11 nonzero? Wait: ensure old CleanBest is within <24 of newClean by starting old CleanBest near newClean!)
        int[] oldCleanNearNew = newClean.ToArray();
        for (int c = 0; c < 16; c++)
        {
            oldCleanNearNew[Width * (rank - 1) + c] = oldCleanNearNew[Width * (rank - 1) + c] * 3 % p;
            oldCleanNearNew[Width * (rank - 1) + 16 + c] = oldCleanNearNew[Width * (rank - 1) + 16 + c] * 5 % p;
        }
        lane.CleanBest = oldCleanNearNew;

        var newCleanInfo = new LiveState.PrecomputedCleanInfo(0, 0, 0, 4, 0, -1, 12);
        int[] newCleanRes = FieldResidual(newClean, p);
        LiveState.UpdateProtectedCleanArchive(lane, newClean, shErr, newCleanRes, in shSub, isRefresh: false,
            out bool promotedMain, allowCrossPrimeTransfer: false, precomputedClean: newCleanInfo);
        Assert.True(promotedMain);
        Assert.True(lane.CleanAlt.AsSpan().SequenceEqual(nearStruct),
            "Expected prevStruct (>=24 Hamming distance from new CleanBest) to be promoted into CleanAlt");
    }
}
