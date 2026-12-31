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
            foreach (var sl in next)
            {
                if (inFlightSet.Contains(sl.Lane))
                    Assert.False(sl.IsContinuation, "Overlapping in-flight merit slot must anchor rather than continue stale Current");
            }
        }

        Assert.True(f13Leader.SessionPrimeVisits > f13Bystander.SessionPrimeVisits * 3 / 2,
            $"Expected F13 leader visits ({f13Leader.SessionPrimeVisits}) > 1.5x F13 bystander ({f13Bystander.SessionPrimeVisits})");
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
            allowCrossPrimeTransfer: true, precomputedClean: preAsync);
        Assert.True(asyncRec);
        asyncState.CollectPrimeWorkers(finish: true);

        Assert.Equal(syncState.CrossPrimeTransfersTried, asyncState.CrossPrimeTransfersTried);
        Assert.Equal(syncState.CrossPrimeFourLawPreserved, asyncState.CrossPrimeFourLawPreserved);
        Assert.Equal(syncSrc.CleanBestNormalWeight, asyncSrc.CleanBestNormalWeight);
        for (int i = 0; i < 3; i++)
        {
            Assert.Equal(syncState.PrimeLanes[i].CleanBestErrors, asyncState.PrimeLanes[i].CleanBestErrors);
            Assert.Equal(syncState.PrimeLanes[i].CleanBestExactBlocks, asyncState.PrimeLanes[i].CleanBestExactBlocks);
        }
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
            live.cleanPolishWorker = Task.Run(() =>
            {
                workerStarted.Set();
                releaseWorker.Wait(TimeSpan.FromSeconds(10));
            });
            Assert.True(workerStarted.Wait(TimeSpan.FromSeconds(5)));

            var state = new Checkpoint(options, 10, [[]], 50, Live: live);
            using var writer = new CheckpointWriter(path, 9);

            // Periodic save (final: false) must return while cleanPolishWorker is still blocked.
            writer.Save(state, final: false);
            Assert.False(live.cleanPolishWorker.IsCompleted);

            releaseWorker.Set();
            writer.Save(state with { Rounds = 11, Seconds = 100 }, final: true);
            Assert.True(live.cleanPolishWorker.IsCompleted);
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
    /// Clean nonlinear width sizing starts witness-guided clean candidates in [8, 12] products, and
    /// constructive Tucker-core window exchange swaps an overlapping outside product into a dead window.
    /// </summary>
    [Fact]
    public void CleanNonlinearWidthAndTuckerCoreWindowExchangeRescueDeadWindow()
    {
        int width = LiveState.TargetNonlinearProductWidth(
            rank: 45, coverMin: 0, new Random(17), initClean: true, allowPartialCover: false, witnessCount: 20);
        Assert.InRange(width, 8, 12);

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
                int activeAxes = 0;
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
                activeAxes = (a0 ? 1 : 0) + (a1 ? 1 : 0) + (a2 ? 1 : 0);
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

        long beforeExchanged = LiveState.FlatWindowCoreExchanged;
        bool rescued = LiveState.TryExchangeDeadJointWindowByTuckerCore(
            damaged, p, deadIds, strictNonlinearMask: 3UL, new Random(99), out int[] viableIds);
        Assert.True(rescued);
        Assert.Equal(3, viableIds.Length);
        Assert.NotEqual(LiveState.FlatVerdict.Dead,
            LiveState.CheckJointWindow(damaged, p, Array.ConvertAll(viableIds, static id => id * Width)));
        Assert.True(LiveState.FlatWindowCoreExchanged > beforeExchanged);
    }
}
