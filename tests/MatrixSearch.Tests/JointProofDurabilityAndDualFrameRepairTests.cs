using System.Text.Json;
using Xunit;
using static RankGpu;
using static RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Regression coverage for Joint proof durability, dual-frame deficit repair, recruitment locks and overlap accounting.</summary>
public sealed class JointProofDurabilityAndDualFrameRepairTests
{
    /// <summary>Multiple exact Joint pass or LU hits persist to PendingWorkerHits before commit and return lowest rank first.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void ExactJointBatchQueuesEveryExactHitAndReturnsLowestRankFirst(bool viaExactLu, bool reverseOrder)
    {
        int[] rank48 = LoadRank48Mod(7);
        int[] rank64 = SchoolbookPrefix(64);
        Assert.Equal(48 * Width, rank48.Length);
        Assert.Equal(64 * Width, rank64.Length);
        Assert.Equal(0, FieldResidual(rank48, 7).Count(static v => v != 0));
        Assert.Equal(0, FieldResidual(rank64, 7).Count(static v => v != 0));

        using var state = new LiveState();
        var items = reverseOrder
            ? new (int[] Candidate, int P, int ParentRank, bool ViaExactLuClosure, bool ThrowOnCommit)[]
            {
                (rank48, 7, 48, viaExactLu, false),
                (rank64, 7, 64, viaExactLu, false),
            }
            : new (int[] Candidate, int P, int ParentRank, bool ViaExactLuClosure, bool ThrowOnCommit)[]
            {
                (rank64, 7, 64, viaExactLu, false),
                (rank48, 7, 48, viaExactLu, false),
            };
        if (!viaExactLu)
        {
            // Prepend a non-zero slot configured to fault if OfferJointCandidate were reached before exact-hit persistence.
            int[] nonExact = rank48.ToArray();
            nonExact[0] = (nonExact[0] + 1) % 7;
            items = [(nonExact, 7, 48, false, true), .. items];
        }

        var (hit, hitP) = state.Defect.ProbeSyntheticJointBatchHitsForTest(items, state);
        Assert.NotNull(hit);
        Assert.Equal(7, hitP);
        Assert.Equal(48 * Width, hit.Length);
        Assert.Equal(2, state.PendingWorkerHits.Count);
        Assert.Contains(state.PendingWorkerHits, static h => h.P == 7 && h.Factors.Length == 48 * Width);
        Assert.Contains(state.PendingWorkerHits, static h => h.P == 7 && h.Factors.Length == 64 * Width);
    }

    /// <summary>RescueExactJointSlots skips uninitialized default tuple slots and persists completed zero-error slots.</summary>
    [Fact]
    public void RescueExactJointSlotsIgnoresDefaultTupleAndPersistsCompletedZeroErrorSlot()
    {
        int[] rank48 = LoadRank48Mod(11);
        using var state = new LiveState();
        var solved = new (int[] X, int Errors, float Ms)[]
        {
            default, // Unfinished Parallel.For slot: X == null, Errors == 0.
            (rank48, 0, 1.25f),
        };
        LiveDefect.RescueExactJointSlotsForTest(solved, [(11, 48), (11, 48)], state);
        var queued = Assert.Single(state.PendingWorkerHits);
        Assert.Equal(11, queued.P);
        Assert.Equal(48 * Width, queued.Factors.Length);
    }

    /// <summary>Dual-frame paired/rank-sum opening and InvertFrame48 preserve 0/0/0/0 cleanliness in the protected frame.</summary>
    [Fact]
    public void DualFrameDeficitRepairAndInvertFramePreserveProtectedFourLawCleanliness()
    {
        const int p = 7;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json")));
        int[] clean = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == 44 && l.GetProperty("P").GetInt32() == p)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;

        var cleanSub = Evaluate216(clean, p);
        Assert.Equal(0, cleanSub.DeficientBlocks + cleanSub.SpanDeficientBlocks + cleanSub.PairedDeficientBlocks + cleanSub.LocalRankSumDeficientBlocks);

        int failures = EvaluateShearPanel8(clean, p, out int failIdx);
        Assert.True(failures > 0 && failIdx >= 0);
        var (axis, rowI, colJ, sign) = ShearPanel8[failIdx];
        int[] sheared = new int[clean.Length];
        ApplyElementaryShear(clean, sheared, p, axis, rowI, colJ, sign);
        int[] shearBasisInv = ComposeShearBasisInv48(null, p, axis, rowI, colJ, sign);

        int[]? inverted = InvertFrame48(shearBasisInv, p);
        Assert.NotNull(inverted);
        int[] restoredOrig = UnapplyBasisFrame(sheared, shearBasisInv, p);
        Assert.Equal(clean, restoredOrig);
        Assert.Equal(sheared, UnapplyBasisFrame(restoredOrig, inverted, p));

        bool repaired = false;
        for (int seed = 0; seed < 16 && !repaired; seed++)
        {
            if (!TryOpenPairedAndRankSumDeficits(sheared, p, shearBasisInv, [], includeRankSums: true,
                maxOpenSteps: 8, maxPolishSteps: 12, new Random(100 + seed), out int[] fixedSheared, out ulong mask))
                continue;
            repaired = true;
            Assert.NotEqual(0UL, mask);
            int[] backToWorking = UnapplyBasisFrame(fixedSheared, shearBasisInv, p);
            Assert.True(FullFeasible(backToWorking, p));
            var workingSub = Evaluate216SingleFrame(backToWorking, default, fromOriginalFrame: false, p: p);
            Assert.Equal(0, workingSub.DeficientBlocks);
            Assert.Equal(0, workingSub.SpanDeficientBlocks);
            Assert.Equal(0, workingSub.PairedDeficientBlocks);
            Assert.Equal(0, workingSub.LocalRankSumDeficientBlocks);
        }
        Assert.True(repaired);
    }

    /// <summary>Non-exact recruitment targets remain unlocked on CUDA while exact Strassen targets lock their local coordinates.</summary>
    [Fact]
    public void RecruitmentLocksOnlyFreezeExactTargetsLeavingNonExactTargetsEditable()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "nonlinear-controls.json")));
        int[] split46 = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == 11)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;
        var lane = new PrimeLane
        {
            Rank = 46,
            P = 11,
            Origin = "orbit/Split",
            FeasibleBest = split46,
            FeasibleErrors = 8,
            FeasibleDeficientBlocks = 1,
        };

        // CutTurn = 3 selects strassenMode == false on single-block fallback.
        var nonStrassen = LiveDefect.ProbeRecruitWindowForTest(lane, seed: 1, cutTurn: 3, multiBlock: false);
        Assert.False(BlocksAreExact(nonStrassen.X, 11, [169]));
        Assert.Null(nonStrassen.Blocks);

        // CutTurn = 0 selects strassenMode == true on single-block recruitment, locking exact block 169 on the 7 team products.
        var strassen = LiveDefect.ProbeRecruitWindowForTest(lane, seed: 1, cutTurn: 0, multiBlock: false);
        Assert.True(BlocksAreExact(strassen.X, 11, [169]));
        Assert.NotNull(strassen.Blocks);
        Assert.Equal(7, strassen.Blocks!.Count(static slotLock => slotLock != null));
    }

    /// <summary>CollectReadyPrimeForJoint flushes Prime reward immediately and staging-time ExternalCurrentGeneration guards stale anchors.</summary>
    [Fact]
    public void CollectReadyPrimeForJointFlushesRewardAndExternalBreakthroughGuardsPrefetchedAnchor()
    {
        using var state = new LiveState();
        state.Allocation.Exclude47();
        state.Allocation.Credit[7] = 10;
        int[] start = TraceStart(46, 7, new Random(19), true);
        int startErr = FieldResidual(start, 7).Count(static v => v != 0);
        int[] schoolbookPrefix = SchoolbookPrefix(46);
        int betterErr = FieldResidual(schoolbookPrefix, 7).Count(static v => v != 0);
        Assert.True(betterErr < startErr);

        var lane = new PrimeLane
        {
            Rank = 46,
            P = 7,
            Origin = "control/reward",
            Best = start,
            Current = start,
            Visits = 6,
            LastReseed = -10,
            Errors = startErr,
            FeasibleBest = start,
            FeasibleErrors = startErr,
        };
        state.PrimeLanes.Add(lane);
        state.StagePrimeBatch(slot: 1, rank: 46, seed: 301, batchCount: 1, trials: state.PrimeTrials, maxDepth: 2);
        Assert.Single(state.SimulateZeroDeltaStagedPrimeOutputsForTest(1));

        // Enqueue 3 completed Prime waves where the head wave improves lane.Errors and earns a positive reward.
        var rewardLane = new PrimeLane { Rank = 46, P = 7, Best = start, Current = start, Errors = startErr };
        state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(rewardLane, schoolbookPrefix, betterErr)], enqueuePending: true);
        for (int i = 0; i < 2; i++)
        {
            var idle = new PrimeLane { Rank = 46, P = 7, Best = start, Current = start, Errors = startErr };
            state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(idle, start, startErr)], enqueuePending: true);
        }

        Assert.Equal(0, state.Allocation.Signal[7]);
        double phaseCommitBefore = Phases.ReadEnginePhaseMsForTest(7, Phases.Commit);
        double primeCommitBefore = state.PrimeCommitMs;
        double hostMs = state.CollectReadyPrimeForJoint(48);
        double phaseCommitDelta = Phases.ReadEnginePhaseMsForTest(7, Phases.Commit) - phaseCommitBefore;
        double innerCommitDelta = state.PrimeCommitMs - primeCommitBefore;
        Assert.True(hostMs >= 0);
        Assert.True(innerCommitDelta >= 0);
        // Phases.Commit must record innerCommit + outerOverhead == hostMs once, never hostMs + innerCommit twice.
        Assert.InRange(phaseCommitDelta, 0, hostMs + 0.05);
        Assert.True(state.Allocation.Signal[7] > 0);
        Assert.Equal(state.Allocation.Signal[7], state.Allocation.LifetimeReward[7]);

        // Simulate an external SAT/Joint breakthrough replacing lane.Current AFTER StagePrimeBatch planned an anchored visit.
        int[] externalWinner = TraceStart(46, 7, new Random(99), true);
        lane.Current = externalWinner;
        state.EnqueueUncommittedStagedPrimeForTest(1, [(lane, start, startErr)], Task.CompletedTask);
        state.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false);
        Assert.Same(externalWinner, lane.Current);
    }

    /// <summary>Sibling guard exceptions in FinishJointBatch and async launch failures in CommitAndExecuteJointBatch preserve exact discoveries.</summary>
    [Fact]
    public void SiblingFinishFaultAndAsyncLaunchFaultPreserveCompletedExactDiscoveries()
    {
        int[] rank48 = LoadRank48Mod(7);

        // 1. Two-window FinishJointBatch fault injection: window 0 finds exact LU closure, window 1's guard throws.
        using (var luSink = new LiveState())
        {
            Assert.ThrowsAny<Exception>(() => luSink.Defect.ProbeFaultedFinishLuRescueForTest(rank48, 7, luSink));
            var rescuedLu = Assert.Single(luSink.PendingWorkerHits);
            Assert.Equal(7, rescuedLu.P);
            Assert.Equal(48 * Width, rescuedLu.Factors.Length);
            Assert.Equal(0, FieldResidual(rescuedLu.Factors, 7).Count(static v => v != 0));
        }

        // 2. Overlapped LaunchJointBatchAsync fault injection: slot 0 is a host-only 0-error hit, beforeLaunch throws.
        using (var asyncSink = new LiveState())
        {
            asyncSink.Allocation.Exclude47();
            asyncSink.Allocation.Credit[7] = 10;
            int[] start = TraceStart(46, 7, new Random(31), true);
            int startErr = FieldResidual(start, 7).Count(static v => v != 0);
            asyncSink.PrimeLanes.Add(new PrimeLane
            {
                Rank = 46,
                P = 7,
                Origin = "overlap/ready",
                Best = start,
                Current = start,
                Errors = startErr,
                FeasibleBest = start,
                FeasibleErrors = startErr,
            });
            asyncSink.StagePrimeBatch(slot: 1, rank: 46, seed: 401, batchCount: 1, trials: asyncSink.PrimeTrials, maxDepth: 1);
            Assert.Single(asyncSink.SimulateZeroDeltaStagedPrimeOutputsForTest(1));
            Assert.True(asyncSink.CanOverlapJointReplay(default));

            var ex = Assert.Throws<InvalidOperationException>(() =>
                asyncSink.Defect.ProbeFaultedAsyncLaunchHostHitRescueForTest(rank48, 7, asyncSink));
            Assert.Contains("Injected async launch failure", ex.Message);
            var rescuedHost = Assert.Single(asyncSink.PendingWorkerHits);
            Assert.Equal(7, rescuedHost.P);
            Assert.Equal(48 * Width, rescuedHost.Factors.Length);
            Assert.Equal(0, FieldResidual(rescuedHost.Factors, 7).Count(static v => v != 0));
        }
    }

    /// <summary>Prepared exact recruitment targets stay protected in Accept across single-block (seed 37) and multi-block (seed 541) windows.</summary>
    [Theory]
    [InlineData(37, false)]
    [InlineData(541, true)]
    public void RecruitmentAcceptRejectsEditsBreakingPreparedExactPrimaryTarget(int seed, bool multiBlock)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "nonlinear-controls.json")));
        int[] split46 = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == 11)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;
        var lane = new PrimeLane
        {
            Rank = 46,
            P = 11,
            Origin = "orbit/Split",
            FeasibleBest = split46,
            FeasibleErrors = 8,
            FeasibleDeficientBlocks = 1,
        };

        var win = LiveDefect.ProbeRecruitWindowForTest(lane, seed, cutTurn: 0, multiBlock: multiBlock);
        Assert.True(BlocksAreExact(win.X, 11, [169]));
        Assert.NotNull(win.Accept);
        Assert.True(win.Accept!(win.X));

        // Perturb an unlocked window slot so that it activates all three legs of primary block 169,
        // breaking block 169's exactness while preserving FullFeasible and local >= 7 activity / 4D spans.
        var coords169 = BlockCoords216[169];
        bool testedBreak = false;
        for (int si = 0; si < win.Starts.Length && !testedBreak; si++)
        {
            int baseOff = win.Starts[si];
            int[] broken = win.X.ToArray();
            for (int a = 0; a < 3; a++)
            {
                int pos = baseOff + 16 * a + coords169[a][0];
                if (broken[pos] == 0)
                    broken[pos] = 1;
                else
                    broken[pos] = broken[pos] % 10 + 1;
            }
            if (BlocksAreExact(broken, 11, [169]) || !FullFeasible(broken, 11))
                continue;
            testedBreak = true;
            Assert.False(win.Accept(broken));
        }
        Assert.True(testedBreak);
    }

    /// <summary>Locked-column no-op ties skip Accept during changed-tie search and Compute preserves cached Pass-0 RHS bytes.</summary>
    [Fact]
    public void JointReplayLockedNoOpTieSkipsGuardAndPreservesRhsCache()
    {
        const int p = 7;
        int[] x = SchoolbookPrefix(1);
        x[1] = 1;
        var cache = new JointResidual(p);
        var locks = new int[]?[1][] { new int[]?[Width] };
        locks[0]![2] = []; // Lock coordinate 2 on axis 0.

        int guardCalls = 0;
        var prep = PrepareJoint(x, p, [0], [0], null, 1, 3, blocks: locks, accept: _ =>
        {
            guardCalls++;
            return true;
        }, residual: cache, collectChangedTie: true);
        byte[] expectedRhs = prep.Rhs.ToArray();

        // Finalist 0: zero delta (winner == x, enters seekingTie, guardCalls == 1).
        // Finalist 1: nonzero delta ONLY on locked coordinate 2 (no-op y == x, skipped before guard!).
        // Finalist 2: nonzero delta on unlocked coordinate 1 (x[1]: 1 -> 3, tied at 64 errors, guardCalls == 2).
        byte[] topDelta = new byte[48];
        topDelta[16 + 2] = 4;
        topDelta[32 + 1] = 2;
        var result = ReplayJointTop(prep, topDelta, [64, 64, 64], 3);

        Assert.Equal(2, guardCalls);
        Assert.Equal(x, result.X);
        int[] tie = Assert.IsType<int[]>(cache.ChangedTie?.Candidate);
        Assert.Equal(3, tie[1]);
        // Pass-0 RHS factors (x) remain cached in JointResidual even after Compute evaluated `tie`.
        Assert.Same(prep.Rhs, cache.PrepareRhs(x, p, null));
        Assert.Equal(expectedRhs, prep.Rhs);
    }

    /// <summary>CloneForReplay preserves widthHasViable, recent window masks and PlannedJointJob.WidthAnchor reference equality.</summary>
    [Fact]
    public void CloneForReplayPreservesViableFlagsRecentWindowsAndWidthAnchorIdentity()
    {
        int[] x = SchoolbookPrefix(46);
        var lane = new PrimeLane
        {
            Rank = 46,
            P = 7,
            Origin = "orbit/Split",
            FeasibleBest = x,
            FeasibleErrors = 18,
        };
        for (int i = 0; i < 4; i++)
            lane.RecordWindowScreen(3, firstExcluded: true, foundViable: i == 0);
        lane.RememberWindow(0x12345UL);
        Assert.False(lane.HasKnownAllExcludedMaxWidth);
        Assert.True(lane.SeenRecentWindow(0x12345UL));

        var clone = lane.CloneForReplay();
        Assert.Same(lane.FeasibleBest, clone.FeasibleBest);
        Assert.False(clone.HasKnownAllExcludedMaxWidth);
        Assert.True(clone.SeenRecentWindow(0x12345UL));
        clone.RememberWindow(0x99999UL);
        Assert.False(lane.SeenRecentWindow(0x99999UL));
    }

    /// <summary>Staged exact Joint batches survive shutdown drain, Freeze, discarded incompatible consumption, normal consumption, and launch faults with deduplicated raw hits.</summary>
    [Fact]
    public void StagedExactJointBatchSurvivesShutdownDrainDiscardedBatchAndDeduplicatesRawHits()
    {
        int[] rank48 = LoadRank48Mod(7);
        int[] nonExact48 = rank48.ToArray();
        int nz = Array.FindIndex(nonExact48, static v => v != 0);
        nonExact48[nz] = nonExact48[nz] % 6 + 1;
        int parentErr = FieldResidual(nonExact48, 7).Count(static v => v != 0);

        PrimeLane MakeLane() => new()
        {
            Rank = 48,
            P = 7,
            Origin = "staged/exact48",
            Best = nonExact48,
            Current = nonExact48,
            Errors = parentErr,
            FeasibleBest = nonExact48,
            FeasibleErrors = parentErr,
        };

        // 1. Shutdown Drain() with eligible lift ceiling recovers the staged exact rank-48 identity.
        using (var drainState = new LiveState { liveLiftCeiling = 50 })
        {
            drainState.Defect.StagePreparedLaneJointBatchForTest(0, 46, 701, MakeLane(), rank48, 0, false, true, Task.CompletedTask);
            var proofs = drainState.Drain([], [], 0);
            var proof = Assert.Single(proofs);
            Assert.Equal(48 * Width, proof.Length);
            Assert.True(Exact(proof));
        }

        // 2. Freeze() harvests staged exact discoveries into PendingWorkerHits before serialization.
        using (var freezeState = new LiveState { liveLiftCeiling = 50 })
        {
            freezeState.Defect.StagePreparedLaneJointBatchForTest(0, 46, 702, MakeLane(), rank48, 0, false, true, Task.CompletedTask);
            using var frozen = freezeState.Freeze();
            var hit = Assert.Single(frozen.PendingWorkerHits);
            Assert.Equal(7, hit.P);
            Assert.Equal(48 * Width, hit.Factors.Length);
        }

        // 3. Discarded incompatible staged batch (stagedTrials: 16 vs requested trials: 32) preserves the exact hit
        //    deterministically even when batch 704 finishes before batch 703 is released and awaited.
        using (var discardState = new LiveState { liveLiftCeiling = 50 })
        {
            var hold703 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            discardState.Defect.StagePreparedLaneJointBatchForTest(0, 46, 703, MakeLane(), rank48, 0, false, true, hold703.Task, stagedTrials: 16);
            discardState.Defect.StagePreparedLaneJointBatchForTest(0, 46, 704, MakeLane(), nonExact48, 0, false, true, Task.CompletedTask, stagedTrials: 32);
            _ = discardState.Defect.InspectStagedJointWindowForTest(0, 1, 0);
            hold703.SetResult();
            _ = discardState.Defect.InspectStagedJointWindowForTest(0, 0, 0);
            _ = discardState.Defect.ConsumeOrRunJointBatch(0, 46, 705, batchSize: 1, trials: 32, hitSink: discardState);
            var hit = Assert.Single(discardState.PendingWorkerHits);
            Assert.Equal(7, hit.P);
            Assert.Equal(48 * Width, hit.Factors.Length);
        }

        // 4. Normal consumption and injected launch failure each produce exactly 1 deduplicated raw hit (not 2 identical).
        using (var consumeState = new LiveState { liveLiftCeiling = 50 })
        {
            consumeState.Defect.StagePreparedLaneJointBatchForTest(0, 46, 706, MakeLane(), rank48, 0, false, true, Task.CompletedTask, stagedTrials: 16);
            _ = consumeState.Defect.InspectStagedJointWindowForTest(0, 0, 0);
            _ = consumeState.Defect.ConsumeOrRunJointBatch(0, 46, 707, batchSize: 1, trials: 16, hitSink: consumeState);
            Assert.Single(consumeState.PendingWorkerHits);
        }
        using (var faultState = new LiveState { liveLiftCeiling = 50 })
        {
            Assert.Throws<InvalidOperationException>(() =>
                faultState.Defect.ProbeFaultedAsyncLaunchHostHitRescueForTest(rank48, 7, faultState));
            Assert.Single(faultState.PendingWorkerHits);
        }

        // 5. Periodic checkpoint peek + lift before normal consumption publishes and counts the staged endpoint once.
        using (var periodicState = new LiveState { liveLiftCeiling = 50 })
        {
            periodicState.Defect.StagePreparedLaneJointBatchForTest(0, 46, 708, MakeLane(), rank48, 0, false, true, Task.CompletedTask, stagedTrials: 16);
            _ = periodicState.Defect.InspectStagedJointWindowForTest(0, 0, 0);
            periodicState.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false, ceiling: 50);
            int[]? proof = periodicState.TakeWorkerProof(50);
            Assert.NotNull(proof);
            Assert.True(Exact(proof));
            Assert.Empty(periodicState.PendingWorkerHits);
            Assert.Equal(1, periodicState.ModularHits);
            Assert.Equal(1, periodicState.Lifts);

            periodicState.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false, ceiling: 50);
            Assert.Empty(periodicState.PendingWorkerHits);
            _ = periodicState.Defect.ConsumeOrRunJointBatch(0, 46, 709, batchSize: 1, trials: 16, hitSink: periodicState);
            Assert.Empty(periodicState.PendingWorkerHits);
            Assert.Null(periodicState.TakeWorkerProof(50));
            Assert.Equal(1, periodicState.ModularHits);
            Assert.Equal(1, periodicState.Lifts);
        }
    }

    private static int[] LoadRank48Mod(int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "fixtures", "rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        int[] x = new int[48 * Width];
        int t = 0;
        foreach (var term in terms.EnumerateArray())
        {
            for (int a = 0; a < 3; a++)
            {
                string prop = a == 0 ? "U" : a == 1 ? "V" : "W";
                int idx = 0;
                foreach (var entry in term.GetProperty(prop).EnumerateArray())
                {
                    int val = entry.ValueKind == JsonValueKind.Number
                        ? Mod(entry.GetInt32(), p)
                        : ParseFractionMod(entry.GetString()!, p);
                    x[t * Width + 16 * a + idx++] = val;
                }
            }
            t++;
        }
        return x;
    }

    private static int ParseFractionMod(string s, int p)
    {
        int slash = s.IndexOf('/');
        if (slash < 0)
            return Mod(int.Parse(s), p);
        int num = Mod(int.Parse(s.AsSpan(0, slash)), p);
        int den = Mod(int.Parse(s.AsSpan(slash + 1)), p);
        return num * Reciprocal(den, p) % p;
    }

    private static int[] SchoolbookPrefix(int rank)
    {
        int[] x = new int[rank * Width];
        for (int t = 0; t < rank; t++)
        {
            int i = t / 16, j = (t / 4) % 4, k = t % 4;
            x[t * Width + 4 * i + j] = 1;
            x[t * Width + 16 + 4 * j + k] = 1;
            x[t * Width + 32 + 4 * k + i] = 1;
        }
        return x;
    }
}
