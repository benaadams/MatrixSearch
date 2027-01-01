using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks the scheduler's bounded Prime dispatch during Joint replay without CUDA.</summary>
public sealed class JointPrimeOverlapTests
{
    private static LiveState.PrimeLane Stage(LiveState state, string? shared = null, string? prime = null, string? joint = null)
    {
        state.Allocation.Exclude47();
        state.ConfigureFieldTrials(shared, prime, joint);
        state.Allocation.Credit[7] = 10;
        var x = LiveState.TraceStart(46, 7, new Random(17), true);
        var lane = new LiveState.PrimeLane
        {
            Rank = 46,
            P = 7,
            Origin = "control/only",
            Best = x,
            Current = x,
            Visits = 10,
            Errors = FieldResidual(x, 7).Count(v => v != 0)
        };
        state.PrimeLanes.Add(lane);
        state.StagePrimeBatch(slot: 1, rank: 46, seed: 153, batchCount: 1, trials: state.PrimeTrials);
        // Wait for preparation without removing the FIFO head.
        Assert.Single(state.SimulateZeroDeltaStagedPrimeOutputsForTest(1));
        return lane;
    }

    /// <summary>Only lower-rank live workers scale field trials, including prefetched waves.</summary>
    [Theory]
    [InlineData(null, null, null, 1, 2)]
    [InlineData(" ", "", " ", 1, 2)]
    [InlineData("1", null, null, 1, 1)]
    [InlineData("2", null, null, 2, 2)]
    [InlineData("4", null, null, 4, 4)]
    [InlineData(null, "4", null, 4, 2)]
    [InlineData(null, null, " 1 ", 1, 1)]
    [InlineData("4", "2", null, 2, 4)]
    [InlineData("4", null, "1", 4, 1)]
    [InlineData("2", "1", "4", 1, 4)]
    public void LowerTrialBudgetMatchesStagedWave(string? shared, string? prime, string? joint, int primeScale, int jointScale)
    {
        using var state = new LiveState();
        state.ConfigureFieldTrials(shared, prime, joint);
        Assert.Equal(2048, state.PrimeTrials);
        Assert.Equal(4096, state.JointTrials);
        Stage(state, shared, prime, joint);
        Assert.Equal(2048 * primeScale, state.PrimeTrials);
        Assert.Equal(4096 * jointScale, state.JointTrials);
        Assert.True(state.CanOverlapJointReplay([]));
        state.ConfigureFieldTrials(shared, prime, jointScale == 1 ? "4" : "1");
        Assert.True(state.CanOverlapJointReplay([]));
        state.ConfigureFieldTrials(primeScale == 1 ? "2" : "1");
        Assert.False(state.CanOverlapJointReplay([]));
        Assert.Equal(1, state.JointOverlap.Incompatible);
    }

    /// <summary>Reject unsupported settings before preparing any batches.</summary>
    [Theory]
    [InlineData("0")]
    [InlineData("3")]
    [InlineData("8")]
    [InlineData("bad")]
    public void InvalidLowerTrialBudgetFailsAtStartup(string setting)
    {
        using var state = new LiveState();
        state.ConfigureFieldTrials(setting, setting, setting);
        state.Allocation.Exclude47();
        state.ConfigureFieldTrials(null, "2", "4");
        Assert.Contains("MATRIX_LOWER_TRIAL_SCALE", Assert.Throws<ArgumentException>(
            () => state.ConfigureFieldTrials(setting)).Message);
        Assert.Contains("MATRIX_LOWER_PRIME_TRIAL_SCALE", Assert.Throws<ArgumentException>(
            () => state.ConfigureFieldTrials(null, setting)).Message);
        Assert.Contains("MATRIX_LOWER_JOINT_TRIAL_SCALE", Assert.Throws<ArgumentException>(
            () => state.ConfigureFieldTrials(null, "1", setting)).Message);
        Assert.Equal(4096, state.PrimeTrials);
        Assert.Equal(16384, state.JointTrials);
    }

    /// <summary>Conflicting or stale inputs stay staged for ordinary validation and dispatch.</summary>
    [Fact]
    public void OverlapRequiresPriorityAndAReadyIndependentContinuation()
    {
        using var state = new LiveState();
        Assert.False(state.CanOverlapJointReplay([]));
        var lane = Stage(state);
        Assert.True(state.CanOverlapJointReplay([]));
        Assert.False(state.CanOverlapJointReplay([lane]));
        state.Allocation.Credit[8] = 11;
        Assert.False(state.CanOverlapJointReplay([]));
        Assert.Equal(1, state.JointOverlap.OtherEngine);
        Assert.Equal(1, state.JointOverlap.JointConflict);
        state.Allocation.Credit[8] = 0;
        lane.PendingBurst = 1;
        Assert.False(state.CanOverlapJointReplay([]));
        lane.PendingBurst = 0;
        Assert.True(state.CanOverlapJointReplay([]));
        lane.Current = LiveState.TraceStart(46, 7, new Random(53), true);
        Assert.False(state.CanOverlapJointReplay([]));
        Assert.Equal(2, state.JointOverlap.Stale);
        Assert.Equal(2, state.JointOverlap.Eligible);
        var next = Assert.Single(state.DequeueAndValidateStagedPrimeForTest(1));
        Assert.Same(lane.Current, next.Input);
        Assert.Equal(10, lane.Visits);
        Assert.Equal(0, state.PrimeDispatches);
    }

    /// <summary>Even completed predecessors stay in commit order until normal collection.</summary>
    [Theory]
    [InlineData(true, 1, false)]
    [InlineData(false, 2, true)]
    [InlineData(false, 3, false)]
    public void OverlapRespectsPendingLanesAndDepth(bool shared, int count, bool eligible)
    {
        using var state = new LiveState();
        var lane = Stage(state);
        for (int i = 0; i < count; i++)
        {
            var other = shared ? lane : new LiveState.PrimeLane
            {
                Rank = 46,
                P = 7,
                Best = lane.Best,
                Current = lane.Current,
                Errors = lane.Errors
            };
            state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(other, other.Current, other.Errors)], enqueuePending: true);
        }
        Assert.Equal(eligible, state.CanOverlapJointReplay([]));
        Assert.Equal(shared ? 1 : 0, state.JointOverlap.PendingConflict);
        Assert.Equal(count == 3 ? 1 : 0, state.JointOverlap.PendingFull);
        Assert.Equal(0, state.LowerGpu.PrimeSlots);
        state.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false);
        Assert.Equal(count, state.LowerGpu.PrimeSlots);
    }

    /// <summary>Only release a completed head before Joint when Prime is next in line.</summary>
    [Fact]
    public void CollectingOneReadyHeadLetsAnIndependentWaveUseTheFreeSlot()
    {
        using var state = new LiveState();
        var lane = Stage(state);
        for (int i = 0; i < 3; i++)
        {
            var other = new LiveState.PrimeLane
            {
                Rank = 46,
                P = 7,
                Best = lane.Best,
                Current = lane.Current,
                Errors = lane.Errors
            };
            state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(other, other.Current, other.Errors)], enqueuePending: true);
        }
        state.Allocation.Credit[8] = 11;
        state.CollectReadyPrimeForJoint(48);
        Assert.Equal(0, state.LowerGpu.PrimeSlots);
        state.Allocation.Credit[8] = 0;
        state.CollectReadyPrimeForJoint(48);
        state.CollectReadyPrimeForJoint(48);
        Assert.Equal(1, state.LowerGpu.PrimeSlots);
        Assert.Equal(1, state.JointOverlap.CollectedBeforeJoint);
        Assert.True(state.CanOverlapJointReplay([]));
        Assert.False(state.CanOverlapJointReplay([lane]));
        state.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false);
        Assert.Equal(3, state.LowerGpu.PrimeSlots);
    }

    /// <summary>A shared lane behind the head still blocks overlap after freeing one queue entry.</summary>
    [Fact]
    public void CollectingTheHeadDoesNotBypassALaterConflict()
    {
        using var state = new LiveState();
        var lane = Stage(state);
        var first = new LiveState.PrimeLane { Rank = 46, P = 7, Best = lane.Best, Current = lane.Current, Errors = lane.Errors };
        var last = new LiveState.PrimeLane { Rank = 46, P = 7, Best = lane.Best, Current = lane.Current, Errors = lane.Errors };
        foreach (var item in new[] { first, lane, last })
            state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, [(item, item.Current, item.Errors)], enqueuePending: true);

        state.CollectReadyPrimeForJoint(48);
        Assert.Equal(1, state.JointOverlap.CollectedBeforeJoint);
        Assert.Equal(1, state.LowerGpu.PrimeSlots);
        state.CollectReadyPrimeForJoint(48);
        Assert.Equal(1, state.LowerGpu.PrimeSlots);
        Assert.False(state.CanOverlapJointReplay([]));
        Assert.Equal(1, state.JointOverlap.PendingConflict);
        state.CollectPrimeWorkers(finish: true, drainBackgroundCpu: false);
        Assert.Equal(3, state.LowerGpu.PrimeSlots);
    }

    /// <summary>One extra device batch is billed to Prime without another population visit.</summary>
    [Fact]
    public void ReplayLaunchChargesOnlyPrimeAndLeavesThePopulationClockAlone()
    {
        using var state = new LiveState();
        state.Allocation.Exclude47();
        var replay = new TaskCompletionSource();
        LiveDefect.CompleteJointReplay(replay.Task, () =>
        {
            state.ChargeOverlappedPrime(1.5, 2.25);
            replay.SetResult();
        });
        LiveDefect.CompleteJointReplay(replay.Task, () => throw new InvalidOperationException(), state);
        Assert.Equal(1, state.JointOverlapReplayFinished);
        Assert.Equal(1, state.JointOverlapPrimeWaves);
        Assert.Equal(1.5, state.JointOverlapPrimeMs);
        Assert.Equal(2.25, state.JointOverlapPrimeHostMs);
        Assert.Equal(1, state.Batches[15]);
        Assert.Equal(0, state.Batches[19]);
        Assert.Equal(0, state.Visits[1]);
        Assert.Equal(1.5, state.Device[15]);
        Assert.Equal(2.25, state.Wall[7]);
        Assert.Equal(1.5, state.Allocation.Work[7]);
        Assert.Equal(0, state.Allocation.Work[9]);
        Assert.Equal(0, state.LowerGpu.PrimeSlots);
    }

    /// <summary>Joint faults surface even when a concurrent Prime launch also failed.</summary>
    [Fact]
    public void FailureDuringOverlapDoesNotHideEitherFault()
    {
        var replay = new TaskCompletionSource();
        var primeError = new InvalidOperationException("Prime");
        var replayError = new InvalidDataException("Joint");
        var both = Assert.Throws<AggregateException>(() => LiveDefect.CompleteJointReplay(replay.Task, () =>
        {
            replay.SetException(replayError);
            throw primeError;
        }));
        Assert.Collection(both.InnerExceptions,
            error => Assert.Same(primeError, error),
            error => Assert.Same(replayError, error));
        Assert.Same(replayError, Assert.Throws<InvalidDataException>(() =>
            LiveDefect.CompleteJointReplay(replay.Task, () => throw primeError)));
    }
}
