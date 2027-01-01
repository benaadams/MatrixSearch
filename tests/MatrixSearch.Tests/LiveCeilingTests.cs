using System.Text.Json;
using Xunit;
using static RankGpu;
using static RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Checks which pending endpoints the live scheduler may process after a rank promotion.</summary>
[Collection("LiveStateWorkers")]
public sealed class LiveCeilingTests
{
    private static int[] QueueBinaryEndpoint(LiveState state)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/binary47.json"));
        int[] factors = doc.RootElement.GetProperty("seeds")[0].Deserialize<int[]>()!;
        Assert.Equal(47 * Width, factors.Length);
        Assert.All(FieldResidual(factors, 2), static v => Assert.Equal(0, v));
        state.PendingWorkerHits.Enqueue(new(2, factors));
        return factors;
    }

    private static void StageSignedCompletion(LiveState state)
    {
        int[] factors = TraceStart(46, 7, new Random(5), balanced: true);
        int errors = CountFieldErrors(factors, 7);
        PrimeLane NewLane() => new() { Rank = 46, P = 7, Origin = "H2", Best = factors, Current = factors, Errors = errors };
        state.SignedLanes.Add(NewLane());
        state.TiedLanes.Add(NewLane());
        var plan = state.PlanSignedJobsReadOnly(11, 1, 64, 64);
        state.StageSyntheticPendingSignedForTest(plan, [(factors, errors, 0.5f), (factors, errors, 0.5f)], 0.2);
    }

    /// <summary>Collecting a Signed batch defers a rank-47 binary endpoint until the full shutdown drain.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SignedCompletionHonorsRoundCeilingAndLeavesBinaryEndpointForDrain(bool finish)
    {
        using var state = new LiveState { Visits = [0, 7] };
        int[] binary = QueueBinaryEndpoint(state);
        StageSignedCompletion(state);

        Assert.Null(state.Collect(1, 0, [], finish, ceiling: 47));
        Assert.Equal(0.5, state.SignedLanes.Single().KernelMs);
        Assert.Equal(0.5, state.TiedLanes.Single().KernelMs);
        Assert.Equal(0, state.ModularHits);
        Assert.Empty(state.Attempted);
        Assert.Same(binary, Assert.Single(state.PendingWorkerHits).Factors);

        _ = state.Drain([[], []], [new(), new()], round: 0);
        Assert.Equal(1, state.ModularHits);
        Assert.Empty(state.PendingWorkerHits);
    }

    /// <summary>Prime skips the direct-sum sweep only while a queued endpoint can improve the incumbent.</summary>
    [Theory]
    [InlineData(47, false)]
    [InlineData(47, true)]
    [InlineData(48, false)]
    public void PrimeSweepUsesCurrentCeilingWhenConsumingCompletedBatch(int ceiling, bool signedReady)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/field/lower_frontier40_46.json"));
        var row = doc.RootElement.GetProperty("FrontierLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == 40 && l.GetProperty("P").GetInt32() == 7);
        int[] factors = row.GetProperty("CleanBest").Deserialize<int[]>()!;
        Assert.True(FullFeasible(factors, 7));
        Assert.Equal(64, AxisMatrixRankSum(factors, 1, 7));
        int errors = CountFieldErrors(factors, 7);

        var output = Directory.CreateTempSubdirectory();
        try
        {
            using var state = new LiveState { Visits = [0, 7], directory = output.FullName, PrimeDispatches = 128 };
            int[] binary = QueueBinaryEndpoint(state);
            if (signedReady)
                StageSignedCompletion(state);
            for (int i = 0; i < 16; i++)
            {
                state.PrimeLanes.Add(new()
                {
                    Rank = 40,
                    P = 7,
                    Origin = $"trace{i}",
                    Best = factors,
                    Current = factors,
                    Errors = errors,
                    FeasibleBest = factors,
                    FeasibleErrors = errors
                });
            }
            var items = state.PrimeLanes.Select(lane => (lane, factors, errors)).ToArray();
            state.EnqueueOrFinishSyntheticMultiPrimeForTest(1, items, enqueuePending: true);

            // Stop at the next CUDA launch after committing the previous batch.
            try
            {
                Assert.Throws<OperationCanceledException>(() => state.ConsumeOrRunPrimeBatch(1, 46, 17,
                    beforeLaunch: static () => throw new OperationCanceledException(), ceiling: ceiling));
                if (ceiling == 47)
                {
                    Assert.NotNull(state.tightLoopWork);
                    Assert.Same(binary, Assert.Single(state.PendingWorkerHits).Factors);
                    Assert.Equal(0, state.ModularHits);
                }
                else
                {
                    Assert.Null(state.tightLoopWork);
                    Assert.Empty(state.PendingWorkerHits);
                    Assert.Equal(1, state.ModularHits);
                }
            }
            finally
            {
                state.CollectPrimeWorkers(finish: true);
            }
        }
        finally
        {
            output.Delete(recursive: true);
        }
    }
}
