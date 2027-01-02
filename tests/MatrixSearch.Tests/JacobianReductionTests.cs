using System.Text.Json;
using Xunit;
using static RankGpu;
using static RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Cached witness data and the separately retained parent reduction.</summary>
public sealed class JacobianReductionTests
{
    /// <summary>Deferring the row copy preserves ordered witnesses, guards and full reductions.</summary>
    [Theory]
    [InlineData(44, 13)]
    [InlineData(46, 7)]
    public void DeferredRowsReproduceEagerReduction(int rank, int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json")));
        var lane = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p);
        int[] x = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        int[] residual = FieldResidual(x, p);
        var eager = ComputeMultiWitnessObstructionCore(x, p, 0, 24, residual, retainReduction: true, out var strongEager);
        Assert.NotNull(strongEager);
        Assert.NotNull(eager.Reduction);
        GC.Collect(2, GCCollectionMode.Forced, blocking: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true);
        Assert.True(eager.Reduction.TryGetTarget(out var afterGc));
        Assert.Same(strongEager, afterGc);
        var expected = ParentReduction(eager, x, residual);
        Assert.Same(strongEager, expected);
        var deferred = ComputeMultiWitnessObstructionCore(x, p, 0, 24, residual, retainReduction: false);

        Assert.NotNull(deferred.Reduction);
        Assert.False(deferred.Reduction.TryGetTarget(out _));
        Assert.Equal(eager.RankJ, deferred.RankJ);
        Assert.Equal(eager.NormalWeight, deferred.NormalWeight);
        Assert.Equal(eager.InvisibleWitnessCount, deferred.InvisibleWitnessCount);
        Assert.Equal(eager.Witnesses, deferred.Witnesses);
        Assert.Equal(eager.HomogeneousGuards, deferred.HomogeneousGuards);
        var actual = ParentReduction(deferred, x, residual);
        Assert.True(expected.ParentRemainder.SequenceEqual(actual.ParentRemainder));
        int[] probe = new int[4096];
        var rng = new Random(1234);
        for (int i = 0; i < probe.Length; i++)
            probe[i] = rng.Next(-p, p);
        byte[] expectedRemainder = new byte[4096], actualRemainder = new byte[4096];
        expected.ReduceToRemainder(probe, expectedRemainder);
        actual.ReduceToRemainder(probe, actualRemainder);
        Assert.Equal(expectedRemainder, actualRemainder);
        Assert.Equal(expected.Check(probe), actual.Check(probe));
    }

    /// <summary>One reduction serves every view of a cached parent, including after eviction.</summary>
    [Fact]
    public void SingleWitnessDefersRowsUntilConcurrentParentRequests()
    {
        const int p = 11;
        string caller = $"{nameof(SingleWitnessDefersRowsUntilConcurrentParentRequests)}_{Guid.NewGuid():N}";
        int[] x = new int[Width];
        x[1] = 3;
        x[21] = 5;
        x[39] = 7;
        int[] residual = FieldResidual(x, p);
        var single = GetJacobianObstructionWitness(x, p, residual, caller);
        var small = GetMultiWitnessObstructionBasis(x, p, 8, residual, retainReduction: true, caller);
        var full = GetMultiWitnessObstructionBasis(x, p, 24, residual, caller: caller);
        Assert.Equal(8, small.Witnesses.Length);
        Assert.Equal(24, full.Witnesses.Length);
        Assert.Equal(single.Witness, small.Witnesses[0]);
        Assert.NotNull(full.Reduction);
        Assert.Same(full.Reduction, small.Reduction);
        Assert.False(full.Reduction.TryGetTarget(out _));
        var before = JacobianStats[caller];
        Assert.Equal(1, before.WitnessBuilds);
        Assert.Equal(2, before.WitnessHits);
        Assert.Equal(0, before.CopiedBytes);
        Assert.True(before.DeferredBytes > 0);

        var results = new HomogeneousQuotient[8];
        Parallel.For(0, results.Length, i =>
            results[i] = ParentReduction(i % 2 == 0 ? small : full, x, residual, caller));
        Assert.All(results, value => Assert.Same(results[0], value));
        var built = JacobianStats[caller];
        Assert.Equal(1, built.ReductionRebuilds);
        Assert.Equal(results.Length - 1, built.ReductionHits);
        Assert.Equal(before.DeferredBytes, built.CopiedBytes);

        full.Reduction.SetTarget(null);
        var replacement = ParentReduction(small, x, residual, caller);
        Assert.NotSame(results[0], replacement);
        Assert.True(results[0].ParentRemainder.SequenceEqual(replacement.ParentRemainder));
        Assert.Same(replacement, ParentReduction(full, x, residual, caller));
        Assert.Equal(2, JacobianStats[caller].ReductionRebuilds);
        GC.KeepAlive(results);
        GC.KeepAlive(replacement);
    }
}
