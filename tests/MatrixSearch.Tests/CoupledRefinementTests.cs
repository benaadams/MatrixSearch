using System.Text.Json;
using Xunit;
using static RankGpu;
using static RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Two-leg corrections to obstructions remaining after linear helpers.</summary>
public sealed class CoupledRefinementTests
{
    /// <summary>Replay both edits independently, then check their mixed term and the revised Jacobian.</summary>
    [Theory]
    [InlineData(46, 7, 6, true)]
    [InlineData(40, 11, 3, false)]
    public void OnlyThePairClearsFreshRows(int rank, int p, int seed, bool strict)
    {
        var parent = Load(rank, p);
        var original = parent.ToArray();
        var initial = Repair(parent, p, seed, strict, false);
        var refined = Repair(parent, p, seed, strict, true);
        Assert.Equal(original, parent);
        Assert.True(refined.Metrics.CoupledTried);
        Assert.True(refined.Metrics.CoupledKept);
        Assert.InRange(refined.Metrics.CoupledEvaluated, 1, 24 * (p - 1));
        Assert.Equal(initial.Mask, refined.Mask);
        Assert.Equal(initial.Helpers, refined.Helpers);
        Assert.Equal(strict, refined.Metrics.EnforcedSingleLegHelpers);

        int[] changed = [.. Enumerable.Range(0, parent.Length).Where(i => initial.X[i] != refined.X[i])];
        Assert.Equal(2, changed.Length);
        int product = changed[0] / Width;
        Assert.Equal(product, changed[1] / Width);
        Assert.NotEqual(changed[0] / 16, changed[1] / 16);
        Assert.NotEqual(0UL, refined.Mask & (1UL << product));
        Assert.DoesNotContain(product, refined.Helpers);
        var fresh = GetMultiWitnessObstructionBasis(initial.X, p);
        foreach (int index in changed)
        {
            var single = initial.X.ToArray();
            single[index] = refined.X[index];
            Assert.Equal(0, CountAnnihilatedWitnesses(fresh.Witnesses, FieldResidual(single, p), p));
        }
        int[] residual = FieldResidual(refined.X, p);
        Assert.True(CountAnnihilatedWitnesses(fresh.Witnesses, residual, p) > 0);
        Assert.True(residual.Count(v => v != 0) <= FieldResidual(initial.X, p).Count(v => v != 0));
        var rebuilt = ComputeMultiWitnessObstructionCore(refined.X, p, 0, 24, residual, retainReduction: false);
        Assert.True(rebuilt.NormalWeight < fresh.NormalWeight);
        Assert.Equal(rebuilt.NormalWeight != 0, refined.Obstructed);
        Assert.True(FullFeasible(refined.X, p));
        Assert.True(refined.Metrics.FullCheck.Violations <= initial.Metrics.FullCheck.Violations);
        Assert.True(refined.Metrics.ActualContribCovered >= initial.Metrics.ActualContribCovered);
        Assert.True(refined.Metrics.ExactCoeffCleared >= initial.Metrics.ExactCoeffCleared);

        var beforeHelpers = parent.ToArray();
        for (int t = 0; t < rank; t++)
            if ((refined.Mask & (1UL << t)) != 0)
                refined.X.AsSpan(t * Width, Width).CopyTo(beforeHelpers.AsSpan(t * Width));
        var rows = GetMultiWitnessObstructionBasis(parent, p, 20).Witnesses;
        Assert.Equal(CountAnnihilatedWitnesses(rows, FieldResidual(beforeHelpers, p), p), refined.Before);
        Assert.Equal(CountAnnihilatedWitnesses(rows, residual, p), refined.After);
        var replay = Repair(parent, p, seed, strict, true);
        Assert.Equal(refined.X, replay.X);
        Assert.Equal(refined.Metrics, replay.Metrics);
    }

    /// <summary>When no proposal passes the guards the helper winner and its axes survive unchanged.</summary>
    [Fact]
    public void RejectedEditsPreserveTheIncumbent()
    {
        var parent = Load(46, 7);
        var initial = Repair(parent, 7, 0, true, false);
        var refined = Repair(parent, 7, 0, true, true);
        Assert.False(initial.Metrics.CoupledTried);
        Assert.True(refined.Metrics.CoupledTried);
        Assert.False(refined.Metrics.CoupledKept);
        Assert.Equal(initial.X, refined.X);
        Assert.Equal(initial.Helpers, refined.Helpers);
        Assert.Equal(initial.Axes, refined.Axes);
        Assert.Equal(initial.Metrics, refined.Metrics with { CoupledTried = false, CoupledEvaluated = 0 });
    }

    private static int[] Load(int rank, int p)
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var doc = JsonDocument.Parse(file);
        return doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;
    }

    private static (int[] X, ulong Mask, int[] Helpers, int[] Axes, int Before, int After,
        bool Obstructed, NonlinearCoverageMetrics Metrics) Repair(int[] parent, int p, int seed, bool strict, bool target)
    {
        Assert.True(TryMultiProductNonlinearRepair(parent, p, null, [], new Random(seed),
            out var x, out ulong mask, out var helpers, out var axes, out int before, out int after,
            out bool obstructed, out _, out _, out var metrics, out _,
            strictSingleLegHelpers: strict, allowPartialCover: true, targetCoupled: target));
        return (x, mask, helpers, axes, before, after, obstructed, metrics);
    }
}
