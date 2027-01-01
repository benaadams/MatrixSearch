using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks rank rotation, share changes and checkpoint continuity.</summary>
public sealed class LowerBudgetResumeTests
{
    /// <summary>Both wave sizes stay within their per-rank caps, even across the wrap.</summary>
    [Fact]
    public void RotationCoversEveryRankAtItsDefaultShare()
    {
        int[] cycle = Enumerable.Range(0, 200).Select(i => LiveState.LowerRank(i)).ToArray();
        int[] target = [2, 5, 15, 5, 23, 22, 28];
        for (int rank = 40; rank <= 46; rank++)
        {
            Assert.Equal(target[rank - 40], cycle.AsSpan(0, 100).Count(rank));
            for (int start = 0; start < 100; start++)
            {
                Assert.True(cycle.AsSpan(start, 16).Count(rank) <= 5);
                Assert.True(cycle.AsSpan(start, 6).Count(rank) <= 3);
            }
        }
    }

    /// <summary>Rebase once, preserving the measured device totals through a second resume.</summary>
    [Theory]
    [InlineData("")]
    [InlineData("\"AppliedWeights\":[2,5,18,5,20,22,28],")]
    public void ChangedTargetsOnlyAffectFutureWork(string weights)
    {
        var gpu = JsonSerializer.Deserialize<LowerRankBudget>($$"""
            { {{weights}} "PrimeSlots":1000000, "PrimeMs":[20000,50000,180000,50000,200000,220000,280000] }
            """)!;
        Assert.Equal(1_000_000, gpu.Start!.Slots);
        Assert.Equal(180_000, gpu.Spent(2));
        int[] planned = new int[7];
        for (int wave = 0; wave < 100; wave++)
        {
            Array.Clear(planned);
            for (int j = 0; j < 16; j++)
                planned[gpu.Choose(gpu.PrimeSlots + j, 127, planned) - 40]++;
            for (int i = 0; i < 7; i++)
                gpu.PrimeMs[i] += planned[i];
            gpu.PrimeSlots += 16;
        }
        var resumed = JsonSerializer.Deserialize<LowerRankBudget>(JsonSerializer.Serialize(gpu))!;
        Assert.Equal(gpu.Start.Slots, resumed.Start!.Slots);
        Assert.Equal(gpu.Start.Total, resumed.Start.Total);
        Assert.Equal(gpu.PrimeMs, resumed.PrimeMs);
        for (int i = 0; i < 7; i++)
        {
            double share = 1600.0 * LowerRankBudget.Weights[i] / LowerRankBudget.Weights.Sum();
            Assert.InRange(resumed.Spent(i) - resumed.Start.Total[i], share - 2, share + 2);
        }
    }
}
