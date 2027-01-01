using System.Text.Json;
using Xunit;
using LiveState = RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Check incremental scores and the complete sequence of opening edits.</summary>
public sealed class PairedDeficitTests
{
    private const int Prime = 7;

    /// <summary>Each leg coordinate of a schoolbook product participates in 27 active restrictions.</summary>
    [Fact]
    public void IncidentGainsMatchFullRescoringForEveryCoordinate()
    {
        int[] inv = new int[Prime];
        for (int i = 1; i < Prime; i++)
            inv[i] = RankGpu.Reciprocal(i, Prime);

        int[] factors = new int[64 * RankGpu.Width];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                {
                    int start = (16 * i + 4 * j + k) * RankGpu.Width;
                    factors[start + 4 * i + j] = 1;
                    factors[start + 16 + 4 * j + k] = 1;
                    factors[start + 32 + 4 * k + i] = 1;
                }

        int[] clean = new int[216], damaged = new int[216];
        Assert.Equal(0, Rescore(clean));
        for (int col = 0; col < RankGpu.Width; col++)
        {
            int row = col % 16 / 4, column = col % 4;
            int product = (col / 16) switch
            {
                0 => 16 * row + 4 * column + 3,
                1 => 16 * 3 + 4 * row + column,
                _ => 16 * column + 4 * 3 + row
            };
            int id = product * RankGpu.Width + col;
            Assert.Equal(1, factors[id]);
            factors[id] = 0;
            int deficit = Rescore(damaged);
            Assert.Equal(27 * 3, deficit);
            // Ranking ignores newly damaged blocks. The acceptance check must charge for them.
            Assert.Equal(0, LiveState.PairedDeficitGain(factors, Prime, id, true, inv, clean, deficientOnly: true));
            Assert.Equal(-deficit, LiveState.PairedDeficitGain(factors, Prime, id, true, inv, clean, deficientOnly: false));
            factors[id] = 1;
            Assert.Equal(deficit, LiveState.PairedDeficitGain(factors, Prime, id, true, inv, damaged, deficientOnly: true));
            Assert.Equal(deficit, LiveState.PairedDeficitGain(factors, Prime, id, true, inv, damaged, deficientOnly: false));
        }

        int Rescore(int[] scores)
        {
            int total = 0;
            for (int b = 0; b < scores.Length; b++)
            {
                scores[b] = LiveState.BlockPairedAndRankSumDeficit(factors, Prime, b, true, inv);
                total += scores[b];
            }
            return total;
        }
    }

    /// <summary>Replay three edits and the next random draw from the full 216-block scorer.</summary>
    [Theory]
    [InlineData(false, false, 2011323855)]
    [InlineData(false, true, 2108242721)]
    [InlineData(true, false, 518566214)]
    [InlineData(true, true, 1530811759)]
    public void OpeningPreservesEditOrderAndLocks(bool locked, bool includeRankSums, int expectedNext)
    {
        int[] original = DamagedFixture();
        int[] source = original.ToArray();
        int[] expected = original.ToArray();
        expected[109] = 4;
        expected[152] = 6;
        // Locking blocks 2 and 15 excludes coordinate 3, shifting one edit to product 6.
        if (locked)
            expected[314] = includeRankSums ? 6 : 3;
        else
            expected[3] = 1;

        var rng = new Random(125);
        Assert.True(LiveState.TryOpenPairedAndRankSumDeficits(source, Prime, null, locked ? [2, 15] : [],
            includeRankSums, maxOpenSteps: 3, maxPolishSteps: 0, rng, out int[] result, out ulong mask));
        Assert.Equal(expected, result);
        Assert.Equal(locked ? 0b1001100UL : 0b0001101UL, mask);
        Assert.Equal(expectedNext, rng.Next());
        Assert.Equal(original, source);
    }

    /// <summary>Locking every column leaves the parent and random sequence untouched.</summary>
    [Fact]
    public void FullyLockedRepairSkipsAllTrials()
    {
        int[] source = DamagedFixture();
        var rng = new Random(125);
        Assert.False(LiveState.TryOpenPairedAndRankSumDeficits(source, Prime, null,
            Enumerable.Range(0, 216).ToArray(), includeRankSums: true, maxOpenSteps: 3, maxPolishSteps: 1,
            rng, out int[] result, out ulong mask));
        Assert.Same(source, result);
        Assert.Equal(0UL, mask);
        Assert.Equal(new Random(125).Next(), rng.Next());
    }

    private static int[] DamagedFixture()
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var data = JsonDocument.Parse(file);
        var lane = data.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(x => x.GetProperty("Rank").GetInt32() == 44 && x.GetProperty("P").GetInt32() == Prime);
        int[] factors = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        factors[3] = factors[109] = factors[152] = 0;
        return factors;
    }
}
