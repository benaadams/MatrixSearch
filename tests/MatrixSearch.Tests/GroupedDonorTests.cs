using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks fixed-rank exchanges on the isolated rank-46 Split block.</summary>
public sealed class GroupedDonorTests
{
    private const int P = 11;
    private static readonly int[][] Teams =
    [
        [0, 1, 2, 3, 4, 5],
        [6, 8, 10, 12, 14, 16],
        [7, 9, 11, 13, 15, 17],
        [18, 19, 20, 21, 23, 24],
        [25, 26, 27, 28, 30, 31],
        [32, 34, 36, 38, 42, 44],
        [33, 35, 37, 39, 43, 45]
    ];

    /// <summary>Exercise both eight-donor shapes and the nine-donor deletion screen.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryAnchorGrowsBothWindowSizesRegardlessOfProductOrder(bool reverse)
    {
        int[] original = Parent();
        int Map(int t) => reverse ? 45 - t : t;
        int[] x = new int[original.Length];
        for (int t = 0; t < 46; t++)
            original.AsSpan(t * Width, Width).CopyTo(x.AsSpan(Map(t) * Width));
        int[] residual = FieldResidual(x, P);
        var sub = LiveState.Evaluate216(x, P, residual: residual);
        Assert.Equal(169, sub.WorstBlock);
        Assert.Equal(Mask(new[] { 22, 29, 40, 41 }.Select(Map)), sub.WorstActiveMask);
        int draw = 0;
        for (int anchor = 0; anchor < 46; anchor++)
        {
            if ((sub.WorstActiveMask & (1UL << anchor)) != 0)
                continue;
            int[] team = Teams.Single(group => group.Contains(Map(anchor)));
            int seed = 2 * draw++ + 1;
            ulong donors = LiveState.FindDonorGroup(x, P, residual, sub, seed);
            Assert.Equal(Mask(team.Select(Map)), donors & Mask(team.Select(Map)));
            CheckProjectedRanks(x, donors, sub.WorstBlock);

            ulong transversal = LiveState.FindDonorGroup(x, P, residual, sub, seed + 2 * 42);
            Assert.NotEqual(0UL, transversal & (1UL << anchor));
            foreach (int[] group in Teams)
                Assert.NotEqual(0UL, transversal & Mask(group.Select(Map)));
            CheckProjectedRanks(x, transversal, sub.WorstBlock);

            ulong nine = LiveState.FindDonorGroup(x, P, residual, sub, seed + 4 * 42);
            Assert.NotEqual(0UL, nine & (1UL << anchor));
            CheckProjectedRanks(x, nine, sub.WorstBlock, 9);

            ulong wide = LiveState.FindDonorGroup(x, P, residual, sub, seed + 6 * 42);
            Assert.NotEqual(0UL, wide & (1UL << anchor));
            int wideCount = System.Numerics.BitOperations.PopCount(wide);
            Assert.True(wideCount is 10 or 12);
            CheckProjectedRanks(x, wide, sub.WorstBlock, wideCount, maxRankOverride: 6);
        }
    }

    /// <summary>Check the editable window, locked subset and every fixed factor across team, transversal and nine-donor shapes.</summary>
    [Theory]
    [InlineData(false, false, 8, false)]
    [InlineData(false, true, 8, false)]
    [InlineData(true, true, 8, false)]
    [InlineData(false, false, 8, true)]
    [InlineData(false, true, 8, true)]
    [InlineData(true, true, 8, true)]
    [InlineData(false, false, 9, false)]
    [InlineData(false, true, 9, false)]
    [InlineData(true, true, 9, false)]
    public void GroupedRecruitmentKeepsAllOtherProductsFixed(bool multi, bool strassenMode, int donorCount, bool transversal)
    {
        int[] x = Parent();
        int[] before = (int[])x.Clone();
        ulong active = Mask([22, 29, 40, 41]);
        int groupedCount = 0;
        for (int draw = 1; draw < 16; draw += 2)
        {
            int seed = donorCount == 9 ? draw + 4 * 42 : transversal ? draw + 2 * 42 : draw;
            int[] proposal, targets, slots;
            ulong locked;
            bool grouped;
            if (multi)
            {
                if (!LiveState.TryCreateMultiBlockRecruitProposal(x, P, [], seed, out proposal, out targets,
                    out int[] kept, out _, out locked, out slots, out grouped) || !grouped)
                    continue;
                Assert.True(targets.Length >= 2);
                Assert.NotEmpty(kept);
                Assert.True(LiveState.BlocksAreExact(proposal, P, kept));
            }
            else
            {
                if (!LiveState.TryCreateBlockRecruitProposal(x, P, [], seed, strassenMode, out proposal, out int target,
                    out _, out locked, out slots, out grouped) || !grouped)
                    continue;
                targets = [target];
                if (strassenMode)
                    Assert.True(LiveState.BlocksAreExact(proposal, P, targets));
            }
            groupedCount++;
            Assert.Equal(169, targets[0]);
            Assert.Equal(4 + donorCount, slots.Length);
            ulong window = Mask(slots);
            if (donorCount == 8 && !transversal)
                Assert.Contains(Teams, team => (Mask(team) & window) == Mask(team));
            if (donorCount == 8 && transversal)
            {
                foreach (int[] group in Teams)
                    Assert.NotEqual(0UL, window & Mask(group));
            }
            CheckProjectedRanks(x, window & ~active, targets[0], donorCount);
            Assert.Equal(active, locked & active);
            Assert.Equal(0UL, locked & ~window);
            Assert.True(LiveState.FullFeasible(proposal, P));
            foreach (int block in targets)
            {
                Assert.True(LiveState.ActiveProductsOnBlock(proposal, block) >= 7);
                Assert.True(LiveState.BlockHasFullLocalSpan(proposal, P, block));
            }
            for (int t = 0; t < 46; t++)
                if ((window & (1UL << t)) == 0)
                    Assert.True(before.AsSpan(t * Width, Width).SequenceEqual(proposal.AsSpan(t * Width, Width)));
        }
        Assert.True(groupedCount > 0);
        Assert.Equal(before, x);
    }

    // Recompute on the original parent with scalar elimination, independently
    // of the incremental byte bases used by the window selector.
    private static void CheckProjectedRanks(int[] x, ulong donors, int block, int count = 8, int? maxRankOverride = null)
    {
        int[] ids = Enumerable.Range(0, 46).Where(t => (donors & (1UL << t)) != 0).ToArray();
        Assert.Equal(count, ids.Length);
        int[] ranks = [Rank(0), Rank(1), Rank(2)];
        int minAllowed = maxRankOverride.HasValue ? 3 : 4;
        int maxAllowed = maxRankOverride ?? (4 + count - 7);
        foreach (int r in ranks)
            Assert.InRange(r, minAllowed, maxAllowed);
        if (count == 9)
        {
            foreach (int omitted in ids)
            {
                int drops = 0;
                for (int a = 0; a < 3; a++)
                    if (Rank(a, omitted) < ranks[a])
                        drops++;
                Assert.InRange(drops, 0, 1);
            }
        }

        int Rank(int a, int omit = -1)
        {
            var rows = ids.Where(t => t != omit).Select(t => x.AsSpan(t * Width + 16 * a, 16).ToArray()).ToArray();
            int rank = 0;
            foreach (int c in Enumerable.Range(0, 16).Except(LiveState.BlockCoords216[block][a]))
            {
                int pivot = Array.FindIndex(rows, rank, row => row[c] != 0);
                if (pivot < 0)
                    continue;
                (rows[pivot], rows[rank]) = (rows[rank], rows[pivot]);
                for (int i = rank + 1; i < rows.Length; i++)
                {
                    int f = rows[i][c];
                    for (int j = 0; j < 16; j++)
                        rows[i][j] = (rows[i][j] * rows[rank][c] - f * rows[rank][j]) % P;
                }
                rank++;
            }
            return rank;
        }
    }

    /// <summary>Reject an external error, an active leg spilling outside, and a two-leg outsider.</summary>
    [Fact]
    public void RejectsNonisolatedBlock()
    {
        int[] x = Parent();
        int[] residual = FieldResidual(x, P);
        var sub = LiveState.Evaluate216(x, P, residual: residual);
        Assert.NotEqual(0UL, LiveState.FindDonorGroup(x, P, residual, sub, 1));
        residual[0] = 1;
        Assert.Equal(0UL, LiveState.FindDonorGroup(x, P, residual, sub, 1));
        residual[0] = 0;
        x[22 * Width] = 1;
        Assert.Equal(0UL, LiveState.FindDonorGroup(x, P, residual, sub, 1));
        x[22 * Width] = 0;
        x[5] = x[16 + 4] = 1;
        sub = LiveState.Evaluate216(x, P, residual: residual);
        Assert.NotEqual(0UL, sub.WorstTwoLegDonors);
        Assert.Equal(0UL, LiveState.FindDonorGroup(x, P, residual, sub, 1));
    }

    private static ulong Mask(IEnumerable<int> products) =>
        products.Aggregate(0UL, static (mask, t) => mask | (1UL << t));

    private static int[] Parent()
    {
        string path = Path.Combine(AppContext.BaseDirectory, "nonlinear-controls.json");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        return doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == P)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;
    }
}
