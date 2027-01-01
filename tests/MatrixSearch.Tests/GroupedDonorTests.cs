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

    /// <summary>Every outside product belongs to exactly one of the seven passing teams.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EveryAnchorFindsItsTeamRegardlessOfProductOrder(bool reverse)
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
            ulong donors = LiveState.FindDonorGroup(x, P, residual, sub, 2 * draw++ + 1);
            Assert.Equal(Mask(team.Select(Map)), donors);
        }
    }

    /// <summary>Check the editable window, locked subset and every fixed factor.</summary>
    [Theory]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void GroupedRecruitmentKeepsAllOtherProductsFixed(bool multi, bool strassenMode)
    {
        int[] x = Parent();
        int[] before = (int[])x.Clone();
        ulong active = Mask([22, 29, 40, 41]);
        int groupedCount = 0;
        for (int seed = 1; seed < 16; seed += 2)
        {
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
            Assert.Equal(10, slots.Length);
            ulong window = Mask(slots);
            Assert.Contains(Teams, team => (Mask(team) | active) == window);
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
