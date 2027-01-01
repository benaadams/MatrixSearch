using System.Text.Json;
using Xunit;
using static RankGpu;
using static RankGpu.LiveState;

namespace MatrixSearch.Tests;

/// <summary>Selection and exact replay of nonlinear repair finalists.</summary>
public sealed class NonlinearShortlistTests
{
    /// <summary>Both helpers start at the same trial boundary and see independent copies of every archive slot.</summary>
    [Fact]
    public void PairedReplayUsesOneJobAndLeavesTheSourceLaneUntouched()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "nonlinear-controls.json")));
        var fixture = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == 11);
        int[] x = fixture.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        var lane = new PrimeLane
        {
            Rank = 46,
            P = 11,
            Origin = "test",
            FeasibleBest = x,
            FeasibleErrors = 8,
            JointVisits = 7
        };
        byte[] before = JsonSerializer.SerializeToUtf8Bytes(lane);
        var replay = new LiveDefect.ShortlistReplay([lane], seed: 26);
        var pair = Assert.Single(replay.Run(maxJobs: 1, runCuda: false));
        Assert.Equal((1, 1, 1), (replay.Planned, replay.Tried, replay.Applied));
        Assert.Equal((39, 20, 35), (pair.Incumbent.TrialErrors, pair.Incumbent.TrialViolations, pair.Incumbent.HelperErrors));
        Assert.Equal((40, 19, 30), (pair.Alternate.TrialErrors, pair.Alternate.TrialViolations, pair.Alternate.HelperErrors));
        foreach (var branch in new[] { pair.Incumbent, pair.Alternate })
        {
            Assert.True(branch.Retained);
            Assert.Equal("retained", branch.PreparedOffer);
            Assert.Equal(0, branch.Passes);
            Assert.Empty(branch.PassOffers);
            Assert.Equal(branch.HelperErrors, branch.FinalErrors);
            Assert.True(branch.HelperObstructed);
            Assert.Equal(branch.HelperObstructed, branch.FinalObstructed);
        }
        Assert.Equal(before, JsonSerializer.SerializeToUtf8Bytes(lane));
    }

    /// <summary>Prefer fewer full discrepancies only within the incumbent's error and coverage limits.</summary>
    [Fact]
    public void FullCheckCanBreakACloseContestWithoutLosingPrimaryObjectives()
    {
        const int target = 8;
        var best = new NonlinearScore(40, 2, 1, 9, true, 4, 3, new(3, 4, false));
        var alternate = best with { Errors = 44, Cleared = target, Check = new(2, 3, false) };
        Assert.False(alternate.Improves(best, target));
        Assert.True(alternate.ShortlistAgainst(best, null, target));
        Assert.False(best.ShortlistAgainst(best, null, target));
        Assert.False(alternate.ShortlistAgainst(best, alternate, target));
        Assert.True((alternate with { Check = new(2, 2, false) }).ShortlistAgainst(best, alternate, target));

        Assert.False((alternate with { Errors = 45 }).ShortlistAgainst(best, null, target));
        Assert.False((alternate with { FullCover = false }).ShortlistAgainst(best, null, target));
        Assert.False((alternate with { Covered = 3 }).ShortlistAgainst(best, null, target));
        Assert.False((alternate with { Exact = 2 }).ShortlistAgainst(best, null, target));
        Assert.False((alternate with { Cleared = 7 }).ShortlistAgainst(best, null, target));
        Assert.False((alternate with { Invisible = 3 }).ShortlistAgainst(best, null, target));
        Assert.False((alternate with { Cold = 2 }).ShortlistAgainst(best, null, target));

        var exact = best with { Errors = 0, Check = new(0, 0, true) };
        Assert.True(exact.Improves(best, target));
        Assert.False(best.Improves(exact, target));
        Assert.False(alternate.ShortlistAgainst(exact, null, target));
    }

    /// <summary>A selected alternative carries its own mask and residual through strict helper edits.</summary>
    [Fact]
    public void SwitchedTrialReplaysItsOwnFactorsMaskAndWitnesses()
    {
        const int p = 7, rank = 44;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json")));
        var lane = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p);
        int[] x = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        int[] parentResidual = FieldResidual(x, p);
        var basis = GetMultiWitnessObstructionBasis(x, p, 20, parentResidual);
        var quotient = ParentReduction(basis, x, parentResidual);

        Assert.True(TryMultiProductNonlinearRepair(x, p, null, [], new Random(38),
            out var repaired, out ulong mask, out var helpers, out var axes,
            out int before, out int after, out _, out var witnesses, out var outcome, out var metrics,
            strictSingleLegHelpers: true, allowPartialCover: false));
        Assert.True(metrics.ShortlistSwitched);
        Assert.True(metrics.EnforcedSingleLegHelpers);
        Assert.Equal(NonlinearRepairOutcome.StrictFullCover, outcome);
        Assert.True(FullFeasible(repaired, p));
        var sub = Evaluate216(repaired, p);
        Assert.Equal(0, sub.DeficientBlocks + sub.SpanDeficientBlocks + sub.PairedDeficientBlocks + sub.LocalRankSumDeficientBlocks);
        int[] residual = FieldResidual(repaired, p);
        Assert.Equal(quotient.Check(residual), metrics.FullCheck);
        Assert.Equal(before, after);
        Assert.Equal(CountAnnihilatedWitnesses(witnesses, residual, p), after);
        Assert.NotEqual(0UL, mask);
        Assert.Equal(helpers.Length, axes.Length);
        for (int product = 0; product < rank; product++)
        {
            int helper = Array.IndexOf(helpers, product);
            int changes = 0;
            for (int axis = 0; axis < 3; axis++)
            {
                int offset = product * Width + 16 * axis;
                if (x.AsSpan(offset, 16).SequenceEqual(repaired.AsSpan(offset, 16)))
                    continue;
                changes++;
                if (helper >= 0)
                    Assert.Equal(axes[helper], axis);
            }
            if ((mask & (1UL << product)) != 0)
            {
                Assert.Equal(-1, helper);
                Assert.Equal(2, changes);
            }
            else
                Assert.InRange(changes, 0, helper >= 0 ? 1 : 0);
        }
    }
}
