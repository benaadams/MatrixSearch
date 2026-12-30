using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>
/// Regression tests for lower-rank Prime starvation protection, iterative cokernel nonlinear solves,
/// zero-slack cross-flattening floor escapes, and background worker priority controls.
/// </summary>
public sealed class LowerSchedulerAndCokernelTests
{
    /// <summary>
    /// Replays the cf240ee0 / bc5e21c7 production regime where non-Prime rank-46 engines (FixedMs +
    /// SymmetryMs[6] + JointMs[6]) exceed 28% of total GPU time, verifying that rank-46 Prime is
    /// protected by its 45%-of-target Prime-share floor (>= 12.6% instead of collapsing to 1.0%).
    /// </summary>
    [Fact]
    public void LowerRankBudgetUnstarvesRank46PrimeUnderHeavyFixedOverhead()
    {
        var budget = new LowerRankBudget
        {
            FixedMs = 64_000,
            PrimeSlots = 18_000,
            PrimeMs = [3_900, 16_000, 47_000, 15_900, 36_500, 58_900, 1_800],
            JointMs = [700, 1_800, 6_600, 1_800, 7_300, 8_000, 15_500],
            SymmetryMs = [1_500, 0, 12_000, 0, 20_500, 0, 34_000],
        };

        Span<int> planned = stackalloc int[7];
        int r46Picks = 0;
        int maxR46InSingleWave = 0;
        const int waves = 400;
        for (int w = 0; w < waves; w++)
        {
            planned.Clear();
            for (int s = 0; s < 16; s++)
            {
                int chosen = budget.Choose(budget.PrimeSlots + s, available: 127, planned);
                planned[chosen - 40]++;
            }
            r46Picks += planned[6];
            maxR46InSingleWave = Math.Max(maxR46InSingleWave, planned[6]);
            for (int i = 0; i < 7; i++)
                budget.PrimeMs[i] += planned[i] * 10.0;
            budget.PrimeSlots += 16;
        }

        // Under the old 1-per-100 floor, 6,400 slots yielded only ~64 rank-46 picks (1.0%),
        // whereas without a per-wave cap a resumed deficit would seize 15/16 slots per wave.
        double recoveryWindowShare = r46Picks / (waves * 16.0);
        Assert.InRange(recoveryWindowShare, 0.25, 0.35);
        Assert.True(maxR46InSingleWave <= 6, $"Expected per-wave catch-up cap <= 6/16 slots, got {maxR46InSingleWave}");

        // Continue for 800 additional waves to verify convergence onto the >= 12.6% cumulative Prime floor.
        for (int w = 0; w < 800; w++)
        {
            planned.Clear();
            for (int s = 0; s < 16; s++)
            {
                int chosen = budget.Choose(budget.PrimeSlots + s, available: 127, planned);
                planned[chosen - 40]++;
            }
            for (int i = 0; i < 7; i++)
                budget.PrimeMs[i] += planned[i] * 10.0;
            budget.PrimeSlots += 16;
        }
        double r46PrimeShare = budget.PrimeMs[6] / budget.PrimeMs.Sum();
        Assert.True(r46PrimeShare >= 0.45 * 0.28 - 1e-6, $"Expected rank-46 Prime share >= 12.6%, got {100 * r46PrimeShare:F2}%");

        var alloc = new LiveAllocation();
        alloc.Exclude47();
        Assert.Equal(100.0, alloc.Targets.Sum(), 6);
        Assert.Equal(0.0, alloc.Targets[0]);
        Assert.True(alloc.Targets[7] >= 55.0, $"Expected lower-rank Prime baseline >= 55%, got {alloc.Targets[7]}%");
        Assert.True(alloc.Targets[9] >= 19.0, $"Expected lower-rank Joint baseline >= 19%, got {alloc.Targets[9]}%");
    }

    /// <summary>
    /// QuotientProfile caches MinCrossRank and CrossErrorFloor without extra cross-flattening calls,
    /// matching 64 - min_a rk(Psi_a(P)) on zero-slack truncated schoolbook decompositions.
    /// </summary>
    [Fact]
    public void QuotientProfileCachesExactCrossErrorFloorOnZeroSlackCandidate()
    {
        const int p = 7;
        const int rank = 40;
        var schoolbook40 = new int[rank * Width];
        int term = 0;
        for (int i = 0; i < 4 && term < rank; i++)
            for (int j = 0; j < 4 && term < rank; j++)
                for (int l = 0; l < 4 && term < rank; l++)
                {
                    schoolbook40[term * Width + 4 * i + j] = 1;
                    schoolbook40[term * Width + 16 + 4 * j + l] = 1;
                    schoolbook40[term * Width + 32 + 4 * l + i] = 1;
                    term++;
                }

        int[] res = FieldResidual(schoolbook40, p);
        int errors = res.Count(v => v != 0);
        Assert.Equal(24, errors);

        var prof = LiveState.GetQuotientProfile(schoolbook40, res, p);
        Assert.Equal(40, prof.MinCrossRank);
        Assert.Equal(24, prof.CrossErrorFloor);
        Assert.Equal(errors, prof.CrossErrorFloor);
    }

    private static string FindRepoPath(string relativePath)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MatrixSearch.slnx")))
                return Path.Combine(dir.FullName, relativePath);
        }

        return Path.GetFullPath(relativePath);
    }

    /// <summary>
    /// Iterative cokernel feedback and multi-coordinate first-leg openings preserve exact residual
    /// accounting, HomogeneousQuotient consistency, and four-law invariants on clean lower-rank seeds.
    /// </summary>
    [Fact]
    public void IterativeCokernelNonlinearRepairPreservesCleanInvariantsAndReplay()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/clean_lower40_45.json")));
        var laneJson = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == 44 && l.GetProperty("P").GetInt32() == 7);
        int[] clean = laneJson.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        int[] initRes = FieldResidual(clean, 7);
        var mw = LiveState.GetMultiWitnessObstructionBasis(clean, 7, maxWitnesses: 20, initRes);
        var quotient = LiveState.ParentReduction(mw, clean, initRes);

        bool ok = LiveState.TryMultiProductNonlinearRepair(
            clean, 7, null, [], new Random(20261230),
            out int[] escaped, out ulong nlMask, out int[] helpers, out int[] axes,
            out int beforeCleared, out int afterCleared, out _, out _, out _, out var metrics,
            strictSingleLegHelpers: true, allowPartialCover: false);

        Assert.True(ok);
        Assert.NotEqual(0UL, nlMask);
        Assert.NotEmpty(helpers);
        Assert.Equal(helpers.Length, axes.Length);
        Assert.Equal(beforeCleared, afterCleared);

        int[] finalRes = FieldResidual(escaped, 7);
        Assert.Equal(LiveState.CountAnnihilatedWitnesses(mw.Witnesses, finalRes, 7), afterCleared);
        Assert.Equal(quotient.Check(finalRes), metrics.FullCheck);

        var sub = LiveState.Evaluate216(escaped, 7);
        Assert.Equal(0, sub.DeficientBlocks);
        Assert.Equal(0, sub.SpanDeficientBlocks);
        Assert.Equal(0, sub.PairedDeficientBlocks);
        Assert.Equal(0, sub.LocalRankSumDeficientBlocks);
    }

    /// <summary>
    /// Background priority lowering defaults to enabled and honors MATRIX_NORMAL_PRIORITY opt-out.
    /// </summary>
    [Fact]
    public void BackgroundPriorityHonorsNormalPriorityEnvironmentOverride()
    {
        string? prior = Environment.GetEnvironmentVariable("MATRIX_NORMAL_PRIORITY");
        try
        {
            Environment.SetEnvironmentVariable("MATRIX_NORMAL_PRIORITY", null);
            Assert.True(ShouldLowerBackgroundPriority());

            Environment.SetEnvironmentVariable("MATRIX_NORMAL_PRIORITY", "1");
            Assert.False(ShouldLowerBackgroundPriority());
            Assert.False(TryLowerBackgroundPriority());

            Environment.SetEnvironmentVariable("MATRIX_NORMAL_PRIORITY", "true");
            Assert.False(ShouldLowerBackgroundPriority());
        }
        finally
        {
            Environment.SetEnvironmentVariable("MATRIX_NORMAL_PRIORITY", prior);
        }
    }
}
