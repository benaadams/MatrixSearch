using System.Numerics;
using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>
/// Verifies cold-start --skip-47 frontier seeding across all 21 (Rank, Prime) slots,
/// pre-ceiling cross-prime four-law polish rescue, alternating bilinear cokernel refinement,
/// and private off-block spillover cancellation on 42-frozen-product subproblem traps.
/// </summary>
public sealed class ColdStartFrontierAndCokernelTests
{
    /// <summary>
    /// On a fresh cold --skip-47 start without a saved checkpoint, every lower-rank PrimeLane receives a
    /// FullFeasible champion via AbsorbAndRefill, all 21 (R40..R46 x F7,F11,F13) slots hold verified
    /// four-law (0/0/0/0) CleanBest records, and low-error frontier champions (R46 F11 = 8, R43 F7 &lt;= 62) are active.
    /// </summary>
    [Fact]
    public void ColdStartSkip47PopulatesAllFeasibleLanesAndAllTwentyOneCleanSlots()
    {
        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        state.Defect.LowerRankRotation = true;
        state.InitializePrimes();

        var lowerLanes = state.PrimeLanes.Where(l => l.Rank is >= 40 and <= 46).ToArray();
        Assert.NotEmpty(lowerLanes);

        // Every lower-rank lane must hold a valid FullFeasible record at round 0 so Joint and CP-SAT can select it:
        foreach (var lane in lowerLanes)
        {
            Assert.Equal(lane.Rank * Width, lane.FeasibleBest.Length);
            Assert.True(LiveState.FullFeasible(lane.FeasibleBest, lane.P));
            Assert.InRange(lane.FeasibleErrors, 1, 4096);
        }

        // All 21 (Rank 40..46 x Prime 7, 11, 13) slots must hold verified four-law (0/0/0/0) clean records:
        for (int r = 40; r <= 46; r++)
        {
            foreach (int p in new[] { 7, 11, 13 })
            {
                var cleanAtSlot = lowerLanes
                    .Where(l => l.Rank == r && l.P == p && l.CleanBest.Length == r * Width)
                    .OrderBy(l => l.CleanBestErrors)
                    .FirstOrDefault();
                Assert.NotNull(cleanAtSlot);
                Assert.True(LiveState.FullFeasible(cleanAtSlot!.CleanBest, p));
                int[] res = FieldResidual(cleanAtSlot.CleanBest, p);
                Assert.Equal(cleanAtSlot.CleanBestErrors, res.Count(v => v != 0));
                var sub = LiveState.Evaluate216(cleanAtSlot.CleanBest, p, cleanAtSlot.BasisInv, res);
                Assert.Equal(0, sub.DeficientBlocks);
                Assert.Equal(0, sub.SpanDeficientBlocks);
                Assert.Equal(0, sub.PairedDeficientBlocks);
                Assert.Equal(0, sub.LocalRankSumDeficientBlocks);
            }
        }

        int bestR46F11 = lowerLanes.Where(l => l.Rank == 46 && l.P == 11).Min(l => l.FeasibleErrors);
        int bestR46F13Clean = lowerLanes.Where(l => l.Rank == 46 && l.P == 13 && l.CleanBest.Length == 46 * Width).Min(l => l.CleanBestErrors);
        int bestR43F7 = lowerLanes.Where(l => l.Rank == 43 && l.P == 7).Min(l => l.FeasibleErrors);
        Assert.Equal(8, bestR46F11);
        Assert.True(bestR46F13Clean <= 45);
        Assert.True(bestR43F7 <= 62);
    }

    /// <summary>
    /// Cross-prime transfer rescues four-law (0/0/0/0) clean basins whose unpolished transfer residual
    /// initially exceeds CleanErrorCeiling(R) by running a bounded four-law-preserving scalar descent first.
    /// </summary>
    [Fact]
    public void CrossPrimeTransferRescuesAboveCeilingFourLawCleanBasinsViaPreCeilingDescent()
    {
        int[] clean42F11 = LoadCleanSeed(42, 11);
        Assert.True(LiveState.TransferWeightedSamplesAcrossPrimes(clean42F11, 11, 7, out int[] rawTo7));
        int rawErr7 = CountFieldErrors(rawTo7, 7);
        Assert.True(rawErr7 > LiveState.CleanErrorCeiling(42));

        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        state.Defect.LowerRankRotation = true;
        var srcLane = new LiveState.PrimeLane
        {
            Rank = 42,
            P = 11,
            Origin = "tied/SkewS3",
            Best = clean42F11,
            Current = clean42F11,
            Errors = CountFieldErrors(clean42F11, 11),
            CleanBest = clean42F11,
            CleanBestErrors = CountFieldErrors(clean42F11, 11),
        };
        state.PrimeLanes.Add(srcLane);

        state.TryTransferCleanRecordAcrossPrimes(srcLane, clean42F11, isRefresh: false);

        Assert.True(state.CrossPrimePolishRescued >= 1);
        var rescued7 = state.PrimeLanes.FirstOrDefault(l => l.Rank == 42 && l.P == 7 && l.CleanBest.Length == 42 * Width);
        Assert.NotNull(rescued7);
        Assert.True(rescued7!.CleanBestErrors <= LiveState.CleanErrorCeiling(42));
        var sub7 = LiveState.Evaluate216(rescued7.CleanBest, 7);
        Assert.Equal(0, sub7.DeficientBlocks + sub7.SpanDeficientBlocks + sub7.PairedDeficientBlocks + sub7.LocalRankSumDeficientBlocks);
    }

    /// <summary>
    /// Alternating bilinear cokernel refinement exercises transpose (B &lt;-&gt; A) linear solves on
    /// projected-compatible multi-product supports while preserving FullFeasible and exact residual accounting.
    /// </summary>
    [Fact]
    public void AlternatingBilinearCokernelRefinementPreservesInvariantsAndClearsWitnesses()
    {
        int[] baseX = LoadCleanSeed(46, 7);
        var rng = new Random(20261231);
        bool ok = LiveState.TryMultiProductNonlinearRepair(
            baseX, 7, null, [], rng,
            out int[] escapedX, out ulong nlMask, out int[] helperIds, out int[] helperAxes,
            out _, out int witnessesCleared, out _, out _, out _, out var metrics,
            strictSingleLegHelpers: true, allowPartialCover: false);

        Assert.True(ok);
        Assert.NotEqual(0UL, nlMask);
        Assert.Equal(helperIds.Length, helperAxes.Length);
        Assert.True(LiveState.FullFeasible(escapedX, 7));
        var sub = LiveState.Evaluate216(escapedX, 7);
        Assert.Equal(0, sub.DeficientBlocks + sub.SpanDeficientBlocks + sub.PairedDeficientBlocks + sub.LocalRankSumDeficientBlocks);
        Assert.True(metrics.ProjectedCompatible);
        Assert.True(metrics.AlternatingCokernelTried || metrics.FullCheck.Quiet);
        Assert.True(witnessesCleared > 0);
    }

    /// <summary>
    /// Recruiting outside donors into the 8-error R46 F11 42-frozen-product leader runs private off-block
    /// spillover cancellation while preserving &gt;= 7 active products on the recruited target block and FullFeasible.
    /// </summary>
    [Fact]
    public void FrozenCoreBlockRecruitmentCancelsOffBlockSpilloverWhilePreservingTargetAndExactBlocks()
    {
        int[] r46Eight = LoadNonlinearControl(46, 11, "FeasibleBest");
        Assert.Equal(8, CountFieldErrors(r46Eight, 11));
        var beforeSub = LiveState.Evaluate216(r46Eight, 11);
        Assert.True(beforeSub.DeficientBlocks > 0);

        bool ok = LiveState.TryCreateBlockRecruitProposal(
            r46Eight, 11, null, seed: 4242, strassenMode: true,
            out int[] recruitedX, out int targetBlock, out _, out ulong teamMask, out int[] winIds);

        Assert.True(ok);
        Assert.True(BitOperations.PopCount(teamMask) >= 7);
        Assert.NotEmpty(winIds);
        Assert.True(LiveState.ActiveProductsOnBlock(recruitedX, targetBlock) >= 7);
        Assert.True(LiveState.FullFeasible(recruitedX, 11));
        int afterErr = CountFieldErrors(recruitedX, 11);
        Assert.InRange(afterErr, 0, LiveState.BlockErrorCeiling(46));
    }

    private static int[] LoadCleanSeed(int rank, int p)
    {
        string path = File.Exists("clean_lower40_45.json")
            ? "clean_lower40_45.json"
            : "fixtures/field/clean_lower40_45.json";
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        foreach (var row in doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray())
        {
            if (row.GetProperty("Rank").GetInt32() == rank && row.GetProperty("P").GetInt32() == p)
                return row.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        }
        throw new InvalidDataException($"Missing clean seed R{rank} F{p}");
    }

    private static int[] LoadNonlinearControl(int rank, int p, string field)
    {
        string path = File.Exists("nonlinear-controls.json")
            ? "nonlinear-controls.json"
            : "fixtures/checks/nonlinear-controls.json";
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        foreach (var row in doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray())
        {
            if (row.GetProperty("Rank").GetInt32() == rank && row.GetProperty("P").GetInt32() == p &&
                row.TryGetProperty(field, out var el))
            {
                return el.Deserialize<int[]>()!;
            }
        }
        throw new InvalidDataException($"Missing nonlinear control R{rank} F{p} {field}");
    }
}
