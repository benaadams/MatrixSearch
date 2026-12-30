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
[Collection("LiveStateWorkers")]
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
        int bestR42F7 = lowerLanes.Where(l => l.Rank == 42 && l.P == 7).Min(l => l.FeasibleErrors);
        Assert.Equal(8, bestR46F11);
        Assert.True(bestR46F13Clean <= 45);
        Assert.True(bestR43F7 <= 62);
        Assert.True(bestR42F7 <= 96, $"Expected cold-start R42 F7 feasible champion <= 96 errors, got {bestR42F7}");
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
    /// Alternating bilinear cokernel refinement enforces witness/guard consistency, deduplicates separating
    /// guards, retains the best eligible intermediate half-step, and never credits ordinary repairs in
    /// AlternatingCokernelQuiet telemetry.
    /// </summary>
    [Fact]
    public void AlternatingBilinearCokernelRefinementPreservesInvariantsAndClearsWitnesses()
    {
        foreach (var (rank, seed) in new[] { (46, 20261231), (45, 20261231), (45, 20261241) })
        {
            int[] baseX = LoadCleanSeed(rank, 7);
            var rng = new Random(seed);
            bool ok = LiveState.TryMultiProductNonlinearRepair(
                baseX, 7, null, [], rng,
                out int[] escapedX, out ulong nlMask, out int[] helperIds, out int[] helperAxes,
                out int beforeHelpersCleared, out int witnessesCleared, out _, out var baseWits, out _, out var metrics,
                strictSingleLegHelpers: true, allowPartialCover: false);

            Assert.True(ok);
            Assert.NotEqual(0UL, nlMask);
            Assert.Equal(helperIds.Length, helperAxes.Length);
            Assert.True(LiveState.FullFeasible(escapedX, 7));
            var sub = LiveState.Evaluate216(escapedX, 7);
            Assert.Equal(0, sub.DeficientBlocks + sub.SpanDeficientBlocks + sub.PairedDeficientBlocks + sub.LocalRankSumDeficientBlocks);
            Assert.True(metrics.ProjectedCompatible);
            Assert.True(witnessesCleared > 0);
            Assert.Equal(beforeHelpersCleared, witnessesCleared);
            if (!metrics.AlternatingCokernelTried)
                Assert.False(metrics.AlternatingCokernelQuiet);
            if (rank == 45 && seed == 20261241)
            {
                // Retaining the best intermediate half-step avoids regressing to the 262-error / 583-violation final step:
                int postErr = CountFieldErrors(escapedX, 7);
                Assert.True(postErr <= 253, $"Expected R45 F7 seed 20261241 post-repair errors <= 253, got {postErr}");
            }
            _ = baseWits;
        }

        // Ordinary repair control where alternating refinement is not invoked must never set AlternatingCokernelQuiet:
        int[] r48Mod7 = LoadExactRank48Mod7WithOnePerturbation();
        var ctrlRng = new Random(0);
        LiveState.TryMultiProductNonlinearRepair(
            r48Mod7, 7, null, [], ctrlRng,
            out _, out _, out _, out _,
            out _, out _, out _, out _, out _, out var ctrlMetrics,
            strictSingleLegHelpers: true, allowPartialCover: true);
        if (!ctrlMetrics.AlternatingCokernelTried)
            Assert.False(ctrlMetrics.AlternatingCokernelQuiet);
    }

    /// <summary>
    /// Recruiting outside donors into the 8-error R46 F11 42-frozen-product leader runs private off-block
    /// spillover cancellation while preserving zero errors on the completed target block and all previously
    /// exact coordinate-disjoint &lt;2, 2, 2&gt; blocks (including seeds 174 and 4242).
    /// </summary>
    [Theory]
    [InlineData(174)]
    [InlineData(4242)]
    public void FrozenCoreBlockRecruitmentCancelsOffBlockSpilloverWhilePreservingTargetAndExactBlocks(int seed)
    {
        int[] r46Eight = LoadNonlinearControl(46, 11, "FeasibleBest");
        int[] beforeRes = FieldResidual(r46Eight, 11);
        Assert.Equal(8, beforeRes.Count(v => v != 0));
        var beforeSub = LiveState.Evaluate216(r46Eight, 11, null, beforeRes);
        Assert.True(beforeSub.DeficientBlocks > 0);

        bool ok = LiveState.TryCreateBlockRecruitProposal(
            r46Eight, 11, null, seed: seed, strassenMode: true,
            out int[] recruitedX, out int targetBlock, out _, out ulong teamMask, out int[] winIds);

        Assert.True(ok);
        Assert.True(BitOperations.PopCount(teamMask) >= 7);
        Assert.NotEmpty(winIds);
        Assert.True(LiveState.ActiveProductsOnBlock(recruitedX, targetBlock) >= 7);
        Assert.True(LiveState.FullFeasible(recruitedX, 11));

        int[] afterRes = FieldResidual(recruitedX, 11);
        // Completed Strassen target block must retain zero in-block errors after spillover polishing:
        Assert.True(LiveState.BlocksAreExact(recruitedX, 11, [targetBlock], afterRes),
            $"Seed {seed}: target block {targetBlock} lost exactness during spillover polishing.");

        // Every previously exact block that is coordinate-disjoint from targetBlock (including 52, 58, 64, 70 on seed 4242)
        // must remain exact after spillover polishing:
        var (tm0, tm1, tm2) = LiveState.BlockMaskTriples216[targetBlock];
        ushort m0 = LiveState.SubmatrixMasks36[tm0], m1 = LiveState.SubmatrixMasks36[tm1], m2 = LiveState.SubmatrixMasks36[tm2];
        int checkedDisjointExact = 0;
        for (int b = 0; b < 216; b++)
        {
            var (bm0, bm1, bm2) = LiveState.BlockMaskTriples216[b];
            if ((LiveState.SubmatrixMasks36[bm0] & m0) != 0 ||
                (LiveState.SubmatrixMasks36[bm1] & m1) != 0 ||
                (LiveState.SubmatrixMasks36[bm2] & m2) != 0)
            {
                continue;
            }
            if (LiveState.BlocksAreExact(r46Eight, 11, [b], beforeRes))
            {
                checkedDisjointExact++;
                Assert.True(LiveState.BlocksAreExact(recruitedX, 11, [b], afterRes),
                    $"Seed {seed}: coordinate-disjoint exact block {b} was broken during spillover polishing.");
            }
        }
        Assert.True(checkedDisjointExact >= 4);
    }

    private static int[] LoadExactRank48Mod7WithOnePerturbation()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
        var terms = doc.RootElement.GetProperty("Terms");
        int[] x = Enumerable.Range(0, terms.GetArrayLength()).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(ParseMod7)
                .Concat(term.GetProperty("V").EnumerateArray().Select(ParseMod7))
                .Concat(term.GetProperty("W").EnumerateArray().Select(ParseMod7));
        }).ToArray();
        x[0] = (x[0] + 1) % 7;
        return x;

        static int ParseMod7(JsonElement el)
        {
            string[] parts = el.GetString()!.Split('/');
            int num = Mod(int.Parse(parts[0]), 7);
            return parts.Length == 1 ? num : num * Reciprocal(Mod(int.Parse(parts[1]), 7), 7) % 7;
        }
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
