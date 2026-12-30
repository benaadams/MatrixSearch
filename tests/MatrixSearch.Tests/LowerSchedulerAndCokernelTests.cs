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
    /// protected by its 60%-of-target Prime-share floor (16.8%).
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

        // Continue for 800 additional waves to verify convergence onto the >= 16.8% cumulative Prime floor.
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
        Assert.True(r46PrimeShare >= 0.60 * 0.28 - 1e-6, $"Expected rank-46 Prime share >= 16.8%, got {100 * r46PrimeShare:F2}%");

        var alloc = new LiveAllocation();
        alloc.Exclude47();
        Assert.Equal(100.0, alloc.Targets.Sum(), 6);
        Assert.Equal(0.0, alloc.Targets[0]);
        Assert.True(alloc.Targets[7] >= 60.0, $"Expected lower-rank Prime baseline >= 60%, got {alloc.Targets[7]}%");
        Assert.True(alloc.Targets[8] <= 10.5, $"Expected lower-rank Signed baseline <= 10.5%, got {alloc.Targets[8]}%");
        Assert.True(alloc.Targets[9] >= 23.5, $"Expected lower-rank Joint baseline >= 23.5%, got {alloc.Targets[9]}%");
    }

    /// <summary>
    /// Outstanding slots contribute to estimated rank shares. Only slots selected in the
    /// current wave count against its catch-up limit.
    /// </summary>
    [Fact]
    public void OutstandingPrimeCostsCountTowardTheFloorButLeaveTheNewWaveCapFree()
    {
        const int ranks45And46 = (1 << 5) | (1 << 6);
        var budget = new LowerRankBudget { FixedMs = 10_000, PrimeSlots = 1_000, PrimeMs = [0, 0, 0, 0, 0, 833, 167] };
        int[] wave = new int[7];
        int[] planned = new int[7];
        Assert.Equal(46, budget.Choose(1, ranks45And46, planned, wave));
        planned[6] = 5; // Five outstanding slots take rank 46 above its 16.8% floor.
        Assert.Equal(45, budget.Choose(1, ranks45And46, planned, wave));

        budget.PrimeMs = [0, 0, 0, 0, 0, 900, 100];
        Assert.Equal(46, budget.Choose(1, ranks45And46, planned, wave));
        wave[6] = 5;
        planned[6] += wave[6];
        Assert.Equal(45, budget.Choose(1, ranks45And46, planned, wave));
    }

    /// <summary>
    /// Switching to a distinct structural or alternate snapshot advances the lane's
    /// four-turn idle polish sequence.
    /// </summary>
    [Fact]
    public async Task IdlePolishVisitsBestTwiceThenStructureAndAlternateAndStops()
    {
        const int rank = 46;
        var lane = new LiveState.PrimeLane
        {
            P = 7,
            Rank = rank,
            CleanBestErrors = 64,
            CleanStructErrors = 64,
            CleanAltErrors = 64,
            CleanBest = new int[rank * Width],
            CleanStructBest = new int[rank * Width],
            CleanAlt = new int[rank * Width]
        };
        // Distinguish the snapshots without giving the worker a polishable tensor.
        lane.CleanStructBest[0] = 1;
        lane.CleanAlt[0] = 2;
        using var state = new LiveState { directory = ".", PrimeLanes = [lane] };
        for (int turn = 1; turn <= 4; turn++)
        {
            state.TryScheduleNeglectedCleanPolish();
            await (state.cleanPolishWorker ?? Task.CompletedTask);
            Assert.Equal(turn, lane.CleanPolishWaves);
            int[] expected = turn switch { 3 => lane.CleanStructBest, 4 => lane.CleanAlt, _ => lane.CleanBest };
            // Re-offering the same record must be a no-op.
            state.EnqueueCleanCpuPolish(lane, expected, 64);
            Assert.Equal((long)turn, state.CleanCpuPolishQueued);
        }
        state.TryScheduleNeglectedCleanPolish();
        Assert.Equal(4L, state.CleanCpuPolishQueued);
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

    /// <summary>
    /// When preparation-limited engine 9 (Joint) must defer 75% of its turns, target-proportional
    /// positive credit redistribution preserves exact zero-sum conservation while preventing low-share
    /// numerical engines 2..5 from absorbing a shared negative credit floor and ballooning above 4%.
    /// </summary>
    [Fact]
    public void ZeroSumCreditCapPreventsDeferredJointFromInflatingLowShareEngines()
    {
        var alloc = new LiveAllocation();
        alloc.Exclude47();

        for (int step = 0; step < 2500; step++)
        {
            int pick = alloc.Next(promoted: false);
            if (pick == 9 && step % 4 != 0)
                pick = alloc.ReadyAlternative(9);
            alloc.Charge(pick, ms: 6.0, wall: 6.0, reward: 0.0);
        }

        Assert.Equal(0.0, alloc.Credit.Sum(), 6);
        double jointCap = Math.Max(350.0, 8000.0 * alloc.Targets[9] / 100.0);
        Assert.True(alloc.Credit[9] <= jointCap + 1e-6, $"Expected Joint credit <= {jointCap:F1}, got {alloc.Credit[9]:F1}");

        double totalWork = alloc.Work.Sum();
        double numericalShare = (alloc.Work[2] + alloc.Work[3] + alloc.Work[4] + alloc.Work[5]) / totalWork;
        Assert.True(numericalShare <= 0.04, $"Expected combined numerical share <= 4.0%, got {100 * numericalShare:F2}%");
    }

    /// <summary>
    /// CleanAlt ranks distinct (>= 24 differing coordinates from CleanBest) four-law basins by
    /// (errors, nlCover, -exactBlocks) on both live archive updates and RevalidateCleanAlt, and
    /// background PrecomputedCleanInfo produces identical archive states.
    /// </summary>
    [Fact]
    public void CleanAltRetainsLowestErrorDistinctBasinAndMatchesPrecomputedCleanInfo()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/clean_lower40_45.json")));
        var laneJson = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == 44 && l.GetProperty("P").GetInt32() == 7);
        int[] baseClean = laneJson.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        const int p = 7;
        const int rank = 44;

        static int[] PermuteFirstProducts(int[] src, int cycleLen)
        {
            int[] dst = src.ToArray();
            for (int t = 0; t < cycleLen; t++)
                src.AsSpan(Width * ((t + 1) % cycleLen), Width).CopyTo(dst.AsSpan(Width * t, Width));
            return dst;
        }

        static int[] FindHigherErrorCleanNeighbor(int[] src, int minErrors)
        {
            int[] cur = src.ToArray();
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            for (int pass = 0; pass < 4; pass++)
            {
                int[] res = FieldResidual(cur, p);
                int curErr = res.Count(v => v != 0);
                if (curErr >= minErrors)
                    return cur;
                bool edited = false;
                for (int pos = 0; pos < cur.Length && !edited; pos++)
                {
                    int orig = cur[pos];
                    if (orig == 0)
                        continue;
                    for (int nv = 1; nv < p; nv++)
                    {
                        if (nv == orig)
                            continue;
                        int de = LiveState.SingleCoordErrorDelta(cur, p, res, pos, nv);
                        if (de is < 1 or > 6)
                            continue;
                        cur[pos] = nv;
                        var sub = LiveState.Evaluate216(cur, p);
                        if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                            sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0 &&
                            LiveState.FullFeasible(cur, p))
                        {
                            edited = true;
                            break;
                        }
                        cur[pos] = orig;
                    }
                }
                Assert.True(edited, "Expected a four-law preserving positive-delta perturbation");
            }
            return cur;
        }

        int[] res0 = FieldResidual(baseClean, p);
        int err0 = res0.Count(v => v != 0);
        var sub0 = LiveState.Evaluate216(baseClean, p, null, res0);

        int[] lowAlt = FindHigherErrorCleanNeighbor(PermuteFirstProducts(baseClean, 6), err0 + 1);
        int[] resLow = FieldResidual(lowAlt, p);
        int errLow = resLow.Count(v => v != 0);
        var subLow = LiveState.Evaluate216(lowAlt, p, null, resLow);

        int[] highAlt = FindHigherErrorCleanNeighbor(PermuteFirstProducts(baseClean, 10), errLow + 3);
        int[] resHigh = FieldResidual(highAlt, p);
        int errHigh = resHigh.Count(v => v != 0);
        var subHigh = LiveState.Evaluate216(highAlt, p, null, resHigh) with { ExactBlocks = subLow.ExactBlocks + 25 };

        Assert.True(err0 < errLow && errLow < errHigh);

        var laneDirect = new LiveState.PrimeLane { Rank = rank, P = p };
        var lanePre = new LiveState.PrimeLane { Rank = rank, P = p };

        foreach (var (cand, res, err, sub) in new[] { (baseClean, res0, err0, sub0), (highAlt, resHigh, errHigh, subHigh), (lowAlt, resLow, errLow, subLow) })
        {
            LiveState.UpdateProtectedCleanArchive(laneDirect, cand, err, res, in sub, isRefresh: false, out _, allowCrossPrimeTransfer: false);
            var pre = LiveState.BuildPrecomputedCleanInfo(lanePre, cand, p, err, res, in sub);
            LiveState.UpdateProtectedCleanArchive(lanePre, cand, err, res, in sub, isRefresh: false, out _, allowCrossPrimeTransfer: false, pre);
        }

        Assert.Equal(errLow, laneDirect.CleanAltErrors);
        Assert.True(laneDirect.CleanAlt.AsSpan().SequenceEqual(lowAlt));
        Assert.Equal(laneDirect.CleanBestErrors, lanePre.CleanBestErrors);
        Assert.Equal(laneDirect.CleanAltErrors, lanePre.CleanAltErrors);
        Assert.True(laneDirect.CleanAlt.AsSpan().SequenceEqual(lanePre.CleanAlt));

        // Even if CleanAlt starts on highAlt and RevalidateCleanAlt compares against lowAlt in FeasibleBest,
        // RevalidateCleanAlt must prefer lowAlt's strictly smaller residual error count.
        laneDirect.CleanAlt = highAlt;
        laneDirect.CleanAltErrors = errHigh;
        laneDirect.FeasibleBest = lowAlt;
        LiveState.RevalidateCleanAlt(laneDirect);
        Assert.Equal(errLow, laneDirect.CleanAltErrors);
        Assert.True(laneDirect.CleanAlt.AsSpan().SequenceEqual(lowAlt));
    }

    /// <summary>
    /// Stage 3 coupled two-product residual-cell clean descent recovers an exact planted two-product
    /// trap on the four-law rank-48 mod-7 reference where neither product has a standalone de &lt; 0 edit.
    /// </summary>
    [Fact]
    public void CoupledTwoProductCleanDescentRecoversPlantedTwoProductTrap()
    {
        const int p = 7;
        static int ParseMod(string s, int mod)
        {
            int slash = s.IndexOf('/');
            if (slash < 0)
                return Mod(int.Parse(s), mod);
            int num = Mod(int.Parse(s.AsSpan(0, slash)), mod);
            int den = Mod(int.Parse(s.AsSpan(slash + 1)), mod);
            return num * Reciprocal(den, mod) % mod;
        }

        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        int n = terms.GetArrayLength();
        int[] exact48 = new int[n * Width];
        int tIdx = 0;
        foreach (var term in terms.EnumerateArray())
        {
            var u = term.GetProperty("U");
            var v = term.GetProperty("V");
            var w = term.GetProperty("W");
            for (int c = 0; c < 16; c++)
            {
                exact48[Width * tIdx + c] = ParseMod(u[c].GetString()!, p);
                exact48[Width * tIdx + 16 + c] = ParseMod(v[c].GetString()!, p);
                exact48[Width * tIdx + 32 + c] = ParseMod(w[c].GetString()!, p);
            }
            tIdx++;
        }
        Assert.Equal(0, CountFieldErrors(exact48, p));

        // Find two distinct products t1 != t2 and single coordinates pos1, pos2 whose perturbation supports
        // cancel on >= 1 shared cell so the combined perturbation is four-law clean, has > 0 errors, and has
        // zero standalone single-coordinate moves with de < 0 across the entire 2,304-coordinate state.
        int[]? trapped = null;
        int trappedErr = 0;
        Span<int> inv = stackalloc int[p];
        Span<int> deltas = stackalloc int[p];
        for (int k = 1; k < p; k++)
            inv[k] = Reciprocal(k, p);

        for (int t1 = 0; t1 < n && trapped is null; t1++)
        {
            for (int a1 = 0; a1 < 3 && trapped is null; a1++)
            {
                for (int c1 = 0; c1 < 16 && trapped is null; c1++)
                {
                    int pos1 = Width * t1 + 16 * a1 + c1;
                    if (exact48[pos1] == 0)
                        continue;
                    int nv1 = (exact48[pos1] + 1) % p;
                    if (nv1 == 0)
                        nv1 = 1;
                    int[] cand = exact48.ToArray();
                    cand[pos1] = nv1;
                    int[] r1 = FieldResidual(cand, p);
                    int k1 = r1.Count(val => val != 0);
                    if (k1 is < 2 or > 12)
                        continue;

                    int firstCell = Array.FindIndex(r1, static val => val != 0);
                    int i0 = firstCell >> 8, i1 = (firstCell >> 4) & 15, i2 = firstCell & 15;
                    for (int t2 = t1 + 1; t2 < n && trapped is null; t2++)
                    {
                        for (int a2 = 0; a2 < 3 && trapped is null; a2++)
                        {
                            int b2 = (a2 + 1) % 3, d2 = (a2 + 2) % 3;
                            int ca2 = a2 == 0 ? i0 : a2 == 1 ? i1 : i2;
                            int cb2 = b2 == 0 ? i0 : b2 == 1 ? i1 : i2;
                            int cd2 = d2 == 0 ? i0 : d2 == 1 ? i1 : i2;
                            int bv2 = cand[Width * t2 + 16 * b2 + cb2];
                            int dv2 = cand[Width * t2 + 16 * d2 + cd2];
                            if (bv2 == 0 || dv2 == 0)
                                continue;
                            int pos2 = Width * t2 + 16 * a2 + ca2;
                            int nv2 = (cand[pos2] + Mod(r1[firstCell], p) * inv[bv2 * dv2 % p]) % p;
                            if (nv2 == cand[pos2])
                                continue;
                            int orig2 = cand[pos2];
                            cand[pos2] = nv2;
                            int[] r12 = FieldResidual(cand, p);
                            int err12 = r12.Count(val => val != 0);
                            if (err12 is >= 1 and <= 12)
                            {
                                bool anySingleDrop = false;
                                for (int j = 0; j < cand.Length && !anySingleDrop; j++)
                                {
                                    LiveState.ScoreCoordinateValues(cand, p, r12, j, inv, deltas);
                                    for (int val = 0; val < p; val++)
                                        if (val != cand[j] && deltas[val] < 0)
                                        {
                                            anySingleDrop = true;
                                            break;
                                        }
                                }
                                if (!anySingleDrop && LiveState.FullFeasible(cand, p))
                                {
                                    var sub = LiveState.Evaluate216(cand, p, null, r12);
                                    if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                                        sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
                                    {
                                        trapped = cand;
                                        trappedErr = err12;
                                    }
                                }
                            }
                            if (trapped is null)
                                cand[pos2] = orig2;
                        }
                    }
                }
            }
        }

        Assert.NotNull(trapped);
        bool improved = LiveState.PolishCleanRecordCpu(
            trapped!, p, evalBasis: null, seed: 17,
            out int[] polished, out int polishedErr,
            maxDescentSteps: 16, maxPlateauSteps: 0);

        Assert.True(improved, $"Expected coupled two-product clean descent to escape {trappedErr}-error trap");
        Assert.True(polishedErr < trappedErr);
        Assert.Equal(CountFieldErrors(polished, p), polishedErr);
    }

    /// <summary>
    /// CleanStructBest and CleanAlt remain eligible for Prime, Joint, and recruitment parent rotation
    /// even after CleanExploreBudget decays to zero whenever CleanBest sits within BlockErrorCeiling(R).
    /// </summary>
    [Fact]
    public void CleanStructAndCleanAltStayEligibleWhenExploreBudgetReachesZero()
    {
        const int rank = 46;
        const int p = 11;
        int w = rank * Width;
        var cleanBest = Enumerable.Range(0, w).Select(i => (i % 5) + 1).ToArray();
        var cleanStruct = Enumerable.Range(0, w).Select(i => ((i + 1) % 5) + 1).ToArray();
        var cleanAlt = Enumerable.Range(0, w).Select(i => ((i + 2) % 5) + 1).ToArray();

        var lane = new LiveState.PrimeLane
        {
            Rank = rank,
            P = p,
            FeasibleBest = Enumerable.Range(0, w).Select(i => (i % 3) + 1).ToArray(),
            FeasibleErrors = 12,
            BlockBestDeficient = 0,
            CleanBest = cleanBest,
            CleanBestErrors = 37,
            CleanStructBest = cleanStruct,
            CleanStructErrors = 66,
            CleanAlt = cleanAlt,
            CleanAltErrors = 44,
            CleanExploreBudget = 0,
        };

        Assert.True(lane.HasActiveProtectedClean);
        Assert.True(lane.HasActiveCleanStruct);
        Assert.True(lane.HasActiveCleanAlt);

        bool sawCleanBest = false, sawCleanStruct = false, sawCleanAlt = false;
        for (long turn = 0; turn < 144; turn++)
        {
            var (factors, _) = lane.SelectFeasibleParent(turn);
            if (ReferenceEquals(factors, cleanBest))
                sawCleanBest = true;
            else if (ReferenceEquals(factors, cleanStruct))
                sawCleanStruct = true;
            else if (ReferenceEquals(factors, cleanAlt))
                sawCleanAlt = true;
        }

        Assert.True(sawCleanBest, "Expected CleanBest selection at CleanExploreBudget == 0");
        Assert.True(sawCleanStruct, "Expected CleanStructBest selection at CleanExploreBudget == 0");
        Assert.True(sawCleanAlt, "Expected CleanAlt selection at CleanExploreBudget == 0");
    }

    /// <summary>
    /// Residual mode-flattening ranks r_a(E) = rk_{16x256}((T_4 - P)_{(a)}) are strictly invariant
    /// across all eight ShearPanel8 basis changes even when raw coordinate error counts fluctuate,
    /// and ShearPanel8-guided clean block recruitment preserves working-frame four-law validity.
    /// </summary>
    [Fact]
    public void ResidualModeRanksAreBasisInvariantAndShearGuidedRecruitPreservesWorkingClean()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/clean_lower40_45.json")));
        var laneJson = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == 44 && l.GetProperty("P").GetInt32() == 7);
        int[] baseClean = laneJson.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        const int p = 7;

        int[] baseRes = FieldResidual(baseClean, p);
        int baseErr = baseRes.Count(v => v != 0);
        int baseMaxRk = LiveState.ComputeResidualMaxModeRank(baseRes, p, out int baseSumRk);
        Assert.InRange(baseMaxRk, 1, 16);

        bool sawDifferentRawErrors = false;
        int[] sheared = new int[baseClean.Length];
        foreach (var (ax, i, j, sign) in LiveState.ShearPanel8)
        {
            LiveState.ApplyElementaryShear(baseClean, sheared, p, ax, i, j, sign);
            int[] shRes = FieldResidual(sheared, p);
            int shErr = shRes.Count(v => v != 0);
            if (shErr != baseErr)
                sawDifferentRawErrors = true;
            int shMaxRk = LiveState.ComputeResidualMaxModeRank(shRes, p, out int shSumRk);
            Assert.Equal(baseMaxRk, shMaxRk);
            Assert.Equal(baseSumRk, shSumRk);
        }
        Assert.True(sawDifferentRawErrors, "Expected ShearPanel8 basis change to alter raw coordinate error count");

        bool recruited = LiveState.TryCreateBlockRecruitProposal(
            baseClean, p, basisInv48: null, seed: 3, strassenMode: false,
            out int[] workX, out _, out bool unapplied, out _, out int[] windowIds);
        Assert.True(recruited);
        Assert.False(unapplied);
        Assert.NotEmpty(windowIds);
        Assert.True(LiveState.FullFeasible(workX, p));
        var sub = LiveState.Evaluate216(workX, p);
        Assert.Equal(0, sub.DeficientBlocks);
        Assert.Equal(0, sub.SpanDeficientBlocks);
        Assert.Equal(0, sub.PairedDeficientBlocks);
        Assert.Equal(0, sub.LocalRankSumDeficientBlocks);
    }
}
