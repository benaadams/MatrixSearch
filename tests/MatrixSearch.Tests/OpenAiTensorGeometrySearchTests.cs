using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>
/// Regression tests for adelic projective-height multi-prime CRT scoring and transfer prioritization.
/// </summary>
[Collection("LiveStateWorkers")]
public sealed class OpenAiTensorGeometrySearchTests
{
    private static string FindRepoPath(string relativePath)
    {
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "MatrixSearch.slnx")))
                return Path.Combine(dir.FullName, relativePath);
        }
        return Path.GetFullPath(relativePath);
    }

    private static int[] LoadFrontierCleanFixture(int rank, int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/field/lower_frontier40_46.json")));
        var laneJson = doc.RootElement.GetProperty("FrontierLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == rank && l.GetProperty("P").GetInt32() == p);
        return laneJson.GetProperty("CleanBest").Deserialize<int[]>()!;
    }

    /// <summary>
    /// ComputeAdelicProductProjectiveHeightMilli prefers sparse Z[1/6] / dyadic products over non-smooth primes
    /// and high-L2 modular aliases, and guides two-prime CRT bipartite alignment and low-height telemetry.
    /// </summary>
    [Fact]
    public void AdelicProjectiveHeightScoringPrefersSmoothLowNormCrtProductsAndTracksHits()
    {
        Assert.Equal(0, LiveState.Log2MilliBits(1));
        Assert.Equal(1000, LiveState.Log2MilliBits(2));
        Assert.Equal(3000, LiveState.Log2MilliBits(8));
        Assert.InRange(LiveState.Log2MilliBits(3), 1580, 1590);

        int[] unitLeg = new int[16];
        unitLeg[0] = 1;
        int[] spreadLeg = new int[16];
        spreadLeg[0] = 1;
        spreadLeg[1] = 1;
        spreadLeg[2] = 1;
        int[] concentratedLeg = new int[16];
        concentratedLeg[0] = 2;
        concentratedLeg[1] = 1;

        // Equal L1 norm (3), primitive legs: spread (1, 1, 1) has ||u||_2^2 = 3 < concentrated (2, 1) ||u||_2^2 = 5.
        long hSpread = LiveState.ComputeAdelicProductProjectiveHeightMilli(spreadLeg, unitLeg, unitLeg, 1, 1);
        long hConc = LiveState.ComputeAdelicProductProjectiveHeightMilli(concentratedLeg, unitLeg, unitLeg, 1, 1);
        Assert.True(hSpread < hConc);

        // Dyadic 1/8 and Z[1/6] 1/6 weights have strictly lower adelic projective height than non-smooth 3/5 and 2/5,
        // even though |1| + 8 > |3| + 5 and |1| + 6 == |2| + 5 under naive |num| + den scoring.
        long hDyadicEighth = LiveState.ComputeAdelicProductProjectiveHeightMilli(unitLeg, unitLeg, unitLeg, 1, 8);
        long hSixth = LiveState.ComputeAdelicProductProjectiveHeightMilli(unitLeg, unitLeg, unitLeg, 1, 6);
        long hTwoFifths = LiveState.ComputeAdelicProductProjectiveHeightMilli(unitLeg, unitLeg, unitLeg, 2, 5);
        long hThreeFifths = LiveState.ComputeAdelicProductProjectiveHeightMilli(unitLeg, unitLeg, unitLeg, 3, 5);
        Assert.True(hDyadicEighth < hThreeFifths);
        Assert.True(hSixth < hTwoFifths);
        Assert.True(hDyadicEighth < LiveState.LowAdelicProductHeightCutoffMilli);

        // High-L2 modular alias near M / 3 has height well above LowAdelicProductHeightCutoffMilli.
        int[] aliasLeg = new int[16];
        aliasLeg[0] = 19;
        aliasLeg[1] = -17;
        long hAlias = LiveState.ComputeAdelicProductProjectiveHeightMilli(aliasLeg, aliasLeg, unitLeg, -13, 17);
        Assert.True(hAlias > 2 * LiveState.LowAdelicProductHeightCutoffMilli);

        // Two-product ambiguous-support CRT alignment mod 7 and mod 11 -> mod 13:
        // Both products share the exact same support {0, 1} x {0} x {0} so diagonal (0->0, 1->1) gives low-height
        // Z[1/2] products ((1, 1) with weight 1/2, and (1, -1) with weight 1/4), while cross-pairing aliases mod 77.
        int[] x7 = new int[2 * Width];
        int[] x11 = new int[2 * Width];
        // Product 0: (1/2) * (e0 + e1) \otimes e0 \otimes e0
        x7[0] = 1;
        x7[1] = 1;
        x7[16] = Reciprocal(2, 7);
        x7[32] = 1;
        // Product 1 on F_7: (1/4) * (e0 - e1) \otimes e0 \otimes e0
        x7[Width + 0] = 1;
        x7[Width + 1] = 6;
        x7[Width + 16] = 1;
        x7[Width + 32] = Reciprocal(4, 7);

        // Permute product order on F_11 and scramble 2-torus gauges:
        // Slot 0 on F_11 = Product 1 ((1/4) * (e0 - e1) \otimes e0 \otimes e0)
        x11[0] = 3;
        x11[1] = Mod(-3, 11);
        x11[16] = 5;
        x11[32] = Reciprocal(3 * 5 * 4 % 11, 11);
        // Slot 1 on F_11 = Product 0 ((1/2) * (e0 + e1) \otimes e0 \otimes e0)
        x11[Width + 0] = 4;
        x11[Width + 1] = 4;
        x11[Width + 16] = 2;
        x11[Width + 32] = Reciprocal(4 * 2 * 2 % 11, 11);

        Assert.True(LiveState.TryTransferMultiPrimeCrtAcrossPrimes(
            x7, 7, x11, 11, 13, out int[] x13, out long totalAh));
        Assert.True(totalAh / 2 < LiveState.LowAdelicProductHeightCutoffMilli);

        // Verify exact tensor contraction on F_13:
        // (1/2)(e0 + e1) + (1/4)(e0 - e1) => coeff(e0,e0,e0) = 3/4 mod 13 = 4, coeff(e1,e0,e0) = 1/4 mod 13 = 10.
        int c000 = 0, c100 = 0;
        for (int t = 0; t < 2; t++)
        {
            int o = Width * t;
            c000 = (c000 + x13[o + 0] * x13[o + 16] % 13 * x13[o + 32]) % 13;
            c100 = (c100 + x13[o + 1] * x13[o + 16] % 13 * x13[o + 32]) % 13;
        }
        Assert.Equal(4, c000);
        Assert.Equal(10, c100);

        // End-to-end LiveState clean cross-prime transfer records CrossPrimeAdelicLowHeightHits > 0 on aligned low-height CRT syntheses.
        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        int[] clean46F7 = LoadFrontierCleanFixture(46, 7);
        Assert.True(LiveState.TransferWeightedSamplesAcrossPrimes(clean46F7, 7, 11, out int[] xfer46F11));
        Assert.True(LiveState.PolishCleanRecordCpu(
            xfer46F11, 11, null, seed: 20270111, out int[] clean46F11Aligned, out int err46F11,
            maxDescentSteps: 24, maxPlateauSteps: 12));
        Assert.False(xfer46F11.AsSpan().SequenceEqual(clean46F11Aligned));
        var lane7 = new LiveState.PrimeLane
        {
            Rank = 46,
            P = 7,
            Origin = "clean/split",
            Best = clean46F7,
            Current = clean46F7,
            Errors = CountFieldErrors(clean46F7, 7),
            CleanBest = clean46F7,
            CleanBestErrors = CountFieldErrors(clean46F7, 7),
            CleanBestShearFailures = 0,
            CleanBestTargetHoles = 0,
        };
        var lane11 = new LiveState.PrimeLane
        {
            Rank = 46,
            P = 11,
            Origin = "clean/split",
            Best = clean46F11Aligned,
            Current = clean46F11Aligned,
            Errors = err46F11,
            CleanBest = clean46F11Aligned,
            CleanBestErrors = err46F11,
            CleanBestShearFailures = 0,
            CleanBestTargetHoles = 0,
        };
        state.PrimeLanes.Add(lane7);
        state.PrimeLanes.Add(lane11);
        state.TryTransferCleanRecordAcrossPrimes(lane7, clean46F7);
        Assert.True(state.CrossPrimeCrtTried > 0);
        Assert.True(state.CrossPrimeCrtPreserved > 0);
        Assert.True(state.CrossPrimeAdelicLowHeightHits > 0);
        Assert.True(state.CrossPrimeCrtPreserved <= state.CrossPrimeCrtTried);
    }

    private static int[] LoadExactRank48ModScrambled(int p, Random rng)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        int[] order = Enumerable.Range(0, 48).ToArray();
        rng.Shuffle(order);
        int[] x = new int[48 * Width];
        for (int outIdx = 0; outIdx < 48; outIdx++)
        {
            var term = terms[order[outIdx]];
            int s0 = rng.Next(1, p), s1 = rng.Next(1, p);
            int s2 = Reciprocal(s0 * s1 % p, p);
            ReadOnlySpan<string> keys = ["U", "V", "W"];
            ReadOnlySpan<int> scales = [s0, s1, s2];
            for (int a = 0; a < 3; a++)
            {
                var arr = term.GetProperty(keys[a]);
                for (int c = 0; c < 16; c++)
                {
                    string tok = (arr[c].ValueKind == JsonValueKind.String
                        ? arr[c].GetString()!
                        : arr[c].GetRawText()).Trim();
                    int num, den = 1;
                    int slash = tok.IndexOf('/');
                    if (slash >= 0)
                    {
                        num = int.Parse(tok[..slash]);
                        den = int.Parse(tok[(slash + 1)..]);
                    }
                    else
                    {
                        num = int.Parse(tok);
                    }
                    int val = Mod(num, p) * Reciprocal(Mod(den, p), p) % p;
                    x[Width * outIdx + 16 * a + c] = val * scales[a] % p;
                }
            }
        }
        return x;
    }

    /// <summary>
    /// TrySynthesizeDyadicCenteredCandidate recovers exact Z[1/2] formulas across scrambled odd-prime pairs,
    /// PolishDyadicCenteredResidue restores mod-2 parity and reduces centered residual norm, and LiveScaled
    /// safely admits Rank-46 parity-invariant bridge candidates while rejecting odd-parity violations.
    /// </summary>
    [Fact]
    public void DyadicCenteredResidueBridgeRecoversExactZHalfPolishesParityAndAdmitsRank46Scaled()
    {
        var rng = new Random(20270101);
        int[] r7 = LoadExactRank48ModScrambled(7, rng);
        int[] r11 = LoadExactRank48ModScrambled(11, rng);
        Assert.Equal(0, CountFieldErrors(r7, 7));
        Assert.Equal(0, CountFieldErrors(r11, 11));

        bool okExact = LiveState.TrySynthesizeDyadicCenteredCandidate(
            r7, 7, r11, 11,
            out int[] dyadic48, out int q48,
            out int e2, out int eq, out int e2q, out long normSq,
            out int[]? exactScaled);
        Assert.True(okExact);
        Assert.True(q48 is 2 or 4 or 8);
        Assert.Equal(0, e2);
        Assert.Equal(0, eq);
        Assert.Equal(0, e2q);
        Assert.Equal(0L, normSq);
        Assert.NotNull(exactScaled);
        Assert.True(Exact(exactScaled!));

        Assert.True(LiveState.ProjectDyadicCandidateModOddPrime(dyadic48, q48, 13, out int[] proj13));
        Assert.Equal(0, CountFieldErrors(proj13, 13));

        // Perturb a single coordinate of a Rank-46 parity-invariant start (LiveScaled.Start) by +1 (breaking mod-2 parity)
        // and verify PolishDyadicCenteredResidue restores mod2Errors == 0 and reduces centeredNormSq, while
        // TryAdmitDyadicBridgeCandidate rejects the odd-parity perturbation and admits the polished Rank-46 candidate.
        sbyte[] raw46 = new sbyte[46 * Width];
        LiveScaled.Start(raw46, 46, new Random(77));
        int[] cleanParity46 = Array.ConvertAll(raw46, static b => (int)b);
        var scaled = new LiveScaled();

        int[] brokenParity46 = cleanParity46.ToArray();
        // Flip one nonzero entry by +1 so at least one tensor cell changes mod 2:
        int flipIdx = Array.FindIndex(brokenParity46, static v => v != 0);
        Assert.True(flipIdx >= 0);
        brokenParity46[flipIdx] += 1;
        int[] scratchRes = new int[4096];
        LiveState.EvaluateDyadicCenteredResidual(
            brokenParity46, 4, scratchRes,
            out int badE2, out int badEQ, out int badE2Q, out long badNorm, out _);
        Assert.True(badE2 > 0);
        Assert.False(scaled.TryAdmitDyadicBridgeCandidate(46, 4, brokenParity46));

        int[] polished46 = brokenParity46.ToArray();
        LiveState.PolishDyadicCenteredResidue(
            polished46, 4, out int polE2, out int polEQ, out int polE2Q, out long polNorm, maxSweeps: 2);
        Assert.Equal(0, polE2);
        Assert.True(polEQ <= badEQ);
        Assert.True(polE2Q <= badE2Q && polNorm < badNorm);
        Assert.True(scaled.TryAdmitDyadicBridgeCandidate(46, 4, polished46));
        Assert.NotEmpty(scaled.Lanes[4].Deleted);
        Assert.Equal(1L, scaled.Lanes[4].Admissions);
    }

    /// <summary>
    /// ComputeCrossFlatteningNullspaceMasks matches CrossFlatteningRanks, certifies that single-coordinate tensor
    /// perturbations outside LeftRowMask x RightColMask cannot raise rk(Psi_a), and enables TryLiftCrossFlatteningFloor
    /// to lift cross-flattening rank even when all 64 diagonal target monomials are already satisfied (zero target holes).
    /// </summary>
    [Fact]
    public void CrossFlatteningNullspaceMasksCertifyRankOnePerturbationSupportAndLiftZeroHoleCandidate()
    {
        // Load R40 F11 frontier clean record, which reproduces all 64 target monomials (0 target holes)
        // while still having min_a rk(Psi_a) == 60 < 64 due to off-target errors.
        const int rank = 40;
        const int p = 11;
        int[] baseX = LoadFrontierCleanFixture(rank, p);
        int[] baseRes = FieldResidual(baseX, p);
        Assert.Equal(0, LiveState.CountTargetHoles(baseRes));

        int[] expectedCf = LiveState.CrossFlatteningRanks(baseX, p, baseRes);
        Span<int> ranks3 = stackalloc int[3];
        Span<ulong> left3 = stackalloc ulong[3];
        Span<ulong> right3 = stackalloc ulong[3];
        LiveState.ComputeCrossFlatteningNullspaceMasks(baseX, p, baseRes, ranks3, left3, right3);
        for (int a = 0; a < 3; a++)
        {
            Assert.Equal(expectedCf[a], ranks3[a]);
            Assert.Equal(ranks3[a] == 64, left3[a] == 0UL);
            Assert.Equal(ranks3[a] == 64, right3[a] == 0UL);
        }

        int minCf = Math.Min(ranks3[0], Math.Min(ranks3[1], ranks3[2]));
        Assert.True(minCf < 64);
        int defAxis = ranks3[0] == minCf ? 0 : (ranks3[1] == minCf ? 1 : 2);
        ulong lMask = left3[defAxis], rMask = right3[defAxis];
        Assert.NotEqual(0UL, lMask);
        Assert.NotEqual(0UL, rMask);

        // Verify CrossMap4096 and CrossInvMap4096 are exact mutual inverses and that NO single-cell residual
        // perturbation outside lMask x rMask can increase rk(Psi_defAxis), whereas at least one inside lMask x rMask does!
        var fwd = LiveState.CrossMap4096[defAxis];
        var inv = LiveState.CrossInvMap4096[defAxis];
        int[] testRes = baseRes.ToArray();
        int outsideTested = 0, insideLifted = 0;
        for (int u = 0; u < 4096; u++)
        {
            int flat = fwd[u];
            Assert.Equal(u, inv[flat]);
            int r64 = flat >> 6, c64 = flat & 63;
            bool inNullRect = ((lMask >> r64) & 1UL) != 0 && ((rMask >> c64) & 1UL) != 0;
            if (!inNullRect && (u % 17) != 0)
                continue;

            int saved = testRes[u];
            testRes[u] = Mod(saved - 1, p); // corresponds to P_u += 1 (mod p)
            int rkAfter = LiveState.CrossFlatteningRanks(baseX, p, testRes)[defAxis];
            testRes[u] = saved;

            if (!inNullRect)
            {
                outsideTested++;
                Assert.True(rkAfter <= ranks3[defAxis]);
            }
            else if (rkAfter > ranks3[defAxis])
            {
                insideLifted++;
            }
        }
        Assert.True(outsideTested > 100);
        Assert.True(insideLifted > 0);

        // Verify TryLiftCrossFlatteningFloor lifts min_a rk(Psi_a) on this 0-target-hole candidate
        // (where missingCount == 0 previously returned false unconditionally!).
        bool lifted = LiveState.TryLiftCrossFlatteningFloor(
            baseX, p, minCf + 1, new Random(20270101),
            out int[] liftedX, out int liftedErr, out int liftedMinRk);
        Assert.True(lifted);
        Assert.True(liftedMinRk >= minCf + 1);
        Assert.True(LiveState.FullFeasible(liftedX, p));
        Assert.Equal(CountFieldErrors(liftedX, p), liftedErr);
    }

    /// <summary>
    /// SecondaryPlaneCutPanel12 passes 0/12 on exact rank-48 identities, inverts byte-for-byte via both
    /// InvertCompoundPlaneCutShear and UnapplyBasisFrame(ComposeCompoundPlaneCutBasisInv48), exposes oblique
    /// defects on 0/8-shear lower-rank clean records, and breaks 0/8-shear archive ties by lower plane-cut failures.
    /// </summary>
    [Fact]
    public void SecondaryPlaneCutPanel12PassesRank48InvertsExactlyAndExposesZeroShearLowerDefects()
    {
        var rng = new Random(20270102);
        foreach (int p in new[] { 7, 11, 13 })
        {
            int[] r48 = LoadExactRank48ModScrambled(p, rng);
            Assert.Equal(0, LiveState.EvaluateShearPanel8(r48, p, out _));
            Assert.Equal(0, LiveState.EvaluateSecondaryPlaneCutPanel12(r48, p, out int firstFail48));
            Assert.Equal(-1, firstFail48);

            int[] sheared = new int[r48.Length];
            int[] scratch = new int[r48.Length];
            int[] restored = new int[r48.Length];
            for (int ci = 0; ci < LiveState.SecondaryPlaneCutPanel12.Length; ci++)
            {
                ref readonly var cut = ref LiveState.SecondaryPlaneCutPanel12[ci];
                LiveState.ApplyCompoundPlaneCutShear(r48, sheared, scratch, p, in cut);
                Assert.Equal(0, CountFieldErrors(sheared, p));

                LiveState.InvertCompoundPlaneCutShear(sheared, restored, scratch, p, in cut);
                Assert.True(r48.AsSpan().SequenceEqual(restored));

                int[] basisInv = LiveState.ComposeCompoundPlaneCutBasisInv48(null, p, in cut);
                int[] unapplied = LiveState.UnapplyBasisFrame(sheared, basisInv, p);
                Assert.True(r48.AsSpan().SequenceEqual(unapplied));
            }
        }

        // Verify a genuine 36-error R46 F7 CleanBest champion that saturates 0/8 on single-axis ShearPanel8
        // still exposes > 0 oblique block defects on SecondaryPlaneCutPanel12.
        const string r46F7ZeroShearCleanBase64 =
            "AAEAAAYBAAAAAAABBQAGAQEAAAABAQAAAAABAAAAAQEBBgAAAAEAAAAAAQYAAAABAAEAAAABAAAAAAABBQAAAQEAAAABAAAA" +
            "AAABAAAAAQAAAQAAAAYAAAAAAAEAAAAGAAAAAAEGAAAAAAAAAgABBgAAAAABAQAAAAAAAAAAAQEBBgAAAAAAAAAAAQYAAAAA" +
            "AQYAAAEGAAAAAAAGAgABBgEAAAAAAAAAAAABAAAAAAABAAAAAAAAAAAAAQAAAAAAAAEAAAAAAAAAAAABAAAAAAAAAAAAAQAA" +
            "AAAAAAAAAAEGAQAAAQYAAAAABgEAAAAGAAAAAAEAAAAAAAAAAAABAAEBAAABAQAAAAABAQAAAQEAAAAAAAEAAAAAAAAAAAAB" +
            "AAAAAAAAAAAAAAAAAgYABgAAAAAAAQAAAAAAAAAAAAAAAAAAAAAABgAAAAAAAAABAAAAAQAABgEAAAAGAgABBgAAAAAAAAAA" +
            "AQABAAEBAQEBBgAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQMAAAEAAAAFAAAAAAAAAAAAAAAAAAABAAAAAAAAAAYAAAAA" +
            "AAAAAAAAAQYAAAAABQAGAQAAAAAAAAAAAAAAAAEBAQEBBgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAABAQAB" +
            "AAAAAAAAAAAAAAEAAAAAAAAABgAAAAYAAAAAAQAAAAEAAAAGAgAABgAAAAAAAAAAAQABAAEAAQAAAQAAAAYAAAAAAAAAAAAA" +
            "AAAAAAAAAAAAAQMAAAAAAAAAAAAAAAABAAAABQAAAAAAAAAAAAAAAAAAAAAAAAEAAAABBgAAAQYAAAYBBQAGAQAAAAAAAAAA" +
            "AQABAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAAAAQABAAAAAAAAAAAAAAYAAAABAAAAAAEAAAEG" +
            "AAAAAAAAAQAAAAAAAAAGAAAAAAAAAAAAAQEBAQEBAQEAAAAAAAEAAAAAAAAAAAAAAQAAAAAAAAAAAAAABgAGAAABAAAAAAAA" +
            "AAAAAAAAAAAAAAAAAQAABgAAAAAAAAABAAAAAQAAAAAAAAAGAAAAAAAAAAAAAAAAAAAAAAABAAEGAQAAAQYAAAAAAAAAAAAA" +
            "AAEAAAYBAAAAAAAAAAAAAAAAAQAAAAEBAAAGAAAABgYAAAAAAAAAAAEGAQYAAQABAAEAAAABAAAAAAAAAAAAAAAAAQAAAAEA" +
            "AAAGAAAABgAAAAAAAAAAAAABAAEABgAGAAAAAAEGAAAAAAAAAAAAAAAAAAAAAAEBAAAAAAAABgYAAAAAAAAAAAEGAQYAAAAA" +
            "AAABAAAAAAAGAAAAAAAAAAEBAAIAAAAAAAMABQAAAAAAAAMAAgAAAAAAAAAGAAQAAQYAAAEGAAAAAAYAAAAAAAAAAQAAAAAA" +
            "AAAGAAAAAAAAAAAAAAAAAAEAAQAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAYAAAAAAAAAAAYBBgEBBgAG" +
            "AAAAAAEAAAAAAAAAAAAAAAAAAQEAAAEBAAAGBgAABgYAAAAAAAAAAAAAAAAAAQABAAAAAAAAAAAAAAABBQAGAQAAAAABAQAA" +
            "BgAAAAYGAAAGAQYBAAYABgAAAAAAAAAAAAAAAAAAAAAAAAABBQAAAQAAAAABAAAABgAAAAYAAAAABgAGAAEAAQAAAAAAAAAA" +
            "AAAAAAAAAAAAAAAAAgABBgAAAAABAQAAAAAAAAYGAAAGAQYBAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAICAAEAAAAA" +
            "AAYAAwAAAAAAAAYABAAAAAAAAAAFAAEAAAAAAAAAAAAAAAEGAgABBgAAAAAAAAAAAQAAAAAAAAABAAEAAAAAAAAAAAAAAAAA" +
            "AAAAAAAAAAAAAAABAAAAAAAAAAAAAQAAAAAAAAAGAAABBgEGBgEGAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAABAAABAQAA" +
            "BgYAAAYGAAAAAAAAAAYABgAAAAAAAAAAAAEAAQYBBgEAAAAAAAAAAAAAAAAAAAAAAAABAAAAAQEGAQAAAAYAAAEGAAAAAQAA" +
            "AAAAAAEGAAAAAQAABgEAAAEAAQABAQEBAAAAAAAAAAAAAAAAAAAAAAAAAQYAAAABAAEAAQABAAEAAAAAAAAAAAAAAAAAAAAA" +
            "AAABAAAAAQAABgAAAAEAAAABAAAABgAAAAAAAAEGAAAAAAAABgEAAAAAAAABAQEBAAAAAAAAAAAAAAAAAAAAAAAABgEAAAAA" +
            "AAADAAAAAAAAAAAAAAAAAAEBAAIAAAAAAAYABQAAAAAAAAYABAAAAAAAAAAGAAEAAQABAAAAAAACAAAAAAAAAQAAAAEAAAAA" +
            "AAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAAAAAAEGAQYAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQEGAQAAAAAAAAEGAAAAAAAA" +
            "AAAAAAABAAAABgAAAAYAAAEAAQABAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAYAAAABAQYBBgEGAQYAAAYAAAAAAAAAAAAAAAAA" +
            "AAABAAAAAAAGAAAAAAAAAAEAAAAAAAAAAQAAAAEGAAAGAQYABgEAAAEAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABgAAAAAA" +
            "AAEAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEBBgAABgEAAAYBAAABBgAAAAAAAAEAAAAAAAAABgAAAAEBAQEBAQEB" +
            "AAAAAAAAAAIAAAAAAAAAAAAAAAAAAAAGAAAAAAEAAQAAAAAAAAAAAAAAAAAAAAAAAAABAQAAAQEAAAAAAAYAAAAAAAAAAQAA" +
            "AAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAABAAAAAAAAAAAA";
        const int sampleRank = 46;
        const int sampleP = 7;
        int[] baseClean = Array.ConvertAll(Convert.FromBase64String(r46F7ZeroShearCleanBase64), static b => (int)b);
        Assert.Equal(36, CountFieldErrors(baseClean, sampleP));
        Assert.Equal(0, LiveState.EvaluateShearPanel8(baseClean, sampleP, out _));
        int samplePlaneFail = LiveState.EvaluateSecondaryPlaneCutPanel12(baseClean, sampleP, out int firstPc);
        Assert.True(samplePlaneFail > 0);
        Assert.InRange(firstPc, 0, LiveState.SecondaryPlaneCutPanel12.Length - 1);

        // Verify UpdateProtectedCleanArchive breaks 0/8-shear ties in favor of lower PlaneCutFailures.
        int[] altGauge = baseClean.ToArray();
        altGauge[0] = altGauge[0] * 2 % sampleP;
        for (int c = 1; c < 16; c++)
            altGauge[c] = altGauge[c] * 2 % sampleP;
        int inv2 = Reciprocal(2, sampleP);
        for (int c = 0; c < 16; c++)
            altGauge[16 + c] = altGauge[16 + c] * inv2 % sampleP;

        int[] cRes = FieldResidual(baseClean, sampleP);
        int cErr = cRes.Length - cRes.AsSpan().Count(0);
        var cSub = LiveState.Evaluate216(baseClean, sampleP, null, cRes);
        var cov = LiveState.ComputeNonlinearSupportCover(baseClean, sampleP, cRes);
        int nlCov = cov.TwoLegCoverSize + cov.ColdErrors;
        int holes = LiveState.CountTargetHoles(cRes);
        int maxRk = LiveState.ComputeResidualMaxModeRank(cRes, sampleP, out _);

        var lane = new LiveState.PrimeLane
        {
            Rank = sampleRank,
            P = sampleP,
            Origin = "test/planecut",
            Best = baseClean,
            Current = baseClean,
            Errors = cErr,
        };
        var worseInfo = new LiveState.PrecomputedCleanInfo(
            cov.InvisibleErrors, nlCov, holes, maxRk,
            ShearFailures: 0, FirstFailingShear: -1, NormalWeight: 10,
            PlaneCutFailures: Math.Max(2, samplePlaneFail), FirstFailingPlaneCut: 0);
        var betterInfo = new LiveState.PrecomputedCleanInfo(
            cov.InvisibleErrors, nlCov, holes, maxRk,
            ShearFailures: 0, FirstFailingShear: -1, NormalWeight: 10,
            PlaneCutFailures: Math.Max(0, samplePlaneFail - 1), FirstFailingPlaneCut: 0);

        LiveState.UpdateProtectedCleanArchive(lane, baseClean, cErr, cRes, in cSub, isRefresh: false,
            out bool rec1, allowCrossPrimeTransfer: false, precomputedClean: worseInfo);
        Assert.True(rec1);
        Assert.Equal(worseInfo.PlaneCutFailures, lane.CleanBestPlaneCutFailures);

        LiveState.UpdateProtectedCleanArchive(lane, altGauge, cErr, cRes, in cSub, isRefresh: false,
            out bool rec2, allowCrossPrimeTransfer: false, precomputedClean: betterInfo);
        Assert.True(rec2);
        Assert.True(lane.CleanBest.AsSpan().SequenceEqual(altGauge));
        Assert.Equal(betterInfo.PlaneCutFailures, lane.CleanBestPlaneCutFailures);
    }

    /// <summary>
    /// BuildBaseExact52Panel244 and BuildMixedExact52Panel244 satisfy T_4 = tr(XYZ) with 0 errors across all
    /// 4,096 entries while coupling {0, 1} and {2, 3} across all three legs, CompressPanel244ToRank produces
    /// FullFeasible lower-rank starts, and --skip-47 initialization seeds independent panel244/cross lanes.
    /// </summary>
    [Fact]
    public void Panel244Exact52CrossPanelMixingAndLowerRankCompressionHold()
    {
        foreach (int p in new[] { 2, 7, 11, 13 })
        {
            int[] base52 = LiveState.BuildBaseExact52Panel244(p);
            Assert.Equal(52 * Width, base52.Length);
            Assert.Equal(0, CountFieldErrors(base52, p));
        }

        foreach (int p in new[] { 7, 11, 13 })
        {
            int[] mixed52 = LiveState.BuildMixedExact52Panel244(p, seed: 20270244 + p);
            Assert.Equal(52 * Width, mixed52.Length);
            Assert.Equal(0, CountFieldErrors(mixed52, p));

            // Verify genuine cross-panel coupling: products touch both top {0, 1} and bottom {2, 3} rows/cols on U and W,
            // and pair (0, 26) no longer shares an unmixed block-separated U/W support.
            int coupledU = 0, coupledW = 0;
            for (int t = 0; t < 52; t++)
            {
                int bt = Width * t;
                bool uTop = mixed52.AsSpan(bt, 8).ContainsAnyExcept(0);
                bool uBot = mixed52.AsSpan(bt + 8, 8).ContainsAnyExcept(0);
                if (uTop && uBot)
                    coupledU++;

                bool wLeft = false, wRight = false;
                for (int r = 0; r < 4; r++)
                {
                    if (mixed52[bt + 32 + 4 * r] != 0 || mixed52[bt + 32 + 4 * r + 1] != 0)
                        wLeft = true;
                    if (mixed52[bt + 32 + 4 * r + 2] != 0 || mixed52[bt + 32 + 4 * r + 3] != 0)
                        wRight = true;
                }
                if (wLeft && wRight)
                    coupledW++;
            }
            Assert.True(coupledU >= 16);
            Assert.True(coupledW >= 16);
        }

        foreach (int targetRank in new[] { 46, 44, 42 })
        {
            Assert.True(LiveState.CompressPanel244ToRank(
                targetRank, 7, seed: 20270500 + targetRank,
                out int[] fx, out int fe, out int[]? cx, out int ce));
            Assert.Equal(targetRank * Width, fx.Length);
            Assert.True(LiveState.FullFeasible(fx, 7));
            Assert.Equal(CountFieldErrors(fx, 7), fe);
            if (cx != null)
            {
                Assert.True(LiveState.FullFeasible(cx, 7));
                Assert.Equal(CountFieldErrors(cx, 7), ce);
                var sub = LiveState.Evaluate216(cx, 7, null);
                Assert.Equal(0, sub.DeficientBlocks + sub.SpanDeficientBlocks +
                    sub.PairedDeficientBlocks + sub.LocalRankSumDeficientBlocks);
            }
        }

        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        state.Defect.LowerRankRotation = true;
        state.InitializePrimes();
        var panelLanes = state.PrimeLanes.Where(l => l.Origin == "panel244/cross").ToArray();
        Assert.Equal(12, panelLanes.Length);
        Assert.All(panelLanes, l =>
        {
            Assert.Contains(l.Rank, new[] { 42, 44, 45, 46 });
            Assert.Contains(l.P, new[] { 7, 11, 13 });
            Assert.Equal(l.Rank * Width, l.FeasibleBest.Length);
            Assert.True(LiveState.FullFeasible(l.FeasibleBest, l.P));
        });
    }

    /// <summary>
    /// Verifies PR 26 review safeguards: precomputedRepBoundCheckedMax prevents truncated bounds from entering
    /// ParetoFrontier, ParetoWeakDominates clamps legacy RepairBound &gt; 22 symmetrically, MayNeedCleanShearPanel
    /// stays active when CleanBestShearFailures == 0 and CleanBestPlaneCutFailures &gt; 0, and dyadic synthesis
    /// preserves mod-2q parity on even-integer product weights without 32-bit overflow.
    /// </summary>
    [Fact]
    public void ReviewSafeguardsProtectParetoBoundsLegacyClampingPlaneCutGateAndEvenDyadicWeights()
    {
        // 1. Legacy ParetoPoint.RepairBound > 22 must clamp symmetrically in ParetoWeakDominates:
        int[] fA = [1, 2, 3];
        int[] fB = [1, 2, 4];
        var legacy30 = new LiveState.PrimeLane.ParetoPoint(fA, 25, 60, 30, 0, 0, 4, 0, 90, 0, 0);
        var clamped22 = new LiveState.PrimeLane.ParetoPoint(fB, 25, 60, 22, 0, 0, 4, 0, 90, 0, 0);
        Assert.True(LiveState.ParetoWeakDominates(in legacy30, in clamped22));
        Assert.True(LiveState.ParetoWeakDominates(in clamped22, in legacy30));
        // Lexicographically smaller Factors (fA < fB) wins the tie cleanly instead of clamped22 falsely dominating legacy30:
        Assert.True(LiveState.ParetoDominates(in legacy30, in clamped22));
        Assert.False(LiveState.ParetoDominates(in clamped22, in legacy30));

        // 2. Truncated precomputedRepBound (rep = 11 checked only up to checkedMax = 10) must NOT pollute ParetoFrontier
        // when the lane's actual maxUseful is 21 and the candidate's true replacement bound is > 11:
        int[] clean45 = LoadFrontierCleanFixture(45, 7);
        int err45 = CountFieldErrors(clean45, 7);
        int[] res45 = FieldResidual(clean45, 7);
        var sub45 = LiveState.Evaluate216(clean45, 7, null, res45);
        int cf45 = LiveState.CrossFlatteningRanks(clean45, 7, res45).Min();
        int trueBound45 = LiveState.MinReplacementBoundBounded(
            clean45, 7, res45, cf45, maxUsefulBound: 21, flatInlineBudgetMs: 250.0, screenMaxSets: 64);
        Assert.True(trueBound45 >= 14);

        var paretoLane = new LiveState.PrimeLane
        {
            Rank = 45,
            P = 7,
            Origin = "test/truncated-rep",
            Best = clean45,
            Current = clean45,
            Errors = err45,
        };
        LiveState.UpdateFeasibleChampions(
            paretoLane, clean45, err45, out bool pRec,
            residual: res45, precheckedFeasible: true,
            precomputedRepBound: 11, precomputedSub216: sub45,
            allowCrossPrimeTransfer: false, precomputedRepBoundCheckedMax: 10);
        Assert.True(pRec);
        Assert.Single(paretoLane.ParetoFrontier);
        Assert.Equal(Math.Min(trueBound45, LiveState.ParetoRepairBoundCap), paretoLane.ParetoFrontier[0].RepairBound);

        // 3. MayNeedCleanShearPanel remains true when CleanBest has saturated 0/8 on ShearPanel8
        // while CleanBestPlaneCutFailures > 0 so CleanStructBest can still admit plane-cut improvements:
        paretoLane.CleanBest = clean45;
        paretoLane.CleanBestErrors = err45;
        paretoLane.CleanBestTargetHoles = LiveState.CountTargetHoles(res45);
        paretoLane.CleanBestExactBlocks = sub45.ExactBlocks;
        paretoLane.CleanBestMaxResidualRank = LiveState.ComputeResidualMaxModeRank(res45, 7, out _);
        paretoLane.CleanBestShearFailures = 0;
        paretoLane.CleanBestPlaneCutFailures = 5;
        Assert.True(LiveState.MayNeedCleanShearPanel(
            paretoLane, err45 + 2, paretoLane.CleanBestTargetHoles,
            paretoLane.CleanBestExactBlocks, paretoLane.CleanBestMaxResidualRank));

        // 4. Unsettled replacement-bound evaluations (inline budget expired -> queued) must NEVER be cached in repBoundCache,
        // whereas settled evaluations are cached cleanly:
        int[] unsettledCand = LoadExactRank48ModScrambled(7, new Random(20270991));
        for (int t = 0; t < 3; t++)
            unsettledCand[Width * t] = (unsettledCand[Width * t] + 1) % 7;
        int[] unsettledRes = FieldResidual(unsettledCand, 7);
        Assert.True(unsettledRes.AsSpan().ContainsAnyExcept(0));
        var unsettledSub = LiveState.Evaluate216(unsettledCand, 7, null, unsettledRes);
        int unsettledCf = LiveState.CrossFlatteningRanks(unsettledCand, 7, unsettledRes).Min();
        _ = LiveState.MinReplacementBoundBounded(
            unsettledCand, 7, unsettledRes, unsettledCf, maxUsefulBound: 10,
            precomputedSub216: unsettledSub, flatInlineBudgetMs: -1.0, screenMaxSets: 256);
        Assert.False(LiveState.TryGetCachedReplacementBoundForTest(unsettledCand, 7, null, 256, out _, out _));

        using (var drain = new LiveState())
            drain.CollectPrimeWorkers(finish: true);

        int settled48 = LiveState.MinReplacementBoundBounded(
            unsettledCand, 7, unsettledRes, unsettledCf, maxUsefulBound: 10,
            precomputedSub216: unsettledSub, flatInlineBudgetMs: 250.0, screenMaxSets: 256);
        Assert.True(LiveState.TryGetCachedReplacementBoundForTest(unsettledCand, 7, null, 256, out int cachedMax48, out int cachedBound48));
        Assert.True(cachedMax48 >= 10);
        Assert.Equal(settled48, cachedBound48);

        // 5. Even-integer product weights (+2 on Product A alongside -1/4 on Product B and +1/4 on Product C,
        // summing identically to e_0 \otimes e_0 \otimes e_0 while the remaining 63 target monomials complete T_4)
        // recover exact Z[1/2] over (11, 13), and when non-exact on one unrelated cell distribute 2^3 = 8 = 2 * 2 * 2
        // across all three legs of Product A without forcing a spurious -q congruence error mod 2q = 8:
        static int[] BuildEvenWeightExact66Mod(int p, bool perturbLastCell)
        {
            int[] x = new int[66 * Width];
            // Product 0 (A): +2 * (e_0 + e_2) \otimes e_0 \otimes e_0
            x[0] = 1;
            x[2] = 1;
            x[16] = 2;
            x[32] = 1;
            // Product 1 (B): (-1/4) * (4 e_0 + e_1) \otimes e_0 \otimes e_0
            x[Width + 0] = 4;
            x[Width + 1] = 1;
            x[Width + 16] = Mod(-Reciprocal(4, p), p);
            x[Width + 32] = 1;
            // Product 2 (C): (+1/4) * (e_1 - 8 e_2) \otimes e_0 \otimes e_0
            x[2 * Width + 1] = 1;
            x[2 * Width + 2] = Mod(-8, p);
            x[2 * Width + 16] = Reciprocal(4, p);
            x[2 * Width + 32] = 1;

            int slot = 3;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        if (i == 0 && j == 0 && k == 0)
                            continue;
                        int bt = slot++ * Width;
                        x[bt + 4 * i + j] = 1;
                        x[bt + 16 + 4 * j + k] = 1;
                        x[bt + 32 + 4 * k + i] = perturbLastCell && slot == 66 ? 2 : 1;
                    }
            return x;
        }

        int[] ex11 = BuildEvenWeightExact66Mod(11, perturbLastCell: false);
        int[] ex13 = BuildEvenWeightExact66Mod(13, perturbLastCell: false);
        Assert.Equal(0, CountFieldErrors(ex11, 11));
        Assert.Equal(0, CountFieldErrors(ex13, 13));
        Assert.True(LiveState.TrySynthesizeDyadicCenteredCandidate(
            ex11, 11, ex13, 13,
            out _, out int exQ, out _, out _, out _, out _, out int[]? exScaled, out _));
        Assert.Equal(4, exQ);
        Assert.NotNull(exScaled);
        Assert.True(Exact(exScaled!));

        // Perturb only the 66th product on F_13 so rawZ is non-exact and enters the mod-2q centering path:
        // cells (0, 0, 0) and (2, 0, 0) governed by Product A (+2 * 4 = 8 == 0 mod 8) must still have 0 error mod 8!
        int[] pert13 = BuildEvenWeightExact66Mod(13, perturbLastCell: true);
        Assert.True(LiveState.TrySynthesizeDyadicCenteredCandidate(
            ex11, 11, pert13, 13,
            out int[] centered66, out int pertQ,
            out _, out _, out int pertMod8Err, out _, out _, out long pertHeight));
        Assert.Equal(4, pertQ);
        Assert.True(HasProducts(centered66));
        Assert.True(pertMod8Err <= 1);
        Assert.True(pertHeight < LiveState.LowAdelicProductHeightCutoffMilli);
        int[] checkRes = new int[4096];
        LiveState.EvaluateDyadicCenteredResidual(centered66, 4, checkRes, out _, out _, out _, out _, out _);
        Assert.Equal(0, checkRes[0] & 7);
        Assert.Equal(0, checkRes[2 << 8] & 7);
    }
}
