using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Verifies gauge-canonical projective height preferences, cross-prime WeightedSamples transfer, Witt-jet lifting, and fractional Puiseux degenerations.</summary>
[Collection("LiveStateWorkers")]
public sealed class GlnInspiredSearchTests
{
    /// <summary>Two-torus gauge height canonicalization preserves all 4,096 tensor coordinates and never excludes lower-error high-residue candidates.</summary>
    [Theory]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void GaugeCanonicalHeightPreservesTensorAndDoesNotExcludeHighResidueImprovements(int p)
    {
        int[] clean = LoadCleanFixtureFactors(46, 7);
        if (p != 7)
        {
            Assert.True(LiveState.TransferWeightedSamplesAcrossPrimes(clean, 7, p, out clean));
        }
        int[] origRes = FieldResidual(clean, p);

        var rng = new Random(6100 + p);
        int[] scrambled = ScrambleTwoTorusGauge(clean, p, rng);
        Assert.Equal(origRes, FieldResidual(scrambled, p));

        int rawScrambledHeight = LiveState.ComputeBalancedFactorHeight(scrambled, p);
        int[] canonA = clean.ToArray();
        int[] canonB = scrambled.ToArray();
        LiveState.CanonicalizeProductGaugeHeight(canonA, p);
        LiveState.CanonicalizeProductGaugeHeight(canonB, p);

        Assert.Equal(origRes, FieldResidual(canonA, p));
        Assert.Equal(origRes, FieldResidual(canonB, p));
        Assert.Equal(canonA, canonB);
        Assert.True(LiveState.ComputeBalancedFactorHeight(canonB, p) <= rawScrambledHeight);

        if (p == 7)
        {
            // Verify heuristics act strictly as preferences, never exclusions:
            // construct a strictly higher-error, minimal-height clean neighbor first, then confirm
            // a lower-error candidate with maximally scrambled 2-torus residue height still wins CleanBest.
            int baseErr = origRes.Count(v => v != 0);
            int[]? worseClean = null;
            int[]? worseRes = null;
            LiveState.SubproblemSummary worseSub = default;
            int worseErr = 0;
            int[] probe = clean.ToArray();
            for (int idx = 0; idx < probe.Length && worseClean == null; idx++)
            {
                int prev = probe[idx];
                for (int v = 0; v < 7; v++)
                {
                    if (v == prev)
                        continue;
                    probe[idx] = v;
                    LiveState.Evaluate216FastGate(probe, 7, null, out int dFast, out int sFast);
                    if (dFast == 0 && sFast == 0 && LiveState.FullFeasible(probe, 7))
                    {
                        int[] r = FieldResidual(probe, 7);
                        int e = r.Count(x => x != 0);
                        if (e > baseErr && e <= LiveState.CleanErrorCeiling(46))
                        {
                            var sub = LiveState.Evaluate216(probe, 7, null, r);
                            if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                                sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
                            {
                                worseClean = probe.ToArray();
                                LiveState.CanonicalizeProductGaugeHeight(worseClean, 7);
                                worseRes = FieldResidual(worseClean, 7);
                                worseSub = sub;
                                worseErr = e;
                                break;
                            }
                        }
                    }
                }
                probe[idx] = prev;
            }

            Assert.NotNull(worseClean);
            int[] highHeightBetter = clean.ToArray();
            for (int t = 0; t < 46; t++)
                for (int c = 0; c < 16; c++)
                {
                    highHeightBetter[Width * t + c] = highHeightBetter[Width * t + c] * 3 % 7;
                    highHeightBetter[Width * t + 16 + c] = highHeightBetter[Width * t + 16 + c] * 3 % 7;
                    highHeightBetter[Width * t + 32 + c] = highHeightBetter[Width * t + 32 + c] * 4 % 7;
                }
            Assert.True(LiveState.ComputeBalancedFactorHeight(highHeightBetter, 7) >
                LiveState.ComputeBalancedFactorHeight(worseClean!, 7));

            var lane = new LiveState.PrimeLane { Rank = 46, P = 7, Origin = "orbit/Split" };
            LiveState.UpdateProtectedCleanArchive(lane, worseClean!, worseErr, worseRes!, in worseSub, isRefresh: false, out bool r1);
            var betterSub = LiveState.Evaluate216(highHeightBetter, 7, null, origRes);
            LiveState.UpdateProtectedCleanArchive(lane, highHeightBetter, baseErr, origRes, in betterSub, isRefresh: false, out bool r2);
            Assert.True(r1);
            Assert.True(r2);
            Assert.Equal(baseErr, lane.CleanBestErrors);
        }
    }

    /// <summary>Projective WeightedSamples transfer reconstructs gauge-scrambled rank-48 exactly and preserves four-law lower-rank structure across primes.</summary>
    [Theory]
    [InlineData(11, 7)]
    [InlineData(11, 13)]
    [InlineData(13, 7)]
    [InlineData(13, 11)]
    public void CrossPrimeWeightedSamplesReconstructsScrambledRank48AndTransfersLowerCleanSeeds(int pSrc, int pDst)
    {
        int[] exactSrc = LoadExactRank48Mod(pSrc);
        int[] scrambledSrc = ScrambleTwoTorusGauge(exactSrc, pSrc, new Random(7200 + pSrc * 31 + pDst));
        Assert.All(FieldResidual(scrambledSrc, pSrc), v => Assert.Equal(0, v));

        Assert.True(LiveState.TransferWeightedSamplesAcrossPrimes(scrambledSrc, pSrc, pDst, out int[] transferred48));
        Assert.All(FieldResidual(transferred48, pDst), v => Assert.Equal(0, v));

        int[] clean40 = LoadCleanFixtureFactors(40, 11);
        if (pSrc == 11)
        {
            Assert.True(LiveState.TransferWeightedSamplesAcrossPrimes(clean40, 11, pDst, out int[] xfer40));
            Assert.True(LiveState.FullFeasible(xfer40, pDst));
            var sub = LiveState.Evaluate216(xfer40, pDst);
            Assert.Equal(0, sub.DeficientBlocks + sub.SpanDeficientBlocks + sub.PairedDeficientBlocks + sub.LocalRankSumDeficientBlocks);
        }
    }

    /// <summary>Witt-jet and WeightedSamples rational lifting recovers scrambled rank-48, Kuranishi-obstructed Strassen², and ramified mod-4/odd-p identities.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void LiftFieldRecoversScrambledRank48AndKuranishiObstructedStrassenSquare(int p)
    {
        int[] rank48Scrambled = ScrambleTwoTorusGauge(LoadExactRank48Mod(p), p, new Random(8100 + p));
        int[]? lifted48 = LiftField(rank48Scrambled, p, out int depth48);
        Assert.NotNull(lifted48);
        Assert.True(depth48 >= 1);
        Assert.True(Exact(lifted48!));

        int[] s49Mod = BuildStrassenSquare49().Select(v => Mod(v, p)).ToArray();
        int[] s49Scrambled = ScrambleTwoTorusGauge(s49Mod, p, new Random(8200 + p));
        int[] s49Sheared = new int[s49Scrambled.Length];
        LiveState.ApplyElementaryShear(s49Scrambled, s49Sheared, p, 0, 0, 1, +1);
        LiveState.ApplyElementaryShear(s49Sheared, s49Scrambled, p, 1, 2, 3, -1);

        int[]? lifted49 = LiftField(s49Scrambled, p, out int depth49);
        Assert.NotNull(lifted49);
        Assert.True(depth49 >= 1);
        Assert.True(Exact(lifted49!));
    }

    /// <summary>Multi-scale Witt-jet carry kernel repair recovers ramified colliding-product rational identities from both mod-4 binary and odd-prime reductions.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(5)]
    [InlineData(7)]
    public void LiftFieldRecoversRamifiedCollidingProductIdentities(int p)
    {
        bool fromMod4 = p == 2;
        int initMod = fromMod4 ? 4 : p;
        int[] baseTerms = BuildStrassenSquare49();
        for (int t = 0; t < 49; t++)
        {
            int bt = Width * t;
            for (int col = 0; col < 4; col++)
                baseTerms[bt + col] += initMod * baseTerms[bt + 4 + col];
            for (int row = 0; row < 4; row++)
                baseTerms[bt + 32 + 4 * row + 1] -= initMod * baseTerms[bt + 32 + 4 * row];
        }

        int extra = fromMod4 ? 2 : 1;
        int[] exactScaled = new int[(49 + extra) * Width];
        int[] wc = [0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0];
        int[] wd = [1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1];
        if (fromMod4)
        {
            for (int c = 0; c < 16; c++)
            {
                exactScaled[c] = baseTerms[c] * Scale;
                exactScaled[16 + c] = baseTerms[16 + c] * (Scale / 3);
                exactScaled[32 + c] = (baseTerms[32 + c] + 4 * wc[c]) * Scale;
                exactScaled[48 + c] = baseTerms[c] * Scale;
                exactScaled[48 + 16 + c] = baseTerms[16 + c] * (Scale / 3);
                exactScaled[48 + 32 + c] = (baseTerms[32 + c] + 4 * wd[c]) * Scale;
                exactScaled[96 + c] = baseTerms[c] * Scale;
                exactScaled[96 + 16 + c] = baseTerms[16 + c] * (Scale / 3);
                exactScaled[96 + 32 + c] = (baseTerms[32 + c] - 4 * wc[c] - 4 * wd[c]) * Scale;
            }
        }
        else
        {
            for (int c = 0; c < 16; c++)
            {
                exactScaled[c] = baseTerms[c] * Scale;
                exactScaled[16 + c] = baseTerms[16 + c] * (Scale / 4);
                exactScaled[32 + c] = (baseTerms[32 + c] + 3 * p * wc[c]) * Scale;
                exactScaled[48 + c] = baseTerms[c] * Scale;
                exactScaled[48 + 16 + c] = baseTerms[16 + c] * 3 * (Scale / 4);
                exactScaled[48 + 32 + c] = (baseTerms[32 + c] - p * wc[c]) * Scale;
            }
        }
        for (int t = 1; t < 49; t++)
            for (int j = 0; j < Width; j++)
                exactScaled[Width * (t + extra) + j] = baseTerms[Width * t + j] * Scale;

        Assert.True(Exact(exactScaled));
        int[] modInit = exactScaled.Select(v =>
        {
            int g = Gcd(Math.Abs(v), Scale);
            int num = v / g, den = Scale / g;
            return Mod(num * Reciprocal(Mod(den, initMod), initMod), initMod);
        }).ToArray();
        if (!fromMod4)
            modInit = ScrambleTwoTorusGauge(modInit, p, new Random(9300 + p));

        int[]? lifted = LiftField(modInit, p, out int depth, fromMod4: fromMod4);
        Assert.NotNull(lifted);
        Assert.True(depth >= (fromMod4 ? 2 : 1));
        Assert.True(Exact(lifted!));
    }

    /// <summary>Decoupled fractional-exponent Puiseux expansion certifies half-integer degenerations while preserving standard simple-pole behavior.</summary>
    [Fact]
    public void DecoupledFractionalPuiseuxExpansionCertifiesHalfIntegerDegeneration()
    {
        static double[] PlantSample(double t, bool halfIntegerTerm)
        {
            var x = new double[64 * Width];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                    {
                        int at = Width * (16 * i + 4 * j + k);
                        x[at + 4 * i + j] = x[at + 16 + 4 * j + k] = x[at + 32 + 4 * k + i] = 1;
                    }
            Array.Clear(x, 0, 2 * Width);
            x[0] = x[16] = x[32] = 1;
            x[17] = t;
            if (halfIntegerTerm)
                x[18] = Math.Pow(t, 1.5);
            x[36] = 1 / t;
            x[48] = -1;
            x[64] = 1;
            x[84] = 1 / t;
            return x;
        }

        static double[][] ScrambleTrajectory(double[][] raw)
        {
            var rng = new Random(735);
            var copy = raw.Select(s => s.ToArray()).ToArray();
            foreach (var x in copy)
            {
                int[] order = Enumerable.Range(0, 64).ToArray();
                rng.Shuffle(order.AsSpan());
                var orig = x.ToArray();
                for (int t = 0; t < 64; t++)
                    for (int j = 0; j < Width; j++)
                        x[t * Width + j] = orig[order[t] * Width + j] * (j < 16 ? -2 : j < 32 ? .25 : -2);
            }
            return copy;
        }

        var simpleSamples = ScrambleTrajectory(new[] { 16.0, 20.0, 24.0, 32.0, 40.0 }.Select(k => PlantSample(1.0 / k, false)).ToArray());
        var simpleRes = LiveExpansion.Search(simpleSamples, 2);
        Assert.NotNull(simpleRes);
        Assert.NotNull(simpleRes!.Certificate);
        Assert.Equal(1, simpleRes.Report.Pole);
        Assert.StartsWith("coordinate-", simpleRes.Report.Parameter, StringComparison.Ordinal);

        var puiseuxSamples = ScrambleTrajectory(new[] { 16.0, 20.0, 25.0, 32.0, 40.0 }.Select(k => PlantSample(1.0 / k, true)).ToArray());
        var puiseuxRes = LiveExpansion.Search(puiseuxSamples, 2);
        Assert.NotNull(puiseuxRes);
        Assert.NotNull(puiseuxRes!.Certificate);
        Assert.Equal(2, puiseuxRes.Report.Pole);
        Assert.Contains(":g=0.5:j=3", puiseuxRes.Report.Parameter, StringComparison.Ordinal);
        double formalErr = Math.Sqrt(puiseuxRes.Report.Orders.Take(puiseuxRes.Report.Pole + 1).Sum(e => e * e));
        Assert.True(formalErr < 1e-11);
    }

    /// <summary>
    /// Shared-pivot InChart multi-prime CRT + 2D Gauss lattice reconstruction + Hungarian product alignment
    /// transfers and lifts SL_4(Z)-sheared, rational-reweighted, independently gauge-scrambled and S_48-permuted
    /// rank-48 formulas where single-prime WeightedSamples fails completely.
    /// </summary>
    [Fact]
    public void MultiPrimeCrtTransfersAndLiftsHighHeightShearedPermutedRank48WhereSinglePrimeFails()
    {
        // Verify 2D Gauss lattice weight recovery gives strict precedence to the unique bounded Euclidean solution:
        // For 53 mod 77, 5 / 3 satisfies 2 * 5^2 = 50 < 77 and 2 * 3^2 = 18 < 77, whereas 1 / 16 lies outside the ball.
        Assert.True(LiveState.TryReconstructRationalWeightModM(53, 77, out int w53Num, out int w53Den));
        Assert.Equal(5, w53Num);
        Assert.Equal(3, w53Den);

        int[] oneProd7 = new int[Width];
        int[] oneProd11 = new int[Width];
        oneProd7[0] = Mod(5 * Reciprocal(3, 7), 7); // 5/3 mod 7 = 4
        oneProd7[16] = 1;
        oneProd7[32] = 1;
        oneProd11[0] = Mod(5 * Reciprocal(3, 11), 11); // 5/3 mod 11 = 9
        oneProd11[16] = 1;
        oneProd11[32] = 1;
        Assert.True(LiveState.TryTransferMultiPrimeCrtAcrossPrimes(oneProd7, 7, oneProd11, 11, 13, out int[] oneProd13));
        int transferredTriple13 = oneProd13[0] * oneProd13[16] % 13 * oneProd13[32] % 13;
        Assert.Equal(6, transferredTriple13); // 5 * 3^-1 mod 13 = 6 (not 1/16 mod 13 = 9)

        // Verify non-smooth fraction recovery modulo 1,001:
        const int m3 = 7 * 11 * 13;
        int gammaNonSmooth = Mod(-17 * Reciprocal(19 % 7, 7), 7);
        int g11 = Mod(-17 * Reciprocal(19 % 11, 11), 11);
        int g13 = Mod(-17 * Reciprocal(19 % 13, 13), 13);
        int crtGamma = LiveState.CombineCrtResidues([gammaNonSmooth, g11, g13], [7, 11, 13], out int modOut);
        Assert.Equal(m3, modOut);
        Assert.True(LiveState.TryReconstructRationalWeightModM(crtGamma, m3, out int recNum, out int recDen));
        Assert.Equal(-17, recNum);
        Assert.Equal(19, recDen);

        // Build sheared rank-48 identities via a shared helper:
        static (int Num, int Den, int[] L0, int[] L1, int[] L2)[] BuildShearedRank48(int shearA, int shearB)
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
            var terms = doc.RootElement.GetProperty("Terms");
            var products = new (int Num, int Den, int[] L0, int[] L1, int[] L2)[48];
            for (int t = 0; t < 48; t++)
            {
                var term = terms[t];
                var (n0, d0, l0) = ParsePrimitiveLeg(term.GetProperty("U"));
                var (n1, d1, l1) = ParsePrimitiveLeg(term.GetProperty("V"));
                var (n2, d2, l2) = ParsePrimitiveLeg(term.GetProperty("W"));

                for (int col = 0; col < 4; col++)
                    l0[col] += shearA * l0[4 + col];
                for (int row = 0; row < 4; row++)
                    l2[4 * row + 1] -= shearA * l2[4 * row];

                for (int col = 0; col < 4; col++)
                    l1[8 + col] -= shearB * l1[12 + col];
                for (int row = 0; row < 4; row++)
                    l0[4 * row + 3] += shearB * l0[4 * row + 2];

                int wNum = n0 * n1 * n2;
                int wDen = d0 * d1 * d2;
                int gW = Gcd(Math.Abs(wNum), wDen);
                products[t] = (wNum / gW, wDen / gW, l0, l1, l2);
            }
            return products;
        }

        // 1. Boundary leg magnitude 25 < 77 / 3 (exact max leg entry = 25 on sheared rank48.json, rejected by
        // truncating integer division 77 / 3 == 25): two-prime (7, 11) transfer and lift succeed and survive
        // Freeze() checkpoint round-trips between the F_7 and F_11 endpoints:
        var rng = new Random(20261230);
        var boundary25Products = BuildShearedRank48(shearA: 1, shearB: 8);
        Assert.Equal(25, boundary25Products.Max(p => Math.Max(p.L0.Max(Math.Abs), Math.Max(p.L1.Max(Math.Abs), p.L2.Max(Math.Abs)))));
        int[] b7 = ReduceScrambledAndPermuted(boundary25Products, 7, rng);
        int[] b11 = ReduceScrambledAndPermuted(boundary25Products, 11, rng);
        int[] b13 = ReduceScrambledAndPermuted(boundary25Products, 13, rng);

        Assert.False(LiveState.TransferWeightedSamplesAcrossPrimes(b7, 7, 13, out int[] badSingle) &&
            FieldResidual(badSingle, 13).All(v => v == 0));

        Assert.True(LiveState.TryTransferMultiPrimeCrtAcrossPrimes(b7, 7, b11, 11, 13, out int[] crtTo13));
        Assert.All(FieldResidual(crtTo13, 13), v => Assert.Equal(0, v));
        Assert.True(LiveState.TryTransferMultiPrimeCrtAcrossPrimes(b11, 11, b13, 13, 7, out int[] crtTo7));
        Assert.All(FieldResidual(crtTo7, 7), v => Assert.Equal(0, v));

        var preFreeze = new LiveState();
        Assert.Null(preFreeze.RememberAndTryMultiPrimeCrtLift(b7, 7));
        preFreeze.Attempted = [LiveState.ComputeModularEndpointKey(b7, 7)];
        var postFreeze = preFreeze.Freeze();
        postFreeze.PendingWorkerHits.Clear();
        Assert.NotEmpty(postFreeze.RecentModularEndpoints);
        Assert.Contains(LiveState.ComputeModularEndpointKey(b7, 7), postFreeze.Attempted);
        postFreeze.PendingWorkerHits.Enqueue(new(11, b11));
        int[]? liftedAcrossFreeze = postFreeze.TakeWorkerProof(ceiling: 49);
        Assert.NotNull(liftedAcrossFreeze);
        Assert.True(Exact(liftedAcrossFreeze!));
        Assert.Equal(1, postFreeze.MultiPrimeCrtLifts);

        // Legacy checkpoint case: Attempted survived while RecentModularEndpoints was empty;
        // re-encountering b7 must still record b7 and combine with a newly arrived b11 peer:
        var legacyResumed = postFreeze.Freeze();
        legacyResumed.PendingWorkerHits.Clear();
        legacyResumed.RecentModularEndpoints.Clear();
        Assert.Null(legacyResumed.RememberAndTryMultiPrimeCrtLift(b11, 11));
        legacyResumed.PendingWorkerHits.Enqueue(new(7, b7));
        int[]? liftedFromLegacyAttempted = legacyResumed.TakeWorkerProof(ceiling: 49);
        Assert.NotNull(liftedFromLegacyAttempted);
        Assert.True(Exact(liftedFromLegacyAttempted!));
        Assert.Equal(2, legacyResumed.MultiPrimeCrtLifts);

        // 2. Incompatible earlier primes (mod 3 and mod 5 in opposite-direction lower-triangular frames that do not
        // lie on the upper-triangular shear subgroup of b/h) must never block compatible {7, 11, 13} endpoints:
        int[] f3 = ScrambleTwoTorusGauge(LoadExactRank48Mod(3), 3, rng);
        int[] f3Tmp = new int[f3.Length];
        LiveState.ApplyElementaryShear(f3, f3Tmp, 3, 0, 1, 0, +1);
        f3 = f3Tmp;
        int[] f5 = ScrambleTwoTorusGauge(LoadExactRank48Mod(5), 5, rng);
        int[] f5Tmp = new int[f5.Length];
        LiveState.ApplyElementaryShear(f5, f5Tmp, 5, 1, 3, 2, +2);
        f5 = f5Tmp;
        var peerState = new LiveState();
        Assert.Null(peerState.RememberAndTryMultiPrimeCrtLift(f3, 3));
        Assert.Null(peerState.RememberAndTryMultiPrimeCrtLift(f5, 5));
        Assert.Null(peerState.RememberAndTryMultiPrimeCrtLift(b7, 7));
        int[]? liftedDespite3And5 = peerState.RememberAndTryMultiPrimeCrtLift(b11, 11);
        Assert.NotNull(liftedDespite3And5);
        Assert.True(Exact(liftedDespite3And5!));

        // 3. Genuine three-prime reconstruction:
        // (a) Astra's shear (6, 4) reproducer succeeds across all 6 arrival orders (including [11, 13, 7]), and
        // (b) higher shear (8, 6) has leg entries > 143 / 3 = 47 so EVERY two-prime pair (7, 11), (7, 13), (11, 13)
        //     provably returns null while three-prime CRT (M = 1,001) recovers exact Q across all 6 arrival orders
        //     even when incompatible mod-3 and mod-5 reductions arrived earlier and Freeze() intervened:
        foreach (var (sA, sB, requireAllTwoPrimeNull) in new[] { (6, 4, false), (8, 6, true) })
        {
            var highShearProducts = BuildShearedRank48(shearA: sA, shearB: sB);
            int[] h7 = ReduceScrambledAndPermuted(highShearProducts, 7, rng);
            int[] h11 = ReduceScrambledAndPermuted(highShearProducts, 11, rng);
            int[] h13 = ReduceScrambledAndPermuted(highShearProducts, 13, rng);

            Assert.Null(LiveState.TryReconstructRationalMultiPrimeCrt([h7, h11], [7, 11]));
            Assert.Null(LiveState.TryReconstructRationalMultiPrimeCrt([h7, h13], [7, 13]));
            if (requireAllTwoPrimeNull)
                Assert.Null(LiveState.TryReconstructRationalMultiPrimeCrt([h11, h13], [11, 13]));

            (int[] Factors, int P)[][] allSixOrders =
            [
                [(h11, 11), (h13, 13), (h7, 7)],
                [(h13, 13), (h7, 7), (h11, 11)],
                [(h7, 7), (h11, 11), (h13, 13)],
                [(h7, 7), (h13, 13), (h11, 11)],
                [(h11, 11), (h7, 7), (h13, 13)],
                [(h13, 13), (h11, 11), (h7, 7)],
            ];
            foreach (var order in allSixOrders)
            {
                int[]? lifted3 = LiveState.TryReconstructRationalMultiPrimeCrt(
                    [order[0].Factors, order[1].Factors, order[2].Factors],
                    [order[0].P, order[1].P, order[2].P]);
                Assert.NotNull(lifted3);
                Assert.True(Exact(lifted3!));
            }

            if (requireAllTwoPrimeNull)
            {
                var state3 = new LiveState();
                Assert.Null(state3.RememberAndTryMultiPrimeCrtLift(f3, 3));
                Assert.Null(state3.RememberAndTryMultiPrimeCrtLift(f5, 5));
                Assert.Null(state3.RememberAndTryMultiPrimeCrtLift(h11, 11));
                var frozen3 = state3.Freeze();
                Assert.Null(frozen3.RememberAndTryMultiPrimeCrtLift(h13, 13));
                int[]? lifted3Sequential = frozen3.RememberAndTryMultiPrimeCrtLift(h7, 7);
                Assert.NotNull(lifted3Sequential);
                Assert.True(Exact(lifted3Sequential!));
                Assert.Equal(1, frozen3.MultiPrimeCrtLifts);
            }
        }

        // 4. Cross-prime transfer telemetry consistency on R40 F_11 clean fixture:
        int[] clean40F11 = LoadCleanFixtureFactors(40, 11);
        int err40 = FieldResidual(clean40F11, 11).Count(v => v != 0);
        var xferState = new LiveState();
        xferState.Allocation.Skip47 = true;
        var srcLane40 = new LiveState.PrimeLane
        {
            Rank = 40,
            P = 11,
            Origin = "clean/imported",
            FeasibleBest = clean40F11,
            FeasibleErrors = err40,
            CleanBest = clean40F11,
            CleanBestErrors = err40,
        };
        xferState.PrimeLanes.Add(srcLane40);
        xferState.TryTransferCleanRecordAcrossPrimes(srcLane40, clean40F11);
        Assert.Equal(2, xferState.CrossPrimeTransfersTried);
        Assert.Equal(2, xferState.CrossPrimeFourLawPreserved);
        Assert.Equal(0, xferState.CrossPrimeCrtTried);
        Assert.True(xferState.CrossPrimeFourLawPreserved <= xferState.CrossPrimeTransfersTried);
        Assert.True(xferState.CrossPrimeCrtPreserved <= xferState.CrossPrimeCrtTried);

        static (int Num, int Den, int[] Leg) ParsePrimitiveLeg(JsonElement arr)
        {
            int[] nums = new int[16];
            int[] dens = new int[16];
            int lcmDen = 1;
            int idx = 0;
            foreach (var el in arr.EnumerateArray())
            {
                string[] parts = el.GetString()!.Split('/');
                nums[idx] = int.Parse(parts[0]);
                dens[idx] = parts.Length == 1 ? 1 : int.Parse(parts[1]);
                lcmDen = lcmDen / Gcd(lcmDen, dens[idx]) * dens[idx];
                idx++;
            }
            int[] ints = new int[16];
            int gAll = 0;
            for (int c = 0; c < 16; c++)
            {
                ints[c] = nums[c] * (lcmDen / dens[c]);
                if (ints[c] != 0)
                    gAll = gAll == 0 ? Math.Abs(ints[c]) : Gcd(gAll, Math.Abs(ints[c]));
            }
            if (gAll > 1)
            {
                for (int c = 0; c < 16; c++)
                    ints[c] /= gAll;
            }
            else
            {
                gAll = 1;
            }
            int g = Gcd(gAll, lcmDen);
            return (gAll / g, lcmDen / g, ints);
        }

        static int[] ReduceScrambledAndPermuted((int Num, int Den, int[] L0, int[] L1, int[] L2)[] src, int p, Random rng)
        {
            int n = src.Length;
            int[] order = Enumerable.Range(0, n).ToArray();
            rng.Shuffle(order.AsSpan());
            int[] flat = new int[n * Width];
            for (int outIdx = 0; outIdx < n; outIdx++)
            {
                var item = src[order[outIdx]];
                int gamma = Mod(item.Num, p) * Reciprocal(Mod(item.Den, p), p) % p;
                int s0 = 1 + rng.Next(p - 1), s1 = 1 + rng.Next(p - 1);
                int s2 = gamma * Reciprocal(s0 * s1 % p, p) % p;
                for (int c = 0; c < 16; c++)
                {
                    flat[Width * outIdx + c] = Mod(item.L0[c], p) * s0 % p;
                    flat[Width * outIdx + 16 + c] = Mod(item.L1[c], p) * s1 % p;
                    flat[Width * outIdx + 32 + c] = Mod(item.L2[c], p) * s2 % p;
                }
            }
            return flat;
        }
    }

    private static int[] ScrambleTwoTorusGauge(ReadOnlySpan<int> x, int p, Random rng)
    {
        int[] y = x.ToArray();
        int rank = y.Length / Width;
        for (int t = 0; t < rank; t++)
        {
            int s0 = 1 + rng.Next(p - 1), s1 = 1 + rng.Next(p - 1);
            int s2 = Reciprocal(s0 * s1 % p, p);
            for (int c = 0; c < 16; c++)
            {
                y[Width * t + c] = Mod(y[Width * t + c], p) * s0 % p;
                y[Width * t + 16 + c] = Mod(y[Width * t + 16 + c], p) * s1 % p;
                y[Width * t + 32 + c] = Mod(y[Width * t + 32 + c], p) * s2 % p;
            }
        }
        return y;
    }

    private static int[] BuildStrassenSquare49()
    {
        (int[] U, int[] V, int[] W)[] s2 =
        [
            ([1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]),
            ([0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, -1]),
            ([1, 0, 0, 0], [0, 1, 0, -1], [0, 0, 1, 1]),
            ([0, 0, 0, 1], [-1, 0, 1, 0], [1, 1, 0, 0]),
            ([1, 1, 0, 0], [0, 0, 0, 1], [-1, 0, 1, 0]),
            ([-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]),
            ([0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]),
        ];
        int[] flat = new int[49 * Width];
        int idx = 0;
        for (int outer = 0; outer < 7; outer++)
            for (int inner = 0; inner < 7; inner++)
            {
                int bt = Width * idx++;
                for (int bi = 0; bi < 2; bi++)
                    for (int bj = 0; bj < 2; bj++)
                        for (int ii = 0; ii < 2; ii++)
                            for (int ij = 0; ij < 2; ij++)
                            {
                                int r = 2 * bi + ii, c = 2 * bj + ij;
                                flat[bt + 4 * r + c] = s2[outer].U[2 * bi + bj] * s2[inner].U[2 * ii + ij];
                                flat[bt + 16 + 4 * r + c] = s2[outer].V[2 * bi + bj] * s2[inner].V[2 * ii + ij];
                                flat[bt + 32 + 4 * r + c] = s2[outer].W[2 * bi + bj] * s2[inner].W[2 * ii + ij];
                            }
            }
        return flat;
    }

    private static int Gcd(int a, int b)
    {
        while (b != 0)
            (a, b) = (b, a % b);
        return a == 0 ? 1 : a;
    }

    private static int[] LoadExactRank48Mod(int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
        var terms = doc.RootElement.GetProperty("Terms");
        return Enumerable.Range(0, terms.GetArrayLength()).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)));
        }).ToArray();

        static int ParseRationalMod(string s, int modulus)
        {
            string[] parts = s.Split('/');
            int num = Mod(int.Parse(parts[0]), modulus);
            if (parts.Length == 1)
                return num;
            int den = Mod(int.Parse(parts[1]), modulus);
            return num * Reciprocal(den, modulus) % modulus;
        }
    }

    private static int[] LoadCleanFixtureFactors(int rank, int p)
    {
        string path = File.Exists("clean_lower40_45.json")
            ? "clean_lower40_45.json"
            : "fixtures/field/clean_lower40_45.json";
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        foreach (var item in doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray())
        {
            if (item.GetProperty("Rank").GetInt32() == rank && item.GetProperty("P").GetInt32() == p)
                return item.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        }
        throw new InvalidDataException($"Missing clean fixture for R{rank} F{p}");
    }
}
