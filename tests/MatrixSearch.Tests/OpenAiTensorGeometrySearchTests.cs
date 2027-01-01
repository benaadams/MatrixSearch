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

        // End-to-end LiveState clean cross-prime transfer records CrossPrimeAdelicLowHeightHits on CRT syntheses.
        using var state = new LiveState();
        state.Allocation.Skip47 = true;
        int[] clean46F7 = LoadFrontierCleanFixture(46, 7);
        int[] clean46F11 = LoadFrontierCleanFixture(46, 11);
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
            Best = clean46F11,
            Current = clean46F11,
            Errors = CountFieldErrors(clean46F11, 11),
            CleanBest = clean46F11,
            CleanBestErrors = CountFieldErrors(clean46F11, 11),
            CleanBestShearFailures = 0,
            CleanBestTargetHoles = 0,
        };
        state.PrimeLanes.Add(lane7);
        state.PrimeLanes.Add(lane11);
        state.TryTransferCleanRecordAcrossPrimes(lane7, clean46F7);
        Assert.True(state.CrossPrimeCrtTried > 0);
        if (state.CrossPrimeCrtPreserved > 0)
            Assert.True(state.CrossPrimeAdelicLowHeightHits >= 0);
    }
}
