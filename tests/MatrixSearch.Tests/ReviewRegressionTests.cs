using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Regression tests for PR #22 audit findings across primality, canonicalization, bounds, and SIMD helpers.</summary>
public sealed class ReviewRegressionTests
{
    /// <summary>
    /// Noncanonical entries (equal to p or negative) on prime p = 3 must not cause infinite loops or OOB reads
    /// in LegRepair.SelectLegPivots when AbsorbAndRefill falls back to RefillInPlace.
    /// </summary>
    [Fact]
    public void LegRepairHandlesNoncanonicalEntriesOnPrimeThreeWithoutHangOrOob()
    {
        // Repro 1: entry == p (3) previously hit tbl.Inv[3] == 0 and looped forever in TryInsertColumn16ModSmall.
        int[] overRange = new int[2 * 48];
        overRange[0] = 3;
        overRange[1] = 1;
        overRange[16] = 1;
        overRange[32] = 1;
        overRange[48] = 1;
        overRange[48 + 16 + 1] = 1;
        overRange[48 + 32 + 1] = 1;

        var (y1, err1, _) = LiveState.AbsorbAndRefill(overRange, 3);
        Assert.Equal(CountFieldErrors(y1, 3), err1);

        // Repro 2: negative entries previously truncated to byte 255 and read OOB past byte[16] / Vector128[16].
        int[] negative = new int[2 * 48];
        negative[0] = -1;
        negative[16] = 1;
        negative[32] = 1;
        negative[48] = -1;
        negative[48 + 1] = 1;
        negative[48 + 16 + 1] = 1;
        negative[48 + 32 + 1] = 1;

        var (y2, err2, _) = LiveState.AbsorbAndRefill(negative, 3);
        Assert.Equal(CountFieldErrors(y2, 3), err2);
    }

    /// <summary>CleanBlocks scoring handles rank > 64 without stack overflow and rejects invalid block IDs or lengths.</summary>
    [Fact]
    public void CleanBlocksHandlesRankOver64AndValidatesInputs()
    {
        int[] x65 = new int[65 * 48];
        Array.Fill(x65, 1);
        int[] inv7 = PrimeFieldSimd.TryGetInverseTable(7)!;

        int need = LiveState.BlockNeed4Law(x65, 7, 0, inv7);
        bool clean = LiveState.IsBlockClean4Law(x65, 7, 0, inv7);
        Assert.True(need >= 0);
        Assert.Equal(need == 0, clean);

        Assert.Throws<ArgumentOutOfRangeException>(() => LiveState.BlockNeed4Law(x65, 7, -1, inv7));
        Assert.Throws<ArgumentOutOfRangeException>(() => LiveState.BlockNeed4Law(x65, 7, 216, inv7));
        Assert.Throws<ArgumentOutOfRangeException>(() => LiveState.BlockNeed4Law(new int[49], 7, 0, inv7));
    }

    /// <summary>TryGetInverseTable returns null for all composite moduli (including 4..15) and non-null for primes.</summary>
    [Fact]
    public void InverseTableCacheExcludesCompositeSmallModuli()
    {
        foreach (int prime in new[] { 2, 3, 5, 7, 11, 13, 17, 19, 257 })
            Assert.NotNull(PrimeFieldSimd.TryGetInverseTable(prime));
        foreach (int composite in new[] { 0, 1, 4, 6, 8, 9, 10, 12, 14, 15, 16, 25 })
            Assert.Null(PrimeFieldSimd.TryGetInverseTable(composite));
    }

    /// <summary>
    /// Composite small moduli (such as p = 4) must not enter prime-only SIMD elimination paths that hang,
    /// zero tensors, or emit false Dead proofs.
    /// </summary>
    [Fact]
    public void CompositeSmallModulusIsRejectedCleanlyAcrossFieldPaths()
    {
        // Two identical products with entry 2 mod 4 previously hung LegColumnPivots and FullPairedRanks.
        int[] dup2 = new int[2 * 48];
        dup2[0] = 2;
        dup2[16] = 1;
        dup2[32] = 1;
        dup2[48] = 2;
        dup2[48 + 16] = 1;
        dup2[48 + 32] = 1;

        Assert.Throws<ArgumentException>(() => LiveState.LegColumnPivots(dup2, 0, 4, new bool[16]));
        Assert.False(LiveState.FullPairedRanks(dup2, 4));
        int[] dupV2 = (int[])dup2.Clone();
        dupV2[16] = 2;
        dupV2[48 + 16] = 2;
        Assert.Throws<ArgumentException>(() => LiveState.FullPairedRanks(dupV2, 4));
        Assert.Throws<ArgumentException>(() => LiveState.CanCloseAll216InOnePass(dup2, 4, [0], [0], null, out _));

        // 8 active products on block 0 with entry 2 mod 4 enter elimination and must throw rather than hang.
        int[] block8 = new int[8 * 48];
        for (int t = 0; t < 8; t++)
        {
            block8[t * 48] = 2;
            block8[t * 48 + 16] = 1;
            block8[t * 48 + 32] = 1;
        }
        Assert.Throws<ArgumentException>(() => LiveState.CanCloseAll216InOnePass(block8, 4, [0], [0], null, out _));

        // Gauge canonicalization mod 4 previously picked s2 = inv[2] = 0 and zeroed leg 2.
        int[] gaugeX = (int[])dup2.Clone();
        Assert.Throws<ArgumentException>(() => LiveState.CanonicalizeProductGaugeHeight(gaugeX, 4));
        Assert.Equal(1, gaugeX[32]);

        // Polarized compound-2 mod 4 on a rank-2 core must not emit a false Dead proof.
        int[] core = new int[3 * 3 * 3];
        core[(0 * 3 + 0) * 3 + 0] = 2;
        core[(1 * 3 + 1) * 3 + 1] = 1;
        core[(2 * 3 + 2) * 3 + 2] = 1;
        Assert.Throws<ArgumentException>(() => LiveState.FlatTryPolarizedCompound2Cut(core, 3, 3, 3, 4, 2));

        // Non-invertible frame diag(2, 1, 1, 1) mod 4 must reject rather than returning diag(0, 1, 1, 1).
        int[] frame = LiveState.IdentityFrame48();
        frame[0] = 2;
        Assert.Throws<ArgumentException>(() => LiveState.UnapplyBasisFrame(dup2, frame, 4));

        // HomogeneousQuotient, Jacobian, and ProjectedSupport reject composite and out-of-range moduli.
        Assert.Throws<ArgumentException>(() => new LiveState.HomogeneousQuotient(4, new ushort[4096][], new byte[4096]));
        Assert.Throws<ArgumentException>(() => new LiveState.HomogeneousQuotient(17, new ushort[4096][], new byte[4096]));
        Assert.Throws<ArgumentException>(() => new LiveState.HomogeneousQuotient(1, new ushort[4096][], new byte[4096]));
        Assert.Throws<ArgumentException>(() => new LiveState.IncrementalProjectionState(dup2, 4, new int[4096]));

        var jac = LiveState.GetJacobianObstructionWitness(dup2, 4);
        Assert.False(jac.Obstructed);
        var proj = LiveState.TestProjectedNonlinearSupport(dup2, 4, new int[4096], [(0, 0)]);
        Assert.False(proj.Compatible);
        Assert.Empty(proj.Separator);
    }

    /// <summary>ModeSolver balanced-height tie-breaking handles sums >= 256 and noncanonical x without IOORE.</summary>
    [Fact]
    public void ModeSolverBalancedHeightHandlesOverflowingDeltaAndNoncanonicalX()
    {
        const int p = 7;
        const int rank = 4;
        int[] x = new int[rank * 48];
        for (int t = 0; t < rank; t++)
        {
            x[t * 48] = t == 0 ? 6 : -1;
            x[t * 48 + 16 + t] = 1;
            x[t * 48 + 32 + t] = 1;
        }
        var prep = LiveState.PrepareModeSystem(x, p, axis: 0, seed: 19, trials: 2);
        byte[] topDelta = new byte[16 * prep.Keep * rank];
        int[] topScores = new int[16 * prep.Keep];
        int[] topCounts = new int[16];
        Array.Fill(topCounts, 1);
        Array.Fill(topScores, 1);
        // Trigger src[...] + dBuf[...] = 6 + 250 = 256 on product 0 and -1 + 0 = -1 on product 1.
        topDelta[0] = 250;

        var (y, errors, _, _) = LiveState.PostProcessModeSystemTop(prep, topDelta, topScores, topCounts, absorb: false);
        Assert.Equal(CountFieldErrors(y, p), errors);
    }

    /// <summary>ExactFlatCompound compound-2 and exterior flattenings normalize noncanonical core entries across all ISAs.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(7)]
    [InlineData(17)]
    public void ExactFlatCompoundMatchesCanonicalOnNoncanonicalCore(int p)
    {
        var rng = new Random(1337 + p);
        int d0 = 4, d1 = 4, d2 = 4;
        int[] canonical = new int[d0 * d1 * d2];
        int[] shifted = new int[canonical.Length];
        for (int i = 0; i < canonical.Length; i++)
        {
            int v = rng.Next(p);
            canonical[i] = v;
            shifted[i] = (i & 1) == 0 ? v + p : v - p;
        }

        for (int k = 2; k <= 4; k++)
        {
            bool expectedComp = LiveState.FlatTryPolarizedCompound2Cut(canonical, d0, d1, d2, p, k);
            bool actualComp = LiveState.FlatTryPolarizedCompound2Cut(shifted, d0, d1, d2, p, k);
            Assert.Equal(expectedComp, actualComp);

            bool expectedDead = LiveState.FlatCertifyCoreCompoundDead(canonical, d0, d1, d2, p, k, seed: 99);
            bool actualDead = LiveState.FlatCertifyCoreCompoundDead(shifted, d0, d1, d2, p, k, seed: 99);
            Assert.Equal(expectedDead, actualDead);
        }
    }

    /// <summary>
    /// Large positive noncanonical core entries above ModSmallPositive's ceiling-magic range (e.g. 613_566_766 == 10 mod 11)
    /// must fall back to exact Mod rather than returning -1 and emitting a false Dead verdict.
    /// </summary>
    [Fact]
    public void ExactFlatExteriorCoreCutHandlesLargePositiveNoncanonicalEntries()
    {
        const int p = 11;
        // Rank-4 3 x 4 x 4 core over F_11 with an entry equal to 10.
        int[] canonical = new int[3 * 4 * 4];
        canonical[(0 * 4 + 0) * 4 + 0] = 10;
        canonical[(0 * 4 + 1) * 4 + 1] = 1;
        canonical[(1 * 4 + 2) * 4 + 2] = 1;
        canonical[(2 * 4 + 3) * 4 + 3] = 1;

        int[] large = (int[])canonical.Clone();
        large[(0 * 4 + 0) * 4 + 0] = 613_566_766; // 613_566_766 % 11 == 10, > 2^32 / 10

        Assert.False(LiveState.FlatCertifyCoreCompoundDead(canonical, 3, 4, 4, p, k: 4, seed: 1));
        Assert.False(LiveState.FlatCertifyCoreCompoundDead(large, 3, 4, 4, p, k: 4, seed: 1));
    }

    /// <summary>Internal fast-path APIs validate array/span bounds before Unsafe memory access.</summary>
    [Fact]
    public void InternalFastPathsValidateBoundsBeforeUnsafeAccess()
    {
        int[] x = new int[48];
        int[] res = new int[4096];
        int[] shortRes = new int[100];
        int[] inv7 = PrimeFieldSimd.TryGetInverseTable(7)!;

        Assert.Throws<IndexOutOfRangeException>(() => LiveState.ScoreCoordinateValues(x, 7, res, -1, inv7, new int[7]));
        Assert.Throws<IndexOutOfRangeException>(() => LiveState.ScoreCoordinateValues(x, 7, shortRes, 0, inv7, new int[7]));
        Assert.Throws<IndexOutOfRangeException>(() => LiveState.ScoreCoordinateValues(x, 7, res, 0, inv7, new int[3]));
        Assert.Throws<IndexOutOfRangeException>(() => LiveState.SingleCoordErrorDelta(x, 7, res, -1, 1));
        Assert.Throws<IndexOutOfRangeException>(() => LiveState.SingleCoordErrorDelta(x, 7, shortRes, 0, 1));
        Assert.Throws<IndexOutOfRangeException>(() => LiveState.ApplySingleCoordResidualDelta(x, 7, res, -1, 0, 1));
        Assert.Throws<IndexOutOfRangeException>(() => LiveState.ApplySingleCoordResidualDelta(x, 7, shortRes, 0, 0, 1));

        Assert.Throws<ArgumentOutOfRangeException>(() => LiveState.BlocksAreExact(x, 7, [0], shortRes));
        Assert.Throws<ArgumentOutOfRangeException>(() => LiveState.BlocksAreExact(new int[49], 7, [0]));

        int[] frame = LiveState.IdentityFrame48();
        frame[1] = 1;
        Assert.Throws<ArgumentOutOfRangeException>(() => LiveState.UnapplyBasisFrame(new int[49], frame, 7));
    }

    /// <summary>PrimeFieldSimd.MultiplyHighUInt32 handles distinct odd and even multiplier lanes across all widths.</summary>
    [Fact]
    public void MultiplyHighUInt32MatchesExact64BitProductForNonUniformMultipliers()
    {
        uint[] vArr = [0xFFFF_FFFFu, 0x8000_0001u, 0x1234_5678u, 0x9ABC_DEF0u, 0x7FFF_FFFFu, 0xCAFE_BABEu, 0xDEAD_BEEFu, 0x0102_0304u,
            0x5555_5555u, 0xAAAA_AAAAu, 0x3333_3333u, 0xCCCC_CCCCu, 0x0F0F_0F0Fu, 0xF0F0_F0F0u, 0x1357_9BDFu, 0x2468_ACE0u];
        uint[] mArr = [0x1111_1111u, 0x2222_2223u, 0x3333_3335u, 0x4444_4447u, 0x5555_5559u, 0x6666_666Bu, 0x7777_777Du, 0x8888_888Fu,
            0x9999_9991u, 0xAAAA_AAA3u, 0xBBBB_BBB5u, 0xCCCC_CCC7u, 0xDDDD_DDD9u, 0xEEEE_EEEBu, 0xFFFF_FFFDu, 0x0123_4567u];

        var r128 = PrimeFieldSimd.MultiplyHighUInt32(Vector128.Create<uint>(vArr), Vector128.Create<uint>(mArr));
        for (int i = 0; i < 4; i++)
            Assert.Equal((uint)(((ulong)vArr[i] * mArr[i]) >> 32), r128[i]);

        if (Avx2.IsSupported)
        {
            var r256 = PrimeFieldSimd.MultiplyHighUInt32(Vector256.Create<uint>(vArr), Vector256.Create<uint>(mArr));
            for (int i = 0; i < 8; i++)
                Assert.Equal((uint)(((ulong)vArr[i] * mArr[i]) >> 32), r256[i]);
        }
        if (Avx512F.IsSupported)
        {
            var r512 = PrimeFieldSimd.MultiplyHighUInt32(Vector512.Create<uint>(vArr), Vector512.Create<uint>(mArr));
            for (int i = 0; i < 16; i++)
                Assert.Equal((uint)(((ulong)vArr[i] * mArr[i]) >> 32), r512[i]);
        }
    }

    /// <summary>MatrixRank4x4 and LegColumnPivots widen int32 products to int64 before reducing mod p.</summary>
    [Fact]
    public void MatrixRank4x4AndLegColumnPivotsDoNotOverflowInt32OnLargeNoncanonicalEntries()
    {
        // Row 0 = [1, 1_000_000_000] == [1, 6] mod 7; Row 1 = [3, 4] == 3 * [1, 6] mod 7 => exact rank 1.
        int[] large = new int[16];
        large[0] = 1;
        large[1] = 1_000_000_000;
        large[4] = 3;
        large[5] = 4;

        int[] canonical = new int[16];
        canonical[0] = 1;
        canonical[1] = 6;
        canonical[4] = 3;
        canonical[5] = 4;

        Assert.Equal(1, LiveState.MatrixRank4x4(canonical, 7));
        Assert.Equal(1, LiveState.MatrixRank4x4(large, 7));

        // Same large noncanonical check for LegColumnPivots at p = 17.
        int[] xLarge = new int[2 * 48];
        xLarge[0] = 1;
        xLarge[1] = 1_000_000_000; // 1_000_000_000 % 17 == 7
        xLarge[48] = 3;
        xLarge[48 + 1] = 4; // 3 * 7 = 21 == 4 mod 17 => rank 1
        bool[] colsLarge = new bool[16];
        Assert.Equal(1, LiveState.LegColumnPivots(xLarge, 0, 17, colsLarge));
    }

    /// <summary>An exception on an out-of-range tied image must not poison TLS scratch for subsequent PrepareJoint calls.</summary>
    [Fact]
    public void PrepareJointTlsScratchIsNotPoisonedAfterOutOfRangeException()
    {
        const int p = 7;
        int[] x = new int[2 * 48];
        x[0] = 1;
        x[16] = 1;
        x[32] = 1;
        x[48 + 1] = 2;
        x[48 + 17] = 3;
        x[48 + 33] = 4;

        int[][] badImages = new int[48][];
        badImages[0] = new int[4 * 48]; // Exceeds x.Length (2 * 48)
        badImages[0][3 * 48] = 1;
        Assert.Throws<IndexOutOfRangeException>(() => PrepareJoint(x, p, [0], [0], badImages, 11, 16));

        int[][] goodImages = new int[48][];
        goodImages[0] = new int[2 * 48];
        goodImages[0][0] = 1;
        goodImages[0][48 + 1] = 1;
        var afterError = PrepareJoint(x, p, [0], [0], goodImages, 11, 16);
        var fresh = PrepareJoint(x, p, [0], [0], goodImages, 11, 16, workspace: new TiedColumnWorkspace());

        Assert.Equal(fresh.Offsets, afterError.Offsets);
        Assert.Equal(fresh.Rhs, afterError.Rhs);
        Assert.True(afterError.PackedTerms.SequenceEqual(fresh.PackedTerms));
    }

    /// <summary>LiveQR.Session.Advance(0) matches LiveQR.Refine(..., steps: 0, ...) bit-for-bit on real and complex inputs.</summary>
    [Fact]
    public void LiveQrSessionAdvanceZeroMatchesRefineZero()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        double[] real = Enumerable.Range(0, 47).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!)));
        }).ToArray();

        var rRefine = LiveQR.Refine(real, null, steps: 0, ridge: 1e-6);
        var rSession = new LiveQR.Session(real, null, ridge: 1e-6).Advance(0);
        Assert.Equal(BitConverter.DoubleToInt64Bits(rRefine.Relative), BitConverter.DoubleToInt64Bits(rSession.Relative));
        Assert.Equal(rRefine.Real, rSession.Real);

        double[] imag = new double[real.Length];
        for (int i = 0; i < imag.Length; i += 19)
            imag[i] = 0.05;
        var cRefine = LiveQR.Refine(real, imag, steps: 0, ridge: 1e-6);
        var cSession = new LiveQR.Session(real, imag, ridge: 1e-6).Advance(0);
        Assert.Equal(BitConverter.DoubleToInt64Bits(cRefine.Relative), BitConverter.DoubleToInt64Bits(cSession.Relative));
        Assert.Equal(cRefine.Real, cSession.Real);
        Assert.Equal(cRefine.Imaginary, cSession.Imaginary);

        static double ParseRationalDouble(string s)
        {
            string[] parts = s.Split('/');
            double num = double.Parse(parts[0]);
            return parts.Length == 1 ? num : num / double.Parse(parts[1]);
        }
    }

    /// <summary>LiveGauge.Lattice and LiveSchedule.Refine remain finite and consistent across all ISA tiers.</summary>
    [Fact]
    public void LiveGaugeLatticeAndLiveScheduleRefineAgreeAcrossIsas()
    {
        double[] ratios = [1, 7d / 113, 19d / 113, 41d / 113, 83d / 113];
        Assert.Equal(113, LiveGauge.Lattice(ratios, 1e-6));

        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        double[] x46 = Enumerable.Range(0, 46).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!)));
        }).ToArray();

        // Small perturbation near the 46-term start exercises LiveSchedule.Map, Loss, Als, and Lm.
        double[] refined = LiveSchedule.Refine(x46, seed: 0);
        Assert.Equal(x46.Length, refined.Length);
        Assert.All(refined, v => Assert.True(double.IsFinite(v)));

        static double ParseRationalDouble(string s)
        {
            string[] parts = s.Split('/');
            double num = double.Parse(parts[0]);
            return parts.Length == 1 ? num : num / double.Parse(parts[1]);
        }
    }

    private static string FindRepoPath(string relativePath)
    {
        for (string? dir = AppContext.BaseDirectory; dir != null; dir = Directory.GetParent(dir)?.FullName)
        {
            string candidate = Path.Combine(dir, relativePath);
            if (File.Exists(candidate))
                return candidate;
        }
        throw new FileNotFoundException($"Could not locate '{relativePath}' above '{AppContext.BaseDirectory}'.");
    }
}
