using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Exact re-decomposition of drop sets over F_p.</summary>
public sealed class ExactFlatTests
{
    /// <summary>
    /// Dropping products of the exact rank-48 formula leaves a tensor of rank at most the drop size,
    /// which the solver rebuilds exactly; a perturbed kept product makes the same drop set dead.
    /// </summary>
    [Theory]
    [InlineData(7, 2)]
    [InlineData(7, 5)]
    [InlineData(7, 9)]
    [InlineData(11, 6)]
    [InlineData(13, 8)]
    [InlineData(17, 4)]
    public void ExactDropSetsAreRebuiltAndPerturbedOnesAreDead(int p, int k)
    {
        int[] formula = LoadExactRank48Mod(p);
        Assert.Equal(0, CountFieldErrors(formula, p));
        var random = new Random(4242 + p + k);
        ulong set = 0;
        foreach (int t in Enumerable.Range(0, formula.Length / 48).OrderBy(_ => random.Next()).Take(k))
            set |= 1UL << t;

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Live, RankGpu.LiveState.DecideExactFlat(formula, set, p, out int[]? repair));
        Assert.NotNull(repair);
        Assert.InRange(repair!.Length / 48, 48 - k, 48);
        Assert.Equal(0, CountFieldErrors(repair, p));

        int perturbedProduct = Enumerable.Range(0, formula.Length / 48).First(t => (set >> t & 1) == 0);
        int[] perturbed = (int[])formula.Clone();
        perturbed[48 * perturbedProduct] = (perturbed[48 * perturbedProduct] + 1) % p;
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(perturbed, set, p, out _));
    }

    /// <summary>A perturbed kept product leaves more than one mode dimension, so one replacement cannot close the gap.</summary>
    [Fact]
    public void DroppingOneProductOfAPerturbedFormulaIsDead()
    {
        const int p = 7;
        int[] perturbed = LoadExactRank48Mod(p);
        perturbed[48] = (perturbed[48] + 1) % p;
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(perturbed, 1, p, out _));
    }

    /// <summary>
    /// The remainder of the drop set has mode-0 legs in a plane. With seven directions a contraction
    /// of full rank exists over F_7 and the set is rebuilt. With the eight directions of P^1(F_7)
    /// every contraction over F_7 vanishes on some leg, but over F_49 one exists, the products come
    /// out in F_7, and the set is rebuilt there. A set that has a repair must not be declared dead.
    /// </summary>
    [Theory]
    [InlineData(5)]
    [InlineData(6)]
    public void DirectionsInAPlaneAreRebuilt(int slopes)
    {
        const int p = 7;
        var products = new List<int[]>
        {
            Diagonal(new[] { 1, 0 }, 0, p),
            Diagonal(new[] { 0, 1 }, 1, p),
        };
        for (int slope = 1; slope <= slopes; slope++)
            products.Add(Diagonal(new[] { 1, slope }, slope + 1, p));
        // The kept products, the formula and the negated remainder, sum to T minus the dropped ones.
        int[] candidate = [.. LoadExactRank48Mod(p), .. products.SelectMany(t => Negate(t, p)), .. products.SelectMany(t => t)];
        ulong set = Enumerable.Range(48 + products.Count, products.Count).Aggregate(0UL, (s, t) => s | (1UL << t));

        var verdict = RankGpu.LiveState.DecideExactFlat(candidate, set, p, out int[]? repair);

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Live, verdict);
        Assert.NotNull(repair);
        Assert.Equal(0, CountFieldErrors(repair!, p));
    }

    /// <summary>
    /// A remainder over F_3 with seven products over F_27 and eight over F_3. Four of its products
    /// have the directions of P^1(F_3), so no contraction over F_3 has full rank. The other four
    /// over F_3 are three over F_27, a 2 x 3 x 3 tensor whose pencil has an irreducible determinant,
    /// with directions outside F_3. So F_3 admits no decomposition into seven products: the drop set
    /// of seven is dead, settled over the extension. Dropping eight leaves a repair over F_3, and
    /// the verdict is undecided.
    /// </summary>
    [Fact]
    public void DirectionsOutsideThePrimeFieldAreDead()
    {
        const int p = 3;
        var products = new List<int[]>
        {
            Diagonal(new[] { 1, 0 }, 3, p),
            Diagonal(new[] { 0, 1 }, 4, p),
            Diagonal(new[] { 1, 1 }, 5, p),
            Diagonal(new[] { 1, 2 }, 6, p),
            Diagonal(new[] { 1, 0 }, 0, p),
            Diagonal(new[] { 1, 1 }, 1, p),
            Diagonal(new[] { 1, 2 }, 2, p),
            Term([0, 1], [1, 1, 1], [1, 2, 1]),
        };
        // The formula and the negated remainder are kept, so the remainder is what a repair must produce.
        int[] remainder = [.. LoadExactRank48Mod(p), .. products.SelectMany(t => Negate(t, p))];
        int[] seven = [.. remainder, .. products.Take(7).SelectMany(t => t)];
        int[] eight = [.. remainder, .. products.SelectMany(t => t)];
        ulong sevenSet = Enumerable.Range(48 + products.Count, 7).Aggregate(0UL, (s, t) => s | (1UL << t));
        ulong eightSet = Enumerable.Range(48 + products.Count, 8).Aggregate(0UL, (s, t) => s | (1UL << t));

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(seven, sevenSet, p, out _));
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Undecided, RankGpu.LiveState.DecideExactFlat(eight, eightSet, p, out _));
    }

    /// <summary>
    /// Singular pencils with a shrunk subspace or bivariate mode-0 span are proven dead
    /// deterministically over F_p: both the 2 x 3 x 3 pencil x_0 (e_0 ^ e_1) + x_1 (e_0 ^ e_2)
    /// and a 3 x 5 x 5 tensor with a (3 -> 2) shrunk subspace whose minimal left and right
    /// polynomial kernels have degree two (no degree-one kernel).
    /// </summary>
    [Fact]
    public void BivariateAndShrunkSubspaceSingularPencilsAreProvenDead()
    {
        const int p = 7;
        int[] g1 = Term([1, 0], Unit(0), Unit(1)), g2 = Term([1, 0], Unit(1), Unit(0));
        int[] g3 = Term([0, 1], Unit(0), Unit(2)), g4 = Term([0, 1], Unit(2), Unit(0));
        int[] remainder = [.. LoadExactRank48Mod(p), .. g1, .. Negate(g2, p), .. g3, .. Negate(g4, p)];
        int[] three = [.. remainder, .. g1, .. g2, .. g3];
        int[] four = [.. remainder, .. g1, .. g2, .. g3, .. g4];
        ulong threeSet = Enumerable.Range(48 + 4, 3).Aggregate(0UL, (s, t) => s | (1UL << t));
        ulong fourSet = Enumerable.Range(48 + 4, 4).Aggregate(0UL, (s, t) => s | (1UL << t));

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(three, threeSet, p, out _));
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Undecided, RankGpu.LiveState.DecideExactFlat(four, fourSet, p, out _));

        var degreeTwoShrunk = new List<int[]>
        {
            Term(Unit(0), Unit(0), Unit(0)),
            Term(Unit(0), Unit(1), Unit(1)),
            Term(Unit(1), Unit(0), Unit(1)),
            Term(Unit(2), Unit(1), Unit(2)),
            Term(Unit(0), Unit(2), Unit(3)),
            Term(Unit(0), Unit(3), Unit(4)),
            Term(Unit(1), Unit(3), Unit(3)),
            Term(Unit(2), Unit(4), Unit(4)),
        };
        int[] base5 = [.. LoadExactRank48Mod(p), .. degreeTwoShrunk.SelectMany(t => Negate(t, p))];
        int[] five = [.. base5, .. degreeTwoShrunk.Take(5).SelectMany(t => t)];
        int[] eight = [.. base5, .. degreeTwoShrunk.SelectMany(t => t)];
        ulong fiveSet = Enumerable.Range(48 + degreeTwoShrunk.Count, 5).Aggregate(0UL, (s, t) => s | (1UL << t));
        ulong eightSet = Enumerable.Range(48 + degreeTwoShrunk.Count, 8).Aggregate(0UL, (s, t) => s | (1UL << t));

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(five, fiveSet, p, out _));
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Undecided, RankGpu.LiveState.DecideExactFlat(eight, eightSet, p, out _));
    }

    /// <summary>
    /// The 3 x 3 x 3 alternating tensor x_0 (e_0 ^ e_1) + x_1 (e_0 ^ e_2) + x_2 (e_1 ^ e_2) has
    /// skew-symmetric 3 x 3 contractions in every mode (commutative rank 2) and no shrunk subspace
    /// (non-commutative rank 3), so Kruskal's spectral pencil alone sees a singular pencil without a
    /// shrunk subspace; polarized compound-2 Cauchy-Binet (rank 6 &gt; C(3, 2) = 3) proves the drop set
    /// of three deterministically dead, whereas dropping six leaves a repair and stays undecided.
    /// </summary>
    [Fact]
    public void AlternatingThreeByThreeSpaceWithoutShrunkSubspaceIsProvenDead()
    {
        const int p = 7;
        var alternating = new List<int[]>
        {
            Term(Unit(0), Unit(0), Unit(1)),
            Negate(Term(Unit(0), Unit(1), Unit(0)), p).ToArray(),
            Term(Unit(1), Unit(0), Unit(2)),
            Negate(Term(Unit(1), Unit(2), Unit(0)), p).ToArray(),
            Term(Unit(2), Unit(1), Unit(2)),
            Negate(Term(Unit(2), Unit(2), Unit(1)), p).ToArray(),
        };
        int[] remainder = [.. LoadExactRank48Mod(p), .. alternating.SelectMany(t => Negate(t, p))];
        int[] three = [.. remainder, .. alternating.Take(3).SelectMany(t => t)];
        int[] six = [.. remainder, .. alternating.SelectMany(t => t)];
        ulong threeSet = Enumerable.Range(48 + alternating.Count, 3).Aggregate(0UL, (s, t) => s | (1UL << t));
        ulong sixSet = Enumerable.Range(48 + alternating.Count, 6).Aggregate(0UL, (s, t) => s | (1UL << t));

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.DecideExactFlat(three, threeSet, p, out _));
        Assert.Equal(RankGpu.LiveState.FlatVerdict.Undecided, RankGpu.LiveState.DecideExactFlat(six, sixSet, p, out _));
    }

    /// <summary>
    /// Polarized compound-2 Cauchy-Binet, higher-order Koszul exterior core flattenings (m = 7 up to k = 27),
    /// and rank-one slice substitution each certify strictly new regimes on the concise Tucker core while
    /// never rejecting planted rank-k tensors.
    /// </summary>
    [Fact]
    public void TuckerCoreCompoundExteriorAndSubstitutionCutsSeparateRegimesWithoutFalseRejections()
    {
        const int p = 7;

        // 1. Single-k* (15, 7, 7) core at k = 15 (sum of 19 planted terms):
        //    Kruskal skips (only one mode reaches 15), and Koszul m in {3, 5, 7} have
        //    3*7 = 21 <= 30, 10*7 = 70 <= 90, 35*7 = 245 <= 300; polarized compound-2 has
        //    C(16, 2) = 120 > C(15, 2) = 105 and uniquely proves rank > 15, while k = 19 passes.
        var rng1 = new Random(150719);
        int[] core15 = BuildPlantedCore(15, 7, 7, terms: 19, p, rng1);
        long c2Before = LiveState.FlatExactCompound2;
        Assert.True(LiveState.FlatTryPolarizedCompound2Cut(core15, 15, 7, 7, p, k: 15));
        Assert.True(LiveState.FlatCertifyCoreCompoundDead(core15, 15, 7, 7, p, k: 15, seed: 11));
        Assert.True(LiveState.FlatExactCompound2 > c2Before);
        Assert.False(LiveState.FlatCertifyCoreCompoundDead(core15, 15, 7, 7, p, k: 19, seed: 11));

        // 2. Sub-maximal mode-span (16, 12, 12) core at k = 20 (sum of 24 planted terms, k* = 16 < k <= 27):
        //    Compound-2 has C(17, 2) = 136 <= C(20, 2) = 190, Koszul-3 has 36 <= 40, Koszul-5 has 120 <= 120;
        //    Koszul-7 (35*12 = 420 > 20*20 = 400) uniquely proves rank > 20, while k = 24 passes.
        var rng2 = new Random(161224);
        int[] core20 = BuildPlantedCore(16, 12, 12, terms: 24, p, rng2);
        Assert.False(LiveState.FlatTryPolarizedCompound2Cut(core20, 16, 12, 12, p, k: 20));
        long k7Before = LiveState.FlatExactKoszul7;
        Assert.True(LiveState.FlatCertifyCoreCompoundDead(core20, 16, 12, 12, p, k: 20, seed: 22));
        Assert.True(LiveState.FlatExactKoszul7 > k7Before);
        Assert.False(LiveState.FlatCertifyCoreCompoundDead(core20, 16, 12, 12, p, k: 24, seed: 22));

        // 3. Rank-one slice substitution on (10, 6, 6) at k = 11:
        //    Before peeling, C(11, 2) = 55 <= 55, 3*6 = 18 <= 22, 10*6 = 60 <= 66, 35*6 = 210 <= 220,
        //    so neither compound-2 nor any exterior cut can fire directly; peeling mode-1 slice j = 0
        //    (e_0 (x) e_0) leaves a (10, 5, 5) core at k' = 10 certified dead by compound-2 (55 > 45).
        var rng3 = new Random(100611);
        int[] coreSub = new int[10 * 6 * 6];
        coreSub[0] = 1; // e_0 (x) e_0 (x) e_0
        for (int t = 0; t < 13; t++)
        {
            int[] u = Enumerable.Range(0, 10).Select(i => t < 10 && i == t ? 1 : rng3.Next(p)).ToArray();
            int[] v = Enumerable.Range(0, 5).Select(j => 1 + rng3.Next(p - 1)).ToArray();
            int[] w = Enumerable.Range(0, 5).Select(l => 1 + rng3.Next(p - 1)).ToArray();
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < 5; j++)
                    for (int l = 0; l < 5; l++)
                        coreSub[(i * 6 + (j + 1)) * 6 + (l + 1)] =
                            (coreSub[(i * 6 + (j + 1)) * 6 + (l + 1)] + u[i] * v[j] * w[l]) % p;
        }
        Assert.False(LiveState.FlatTryPolarizedCompound2Cut(coreSub, 10, 6, 6, p, k: 11));
        long subBefore = LiveState.FlatExactSubstituted;
        Assert.True(LiveState.FlatCertifyCoreCompoundDead(coreSub, 10, 6, 6, p, k: 11, seed: 33));
        Assert.True(LiveState.FlatExactSubstituted > subBefore);
        Assert.False(LiveState.FlatCertifyCoreCompoundDead(coreSub, 10, 6, 6, p, k: 14, seed: 33));

        // 4. End-to-end wide windows (k = 20 and k = 24 <= FlatMaxProducts = 27) on rank48.json:
        //    unperturbed rank-48 drop sets of sizes 20 and 24 are never falsely marked dead,
        //    whereas perturbing six kept products makes a 20-product window deterministically dead.
        int[] exact48 = LoadExactRank48Mod(p);
        ulong drop20 = (1UL << 20) - 1;
        ulong drop24 = (1UL << 24) - 1;
        Assert.NotEqual(LiveState.FlatVerdict.Dead, LiveState.DecideExactFlat(exact48, drop20, p, out _));
        Assert.NotEqual(LiveState.FlatVerdict.Dead, LiveState.DecideExactFlat(exact48, drop24, p, out _));

        int[] multiPerturbed = (int[])exact48.Clone();
        for (int t = 24; t < 32; t++)
        {
            multiPerturbed[48 * t + (t - 24)] = (multiPerturbed[48 * t + (t - 24)] + 2) % p;
            multiPerturbed[48 * t + 16 + (t - 24)] = (multiPerturbed[48 * t + 16 + (t - 24)] + 3) % p;
        }
        Assert.Equal(LiveState.FlatVerdict.Dead, LiveState.DecideExactFlat(multiPerturbed, drop20, p, out _));

        static int[] BuildPlantedCore(int d0, int d1, int d2, int terms, int mod, Random rng)
        {
            int[] c = new int[d0 * d1 * d2];
            for (int r = 0; r < terms; r++)
            {
                int[] u = Enumerable.Range(0, d0).Select(i => r < d0 && i == r ? 1 : rng.Next(mod)).ToArray();
                int[] v = Enumerable.Range(0, d1).Select(j => r < d1 && j == r ? 1 : rng.Next(mod)).ToArray();
                int[] w = Enumerable.Range(0, d2).Select(l => r < d2 && l == r ? 1 : rng.Next(mod)).ToArray();
                for (int i = 0; i < d0; i++)
                    for (int j = 0; j < d1; j++)
                        for (int l = 0; l < d2; l++)
                            c[(i * d1 + j) * d2 + l] = (c[(i * d1 + j) * d2 + l] + u[i] * v[j] * w[l]) % mod;
            }
            return c;
        }
    }

    /// <summary>
    /// A pencil with repeated eigenvalues: four products share one mode-0 direction and two another.
    /// The solver must find both eigenvalues and factor each block.
    /// </summary>
    [Fact]
    public void BlocksOfSeveralProductsAreFactored()
    {
        const int p = 7;
        var products = new List<int[]>();
        for (int r = 0; r < 6; r++)
            products.Add(Diagonal(r < 4 ? new[] { 1, 0 } : new[] { 0, 1 }, r, p));
        int[] candidate = [.. LoadExactRank48Mod(p), .. products.SelectMany(t => Negate(t, p)), .. products.SelectMany(t => t)];
        ulong set = Enumerable.Range(48 + products.Count, products.Count).Aggregate(0UL, (s, t) => s | (1UL << t));

        Assert.Equal(RankGpu.LiveState.FlatVerdict.Live, RankGpu.LiveState.DecideExactFlat(candidate, set, p, out int[]? repair));
        Assert.NotNull(repair);
        Assert.Equal(0, CountFieldErrors(repair!, p));
    }

    /// <summary>
    /// The window check returns the verdict it settled even when the cache starts over on that very
    /// entry. A dropped product of the exact formula is rebuilt; with a perturbed kept product the
    /// same drop is dead.
    /// </summary>
    [Fact]
    public void WindowVerdictSurvivesTheCacheStartingOver()
    {
        int[] formula = LoadExactRank48Mod(7);
        int[] perturbed = (int[])formula.Clone();
        perturbed[48] = (perturbed[48] + 1) % 7;
        RankGpu.LiveState.FlatVerdictCapacity = 4;
        try
        {
            for (int t = 0; t < 12; t++)
            {
                Assert.Equal(RankGpu.LiveState.FlatVerdict.Live, RankGpu.LiveState.CheckJointWindow(formula, 7, [48 * t]));
                if (t == 1)
                    continue;
                Assert.Equal(RankGpu.LiveState.FlatVerdict.Dead, RankGpu.LiveState.CheckJointWindow(perturbed, 7, [48 * t]));
            }
        }
        finally
        {
            RankGpu.LiveState.FlatVerdictCapacity = 1 << 18;
        }
    }

    /// <summary>The product alpha (x) e_r (x) e_r with mode-0 leg alpha in the plane of coordinates 0 and 1.</summary>
    private static int[] Diagonal(int[] alpha, int r, int p) => Term(alpha.Select(a => Mod(a, p)).ToArray(), Unit(r), Unit(r));

    /// <summary>The unit vector of coordinate r as a leg.</summary>
    private static int[] Unit(int r)
    {
        var unit = new int[16];
        unit[r] = 1;
        return unit;
    }

    /// <summary>The product of three legs, given by their leading coordinates.</summary>
    private static int[] Term(int[] alpha, int[] beta, int[] gamma)
    {
        var product = new int[48];
        Array.Copy(alpha, product, alpha.Length);
        Array.Copy(beta, 0, product, 16, beta.Length);
        Array.Copy(gamma, 0, product, 32, gamma.Length);
        return product;
    }

    private static IEnumerable<int> Negate(int[] product, int p) => product.Select(v => Mod(-v, p));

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
}
