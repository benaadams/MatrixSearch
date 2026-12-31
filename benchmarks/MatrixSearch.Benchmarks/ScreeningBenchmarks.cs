using System.Text.Json;
using BenchmarkDotNet.Attributes;
using LiveState = RankGpu.LiveState;

namespace MatrixSearch.Benchmarks;

/// <summary>CPU costs for Tucker-core compound/Koszul screens, exact-flat decisions, replacement bounds, and gauge height.</summary>
[MemoryDiagnoser]
public class ScreeningBenchmarks
{
    private const int Modulus = 7;
    private readonly int[] _residual = new int[4096];
    private int[] _factors = null!;
    private int[] _core9 = null!;
    private int[] _core12 = null!;
    private int[] _core12P251 = null!;
    private ulong _dropSet;

    /// <summary>Load a rank-46 F7 fixture and deterministic Tucker cores for compound-2 and Koszul-7 screens.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var data = JsonDocument.Parse(file);
        var lane = data.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(x => x.GetProperty("Rank").GetInt32() == 46 && x.GetProperty("P").GetInt32() == Modulus);
        _factors = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        RankGpu.FieldResidual(_factors, Modulus, _residual);

        var rng = new Random(137);
        _core9 = new int[9 * 9 * 9];
        for (int i = 0; i < _core9.Length; i++)
            _core9[i] = rng.Next(Modulus);

        _core12 = new int[12 * 12 * 12];
        for (int i = 0; i < _core12.Length; i++)
            _core12[i] = rng.Next(Modulus);

        _core12P251 = new int[12 * 12 * 12];
        for (int i = 0; i < _core12P251.Length; i++)
            _core12P251[i] = rng.Next(251);

        _dropSet = (1UL << 0) | (1UL << 3) | (1UL << 7) | (1UL << 11) | (1UL << 15) | (1UL << 19);
    }

    /// <summary>Polarized compound-2 Cauchy-Binet rank screen on a 9x9x9 Tucker core over F7 (k = 9).</summary>
    [Benchmark]
    public bool Compound2Cut() => LiveState.FlatTryPolarizedCompound2Cut(_core9, 9, 9, 9, Modulus, 9);

    /// <summary>Koszul-7 exterior flattening rank screen on a 12x12x12 Tucker core over F7 (k = 20, 420x420 matrix).</summary>
    [Benchmark]
    public bool Koszul7SmallPrime() => LiveState.FlatCertifyCoreCompoundDead(_core12, 12, 12, 12, Modulus, 20, 113);

    /// <summary>Koszul-7 exterior flattening rank screen on a 12x12x12 Tucker core over F251 (k = 20, 420x420 matrix).</summary>
    [Benchmark]
    public bool Koszul7MediumPrime() => LiveState.FlatCertifyCoreCompoundDead(_core12P251, 12, 12, 12, 251, 20, 113);

    /// <summary>Exact-flat Kruskal pencil / Tucker-core verdict on a 6-product drop set over F7.</summary>
    [Benchmark]
    public int DecideExactFlat() => (int)LiveState.DecideExactFlat(_factors, _dropSet, Modulus, out _);

    /// <summary>Three-mode replacement lower bound (mode RREF, quotient co-loops, and flat intersection).</summary>
    [Benchmark]
    public int MinReplacementBound() => LiveState.MinReplacementBound(_factors, Modulus, _residual);

    /// <summary>Three-axis 16x256 residual mode-flattening ranks over F7.</summary>
    [Benchmark]
    public int ResidualMaxModeRank() => LiveState.ComputeResidualMaxModeRank(_residual, Modulus, out _);

    /// <summary>2-torus projective gauge canonical height over F13.</summary>
    [Benchmark]
    public int GaugeCanonicalHeight() => LiveState.ComputeGaugeCanonicalHeight(_factors, 13);
}
