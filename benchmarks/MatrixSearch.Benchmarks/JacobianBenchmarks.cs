using System.Text.Json;
using BenchmarkDotNet.Attributes;
using static RankGpu;
using static RankGpu.LiveState;

namespace MatrixSearch.Benchmarks;

/// <summary>Uncached witness extraction on a rank-46 finite-field search candidate.</summary>
[MemoryDiagnoser]
public class JacobianBenchmarks
{
    private const int Prime = 7;
    private int[] _factors = null!;
    private int[] _residual = null!;

    /// <summary>Read the same parent and precompute its residual for both paths.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json")));
        var lane = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .First(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == Prime);
        _factors = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        _residual = FieldResidual(_factors, Prime);
        if (WitnessOnly() == 0)
            throw new InvalidDataException("Expected an obstructed parent.");
    }

    /// <summary>Retain the elimination for an immediate parent reduction.</summary>
    [Benchmark(Baseline = true)]
    public int RetainReduction() =>
        ComputeMultiWitnessObstructionCore(_factors, Prime, 0, 24, _residual, retainReduction: true).NormalWeight;

    /// <summary>Extract the same witnesses and guards without retaining the pivot rows.</summary>
    [Benchmark]
    public int WitnessOnly() =>
        ComputeMultiWitnessObstructionCore(_factors, Prime, 0, 24, _residual, retainReduction: false).NormalWeight;
}
