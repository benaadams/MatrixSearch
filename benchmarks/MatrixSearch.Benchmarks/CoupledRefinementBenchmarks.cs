using System.Text.Json;
using BenchmarkDotNet.Attributes;
using static RankGpu.LiveState;

namespace MatrixSearch.Benchmarks;

/// <summary>Joint nonlinear repair of a fixed parent with cached Jacobian profiles.</summary>
[MemoryDiagnoser]
public class CoupledRefinementBenchmarks
{
    /// <summary>Use the F7 single-product case and the F11 two-product case.</summary>
    [Params(7, 11)]
    public int Prime { get; set; }
    private int[] _parent = null!;

    /// <summary>Use the same parent, random draws and helper window in both methods.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var doc = JsonDocument.Parse(file);
        var lane = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == Prime);
        _parent = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        if (Refine() == 0)
            throw new InvalidDataException("Expected at least one coupled edit to evaluate.");
    }

    /// <summary>Finish after the linear helpers and obstruction check.</summary>
    [Benchmark(Baseline = true)]
    public int Helpers() => Repair(false);

    /// <summary>Scan the two editable legs for a correction to fresh witness rows.</summary>
    [Benchmark]
    public int Refine() => Repair(true);

    private int Repair(bool target)
    {
        if (!TryMultiProductNonlinearRepair(_parent, Prime, null, [], new Random(Prime == 7 ? 6 : 1),
            out _, out _, out _, out _, out _, out _, out _, out _, out _, out var metrics, out _,
            strictSingleLegHelpers: Prime == 7, allowPartialCover: true, targetCoupled: target))
            throw new InvalidDataException("Missing repair candidate.");
        if (target && (!metrics.CoupledKept || metrics.CoupledPairKept != (Prime == 11)))
            throw new InvalidDataException("Unexpected coupled refinement.");
        return metrics.CoupledEvaluated;
    }
}
