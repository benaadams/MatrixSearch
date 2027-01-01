using System.Text.Json;
using BenchmarkDotNet.Attributes;
using LiveState = RankGpu.LiveState;

namespace MatrixSearch.Benchmarks;

/// <summary>CPU cost of opening paired-rank and local rank-sum deficits before GPU recruitment.</summary>
[MemoryDiagnoser]
public class PairedDeficitBenchmarks
{
    private const int Prime = 7;
    private int[] _factors = null!;

    /// <summary>Remove three entries while preserving activity and span on all 216 blocks.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var data = JsonDocument.Parse(file);
        var lane = data.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(x => x.GetProperty("Rank").GetInt32() == 44 && x.GetProperty("P").GetInt32() == Prime);
        _factors = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        _factors[3] = _factors[109] = _factors[152] = 0;
        var sub = LiveState.Evaluate216(_factors, Prime);
        if (sub.DeficientBlocks != 0 || sub.SpanDeficientBlocks != 0 ||
            sub.PairedDeficientBlocks != 11 || sub.LocalRankSumDeficientBlocks != 1 || OpenThreeSteps() != 13)
            throw new InvalidDataException("Unexpected rank-44 repair fixture or edited products.");
    }

    /// <summary>Score and accept three single-coordinate edits using a fixed random stream.</summary>
    [Benchmark]
    public ulong OpenThreeSteps()
    {
        LiveState.TryOpenPairedAndRankSumDeficits(_factors, Prime, null, [], includeRankSums: true,
            maxOpenSteps: 3, maxPolishSteps: 0, new Random(125), out _, out ulong mask);
        return mask;
    }
}
