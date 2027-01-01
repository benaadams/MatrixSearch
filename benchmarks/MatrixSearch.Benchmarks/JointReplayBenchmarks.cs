using System.Text.Json;
using BenchmarkDotNet.Attributes;

namespace MatrixSearch.Benchmarks;

/// <summary>CPU preparation, verification and commit residuals for three rotating Joint passes.</summary>
[MemoryDiagnoser]
public class JointReplayBenchmarks
{
    private const int Prime = 7;
    private readonly int[] _starts = Enumerable.Range(0, 12).Select(i => i * 48).ToArray();
    private readonly int[][] _axes = new int[3][];
    private readonly byte[][] _deltas = new byte[3][];
    private readonly int[] _scores = new int[3];
    private int[] _factors = null!;

    /// <summary>Choose three fixed edits on a rank-44 parent and compute their GPU score inputs on CPU.</summary>
    [GlobalSetup]
    public void Setup()
    {
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json"));
        using var data = JsonDocument.Parse(file);
        var lane = data.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(x => x.GetProperty("Rank").GetInt32() == 44 && x.GetProperty("P").GetInt32() == Prime);
        _factors = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        int[] edited = (int[])_factors.Clone();
        for (int pass = 0; pass < 3; pass++)
        {
            _axes[pass] = Enumerable.Range(0, _starts.Length).Select(i => (i + pass) % 3).ToArray();
            _deltas[pass] = new byte[16 * _starts.Length];
            int col = edited.AsSpan(pass * 16, 16).IndexOf(0);
            _deltas[pass][col] = 1;
            edited[pass * 16 + col] = 1;
            _scores[pass] = RankGpu.FieldResidual(edited, Prime).Count(v => v != 0);
            if (!RankGpu.HasProducts(edited) || _scores[pass] == 0)
                throw new InvalidDataException("Invalid replay input.");
        }
        if (Recompute() != Reuse())
            throw new InvalidDataException("Replay scores differ.");
    }

    /// <summary>Recompute each RHS and the residual for each accepted offer.</summary>
    [Benchmark(Baseline = true)]
    public int Recompute() => Rotate(null);

    /// <summary>Allocate a single window workspace for the three passes.</summary>
    [Benchmark]
    public int Reuse() => Rotate(new RankGpu.JointResidual(Prime));

    private int Rotate(RankGpu.JointResidual? cache)
    {
        int[] x = _factors;
        int total = 0;
        for (int pass = 0; pass < 3; pass++)
        {
            var prep = RankGpu.PrepareJoint(x, Prime, _starts, _axes[pass], null, 11 + pass, 2048, residual: cache);
            x = RankGpu.ReplayJointTop(prep, _deltas[pass], _scores.AsSpan(pass, 1), 1).X;
            int[] residual = cache?.For(x, Prime) ?? RankGpu.FieldResidual(x, Prime);
            total += residual.Length - residual.AsSpan().Count(0);
        }
        return total;
    }
}
