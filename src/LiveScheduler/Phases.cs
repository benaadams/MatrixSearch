using System.Diagnostics;

// Where the scheduler thread spends the wall time of its engine steps. Process-local
// telemetry: nothing here is part of a checkpoint.
internal static class Phases
{
    internal const int Gpu = 0, Stage = 1, Rebuild = 2, Pack = 3, Plan = 4, Process = 5, Commit = 6, Select = 7, Count = 8;
    internal static readonly string[] Names = ["gpu", "stage", "rebuild", "pack", "plan", "process", "commit", "select"];

    private static readonly double[] ms = new double[RankGpu.EngineCount * Count];
    private static readonly long[] hits = new long[RankGpu.EngineCount * Count];
    private static readonly double[] roundMs = new double[RankGpu.EngineCount];
    private static readonly long[] steps = new long[RankGpu.EngineCount];
    private static readonly Lock gate = new();

    // The engine whose step the scheduler thread is running; set once per round.
    [ThreadStatic]
    internal static int Current;

    internal static long Mark() => Stopwatch.GetTimestamp();

    internal static void Step(int engine, long start, double excludedMs = 0)
        => StepElapsed(engine, Math.Max(0, Stopwatch.GetElapsedTime(start).TotalMilliseconds - excludedMs));

    internal static void StepElapsed(int engine, double elapsedMs)
    {
        lock (gate)
        {
            steps[engine]++;
            roundMs[engine] += elapsedMs;
        }
    }

    internal static void Add(int phase, long start) => Add(Current, phase, Stopwatch.GetElapsedTime(start).TotalMilliseconds);

    internal static void Add(int phase, double elapsed) => Add(Current, phase, elapsed);

    internal static void Add(int engine, int phase, long start) => Add(engine, phase, Stopwatch.GetElapsedTime(start).TotalMilliseconds);

    internal static void Add(int engine, int phase, double elapsed)
    {
        if (elapsed <= 0)
            return;
        lock (gate)
        {
            ms[engine * Count + phase] += elapsed;
            hits[engine * Count + phase]++;
        }
    }

    internal static double ReadEnginePhaseMsForTest(int engine, int phase)
    {
        lock (gate)
            return ms[engine * Count + phase];
    }

    // Named timers answer finer questions; each is reported once per run.
    private static readonly SortedDictionary<string, (double Ms, long Count)> named = new();

    internal static void Named(string name, long start)
    {
        double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (elapsed <= 0)
            return;
        lock (gate)
        {
            var (ms, count) = named.GetValueOrDefault(name);
            named[name] = (ms + elapsed, count + 1);
        }
    }

    internal static object NamedSummary()
    {
        lock (gate)
            return named.Select(pair => new
            {
                name = pair.Key,
                ms = Math.Round(pair.Value.Ms, 1),
                calls = pair.Value.Count,
                perCallMs = Math.Round(pair.Value.Ms / Math.Max(1, pair.Value.Count), 4)
            }).ToArray();
    }

    // One row per engine that ran: the measured phases, and everything else in its rounds.
    internal static object Summary(string[] names)
    {
        double[] times, rounds;
        long[] counts;
        lock (gate)
        {
            times = [.. ms];
            rounds = [.. roundMs];
            counts = [.. steps];
        }
        var rows = new List<object>();
        for (int e = 0; e < times.Length / Count; e++)
        {
            if (counts[e] == 0)
                continue;
            double known = 0;
            var parts = new Dictionary<string, string>();
            for (int p = 0; p < Count; p++)
            {
                double value = times[e * Count + p];
                known += value;
                if (value >= 0.05)
                    parts[Names[p]] = value.ToString("F1");
            }
            parts["other"] = Math.Max(0, rounds[e] - known).ToString("F1");
            rows.Add(new { engine = names[e], steps = counts[e], roundMs = Math.Round(rounds[e], 1), phases = parts });
        }
        return rows;
    }
}
