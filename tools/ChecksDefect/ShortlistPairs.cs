using System.Diagnostics;
using System.Text.Json;
using static RankGpu;

internal static partial class DefectChecks
{
    private static void ShortlistPairs(string[] args)
    {
        const string usage = "--shortlist-pairs <checkpoint.json> [pairs=8] [maxJobs=4096] [seed=20270101] [--cpu]";
        bool runCuda = args[^1] != "--cpu";
        if (!runCuda)
            args = args[..^1];
        if (args.Length is < 2 or > 5)
            throw new ArgumentException(usage);
        int pairs = args.Length > 2 ? int.Parse(args[2]) : 8;
        int maxJobs = args.Length > 3 ? int.Parse(args[3]) : 4096;
        int seed = args.Length > 4 ? int.Parse(args[4]) : 20270101;
        if (pairs < 1 || maxJobs < 1)
            throw new ArgumentException(usage);

        using var stream = File.OpenRead(args[1]);
        using var doc = JsonDocument.Parse(stream);
        var lanes = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Where(l => l.GetProperty("Rank").GetInt32() is >= 40 and <= 46)
            .Select(l =>
            {
                var lane = l.Deserialize<LiveState.PrimeLane>()!;
                if (lane.P is 7 or 11 or 13 && lane.FeasibleBest.Length == lane.Rank * Width && lane.FeasibleErrors > 4096)
                    lane.FeasibleErrors = FieldResidual(lane.FeasibleBest, lane.P).Count(static v => v != 0);
                return lane;
            })
            .ToArray();
        Require(lanes.Any(l => l.P is 7 or 11 or 13 && l.FeasibleBest.Length == l.Rank * Width &&
            l.FeasibleErrors is > 0 and <= 4096), "Expected a lower-rank checkpoint with feasible parents.");

        var watch = Stopwatch.StartNew();
        var replay = new LiveDefect.ShortlistReplay(lanes, seed);
        var results = replay.Run(maxJobs, runCuda).Take(pairs).ToArray();
        watch.Stop();
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            seed,
            runCuda,
            requestedPairs = pairs,
            maxJobs,
            replay.Planned,
            replay.Tried,
            replay.Applied,
            switched = results.Length,
            elapsedSeconds = watch.Elapsed.TotalSeconds,
            incumbentOnlyRecords = results.Count(x => x.Incumbent.Retained && !x.Alternate.Retained),
            alternateOnlyRecords = results.Count(x => x.Alternate.Retained && !x.Incumbent.Retained),
            bothRecorded = results.Count(x => x.Incumbent.Retained && x.Alternate.Retained),
            incumbentFewerErrors = results.Count(x => x.Incumbent.FinalErrors < x.Alternate.FinalErrors),
            alternateFewerErrors = results.Count(x => x.Alternate.FinalErrors < x.Incumbent.FinalErrors),
            results
        }, new JsonSerializerOptions { WriteIndented = true }));
    }
}
