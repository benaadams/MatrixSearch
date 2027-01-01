using System.Diagnostics;
using System.Text.Json;
using static RankGpu;
using static RankGpu.LiveDefect;

internal static unsafe partial class DefectChecks
{
    private static void Main(string[] args) => Controls(args);

    private static void Require(bool condition, string name)
    {
        if (!condition)
            throw new InvalidDataException(name);
    }

    private static void Moves(int p, int axis)
    {
        int a = 16 * axis, b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);
        var rng = new Random(p + axis);
        int[] inv = InverseTable(p);
        for (int test = 0; test < 12; test++)
        {
            var x = new byte[144];
            int m = rng.Next(1, p), n = rng.Next(1, p);
            for (int i = 0; i < 3; i++)
                x[Width * i + a + i] = 1;
            x[b] = x[c] = x[Width + b + 1] = x[Width + c + 1] = 1;
            x[96 + b] = (byte)m;
            x[96 + c] = (byte)rng.Next(1, p);
            x[96 + c + 1] = (byte)rng.Next(1, p);
            foreach (bool triple in new[] { false, true })
            {
                x[96 + b + 1] = triple ? (byte)n : (byte)0;
                int[] before = FieldResidual(Expand(x), p);
                var source = new Entry(x, 0, [], [], []);
                var bank = new Population(p, 3);
                var output = new List<Entry>();
                Rewrites(bank, source, rng, output, 32);
                Require(triple ? bank.TripleBoxes > 0 : bank.BoxMoves > 0, "missing Segre move");
                foreach (var e in output)
                {
                    Require(!x.SequenceEqual(e.Factors) && HasProducts(Expand(e.Factors)), "degenerate box");
                    Require(before.SequenceEqual(FieldResidual(Expand(e.Factors), p)), "box tensor mismatch");
                }
            }
        }
        for (int size = 1; size <= 3; size++)
        {
            // Each projected column is independent except the last, which
            // is the sum of the others modulo U. The desired matrices are
            // diagonal units in a nontrivial basis.
            var x = new byte[Width * size];
            int last = Width * (size - 1);
            for (int i = 0; i < size; i++)
            {
                x[i * Width + a + i] = x[last + a + i] = 1;
                x[i * Width + b + i] = x[i * Width + c + i] = 1;
            }
            var column = new byte[16];
            column[size - 1] = 1;
            var slice = new byte[256];
            slice[17 * (size - 1)] = 1;
            int id = Index47(axis, size - 1, 17 * (size - 1));
            var support = new[] { (id << 8) | 1 };
            var output = new List<Entry>();
            var bank = new Population(p, size);
            Rewrites(bank, new(x, 1, [], support, [1, 1, 1]), rng, output, 32);
            var target = FieldResidual(Expand(x), p);
            target[id] = Mod(target[id] - 1, p);
            Require(bank.CircuitClosures > 0 && output.Any(e =>
                FieldResidual(Expand(e.Factors), p).SequenceEqual(target)), $"circuit {p}/{axis}/{size}");
            slice[17 * (size - 1)] = 0;
            slice[255] = 1;
            Relation r = size switch { 1 => new(-1, -1, 0, 0, 0), 2 => new(0, -1, 1, 1, 0), _ => new(0, 1, 2, 1, 1) };
            var projected = Circuit(x, r, axis, column, slice, size - 1, p, inv, rng, out bool exact);
            Require(!exact && (projected == null || HasProducts(Expand(projected))), "false closure");
        }
    }

    private static int[] SeedValues(int p, int rank) =>
        CutSeeds()[0].Terms[..(rank * Width)].Select(v => v == 2 ? p - 1 : v).ToArray();

    private static void Validate(Entry e, int p)
    {
        var x = Expand(e.Factors);
        int[] residual = FieldResidual(x, p);
        Require(HasProducts(x) && Sparse(residual).SequenceEqual(e.Support) && e.Errors == e.Support.Length, "bad support");
        for (int a = 0; a < 3; a++)
        {
            var basis = new ModularRows(256, p);
            for (int i = 0; i < 16; i++)
                basis.Add(Enumerable.Range(0, 256).Select(j => residual[Index47(a, i, j)]).ToArray());
            Require(e.ResidualRanks[a] == basis.Count, "residual rank");
            Require(e.Defects[a] == RankSpanProjection.Axis(x, p, a), "defect");
        }
    }
    private static int Prepare(this LiveDefect defect, Population s, int count, Random rng) => LiveDefect.Prepare(s, count, rng, defect.foreground, null);
    private static int[]? Select(this LiveDefect defect, Population s, int count, Random rng) => LiveDefect.Select(defect.foreground, s, count, rng);

    private static void ScoreCpu(this LiveDefect defect, Population s, int count, bool rotations)
    {
        int size = s.Rank * Width;
        for (int i = 0; i < count; i++)
        {
            int[] f = Expand(defect.foreground.Input.Slice(i * size, size).ToArray());
            Require(HasProducts(f) && f.All(v => v < s.P), "malformed proposal");
            int errors = RankSpanProjection.Wrong(f, s.P);
            for (int a = 0; a < 3; a++)
            {
                int d = RankSpanProjection.Axis(f, s.P, a);
                defect.foreground.Scores[3 * i + a] = errors * 32 + d;
                if (!rotations)
                    continue;
                var rotated = new int[size];
                for (int t = 0; t < size; t += Width)
                    for (int j = 0; j < Width; j++)
                        rotated[t + j] = f[t + (j + 16 * a) % Width];
                Require(RankSpanProjection.Wrong(rotated, s.P) == errors &&
                    RankSpanProjection.Axis(rotated, s.P, 0) == d, "orientation mismatch");
            }
        }
    }

    private static int[] Objectives(Entry e) => [e.Errors, e.Total, .. e.Defects];

    private static void RoundTrip(this LiveDefect defect, Population s)
    {
        var x = SeedValues(s.P, s.Rank);
        defect.Seed(x, s.P);
        defect.Seed(x, s.P);
        Require(s.Pending.Count == 1, "duplicate seed");
        const int count = 96;
        for (int step = 0; step < 3; step++)
        {
            var rng = new Random(s.P + step);
            int pending = defect.Prepare(s, count, rng);
            defect.ScoreCpu(s, count, step == 0);
            var best = s.Archive.Concat(s.Projection).Select(Objectives).ToList();
            for (int i = 0; i < count; i++)
            {
                int[] d = defect.foreground.Scores[(3 * i)..(3 * i + 3)].Select(v => v & 31).ToArray();
                best.Add([defect.foreground.Scores[3 * i] >> 5, d.Sum(), .. d]);
            }
            Require(defect.Select(s, count, rng) == null, "unexpected hit");
            s.Pending.RemoveRange(0, pending);
            s.Steps++;
            for (int a = 0; a < 5; a++)
                Require(best.Min(v => v[a]) == s.Archive.Concat(s.Projection).Min(e => Objectives(e)[a]), "lost objective");
            Require(s.Archive.Select(e => Convert.ToBase64String(e.Factors)).Distinct().Count() == s.Archive.Length,
                "duplicate survivor");
            foreach (var e in s.Archive)
                Validate(e, s.P);
        }
        Require(s.CrossoverBoxes > 0, "missing crossover box");
        Console.WriteLine($"F{s.P}/{s.Rank} 288 scored, {s.BoxMoves} boxes, {s.CrossoverBoxes} crossover boxes, {s.CircuitTrials} circuits, " +
            $"{s.CircuitClosures} closed, {s.CircuitProjections} projected, {s.RewriteChildren} descendants");
    }

    private static void Deletions()
    {
        using var file = JsonDocument.Parse(File.ReadAllText("src/RankOrbitSeeds.json"));
        var dyadic = file.RootElement.GetProperty("Sixteenths").Deserialize<int[]>()!;
        foreach (int p in new[] { 3, 5, 7, 101 })
        {
            int inv = Reciprocal(16 % p, p);
            var x = dyadic.Select(v => Mod(v * inv, p)).ToArray();
            Require(FieldResidual(x, p).All(v => v == 0), "reference");
            var d = new LiveDefect();
            var s = d.Pool(p, 47);
            for (int t = 0; t < 48; t++)
            {
                int[] deletion = [.. x[..(t * Width)], .. x[((t + 1) * Width)..]];
                d.Seed(deletion, p);
                Require(s.Pending[^1].Trap && s.Pending[^1].ResidualRanks is [1, 1, 1], "deletion");
            }
            var old = JsonSerializer.Serialize(new
            {
                Pools = new[] { new { s.P, s.Rank, Pending = s.Pending.Select(e => e with { ResidualRanks = [] }) } }
            });
            d = JsonSerializer.Deserialize<LiveDefect>(old)!;
            s = d.Pools[0];
            Require(s.Pending.Count == 48 && s.Pending.All(e => e.Trap), "pending migration");
            var rng = new Random(p);
            int pending = d.Prepare(s, 128, rng);
            d.ScoreCpu(s, 128, true);
            d.Select(s, 128, rng);
            s.Pending.RemoveRange(0, pending);
            Require(s.Archive.Any(e => !e.Trap) && s.Archive.Any(e => e.Trap), "archive diversity");
            d.Prepare(s, 2048, new Random(42));
            var first = d.foreground.Input.ToArray();
            d.Prepare(s, 2048, new Random(42));
            Require(d.foreground.Input.SequenceEqual(first) && s.TrapBypasses > 0, "parallel generation");
            Console.WriteLine($"F{p} all 48 reference deletions migrated, retained " +
                $"{s.Archive.Count(e => !e.Trap)} alternatives");
        }
    }

    private static void Checkpoint(this LiveDefect defect)
    {
        var pool = defect.Pool(3, 47);
        var best = pool.Archive[0];
        var legacy = JsonSerializer.Serialize(new
        {
            Pools = defect.Pools.Where(s => s.P != 7).Select(s => new { s.P, s.Rank, s.Steps, s.Pending, s.Archive, GpuMs = 1.25 })
        });
        var loaded = JsonSerializer.Deserialize<LiveDefect>(legacy)!;
        Require(loaded.KernelMs == 7.5 && loaded.Pools.All(s => s.BoxMoves == 0), "old counters");
        Require(loaded.BestTernary()!.SequenceEqual(Expand(best.Factors)), "best ternary");
        loaded.Offer(Expand(best.Factors));
        Require(loaded.Pool(3, 47).Offers == 1, "offer");
        loaded.RoundTripResume();
        var json = JsonSerializer.Serialize(defect);
        Require(!json.Contains("KernelMs") && JsonSerializer.Serialize(JsonSerializer.Deserialize<LiveDefect>(json)) == json,
            "checkpoint round trip");
        Require(JsonSerializer.Serialize(defect.Summary()).Contains("CircuitClosures"), "summary");
        var trap = best with { ResidualRanks = [1, 1, 1] };
        pool.Archive = [trap, pool.Archive[1]];
        Entry[] parents = [pool.Archive[1]];
        var rng = new Random(44);
        int selected = Enumerable.Range(0, 10000).Count(_ => Parent(pool, parents, rng).Trap);
        Require(selected is > 0 and < 800 && pool.TrapBypasses > 5000, "trap frequency");
        Console.WriteLine($"Legacy checkpoint resumed, rank-one parent selected {selected}/10000");
    }

    private static void RoundTripResume(this LiveDefect defect)
    {
        var s = defect.Pool(3, 47);
        var rng = new Random(131);
        defect.Prepare(s, 64, rng);
        defect.ScoreCpu(s, 64, false);
        defect.Select(s, 64, rng);
        foreach (var e in s.Archive)
            Validate(e, s.P);
        defect.foreground.Scores[1] += 32;
        try
        { defect.Select(s, 64, rng); }
        catch (InvalidDataException) { return; }
        throw new Exception("inconsistent scores accepted");
    }

    internal static void Controls(string[] args)
    {
        if (args is ["--shortlist-pairs", ..])
        {
            ShortlistPairs(args);
            return;
        }
        if (args is ["--worker-results"])
        {
            WorkerResultControls();
            return;
        }
        if (args is ["--resume-field", var state])
        {
            ResumeField(state);
            return;
        }
        if (args is ["--loops"])
        {
            LoopControls();
            return;
        }
        if (args is ["--independent"])
        {
            IndependentControls();
            return;
        }
        if (args is ["--lower" or "--lower-cpu"])
        {
            LowerControls(includeCuda: args[0] == "--lower");
            return;
        }
        if (args is ["--prime"])
        {
            PrimeControls();
            return;
        }
        FieldControls();
        if (args is ["--field"])
            return;
        if (args is ["--window-bench", var file])
        {
            WindowBenchmark(file);
            return;
        }
        if (args is ["--exploration-bench", var checkpoint])
        {
            ExplorationBenchmark(checkpoint);
            return;
        }
        if (args is ["--transition-bench", var snapshot])
        {
            TransitionBenchmark(snapshot);
            return;
        }
        var d = new LiveDefect();
        foreach (int p in new[] { 3, 5, 7, 101 })
            for (int axis = 0; axis < 3; axis++)
                Moves(p, axis);
        foreach (var s in d.Pools)
            d.RoundTrip(s);
        JointControls(args.Contains("--bench") || args.Contains("--joint-bench"));
        TransitionControls();
        ExplorationControls();
        WindowControls();
        Deletions();
        PipelineControls(d);
        if (args.Contains("--bench"))
            d.Measure();
        d.Checkpoint();
        Console.WriteLine("CPU controls passed");
        if (args.Contains("--gpu-ab"))
            DeviceComparison();
    }

    private static void Measure(this LiveDefect defect)
    {
        var s = defect.Pool(5, 47);
        var rng = new Random(137);
        foreach (int count in new[] { 8192, 16384 })
        {
            var clock = new Stopwatch();
            var prep = new double[13];
            var selection = new double[13];
            for (int i = 0; i < prep.Length; i++)
            {
                clock.Restart();
                defect.Prepare(s, count, rng);
                prep[i] = clock.Elapsed.TotalMilliseconds;
            }
            defect.ScoreCpu(s, count, false);
            var original = s.Archive;
            for (int i = 0; i < selection.Length; i++)
            {
                s.Archive = original;
                clock.Restart();
                defect.Select(s, count, rng);
                selection[i] = clock.Elapsed.TotalMilliseconds;
            }
            s.Archive = original;
            Console.WriteLine($"{count} F5/47 CPU medians of 13: prepare {prep.Order().ElementAt(6):F2} ms, " +
                $"select {selection.Order().ElementAt(6):F2} ms, input {count * 47 * Width / 1048576.0:F2} MiB");
        }
    }
}
