using System.ComponentModel;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    internal const int Width = 48;
    internal const string DefaultSource = "fixtures/rank48.json";
    private static readonly string[] Modes = ["deletion", "random", "paired", "reduction", "rebuild", "orbit4", "expand", "compression", "augment", "shear", "sparse", "cyclic", "jacobian", "exchange", "dense", "dyadic", "blocks", "merged", "orbit-fit"];

    [LibraryImport("matrix_rank", EntryPoint = "rank_refine")]
    private static unsafe partial int Fit(double* factors, int* masks, int* policies, int rank, int count, int sweeps, int cycles, double penalty,
        double* losses, int* steps, float* milliseconds, double* endpoint, double* endpointLoss);

    internal sealed record Candidate(int Rank, int Round, int Lane, int Mask, int Sweep, string Mode, double Loss, double[] Factors, int Policy = 0,
        int? ParentRound = null, int? DeletedTerm = null, Ancestry? Trace = null);
    private sealed record Batch(double[] Factors, int[] Masks, int[] Families, double[] Losses, int[] Steps)
    {
        internal int[] Policies { get; } = new int[Masks.Length];
        internal bool[] Lift { get; } = new bool[Masks.Length];
        internal bool[] Shear { get; } = new bool[Masks.Length];
        internal bool[] Repeatable { get; } = new bool[Masks.Length];
        internal Candidate?[] Parents { get; } = new Candidate?[Masks.Length];
        internal Candidate?[] Donors { get; } = new Candidate?[Masks.Length];
        internal string?[] Operations { get; } = new string?[Masks.Length];
        internal int[] Arms { get; } = new int[Masks.Length];
        internal List<Candidate> Transfers { get; } = [];
        internal int IslandWidth { get; set; }
        internal double SolverMs { get; set; }
        internal int ColonyWidth { get; set; }
        internal int MainCount => Masks.Length - 2 * (IslandWidth + ColonyWidth);
        internal static Batch Create(int count, int rank) =>
            new(new double[count * rank * Width], new int[count], new int[count], new double[count], new int[count]);
    }
    internal sealed record Options(int Seed, int Walks, int Sweeps, int[] Ranks, string? Source, double Penalty = 0,
        bool Portfolio = false, bool Blind = false, string[]? WarmStarts = null, bool Explore = false);
    internal sealed record Checkpoint(Options Options, int Rounds, Candidate?[][] Elites, double Seconds, Progress[]? History = null,
        Budget? Schedule = null, ArchiveMark? Archive = null, int? Solved = null, LiveState? Live = null);

    internal static double[] Load(string path) =>
        DyadicGpu.Pack(OrbitSearch.Read(path)).Select(value => value / (double)DyadicRules.Grid).ToArray();

    private static int Sign(int mask, int index)
    {
        int leg = index / 16;
        int row = leg * 4 + index / 4 % 4;
        int column = (leg + 1) % 3 * 4 + index % 4;
        return ((mask >> row ^ mask >> column) & 1) == 0 ? 1 : -1;
    }


    private static unsafe double Solve(Batch batch, int rank, int sweeps, double penalty = 0, Batch? endpoint = null, int cycles = 1)
    {
        if (endpoint != null)
        {
            if (endpoint.Factors.Length != batch.Factors.Length || endpoint.Masks.Length != batch.Masks.Length)
                throw new ArgumentException("Endpoint batch must match the input");
            batch.Masks.CopyTo(endpoint.Masks, 0);
            batch.Families.CopyTo(endpoint.Families, 0);
            batch.Policies.CopyTo(endpoint.Policies, 0);
            batch.Parents.CopyTo(endpoint.Parents, 0);
            batch.Donors.CopyTo(endpoint.Donors, 0);
            batch.Operations.CopyTo(endpoint.Operations, 0);
            batch.Arms.CopyTo(endpoint.Arms, 0);
            Array.Fill(endpoint.Steps, sweeps * cycles);
        }
        fixed (double* factors = batch.Factors, losses = batch.Losses)
        fixed (double* terminal = endpoint?.Factors, terminalLoss = endpoint?.Losses)
        fixed (int* masks = batch.Masks, steps = batch.Steps, policies = batch.Policies)
        {
            float milliseconds = 0;
            int status = Fit(factors, masks, policies, rank, batch.Masks.Length, sweeps, cycles, penalty, losses, steps, &milliseconds,
                terminal, terminalLoss);
            if (status != 0)
                throw new InvalidOperationException($"CUDA rank solver failed with status {status}");
            batch.SolverMs = milliseconds;
            return milliseconds;
        }
    }

    internal static readonly double[] NegativeTarget = Array.ConvertAll(Formulas.Target(4), x => (double)-x);

    internal static double Loss(ReadOnlySpan<double> values, Span<double> residual = default)
    {
        double result = 0;
        // Accumulate each output coordinate in term order, and square in the original scalar order.
        Span<double> row = stackalloc double[16];
        for (int index = 0; index < 4096; index += 16)
        {
            var a = Vector256.LoadUnsafe(ref NegativeTarget[index]);
            var b = Vector256.LoadUnsafe(ref NegativeTarget[index + 4]);
            var c = Vector256.LoadUnsafe(ref NegativeTarget[index + 8]);
            var d = Vector256.LoadUnsafe(ref NegativeTarget[index + 12]);
            int i = index / 256, j = 16 + index / 16 % 16;
            for (int offset = 0; offset < values.Length; offset += Width)
            {
                var ab = Vector256.Create(values[offset + i] * values[offset + j]);
                ReadOnlySpan<double> output = values.Slice(offset + 32, 16);
                a += ab * Vector256.LoadUnsafe(in output[0]);
                b += ab * Vector256.LoadUnsafe(in output[4]);
                c += ab * Vector256.LoadUnsafe(in output[8]);
                d += ab * Vector256.LoadUnsafe(in output[12]);
            }
            a.StoreUnsafe(ref row[0]);
            b.StoreUnsafe(ref row[4]);
            c.StoreUnsafe(ref row[8]);
            d.StoreUnsafe(ref row[12]);
            for (int k = 0; k < 16; k++)
            {
                if (!residual.IsEmpty)
                    residual[index + k] = -row[k];
                result += row[k] * row[k];
            }
        }
        return result;
    }

    private static double PeakTermNorm(double[] factors)
    {
        double peak = 0;
        for (int offset = 0; offset < factors.Length; offset += Width)
            peak = Math.Max(peak, TermNorm(factors, offset));
        return peak;
    }

    internal const int Scale = 720720;

    private static int RoundFraction(double value)
    {
        double distance = double.PositiveInfinity;
        int best = 0;
        for (int denominator = 1; denominator <= 16; denominator++)
        {
            int numerator = (int)Math.Round(value * denominator);
            double error = Math.Abs(value - numerator / (double)denominator);
            if (error >= distance)
                continue;
            best = numerator * (Scale / denominator);
            distance = error;
        }
        return best;
    }

    private static string Fraction(int value)
    {
        int divisor = (int)BigInteger.GreatestCommonDivisor(value, Scale);
        return divisor == Scale ? (value / divisor).ToString() : $"{value / divisor}/{Scale / divisor}";
    }

    internal static bool Exact(int[] factors)
    {
        BigInteger scale = BigInteger.Pow(Scale, 3);
        int[] target = Formulas.Target(4);
        for (int index = 0; index < 4096; index++)
        {
            BigInteger value = 0;
            for (int offset = 0; offset < factors.Length; offset += Width)
                value += (BigInteger)factors[offset + index / 256] * factors[offset + 16 + index / 16 % 16] * factors[offset + 32 + index % 16];
            if (value != scale * target[index])
                return false;
        }
        return true;
    }

    internal static int[]? Reconstruct(double[] factors)
    {
        int[] rounded = new int[factors.Length];
        for (int normalize = 0; normalize <= 3; normalize++)
        {
            bool valid = true;
            for (int offset = 0; offset < factors.Length && valid; offset += Width)
            {
                double[] multipliers = [1, 1, 1];
                if (normalize > 0)
                {
                    int carry = normalize - 1;
                    for (int leg = 0; leg < 3; leg++)
                    {
                        if (leg == carry)
                            continue;
                        double peak = 0;
                        for (int index = 0; index < 16; index++)
                            peak = Math.Max(peak, Math.Abs(factors[offset + leg * 16 + index]));
                        if (!(peak > 0))
                            return null;
                        multipliers[leg] = 1 / peak;
                        multipliers[carry] *= peak;
                    }
                }
                for (int leg = 0; leg < 3 && valid; leg++)
                {
                    bool nonzero = false;
                    for (int index = 0; index < 16; index++)
                    {
                        int position = offset + leg * 16 + index;
                        double value = factors[position] * multipliers[leg];
                        if (!double.IsFinite(value) || Math.Abs(value) > 64)
                        {
                            valid = false;
                            break;
                        }
                        rounded[position] = RoundFraction(value);
                        nonzero |= rounded[position] != 0;
                    }
                    valid &= nonzero;
                }
            }
            if (valid && Exact(rounded))
                return rounded;
        }
        return null;
    }

    private static void SaveSolution(string directory, Candidate candidate, int[] rounded)
    {
        string[] Leg(int term, int leg) => rounded.AsSpan(term * Width + 16 * leg, 16).ToArray().Select(Fraction).ToArray();
        string origin = $"Direct fit ({candidate.Mode}), rank {candidate.Rank}, round {candidate.Round}, lane {candidate.Lane}, sweep {candidate.Sweep}";
        var terms = Enumerable.Range(0, candidate.Rank).Select(term => new { U = Leg(term, 0), V = Leg(term, 1), W = Leg(term, 2) });
        string file = candidate.Rank == 48 ? "best.json" : $"improvement-{candidate.Rank}.json";
        Program.Save(Path.Combine(directory, file), new { Side = 4, Origin = origin, Terms = terms });
        DyadicGpuSearch.Verify(directory);
    }

    internal static void SaveLiveSolution(string directory, int round, int[] proof)
    {
        if (proof.Length == 0 || proof.Length % Width != 0 || !Exact(proof))
            throw new InvalidDataException("Invalid live promotion");
        SaveSolution(directory, new(proof.Length / Width, round, -1, 0, 0, "live", 0,
            Array.ConvertAll(proof, x => x / (double)Scale)), proof);
    }

    private static Candidate Inspect(Batch batch, int lane, int rank, int round)
    {
        double[] factors = batch.Factors.AsSpan(lane * rank * Width, rank * Width).ToArray();
        double loss = Loss(factors);
        if (!double.IsFinite(loss) || !double.IsFinite(batch.Losses[lane]) || Math.Abs(loss - batch.Losses[lane]) > 1e-9 * Math.Max(1, loss))
            throw new InvalidOperationException("CPU/CUDA residual mismatch");
        Candidate item = new(rank, round, lane, batch.Masks[lane], batch.Steps[lane], Modes[batch.Families[lane]], loss, factors, batch.Policies[lane]);
        int arm = batch.Arms[lane];
        return Link(item, batch.Parents[lane], arm == 0 ? batch.Operations[lane] ?? item.Mode : ArmNames[arm - 1], arm, batch.Donors[lane]);
    }

    internal static void SeedCampaign(string directory)
    {
        if (Directory.EnumerateFileSystemEntries(directory).Any())
            throw new InvalidOperationException("Choose an empty output directory or use --resume");
        using FileStream file = new(Path.Combine(directory, "run.lock"), FileMode.CreateNew, FileAccess.Write, FileShare.None);
        File.Copy(DefaultSource, Path.Combine(directory, "source.json"));
        Options options = new(20261213, 1024, 256, PortfolioRanks, DefaultSource, Portfolio: true, Explore: true);
        Program.SaveCheckpoint(Path.Combine(directory, "checkpoint.json"), new Checkpoint(options, 0,
            PortfolioRanks.Select(_ => Array.Empty<Candidate>()).ToArray(), 0, PortfolioRanks.Select(_ => new Progress()).ToArray()));
    }

    internal static void Run(string[] args)
    {
        RunArguments request = ParseRunArguments(args);
        string directory = request.Directory;
        Directory.CreateDirectory(directory);
        if (!request.Resume && Directory.EnumerateFileSystemEntries(directory).Any())
            throw new InvalidOperationException("Choose an empty output directory or --resume");
        using FileStream runLock = new(Path.Combine(directory, "run.lock"),
            request.Resume ? FileMode.OpenOrCreate : FileMode.CreateNew, FileAccess.Write, FileShare.None);
        string checkpointPath = Path.Combine(directory, "checkpoint.json");
        string sourceCopy = Path.Combine(directory, "source.json");
        Checkpoint checkpoint = OpenRunCheckpoint(request, checkpointPath, sourceCopy, out bool fallback);
        if (request.Live || checkpoint.Live != null)
            TryLowerBackgroundPriority();
        var run = new SearchRun(request, checkpoint, sourceCopy, fallback);
        run.Execute(checkpoint, checkpointPath);
    }

    // Overlapped multi-core Prime post-processing, CPU polish, and CP-SAT workers starve the CUDA
    // dispatch thread and desktop compositor at Normal OS priority on 32-core Windows workstations.
    internal static bool ShouldLowerBackgroundPriority() =>
        Environment.GetEnvironmentVariable("MATRIX_NORMAL_PRIORITY") is not ("1" or "true" or "TRUE");

    internal static bool TryLowerBackgroundPriority(Process? process = null)
    {
        if (!ShouldLowerBackgroundPriority())
            return false;
        try
        {
            var target = process ?? Process.GetCurrentProcess();
            if (target.PriorityClass is ProcessPriorityClass.Normal or ProcessPriorityClass.AboveNormal or ProcessPriorityClass.High)
                target.PriorityClass = ProcessPriorityClass.BelowNormal;
            if (process == null && Thread.CurrentThread.Priority == ThreadPriority.Normal)
                Thread.CurrentThread.Priority = ThreadPriority.AboveNormal;
            return true;
        }
        catch (Exception e) when (e is Win32Exception or InvalidOperationException or PlatformNotSupportedException or NotSupportedException or ThreadStateException)
        {
            return false;
        }
    }

    internal static void Test(string[] args)
    {
        TestCore();
        double[] source = Load(args.Length > 1 ? args[1] : DefaultSource);
        if (Loss(source) != 0 || Reconstruct(source) == null)
            throw new InvalidOperationException("Bad control");
        double[] damaged = (double[])source.Clone();
        for (int term = 0; term < 48; term++)
            Array.Clear(damaged, term * Width, 16);
        if (Reconstruct(damaged) != null)
            throw new InvalidOperationException("Zero factors were accepted");
        Batch control = new(damaged, [0], [0], new double[1], new int[1]);
        Solve(control, 48, 32);
        Candidate restored = Inspect(control, 0, 48, 0);
        int[]? recovered = Reconstruct(restored.Factors);
        if (restored.Sweep == 0 || recovered == null)
            throw new InvalidOperationException($"CUDA failed rank-48 recovery at loss {restored.Loss}");
        const string directory = "results/rank-gpu-test";
        Directory.CreateDirectory(directory);
        SaveSolution(directory, restored, recovered);
        TestEndurance(source, Path.Combine(directory, "best.json"));
        TestResearch(source);
        TestRepair(source);
        double[] rational = (double[])source.Clone();
        for (int index = 0; index < 16; index++)
        {
            rational[index] /= 3;
            rational[16 + index] *= 3;
        }
        if (Reconstruct(rational) == null)
            throw new InvalidOperationException("Non-dyadic control rejected");
        double[] corrupt = (double[])source.Clone();
        corrupt[0] += .5;
        if (Reconstruct(corrupt) != null)
            throw new InvalidOperationException("Corrupted coefficient was accepted");
        for (int leg = 0; leg < 3; leg++)
        {
            double[] missing = (double[])source.Clone();
            for (int term = 0; term < 48; term++)
                Array.Clear(missing, term * Width + leg * 16, 16);
            if (Complete(missing) == null)
                throw new InvalidOperationException($"Algebraic completion failed for leg {leg}");
        }
        TestPopulation();
        TestStrategies(source);
        TestExploration(source);
        foreach (int rank in Enumerable.Range(34, 15))
        {
            Options options = new(20261213, 16, 32, [rank], null);
            Batch batch = Initialize(options, 0, rank, source, [], new Progress(), [], options.Walks);
            double[] initial = (double[])batch.Factors.Clone();
            Solve(batch, rank, options.Sweeps);
            for (int lane = 0; lane < options.Walks; lane++)
            {
                Candidate result = Inspect(batch, lane, rank, 0);
                double before = Loss(initial.AsSpan(lane * rank * Width, rank * Width));
                if (!(result.Loss < before) || result.Sweep == 0)
                    throw new InvalidOperationException("No optimization progress");
                if (result.Mask == 0)
                    continue;
                double[] projected = (double[])result.Factors.Clone();
                Pair(projected, result.Mask);
                if (!projected.SequenceEqual(result.Factors))
                    throw new InvalidOperationException("Broken orbit symmetry");
            }
        }
        SupportControls();
        Console.WriteLine($"CUDA rank tests passed for 34–48 plus temporary ranks 49–50. Refinement, modular constraints, lifting, crossover, transfer, injection, snapshots, staged fractions, promotion scheduling, migration, archive recovery and allocation checks passed. Rank-48 control recovered (loss {restored.Loss:G5}), corruption rejected.");
    }
}
