using System.Diagnostics;
using System.IO.Pipes;
using System.Text.Json;

static void Require(bool ok, string message)
{
    if (!ok)
        throw new InvalidDataException(message);
}

static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "fixtures", name);

static int[] Ternary() => File.ReadAllText(Fixture("F3Two.txt")).Trim().Select(c => c - '0').ToArray();

static int[] BinarySeed(int index)
{
    using var input = File.OpenRead(Fixture("binary47.json"));
    using var data = JsonDocument.Parse(input);
    var x = data.RootElement.GetProperty("seeds")[index].Deserialize<int[]>()!;
    Require(x.Length == 47 * 48 && !x.AsSpan().ContainsAnyExceptInRange(0, 1) &&
        RankBinary.Exact(x, 4) && !RankBinary.Liftable(x, 4, out _, out _), $"Invalid binary seed {index}");
    return x;
}

static int[] Sparse(int p)
{
    var x = new int[2256];
    for (int t = 0; t < 47; t++)
    {
        int i = t / 16, j = t / 4 % 4, k = t % 4;
        x[t * 48 + i * 4 + j] = p - 1;
        x[t * 48 + 16 + j * 4 + k] = x[t * 48 + 32 + k * 4 + i] = 1;
    }
    return x;
}

// The timeout and disposal controls use this executable as a separate worker.
if (args is ["--worker"])
{
    using var input = new BinaryReader(Console.OpenStandardInput());
    input.ReadInt32();
    int seed = input.ReadInt32();
    if (seed < 0)
    {
        // Signal the test only after receiving the entire repair request. Leave
        // its reply pending until the client closes the pipe or kills the worker.
        input.ReadInt32();
        input.BaseStream.ReadExactly(new byte[47 * 48]);
        using var ready = new NamedPipeClientStream(".", Hosts.ReadyPipe(-seed), PipeDirection.Out);
        ready.Connect(5000);
        input.BaseStream.ReadByte();
    }
    else if (seed == 0)
        Thread.Sleep(10000);
    else if (seed == 1)
        Console.OpenStandardOutput().Write([.. Enumerable.Repeat((byte)3, 2256), 0]);
    else
        Console.OpenStandardOutput().Write([.. new byte[2256], 1, .. Enumerable.Repeat((byte)1, 2256)]);
    return;
}

foreach (var (cores, workerOverride, expected) in new (int, string?, int)[]
{
    (1, null, 1), (8, null, 1), (16, null, 1), (24, null, 1), (32, null, 2), (48, null, 3), (64, null, 4),
    (16, "1", 1), (16, "4", 4), (2, "4", 2), (32, "0", 2), (32, "5", 2), (32, "invalid", 2)
})
    Require(LiveRepair.ComputeWorkerLimit(cores, workerOverride) == expected, $"Worker budget for {cores} CPUs with override '{workerOverride}'");

using var client = new LiveSatClient(args is ["timeout"] ? Hosts.Checks : Hosts.Worker);
if (args is ["reduction", string reductionPath])
{
    ReductionControls.Run(reductionPath);
    return;
}
if (args is ["batch", string batchPath, string batchLimit])
{
    Portfolio.Batch(batchPath, int.Parse(batchLimit));
    return;
}
if (args is ["portfolio", string portfolioPath, string limit, string repeats])
{
    Portfolio.Compare(portfolioPath, int.Parse(limit), int.Parse(repeats));
    return;
}
if (args is ["parallel"])
{
    var tasks = new[] { 2, 3, 5, 7 }.Select(p => Task.Run(() =>
    {
        using var solver = new LiveSatClient(Hosts.Worker);
        int[] x = p == 2 ? BinarySeed(0) : Sparse(p);
        HashSet<string> seen = [];
        int pid = -1;
        for (int j = 0; j < 2; j++)
        {
            int[] y = solver.Repair(x, p, 72, 1500);
            if (p == 2)
                Require(x.SequenceEqual(y) || Audit.Check("live", y, 4) == 0, "Parallel lift");
            else
                Require(Audit.Check("live", y, p) < Audit.Check("live", x, p), "Parallel repair");
            foreach (var v in solver.TakeBinaryVariants())
                Require(p == 2 && seen.Add(string.Join(',', RankBinary.Pack(v).Order()))
                    && RankBinary.Exact(v, 4) && !RankBinary.Liftable(v, 4, out _, out _), "Duplicate or invalid variant");
            if (j == 0)
                pid = solver.WorkerId;
            else
                Require(pid == solver.WorkerId, "Lost persistent worker");
        }
        if (p == 2)
            Require(seen.Count > 0, "No alternative parents");
        TimeSpan cpu = solver.CpuTime;
        solver.Dispose();
        Require(cpu > TimeSpan.Zero && solver.CpuTime >= cpu, "Lost SAT process CPU time after exit");
        Console.WriteLine($"Concurrent F{p} requests passed, distinct variants={seen.Count}");
        return pid;
    })).ToArray();
    Require(Task.WhenAll(tasks).GetAwaiter().GetResult().Distinct().Count() == tasks.Length, "Shared worker");
    return;
}
if (args is ["binary", string path, string milliseconds])
{
    Snapshot.Binary(client, path, int.Parse(milliseconds));
    return;
}
if (args is ["snapshot", string checkpoint, string count, string budget])
{
    Snapshot.Run(client, checkpoint, int.Parse(count), int.Parse(budget));
    return;
}
if (args is ["windows"])
{
    WindowControls.Run();
    return;
}
if (args is ["diversity", string file])
{
    Snapshot.Diversity(client, file);
    return;
}
if (args is ["timeout"])
{
    // Simulate a trace session that only resumes the parent. Each replacement
    // worker must still reach its pipe and send the expected malformed reply.
    Environment.SetEnvironmentVariable("DOTNET_DiagnosticPorts", $"matrix-test-{Environment.ProcessId}.socket,suspend,connect");
    var timer = Stopwatch.StartNew();
    var pending = Task.Run(() => client.Repair(Ternary(), 3, 0, 100));
    Require(SpinWait.SpinUntil(() => client.WorkerId > 0, 1000), "Missing timeout worker");
    using var child = Process.GetProcessById(client.WorkerId);
    try
    {
        pending.GetAwaiter().GetResult();
        throw new Exception("Missing timeout");
    }
    catch (TimeoutException)
    {
        Require(timer.ElapsedMilliseconds < 4000 && client.WorkerId == -1 && child.HasExited, "Timeout cleanup");
        Console.WriteLine($"Timeout and cleanup in {timer.ElapsedMilliseconds} ms");
    }
    try
    {
        client.Repair(new int[2256], 2, 1, 100);
        throw new Exception("Accepted an invalid lift");
    }
    catch (IOException e) when (e.Message.Contains("invalid repair"))
    {
        Console.WriteLine("Rejected invalid mod-4 witness after restart");
    }
    try
    {
        client.Repair(new int[2256], 2, 2, 100);
        throw new Exception("Accepted a false graph variant");
    }
    catch (IOException e) when (e.Message.Contains("invalid binary variant"))
    {
        Require(client.TakeBinaryVariants().Length == 0, "Stale graph variant");
        Console.WriteLine("Rejected forged binary graph variant");
    }
    return;
}
if (args is ["parent"])
{
    client.Repair(Ternary(), 3, 1, 5);
    Console.WriteLine(client.WorkerId);
    // Windows closes the job object even during a solve. Unix signals EOF
    // to an idle worker when the parent exits and its pipe descriptors close.
    if (OperatingSystem.IsWindows())
        client.Repair(Ternary(), 3, 2, 30000);
    // Also bound the lifetime of this helper if the test runner is interrupted.
    Thread.Sleep(10000);
    return;
}

// A nontrivial positive lift with free variables, overlapping products and
// high bits outside the binary support. Check all cells independently.
static int[] Tensor(int[] x)
{
    int[] sum = new int[4096];
    for (int t = 0; t < x.Length; t += 48)
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
                for (int c = 0; c < 16; c++)
                    sum[(a * 16 + b) * 16 + c] += x[t + a] * x[t + 16 + b] * x[t + 32 + c];
    return Array.ConvertAll(sum, v => v % 4);
}
var rng = new Random(213);
int[] witness = Enumerable.Range(0, 48 * 7).Select(_ => rng.Next(4)).ToArray();
int[] target = Tensor(witness);
var lift = BinaryLift.Solve(Array.ConvertAll(witness, v => v & 1), target, out _);
Require(lift != null && Tensor(lift).SequenceEqual(target) && lift.Zip(witness).All(v => (v.First ^ v.Second) % 2 == 0),
    "Positive lift");
int[] binary = BinarySeed(0);
int[] product = new int[4096];
for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++)
            product[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = 1;
Require(BinaryLift.Solve(binary, product, out int conflict) == null && conflict >= 0, "Missed obstruction");
Console.WriteLine("Positive and obstructed lift controls passed");

int Check(int[] x, int p, int seed, int budget)
{
    int[] copy = (int[])x.Clone();
    var timer = Stopwatch.StartNew();
    int[] y = client.Repair(x, p, seed, budget);
    int before = Audit.Check("live", x, p), after = Audit.Check("live", y, p);
    Console.WriteLine($"F{p} pid={client.WorkerId} errors={before}->{after} budget={budget} ms elapsed={timer.ElapsedMilliseconds} ms");
    Require(x.SequenceEqual(copy) && y.Length == 2256 && y.All(v => v >= 0 && v < (p == 2 ? 4 : p)), "Domain");
    if (p == 2)
        Require(x.SequenceEqual(y) || Audit.Check("live", y, 4) == 0, "Unverified lift");
    else
        Require(after <= before, "Regression");
    return before - after;
}

Check(binary, 2, 17, 1200);
{
    // Verify LiveRepair compound screen gating and odd-width (17 -> 21 -> 24) escalation clamp:
    int[] x44 = Sparse(7)[..(44 * 48)];
    int[] res44 = RankGpu.FieldResidual(x44, 7);
    int[] err44 = Enumerable.Range(0, 4096).Where(u => res44[u] != 0).ToArray();
    var widenWatch = Stopwatch.StartNew();
    var widenRng = new Random(2026);

    // 1. Odd starting width 17 where 17 and 21 are dead must clamp next width to 24 and adopt width 24:
    var patch17 = LiveRepair.Window(x44, res44, 7, err44[0], err44, 17, widenRng, -1, useQuotient: false);
    Require(patch17.Terms.Length == 17, $"Expected 17-term patch, got {patch17.Terms.Length}");
    var widened = LiveRepair.ScreenAndEscalateOddWindow(
        x44, res44, 7, score: 20, err44[0], err44, patch17,
        useQuotient: true, remaining: 1200, widenWatch, deadline: 1500, widenRng,
        screenOverride: cand => cand.Terms.Length < 24);
    Require(widened.Patch.Terms.Length == 24, $"Expected width-24 escape from 17->21->24, got {widened.Patch.Terms.Length}");
    Require(widened.ScreenCalls == 2, $"Expected 2 screen calls (17 and 21, skipping redundant 24), got {widened.ScreenCalls}");

    // 2. Width 24 (> 13, >= maxW) and low-budget width 16 (remaining < 450) must perform zero compound screens:
    var patch24 = LiveRepair.Window(x44, res44, 7, err44[0], err44, 24, widenRng, -1, useQuotient: false);
    var atMax = LiveRepair.ScreenAndEscalateOddWindow(
        x44, res44, 7, score: 20, err44[0], err44, patch24,
        useQuotient: true, remaining: 1200, widenWatch, deadline: 1500, widenRng);
    Require(atMax.ScreenCalls == 0, $"Expected 0 screen calls at width 24, got {atMax.ScreenCalls}");

    var patch16 = LiveRepair.Window(x44, res44, 7, err44[0], err44, 16, widenRng, -1, useQuotient: false);
    var lowRem = LiveRepair.ScreenAndEscalateOddWindow(
        x44, res44, 7, score: 20, err44[0], err44, patch16,
        useQuotient: true, remaining: 100, widenWatch, deadline: 150, widenRng);
    Require(lowRem.ScreenCalls == 0, $"Expected 0 screen calls when widening/Tucker cannot run, got {lowRem.ScreenCalls}");

    // 3. Isolated single-block R46 F11 Split parent rejects excluded 13-product (5+4) windows,
    //    samples diverse width-14 grouped windows without replacement across 200 seeds (including
    //    request seeds 22 and 97 without second-screen rejection), and enters branching CP-SAT
    //    search within the production 650 ms / 2-worker budget:
    string splitFixture = Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "fixtures", "checks", "nonlinear-controls.json");
    if (File.Exists(splitFixture))
    {
        using var splitDoc = JsonDocument.Parse(File.ReadAllBytes(splitFixture));
        int[] split46 = splitDoc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray()
            .Single(l => l.GetProperty("Rank").GetInt32() == 46 && l.GetProperty("P").GetInt32() == 11)
            .GetProperty("FeasibleBest").Deserialize<int[]>()!;
        int[] splitRes = LiveRepair.Residual(split46, 11);
        int[] dead54Offsets = new[] { 0, 1, 2, 3, 4, 6, 8, 10, 12, 22, 29, 40, 41 }.Select(t => 48 * t).ToArray();
        Require(LiveRepair.IsWindowCompoundDead(split46, splitRes, 11, dead54Offsets, 7),
            "Expected 13-product 5+4 Split window to be excluded by exterior-rank screen");

        ulong splitCorePool = ((1UL << 46) - 1) ^ ((1UL << 22) | (1UL << 29) | (1UL << 40) | (1UL << 41));
        Require(LiveRepair.IsCertifiedF11Split46Core(split46, 11, splitCorePool, 169),
            "Expected Split46 fixture to match certified 42-product F11 core fingerprint");
        int[] rescaledPermuted = (int[])split46.Clone();
        for (int i = 0; i < 48; i++)
            (rescaledPermuted[i], rescaledPermuted[48 + i]) = (rescaledPermuted[48 + i], rescaledPermuted[i]);
        for (int i = 0; i < 16; i++)
        {
            rescaledPermuted[i] = rescaledPermuted[i] * 3 % 11;
            rescaledPermuted[16 + i] = rescaledPermuted[16 + i] * 5 % 11;
            rescaledPermuted[32 + i] = rescaledPermuted[32 + i] * 3 % 11; // 3 * 5 * 3 = 45 ≡ 1 (mod 11)
        }
        Require(LiveRepair.IsCertifiedF11Split46Core(rescaledPermuted, 11, splitCorePool, 169),
            "Expected permuted and factor-rescaled Split46 core to preserve certified fingerprint");
        rescaledPermuted[0] = (rescaledPermuted[0] + 1) % 11;
        Require(!LiveRepair.IsCertifiedF11Split46Core(rescaledPermuted, 11, splitCorePool, 169),
            "Expected modified core product to reject certified Split46 core fingerprint");

        var distinctWindows = new HashSet<string>(200);
        int width14Count = 0;
        for (int reqSeed = 0; reqSeed < 200; reqSeed++)
        {
            int groupedSeed = new Random(reqSeed).Next();
            Require(LiveRepair.TrySelectIsolatedGroupedTerms(split46, splitRes, 11, groupedSeed, out int[] groupedTerms) &&
                groupedTerms.Length is >= 14 and <= 16 &&
                new[] { 22 * 48, 29 * 48, 40 * 48, 41 * 48 }.All(groupedTerms.Contains) &&
                !LiveRepair.IsWindowCompoundDead(split46, splitRes, 11, groupedTerms, groupedSeed) &&
                (groupedTerms.Length > 14 || !LiveRepair.HasTwoLegProjectedOffBlockDrop(split46, splitRes, 11, groupedTerms)),
                $"Expected surviving drop-free grouped Tucker window on request seed {reqSeed}");
            if (groupedTerms.Length == 14)
                width14Count++;
            distinctWindows.Add(string.Join(',', groupedTerms));
        }
        Require(width14Count == 200, $"Expected 200/200 width-14 selections on Split46, got {width14Count}");
        Require(distinctWindows.Count >= 140,
            $"Expected >= 140 distinct width-14 grouped windows across 200 seeds, got {distinctWindows.Count}");

        foreach (int probeSeed in new[] { 0, 1, 2, 3, 7, 22, 97 })
        {
            int groupedSeed = probeSeed <= 3 ? probeSeed : new Random(probeSeed).Next();
            Require(LiveRepair.TrySelectIsolatedGroupedTerms(split46, splitRes, 11, groupedSeed, out int[] terms),
                $"Expected grouped window for seed {probeSeed}");
            var tuckerWatch = Stopwatch.StartNew();
            _ = LiveRepair.SolveTuckerCompressed(split46, splitRes, 11, terms, groupedSeed, tuckerWatch, 650, 2,
                out var tuckerStats, skipCompoundScreen: false);
            Require(tuckerStats.EnteredSolver && tuckerStats.TunedPresolve && tuckerStats.Branches > 0 && tuckerStats.SolverWallMs > 0,
                $"Expected wider Tucker CP-SAT to enter branching search within 650 ms on seed {probeSeed}, got branches={tuckerStats.Branches}, wall={tuckerStats.SolverWallMs:F1} ms");
        }
    }
}
int pid = client.WorkerId;
binary[0] ^= 1;
Check(binary, 2, 18, 600);
Check(BinarySeed(1), 2, 19, 3000);
foreach (int p in new[] { 3, 5, 7 }) Require(Check(Sparse(p), p, 42, 1500) > 0, "No planted repair");
Require(Check(Ternary(), 3, 73, 2200) > 0, "Missing basis repair");
const string savedParent = "results/discovery-audit/Gpu/confirm/search-5-47-False.json";
if (File.Exists(savedParent))
{
    using var data = JsonDocument.Parse(File.ReadAllText(savedParent));
    Check(data.RootElement.GetProperty("parents")[0].Deserialize<int[]>()!, 5, 76, 2200);
}
Require(pid == client.WorkerId, "Child was not reused");
using (var child = Process.GetProcessById(pid))
{
    child.Kill();
    Require(child.WaitForExit(2000), "Failed to simulate worker crash");
}
Check(Ternary(), 3, 74, 20);
Require(pid != client.WorkerId, "Worker did not restart");
using (var child = Process.GetProcessById(client.WorkerId))
{
    client.Dispose();
    Require(child.WaitForExit(2000), "Dispose left idle worker running");
}
using (var ready = new NamedPipeServerStream(Hosts.ReadyPipe(Environment.ProcessId), PipeDirection.In,
    1, PipeTransmissionMode.Byte, PipeOptions.Asynchronous))
using (var blocked = new LiveSatClient(Hosts.Checks))
{
    var active = Task.Run(() => blocked.Repair(Ternary(), 3, -Environment.ProcessId, 30000));
    ready.WaitForConnectionAsync().WaitAsync(TimeSpan.FromSeconds(10)).GetAwaiter().GetResult();
    using var child = Process.GetProcessById(blocked.WorkerId);
    Require(!active.IsCompleted, "Repair finished before disposal");
    blocked.Dispose();
    try
    {
        active.WaitAsync(TimeSpan.FromSeconds(3)).GetAwaiter().GetResult();
        throw new InvalidOperationException("Interrupted repair returned a result");
    }
    catch (IOException e) when (e.InnerException is IOException or ObjectDisposedException) { }
    Require(blocked.WorkerId == -1 && child.WaitForExit(2000), "Dispose left busy worker running");
}
using (var parent = Process.Start(new ProcessStartInfo(Hosts.Checks, "parent")
{ UseShellExecute = false, CreateNoWindow = true, RedirectStandardOutput = true })!)
{
    try
    {
        var output = parent.StandardOutput.ReadLineAsync().WaitAsync(TimeSpan.FromSeconds(5)).GetAwaiter().GetResult();
        if (!int.TryParse(output, out int id))
            throw new InvalidDataException("Missing worker process ID");
        using var child = Process.GetProcessById(id);
        Thread.Sleep(200);
        parent.Kill();
        Require(parent.WaitForExit(2000) && child.WaitForExit(2000), "Orphaned worker");
    }
    finally
    {
        if (!parent.HasExited)
            parent.Kill();
    }
}
Console.WriteLine("Reuse, restart, concurrent disposal and abrupt parent exit passed");

internal static class Hosts
{
    internal static string Checks => Executable("ChecksSat");
    internal static string Worker => Executable("LiveSat");
    internal static string ReadyPipe(int processId) => $"checks-sat-ready-{processId}";

    private static string Executable(string name) =>
        Path.Combine(AppContext.BaseDirectory, OperatingSystem.IsWindows() ? name + ".exe" : name);
}
