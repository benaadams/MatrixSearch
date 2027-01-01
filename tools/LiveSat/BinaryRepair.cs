using System.Diagnostics;
using Google.OrTools.Sat;

internal sealed class BinaryRepair
{
    // The graph owns basis equivalence. Suppress repeated term multisets within
    // this worker even if the scheduler presents the terms in a different order.
    private readonly HashSet<string> inspected = [];
    private readonly HashSet<string> exhausted = [];
    private readonly Dictionary<string, int> dryRequests = [];
    private readonly Queue<string> history = [];

    private void Remember(string key)
    {
        if (!inspected.Add(key))
            return;
        history.Enqueue(key);
        if (history.Count > 1024)
        {
            var oldest = history.Dequeue();
            inspected.Remove(oldest);
            exhausted.Remove(oldest);
            dryRequests.Remove(oldest);
        }
    }

    private static string Key(int[] x)
    {
        ulong[] terms = new ulong[x.Length / 48];
        for (int i = 0; i < x.Length; i++)
            terms[i / 48] |= (ulong)x[i] << (i % 48);
        Array.Sort(terms);
        return Convert.ToBase64String(System.Runtime.InteropServices.MemoryMarshal.AsBytes(terms.AsSpan()));
    }

    internal int[] Search(int[] x, int[] target, int[] residual, Random rng, Stopwatch watch, int budget,
        List<int[]> variants)
    {
        var errors = Enumerable.Range(0, residual.Length).Where(i => residual[i] != 0).ToArray();
        var initial = errors.Length == 0 ? BinaryLift.Analyze(x, target) : null;
        if (initial?.Lift is { } lifted)
            return VerifyLift(lifted);
        var parent = Key(x);
        Remember(parent);
        // A pair exchange alone does not justify another full search of the
        // same parent. Periodically retry the full budget with fresh masks.
        int dry = dryRequests.GetValueOrDefault(parent);
        if (initial != null && dry != 0)
        {
            rng = new Random(rng.Next() ^ dry);
            if (dry % 8 != 0)
                budget = Math.Min(budget, Math.Max(250, budget / (dry == 1 ? 2 : 4)));
        }
        List<(int[] Value, BinaryLift.Analysis Proof, bool Window)> candidates = [];
        int[]? Inspect(int[] y, bool window)
        {
            var key = Key(y);
            if (inspected.Contains(key))
                return null;
            for (int i = 0; i < y.Length; i += 16)
                if (!y.AsSpan(i, 16).Contains(1))
                    return null;
            if (Audit.Check("live", y, 2) != 0)
                throw new InvalidDataException("Invalid binary repair");
            var proof = BinaryLift.Analyze(y, target);
            if (proof.Lift is { } hit)
                return VerifyLift(hit);
            Remember(key);
            candidates.Add((y, proof, window));
            return null;
        }

        // A rank-one sum of pair columns permits a coordinated exchange that
        // reaches across the entire scheme, beyond a local CP window.
        if (initial != null && !exhausted.Contains(parent))
        {
            bool complete = true;
            foreach (var y in Exchanges(x, rng))
            {
                if (watch.ElapsedMilliseconds >= budget / 8 || candidates.Count >= 10)
                {
                    complete = false;
                    break;
                }
                if (Inspect(y, window: false) is { } hit)
                    return hit;
            }
            if (complete)
                exhausted.Add(parent);
        }

        // Independent windows have independent masks and solvers. Only the
        // request thread updates the cache or publishes verified candidates.
        int lanes = LiveRepair.WorkerLimit >= 2 && Environment.ProcessorCount >= 6 && budget >= 300 ? 2 : 1;
        var generators = Enumerable.Range(0, lanes).Select(_ => new Random(rng.Next())).ToArray();
        int[] widths = Enumerable.Repeat(12, lanes).ToArray();
        var results = new (int[]? Value, bool Coupled)[lanes];
        for (int round = 0; round < 256 && watch.ElapsedMilliseconds + 20 < budget; round++)
        {
            Parallel.For(0, lanes, lane =>
            {
                bool alternate = candidates.Count != 0 && (round + lane) % 3 == 2;
                var best = alternate ? candidates.MinBy(c => c.Proof.Failures) : default;
                int[] current = alternate ? best.Value : x;
                int[] certificate = (alternate ? best.Proof : initial)?.Certificate ?? [];
                var random = generators[lane];
                bool coupled = (round + lane) % 3 != 1;
                long deadline = Math.Min(budget, watch.ElapsedMilliseconds +
                    Math.Max(100, coupled ? budget / 2 : budget / 6));
                var (terms, mask) = Select(current, certificate, errors, random, widths[lane]);
                bool[]? fixedLow = null;
                results[lane] = default;
                if (certificate.Length != 0)
                {
                    // Grow only until some low bits survive elimination. The
                    // second lane explores wider supports on the same budget.
                    int expansions = lane == 0 && lanes > 1 ? 4 : 7;
                    for (int pass = 0; !BinaryReduction.CanChange(current, terms, mask, out fixedLow); pass++)
                    {
                        if (pass >= expansions || watch.ElapsedMilliseconds + 20 >= deadline)
                            return;
                        foreach (int t in terms)
                        {
                            int u = certificate[random.Next(certificate.Length)];
                            mask[t + (u >> 8)] = mask[t + 16 + (u >> 4 & 15)] = mask[t + 32 + (u & 15)] = true;
                        }
                    }
                }
                var y = BinaryWindow.Solve(current, target, terms, mask, certificate, coupled, random.Next(),
                    watch, deadline, out var status, fixedLow: fixedLow);
                results[lane] = (y, coupled);
                if (coupled)
                    widths[lane] = status == CpSolverStatus.Unknown ? 8 : Math.Min(12, widths[lane] + 2);
            });
            foreach (var (result, coupled) in results)
            {
                if (result == null)
                    continue;
                if (coupled)
                    return VerifyLift(result);
                if (Inspect(result, window: true) is { } hit)
                    return hit;
            }
        }
        // Retain discoveries from local models and the best global exchange
        // per batch. The remaining exchanges have already had a full lift test.
        variants.AddRange(candidates.Where(c => c.Window).OrderBy(c => c.Proof.Failures)
            .Concat(candidates.Where(c => !c.Window).OrderBy(c => c.Proof.Failures).Take(1))
            .Take(4).Select(c => c.Value));
        if (initial != null && inspected.Contains(parent))
            dryRequests[parent] = candidates.Any(c => c.Window) ? 0 : dry + 1;
        return x;
    }

    private static int[] VerifyLift(int[] y)
    {
        if (y.Any(v => (uint)v > 3) || Audit.Check("live", y, 4) != 0)
            throw new InvalidDataException("Invalid mod-4 witness");
        return y;
    }

    // A certificate annihilates every first derivative. Contract it with
    // one factor to find mixed derivatives where simultaneous edits on the
    // other two legs can change the obstruction or its Jacobian.
    internal static (int[] Terms, bool[] Mask) Select(int[] x, int[] certificate, int[] errors, Random rng, int width)
    {
        int n = x.Length / 48;
        int[] cells = certificate.Length == 0 ? errors : certificate;
        int focus = cells[rng.Next(cells.Length)];
        int[] order = Enumerable.Range(0, n).ToArray();
        rng.Shuffle(order);
        var pairs = new List<(int A, int B)>[n];
        double[] weights = new double[n];
        Span<bool> mixed = stackalloc bool[3 * 256];
        foreach (int i in order)
        {
            int t = 48 * i;
            mixed.Clear();
            foreach (int u in cells)
            {
                int a = u >> 8, b = u >> 4 & 15, c = u & 15;
                if (x[t + 32 + c] != 0)
                    mixed[16 * a + b] ^= true;
                if (x[t + a] != 0)
                    mixed[256 + 16 * b + c] ^= true;
                if (x[t + 16 + b] != 0)
                    mixed[512 + 16 * c + a] ^= true;
            }
            pairs[i] = [];
            for (int j = 0; j < mixed.Length; j++)
                if (mixed[j])
                    pairs[i].Add((t + j / 16, t + (j / 256 + 1) % 3 * 16 + j % 16));
            int match = x[t + (focus >> 8)] + x[t + 16 + (focus >> 4 & 15)] + x[t + 32 + (focus & 15)];
            weights[i] = (1 + Math.Log2(1 + pairs[i].Count) + match) * (0.4 + rng.NextDouble());
        }
        int[] terms = order.OrderByDescending(i => weights[i]).Take(rng.Next(8, width + 1)).Select(i => 48 * i).ToArray();
        bool[] mask = Array.ConvertAll(x, v => v != 0);
        foreach (int t in terms)
        {
            mask[t + (focus >> 8)] = mask[t + 16 + (focus >> 4 & 15)] = mask[t + 32 + (focus & 15)] = true;
            var choices = pairs[t / 48];
            if (choices.Count != 0)
            {
                var (a, b) = choices[rng.Next(choices.Count)];
                mask[a] = mask[b] = true;
            }
        }
        return (terms, mask);
    }

    private static IEnumerable<int[]> Exchanges(int[] x, Random rng)
    {
        int[] order = Enumerable.Range(0, x.Length / 48).Select(i => 48 * i).ToArray();
        rng.Shuffle(order);
        for (int axis = 0; axis < 3; axis++)
        {
            int a = axis * 16, b = (axis + 1) % 3 * 16, c = (axis + 2) % 3 * 16;
            int[] rows = new int[16];
            foreach (int t in order)
            {
                int v = 0;
                for (int j = 0; j < 16; j++)
                    v |= x[t + b + j] << j;
                for (int i = 0; i < 16; i++)
                    if (x[t + a + i] != 0)
                        rows[i] ^= v;
            }
            int pattern = rows.FirstOrDefault(v => v != 0);
            if (pattern == 0 || rows.Any(v => v != 0 && v != pattern))
                continue;
            foreach (int pivot in order)
            {
                int[] y = (int[])x.Clone();
                // Replace M_pivot by sum M_i and XOR C_pivot into each other C_i.
                foreach (int t in order)
                    for (int j = 0; j < 16; j++)
                    {
                        if (t != pivot)
                            y[t + c + j] ^= x[pivot + c + j];
                        else
                        {
                            y[t + a + j] = rows[j] == 0 ? 0 : 1;
                            y[t + b + j] = pattern >> j & 1;
                        }
                    }
                if (order.All(t => y.AsSpan(t + c, 16).Contains(1)))
                    yield return y;
            }
        }
    }
}
