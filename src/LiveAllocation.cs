internal static partial class RankGpu
{
    // One allocation window spans eight seconds of recorded CUDA work.
    // Deficits integrate the share in effect at dispatch, so changing a target
    // never requests a catch-up batch for hours of historical GPU time.
    internal sealed class LiveAllocation : System.Text.Json.Serialization.IJsonOnDeserialized
    {
        private const int ScaledEngine = 6, BoostWindows = 6;
        private const double WindowDurationMs = 8000;
        public double GraphWallMs { get; set; }
        public double GraphKernelMs { get; set; }
        private static readonly double[] Baseline = [15, 11, 1.5, 1.5, .5, 1.5, 5, 31, 18, 15];
        private static readonly double[] Floors = [9, 6, .5, .5, .25, .5, 0, 18, 10, 9];
        // Separate ordinary rank-46 defect pools (engine 1) from multi-rank 40-46
        // joint and block-recruitment repair (engine 9) so joint gains reward joint directly,
        // and trim rank-46-only continuous baselines so FixedMs does not crowd out rank-46 Prime.
        private static readonly double[] LowerBaseline = [0, 2.0, .5, .5, .5, .75, 1.25, 60.5, 10, 24];
        private static readonly double[] LowerFloors = [0, 1.25, .25, .25, .25, .25, 0, 38, 6, 16];
        public int? FirstRound { get; set; }
        public long Windows { get; set; }
        public long ScaledUntilWindow { get; set; }
        public double[] Targets { get; set; } = [.. Baseline];
        public double[] Credit { get; set; } = new double[10];
        public double[] Work { get; set; } = new double[10];
        public double[] Host { get; set; } = new double[10];
        public double[] WindowMs { get; set; } = new double[10];
        public double[] WindowCost { get; set; } = new double[10];
        public double[] Signal { get; set; } = new double[10];
        public double[] Rate { get; set; } = new double[10];
        public double[] LifetimeReward { get; set; } = new double[10];
        public int[] Nontrivial
        {
            get;
            set => field = value.Length == 6 ? [.. value, 4097, 4097] : value;
        } = Enumerable.Repeat(4097, 8).ToArray();
        public long[] TierRecords { get; set; } = new long[10];
        public bool Promoted { get; set; }
        public bool Skip47 { get; set; }
        private bool WalkDisabled => Promoted || Skip47;

        public void Exclude47()
        {
            if (Skip47)
                return;
            Skip47 = true;
            Array.Clear(Credit);
            Rebalance();
        }

        public double[] Assisted { get; set; } = new double[10];
        public long CpuRecords { get; set; }

        void System.Text.Json.Serialization.IJsonOnDeserialized.OnDeserialized()
        {
            // Extend the ledger while preserving partial windows and credits.
            if (Targets.Length >= 7)
            {
                static T[] Grow<T>(T[] a) => a.Length is >= 7 and < 10 ? [.. a, .. new T[10 - a.Length]] : a;
                Targets = Grow(Targets);
                Credit = Grow(Credit);
                Work = Grow(Work);
                Host = Grow(Host);
                WindowMs = Grow(WindowMs);
                WindowCost = Grow(WindowCost);
                Signal = Grow(Signal);
                Rate = Grow(Rate);
                LifetimeReward = Grow(LifetimeReward);
                Assisted = Grow(Assisted);
                TierRecords = Grow(TierRecords);
            }
            // Older checkpoints could owe the walk engine many windows of
            // CPU-only graph work. Discard that deficit, keeping the history.
            if (Credit.Length == Baseline.Length && Credit[0] < -WindowDurationMs)
                Array.Clear(Credit);
            // Cap inherited virtual credit on resume to one allocation window so
            // multi-hour checkpoints never carry hundreds of seconds of stale backlog.
            for (int i = 0; i < Credit.Length; i++)
                Credit[i] = Math.Clamp(Credit[i], -WindowDurationMs, WindowDurationMs);
            if (Targets.Length == Baseline.Length)
                Rebalance();
        }

        public void Attribute(Candidate c, int owner, double gain)
        {
            if (gain < 1e-6)
                return;
            if (owner < 0)
                CpuRecords++;
            if (c.Trace is not { } trace)
                return;
            int mask = Provenance(trace);
            var ancestors = Enumerable.Range(0, Baseline.Length).Where(i => i != owner && (mask & (1 << i)) != 0).ToArray();
            foreach (int i in ancestors)
            {
                double credit = .25 * Math.Min(2, Math.Log(1 + 100 * gain)) / ancestors.Length;
                Assisted[i] += credit;
                Signal[i] += credit;
                LifetimeReward[i] += credit;
            }
        }

        public int Next(bool promoted)
        {
            if (promoted != Promoted)
            {
                Promoted = promoted;
                Array.Clear(Credit);
                Rebalance();
            }
            int first = WalkDisabled ? 1 : 0;
            for (int i = first; i < Baseline.Length; i++)
                if (Work[i] == 0)
                    return i;
            int best = first;
            for (int i = first + 1; i < Baseline.Length; i++)
                if (Credit[i] > Credit[best])
                    best = i;
            return best;
        }

        internal int ReadyAlternative(int blocked = 1)
        {
            int first = WalkDisabled ? 1 : 0;
            int best = -1;
            for (int i = first; i < Baseline.Length; i++)
            {
                if (i == blocked)
                    continue;
                if (best < 0 || Credit[i] > Credit[best])
                    best = i;
            }
            return best >= 0 ? best : 2;
        }

        public void Charge(int engine, double ms, double wall, double reward)
            => Account(engine, ms, wall, reward, false);

        // These tasks run alongside every engine. Their CPU time remains in
        // the throughput ledger but cannot spend the regular walk GPU quota.
        public void ChargeGraph(double ms, double wall, double reward)
        {
            Account(0, ms, wall, reward, true);
            GraphWallMs += wall;
            GraphKernelMs += ms;
        }

        private void Account(int engine, double ms, double wall, double reward, bool graph)
        {
            if (!double.IsFinite(ms + wall + reward) || ms < 0 || wall < 0 || reward < 0)
                throw new InvalidDataException("Invalid allocation sample");
            // Limit CPU preparation charges, retaining the full wall time
            // for throughput estimates and the kernel/wall diagnostics.
            double cost = graph ? ms : engine is 1 or 7 or 8 or 9 && ms > 0 ? Math.Clamp(wall, ms, 1.35 * ms) : Math.Max(wall, ms);
            for (int i = 0; i < Baseline.Length; i++)
                Credit[i] += cost * Targets[i] / 100;
            Credit[engine] -= cost;
            // Cap positive backlog credit on any preparation-limited engine at one target-proportional
            // allocation window (>= 350 ms so sub-window batch jitter is untouched) and redistribute
            // excess proportionally across the remaining active targets so zero-sum conservation is
            // preserved without dragging low-share engines down to a shared negative credit floor.
            if (!graph)
            {
                int first = WalkDisabled ? 1 : 0;
                for (int pass = 0; pass < 2; pass++)
                {
                    for (int b = first; b < Baseline.Length; b++)
                    {
                        if (Targets[b] <= 0)
                            continue;
                        double cap = Math.Max(350.0, WindowDurationMs * Targets[b] / 100.0);
                        if (Credit[b] <= cap)
                            continue;
                        double otherTarget = 0;
                        for (int j = first; j < Baseline.Length; j++)
                            if (j != b && Targets[j] > 0)
                                otherTarget += Targets[j];
                        if (otherTarget <= 0)
                            continue;
                        double excess = Credit[b] - cap;
                        Credit[b] = cap;
                        for (int j = first; j < Baseline.Length; j++)
                            if (j != b && Targets[j] > 0)
                                Credit[j] += excess * Targets[j] / otherTarget;
                    }
                }
            }
            Work[engine] += ms;
            Host[engine] += wall;
            WindowMs[engine] += ms;
            WindowCost[engine] += Math.Max(ms, wall);
            Signal[engine] += reward;
            LifetimeReward[engine] += reward;
            // Scaled.Step pays two units per verified new modulus above q.
            // Neither historical rates nor assisted credit can renew this.
            if (engine == ScaledEngine && reward >= 2)
            {
                ScaledUntilWindow = Windows + BoostWindows;
                Rebalance();
            }
            if (WindowMs.Sum() < WindowDurationMs)
                return;
            for (int i = 0; i < Baseline.Length; i++)
            {
                // Saturate rewards. A flood of small steps must not starve
                // slow routes or acquire credit for solving a different rank.
                double value = 1000 * Signal[i] / Math.Max(250, WindowCost[i]);
                Rate[i] = .65 * Rate[i] + .35 * Math.Min(2, value);
            }
            Windows++;
            Rebalance();
            Array.Clear(WindowMs);
            Array.Clear(WindowCost);
            Array.Clear(Signal);
        }

        private void Rebalance()
        {
            int first = WalkDisabled ? 1 : 0;
            var baseline = Skip47 ? LowerBaseline : Baseline;
            var floors = Skip47 ? LowerFloors : Floors;
            bool boosted = Windows < ScaledUntilWindow;
            Targets[ScaledEngine] = boosted ? 10 : baseline[ScaledEngine];
            double spare = 100 - Targets[ScaledEngine] - floors.Skip(first).Sum();
            double total = 0;
            for (int i = first; i < Baseline.Length; i++)
            {
                if (i == ScaledEngine)
                    continue;
                double share = baseline[i];
                Targets[i] = (share - floors[i]) * (1 + Rate[i]);
                total += Targets[i];
            }
            if (WalkDisabled)
                Targets[0] = 0;
            for (int i = first; i < Baseline.Length; i++)
                if (i != ScaledEngine)
                    Targets[i] = floors[i] + spare * Targets[i] / total;
        }

        public HashSet<ulong> FieldNeighborhoods { get; set; } = [];

        public double Measure(LiveDefect.Population pool)
        {
            int i = 2 * (pool.P switch { 3 => 0, 5 => 1, 101 => 2, 7 => 3, _ => throw new InvalidDataException() }) + 47 - pool.Rank;
            int errors = pool.Archive.Where(e => !e.Demoted).Min(e => (int?)e.Errors) ?? 4097;
            int old = Nontrivial[i];
            Nontrivial[i] = Math.Min(old, errors);
            double bonus = 0;
            if (pool.P == 7 && pool.Rank == 47 && errors <= 6 && FieldNeighborhoods.Count < 256 &&
                pool.Archive.FirstOrDefault(e => e.Trap) is { } anchor)
            {
                foreach (var e in pool.Archive)
                {
                    if (e.Demoted || e.Errors is < 2 or > 6)
                        continue;
                    if (FieldNeighborhoods.Count >= 256)
                        break;
                    if (FieldNeighborhoods.Add(LiveDefect.Neighborhood(anchor, e)))
                        bonus = .1;
                }
            }
            if (old == 4097 || errors >= old)
                return bonus;
            return bonus + 1 + Math.Log((1.0 + old) / (1 + errors));
        }

        public object Summary(string[] engines) => new
        {
            FirstRound,
            Windows,
            ScaledUntilWindow,
            CpuRecords,
            Promoted,
            Skip47,
            Nontrivial,
            GraphWallMs,
            GraphKernelMs,
            fieldNeighborhoods = FieldNeighborhoods.Count,
            engines = engines.Select((name, i) => new
            {
                name,
                targetPercent = Targets[i],
                actualPercent = 100 * Work[i] / Math.Max(1e-9, Work.Sum()),
                wallPercent = 100 * Host[i] / Math.Max(1e-9, Host.Sum()),
                assisted = Assisted[i],
                kernelMs = Work[i],
                wallMs = Host[i],
                reward = LifetimeReward[i],
                rate = Rate[i],
                tierRecords = TierRecords[i]
            })
        };
    }
}
