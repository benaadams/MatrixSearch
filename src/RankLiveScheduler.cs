using System.Diagnostics;

internal static partial class RankGpu
{
    // Walk, defect, polish, orbit, als, complex, scaled, prime, signed, joint.
    internal const int EngineCount = 10;

    internal static readonly string[] OrbitLayouts = ["SkewS3","Split","Cycle","Skew","SplitS3",
        "C5","C15","D5","A4","S4","Q8","D4","Z2^3"];

    internal static string OrbitLabel(long visit, int rank)
    {
        int group = (int)(visit % OrbitLayouts.Length);
        string suffix = visit / OrbitLayouts.Length % 2 == 0 ? "" : "Alt";
        return $"{OrbitLayouts[group]}{suffix}-{rank}";
    }

    internal sealed partial class LiveState
    {
        private static readonly string[] Engines = ["walk", "defect", "polish", "orbit", "als", "complex", "scaled", "prime", "signed", "joint"];
        public LiveScaled Scaled { get; set; } = new();
        // Keep a second donor at each cap outside the known Lab trace
        // profile. This is a scheduling heuristic, never a rejection test.
        public Candidate?[] Alternate { get; set; } = new Candidate?[Caps.Length];
        public bool ClusterBaseline { get; set; }
        public bool PencilBaseline { get; set; }
        public bool CoupledBaseline { get; set; }
        public long LabRecords { get; set; }
        public long AlternateRecords { get; set; }
        public LiveAllocation Allocation { get; set; } = new();
        internal bool Skip47 => Allocation.Skip47;

        // Staged work and these settings are worker-local. A resume reads both scales again.
        private (int Prime, int Joint) trialScales = (1, 1);
        private long primeTrialsRun;
        internal int PrimeTrials => 2048 * trialScales.Prime;
        internal int JointTrials => 4096 * trialScales.Joint;

        internal void ConfigureFieldTrials(string? shared, string? prime = null, string? joint = null)
        {
            if (!Skip47)
                return;

            static int? Scale(string? value, string name) => value?.Trim() switch
            {
                null or "" => null,
                "1" => 1,
                "2" => 2,
                "4" => 4,
                _ => throw new ArgumentException($"{name} must be 1, 2 or 4")
            };

            int? common = Scale(shared, "MATRIX_LOWER_TRIAL_SCALE");
            trialScales = (
                Scale(prime, "MATRIX_LOWER_PRIME_TRIAL_SCALE") ?? common ?? 1,
                Scale(joint, "MATRIX_LOWER_JOINT_TRIAL_SCALE") ?? common ?? 2);
        }

        internal static readonly int[] Caps = [.. NormLimits, 4096];
        public int? ScheduleRound { get; set; }
        public double[] Device { get; set; } = new double[20];
        public double[] Wall { get; set; } = new double[10];
        public long[] Batches { get; set; } = new long[20];
        public long[] Repairs { get; set => field = UpgradeRepairs(value); } = new long[4];
        public int[] RepairBest { get; set => field = value.Length == 3 ? [.. value, 4097] : value; } = [4097, 4097, 4097, 4097];
        public long RepairRequests { get; set; }
        public long Mod4Obstructed { get; set; }
        public int[] LaneAges { get; set; } = new int[10];
        public long[] Restarts { get; set; } = new long[2];
        public long[] ComplexGauges { get; set; } = new long[2];
        public long NormRejects { get; set; }
        public long[] ModularVisits { get; set; } = new long[2];
        public LiveModularOrbit Modular { get; set; } = new();
        public Candidate?[] Leaders { get; set; } = new Candidate?[2 * Caps.Length];
        public Candidate[][] Recent { get; set; } = [[], []];
        public long[] BoundedWins { get; set; } = new long[2];

        internal void UpgradeScheduler()
        {
            int n = Wall.Length;
            if (n is < 5 or > 10 || Device.Length != 2 * n || Batches.Length != 2 * n || Allocation.Targets.Length != (n >= 7 ? 10 : n))
                throw new InvalidDataException("Inconsistent live allocation dimensions");
            if (n < 10)
            {
                Device = [.. Device, .. new double[20 - 2 * n]];
                Batches = [.. Batches, .. new long[20 - 2 * n]];
                Wall = [.. Wall, .. new double[10 - n]];
                if (n < 7)
                {
                    bool skip = Skip47;
                    Allocation = new();
                    if (skip)
                        Allocation.Exclude47();
                }
            }
            Defect.LowerRankRotation = Skip47;
            Defect.LowerGpu = Skip47 ? LowerGpu : null;
            InitializePrimes();
            InitializeLoops();
            if (Skip47)
                return;
            Defect.ImportPartial();
            for (int i = 0; i < Alternate.Length; i++)
                if (Alternate[i] is { } c && LabProfile(c, NormRatio(c.Factors)))
                    Alternate[i] = null;
        }

        private void InitializeSchedule(Candidate[][] population, int round)
        {
            if (Border.Length == 2 && BorderTrials.Length == 2)
            {
                Border = [.. Border, null, null, null, null];
                BorderTrials = [.. BorderTrials, 0, 0, 0, 0];
            }
            if (!Skip47)
            {
                Walk.InitializeGraph();
                Walk.Graph.Open(directory);
                Walk.Graph.Import(directory);
            }
            UpgradeScheduler();
            if (!CoupledBaseline || !ClusterBaseline || !PencilBaseline)
            {
                PencilBaseline = true;
                Allocation.FieldNeighborhoods.Clear();
                ClusterBaseline = true;
                // Older minima could include reversible one-product edits.
                Array.Fill(Allocation.Nontrivial, 4097);
                foreach (var pool in Defect.Pools)
                    Allocation.Measure(pool);
                CoupledBaseline = true;
            }
            if (Allocation.FirstRound == null)
            {
                Allocation.FirstRound = round;
                if (RepairBest[2] != 0)
                    RepairBest[2] = 4097;
            }
            if (ScheduleRound == null)
            {
                ScheduleRound = round;
                Streams.Clear();
                RankBest = [double.MaxValue, double.MaxValue];
                Records = [0, 0];
            }
            if (Leaders.Length != Caps.Length * 2)
            {
                var saved = Leaders.OfType<Candidate>().ToArray();
                Leaders = new Candidate?[2 * Caps.Length];
                for (int i = Skip47 ? 1 : 0; i < 2; i++)
                    Remember(i, saved.Where(c => c.Rank == 47 - i));
            }
            for (int slot = Skip47 ? 1 : 0; slot < 2; slot++)
                Remember(slot, population[slot]);
        }

        private int Engine(int? solved) => Allocation.Next(solved == 47);

        private long primeStageSeq;
        private long signedStageSeq;

        private static int Prime(long step) => (step % 5) switch { 0 => 3, 1 => 5, 3 => 101, _ => 7 };
        private static int ProposalSeed(int campaignSeed, int slot, long projection) =>
            unchecked(campaignSeed + slot * 1000000007 + (int)projection * 1640531527) & int.MaxValue;
        private static int JointBatchSeed(int campaignSeed, int slot, long jointBatchIndex) =>
            unchecked(campaignSeed + slot * 1000000007 + (int)jointBatchIndex * 1640531527 + 0x3c6ef372) & int.MaxValue;
        private readonly long[] jointStageSeq = new long[2];
        internal int NextJointStageSeed(int campaignSeed, int slot)
        {
            long idx = Math.Max(Batches[18 + slot], jointStageSeq[slot]);
            jointStageSeq[slot] = idx + 1;
            return JointBatchSeed(campaignSeed, slot, idx);
        }
        private int NextPrimeStageSeed(int campaignSeed, int slot) =>
            unchecked(campaignSeed + slot * 1000000007 + (int)(primeStageSeq++) * 1640531527 + 0x27d4eb2f) & int.MaxValue;
        private int NextSignedStageSeed(int campaignSeed) =>
            unchecked(campaignSeed + (int)(signedStageSeq++) * 1640531527 + 0x517cc1b7) & int.MaxValue;

        private void PrefetchJoint(int campaignSeed, int? verified, int inFlightSlot = -1)
        {
            _ = inFlightSlot;
            bool lowerOnly = Skip47 || verified == 47;
            int depth = lowerOnly ? 5 : 2;
            for (int s = lowerOnly ? 1 : 0; s < 2; s++)
            {
                int maxCap = Math.Max(1, depth);
                while (Defect.StagedJointCount(s) < maxCap)
                {
                    int prev = Defect.StagedJointCount(s);
                    Defect.StageJointBatch(s, 47 - s, NextJointStageSeed(campaignSeed, s),
                        6, JointTrials, PrimeLanes, maxDepth: maxCap);
                    if (Defect.StagedJointCount(s) <= prev)
                        break;
                }
            }
        }

        private void PrefetchFieldEngines(int campaignSeed, int? verified)
        {
            bool lowerOnly = Skip47 || verified == 47;
            int primeDepth = lowerOnly ? 2 : 1;
            for (int s = lowerOnly ? 1 : 0; s < 2; s++)
            {
                while (stagedPrime[s].Count < primeDepth && PrimeLanes.Count > 0)
                    StagePrimeBatch(s, 47 - s, NextPrimeStageSeed(campaignSeed, s), 16, PrimeTrials, maxDepth: primeDepth);
            }
            if (stagedSigned == null)
                StageSignedBatch(NextSignedStageSeed(campaignSeed), 6, 4096, 4096);
            PrefetchJoint(campaignSeed, verified);
        }

        private void PrefetchDefect(int campaignSeed, int? verified)
        {
            for (int offset = 0; offset < 2; offset++)
                for (int i = Skip47 || verified == 47 ? 1 : 0; i < 2; i++)
                {
                    long next = Projections[i] + offset;
                    Defect.StageBatch(2 * i + (int)(next & 1), Prime(next), 47 - i, ProposalSeed(campaignSeed, i, next), 8192);
                }
            PrefetchFieldEngines(campaignSeed, verified);
        }

        public int NextSlot(int? solved)
        {
            if (Skip47 || solved == 47)
                return 1;
            int i = 2 * Engine(solved);
            return Device[i] * 2 <= Device[i + 1] * 3 ? 0 : 1;
        }

        // Deferring a batch must not advance its proposal counter or change
        // the population slot chosen by NextSlot. Bill the engine we dispatch.
        private int ReadyEngine(int slot, int campaignSeed, int? verified)
        {
            int engine = Engine(verified);
            if (engine == 9)
            {
                PrefetchJoint(campaignSeed, verified);
                return Defect.JointPreparing(slot) ? Allocation.ReadyAlternative(9) : 9;
            }
            if (engine != 1)
                return engine;

            PrefetchDefect(campaignSeed, verified);
            long step = Projections[slot];
            bool preparing = Defect.Preparing(Prime(step), 47 - slot, 8192, 2 * slot + (int)(step & 1),
                ProposalSeed(campaignSeed, slot, step));
            return preparing ? Allocation.ReadyAlternative(1) : engine;
        }

        private double GraphStep(int round)
        {
            double circuitMs = 0;
            var wide = Walk.Graph.WideTick(round, false, Walk.Pending);
            var beam = Walk.Graph.BeamTick(round, false, Walk.Pending);
            wide.Wall += beam.Wall;
            wide.Reward += beam.Reward;
            if (wide.Wall > 0 || wide.Ms > 0)
            {
                circuitMs = wide.Ms;
                Device[0] += wide.Ms;
                Wall[0] += wide.Wall;
                WalkMs += wide.Wall;
                Allocation.ChargeGraph(wide.Ms, wide.Wall, wide.Reward);
            }
            long bridges = Walk.Graph.Connections;
            Walk.Graph.Survey(round, false, Walk.Pending);
            if (Walk.Graph.Connections > bridges)
            {
                Allocation.Signal[0] += 1;
                Allocation.LifetimeReward[0] += 1;
            }
            return circuitMs;
        }

        internal bool SimulateCpuOnlyDispatchForTest { get; set; }

        public (int[]? Proof, double DeviceMs) Round(int slot, int round, Options settings, Progress h,
            Candidate[] population, List<Candidate> fresh, int? verified)
        {
            if (Skip47 && slot != 1)
                throw new InvalidOperationException("Rank 47 is disabled");
            int rank = 47 - slot;
            int targetCeiling = verified ?? 48;
            int seed = unchecked(settings.Seed + round * 1640531527) & int.MaxValue;
            long roundStart = Phases.Mark();
            int engine = ReadyEngine(slot, settings.Seed, verified);
            int index = 2 * engine + slot;
            Phases.Current = engine;
            Phases.Add(Phases.Plan, roundStart);
            Visits[slot]++;
            double circuitMs = !Skip47 && verified == null && (engine == 0 || (round & 63) == 0)
                ? GraphStep(round) : 0;
            double preJointPrimeHostMs = engine == 9 && !DisableJointOverlap
                ? CollectReadyPrimeForJoint(targetCeiling) : 0;
            var hit = Collect(slot, round, fresh, false, ceiling: targetCeiling);
            if (hit != null)
            {
                Phases.Step(engine, roundStart, preJointPrimeHostMs);
                return (hit, circuitMs);
            }
            // Credit only results produced by this engine. Concurrent QR, gauge
            // and schedule completions use the same leaders but a separate ledger.
            double previousBest = RankBest[slot];
            Remember(slot, fresh);
            int first = fresh.Count;
            double reward = 0;
            long lifts = Lifts;
            Candidate[] parents = engine is 2 or 4 or 5 || refine[slot] == null || recovery[slot] == null || explore[slot] == null ?
                Parents(slot, population) : [];
            Launch(slot, seed, parents, Skip47 || verified == 47 || slot == 0, Skip47 || verified == 47);
            var watch = Stopwatch.StartNew();
            double ms;
            double extraPrimeMs = 0, extraPrimeHostMs = 0;
            bool jointBatch = false;
            if (SimulateCpuOnlyDispatchForTest)
            {
                ms = 1.0;
            }
            else
                switch (engine)
                {
                    case 0:
                        {
                            double before = Walk.KernelMs;
                            var graph = Walk.Graph;
                            long classes = graph.NewEndpoints;
                            if (Walk.Batches % 4 == 0)
                            {
                                long feedStart = Phases.Mark();
                                FeedWalk(seed);
                                Phases.Add(Phases.Plan, feedStart);
                            }
                            long stepStart = Phases.Mark();
                            var x = Walk.Step(seed, 16384, out int p, affine: Walk.Batches % 4 != 0);
                            double stepMs = Stopwatch.GetElapsedTime(stepStart).TotalMilliseconds;
                            if (x != null && x.Length < Math.Max(targetCeiling, liveLiftCeiling) * Width)
                            {
                                if (p == 0)
                                    QueueVerifiedProof(x);
                                else if (!FieldResidual(x, p).Any(v => v != 0))
                                    QueueWorkerHit(x, p);
                            }
                            while (Walk.ShadowProofs.TryDequeue(out var proof))
                                QueuePendingCertificate(proof);
                            FlushPendingCertificates();
                            ms = Walk.KernelMs - before;
                            Phases.Add(Phases.Gpu, ms);
                            Phases.Add(Phases.Process, stepMs - ms);
                            WalkMs += watch.Elapsed.TotalMilliseconds;
                            hit = TakeWorkerProof(targetCeiling);
                            reward = 2 * (graph.NewEndpoints - classes);
                            if (x != null && p != 2 && x.Length <= 47 * Width)
                                reward += 3;
                            while (Walk.ToDefect.TryDequeue(out var offer))
                                Defect.FromWalk(offer.P, offer.Factors);
                            break;
                        }
                    case 1:
                        {
                            long step = Projections[slot]++;
                            int p = Prime(step);
                            if (Batches[index] % 6 == 0)
                                StartModular(slot, seed);
                            double before = Defect.KernelMs;
                            int[]? x;
                            // The consumed buffer stays immutable while the producer
                            // prepares a different pool during GPU scoring and selection.
                            Defect.BeforeScore = () => PrefetchDefect(settings.Seed, verified);
                            try
                            { x = Defect.Step(p, rank, ProposalSeed(settings.Seed, slot, step), 8192); }
                            finally { Defect.BeforeScore = null; }
                            long measureStart = Phases.Mark();
                            reward = Defect.MeasureCompleted(Allocation.Measure);
                            Phases.Add(Phases.Commit, measureStart);
                            ms = Defect.KernelMs - before;
                            DefectMs += watch.Elapsed.TotalMilliseconds;
                            hit ??= Lift(x, p, verified ?? 48);
                            break;
                        }
                    case 9:
                        {
                            long gains = Defect.JointGains;
                            double priorPrimeMs = JointOverlapPrimeMs, priorPrimeHostMs = JointOverlapPrimeHostMs;
                            var joint = Defect.ConsumeOrRunJointBatch(slot, rank,
                                JointBatchSeed(settings.Seed, slot, Batches[index]),
                                batchSize: 6, trials: JointTrials, feasibleLanes: PrimeLanes,
                                beforeLaunch: () => PrefetchJoint(settings.Seed, verified, inFlightSlot: slot),
                                overlap: Skip47 && !DisableJointOverlap ? this : null,
                                hitSink: this);
                            extraPrimeMs = JointOverlapPrimeMs - priorPrimeMs;
                            extraPrimeHostMs = JointOverlapPrimeHostMs - priorPrimeHostMs;
                            jointBatch = true;
                            ms = joint.Ms;
                            reward = Defect.JointGains - gains;
                            hit = TakeWorkerProof(targetCeiling);
                            DefectMs += Math.Max(0, watch.Elapsed.TotalMilliseconds - extraPrimeHostMs);
                            break;
                        }
                    case 2:
                        ms = TrajectoryBatch(slot, round, seed, parents, fresh);
                        ms += Polish(slot, round, seed, PolishParents(slot, parents), fresh);
                        break;
                    case 3:
                        ms = OrbitStep(slot, round, seed, fresh, out reward);
                        break;
                    case 8:
                        {
                            StartLoops(Enumerable.Range(4, 12).Select(i => unchecked(seed + i * 1000000007) & int.MaxValue).ToArray());
                            var batch8 = ConsumeOrRunSignedBatch(seed, pairs: 6, signedTrials: 4096, tiedTrials: 4096,
                                beforeLaunch: () => PrefetchFieldEngines(settings.Seed, verified), ceiling: targetCeiling);
                            ms = batch8.Ms;
                            reward += batch8.Reward;
                            hit = batch8.Hit;
                            break;
                        }
                    case 7:
                        {
                            StartModular(slot, seed);
                            // Dispatch one batched 16-lane GPU field wave
                            // with async background preparation, on-device top-K compaction, and rank-preserving post-processing.
                            var next7 = ConsumeOrRunPrimeBatch(slot, rank, seed, 16, trials: PrimeTrials,
                                beforeLaunch: () => PrefetchFieldEngines(settings.Seed, verified), ceiling: targetCeiling);
                            ms = next7.Ms;
                            reward += next7.Reward;
                            hit = next7.Hit;
                            break;
                        }
                    case 6:
                        (ms, hit, reward) = Scaled.Step(slot, Batches[index], seed);
                        break;
                    case 5:
                        ms = GpuExplore(slot, round, seed, parents, fresh, out hit);
                        break;
                    default:
                        ms = Generate(slot, round, seed, h, parents, fresh);
                        break;
                }
            if (!double.IsFinite(ms) || ms < 0)
                throw new InvalidDataException("Invalid CUDA timing");
            if (Skip47 && engine < 7 && !jointBatch)
                LowerGpu.FixedMs += ms;
            Device[index] += ms;
            Batches[index]++;
            // A Prime wave launched during Joint replay already has its own scheduler charge.
            double elapsed = Math.Max(0, watch.Elapsed.TotalMilliseconds - extraPrimeHostMs);
            Wall[engine] += elapsed;
            // Correct a timing misprediction before the next dispatch.
            if (engine is 1 or 9 && hit == null)
                PrefetchDefect(settings.Seed, verified);
            if (fresh.Count != 0)
            {
                var best = fresh.MinBy(c => c.Loss)!;
                if (hit == null && best.Loss <= Near && best.Loss < previousBest && NormRatio(best.Factors) <= 4096)
                {
                    hit = Reconstruct(best.Factors) ?? Complete(best.Factors) ?? Escalate(best.Factors, h);
                }
                double gain = Remember(slot, fresh.Skip(first), engine);
                reward += Math.Min(2, Math.Log(1 + 100 * gain));
            }
            if (hit != null && hit.Length >= targetCeiling * Width)
            {
                QueueVerifiedProof(hit);
                hit = null;
            }
            if (Lifts > lifts)
                reward += 4;
            if (hit != null)
                reward += 10;
            Allocation.Charge(engine, ms, elapsed, reward);
            Phases.Step(engine, roundStart, extraPrimeHostMs + preJointPrimeHostMs);
            return (hit, ms + circuitMs + extraPrimeMs);
        }

        public ulong[] WalkOffers { get; set; } = [];
        private void FeedWalk(int seed)
        {
            foreach (var pool in Defect.Pools)
            {
                if (pool.P is not (3 or 5 or 7) || Walk.Offers.Any(o => o.P == pool.P))
                    continue;
                var entries = pool.Archive.Where(e => e.Trap).ToArray();
                for (int i = 0; i < entries.Length; i++)
                {
                    var entry = entries[(int)(((long)seed + i) % entries.Length)];
                    ulong key = (ulong)pool.P;
                    foreach (byte v in entry.Factors)
                        key = unchecked((key ^ v) * 1099511628211UL);
                    if (WalkOffers.Contains(key))
                        continue;
                    WalkOffers = [.. WalkOffers.TakeLast(255), key];
                    if (Walk.Offer(pool.P, Array.ConvertAll(entry.Factors, b => (int)b)))
                        break;
                }
            }
        }
    }
}
