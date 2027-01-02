using System.Text.Json;

internal static partial class RankGpu
{
    // Mutable solver state is copied only when the checkpoint writer accepts a snapshot.
    // Tasks and QR workspaces belong to the running process, never to its snapshot.
    internal sealed partial class LiveState : IDisposable
    {
        public sealed record Stream(double[] Real, double[]? Imaginary, double Ridge, double Relative);
        public LiveDefect Defect { get; set; } = new();
        public LiveWalk Walk { get; set; } = new();
        public Dictionary<string, Candidate> StreamParents { get; set; } = [];
        public Dictionary<string, Stream> Streams { get; set; } = [];
        public int FirstRound { get; set; }
        public bool Seeded { get; set; }
        public bool LabSeeded { get; set; }
        public long[] Visits { get; set; } = new long[2];
        public double[] Elapsed { get; set; } = new double[2];
        public long[] Polished { get; set; } = new long[2];
        public long[] Improvements { get; set; } = new long[2];
        public long[] Iterations { get; set; } = new long[2];
        public long[] Starts { get; set; } = new long[2];
        public long[] ScheduleTrials { get; set; } = new long[2];
        public long[] ScheduleGains { get; set; } = new long[2];
        public long[] GaugeTrials { get; set; } = new long[2];
        public long[] Projections { get; set; } = new long[2];
        public double PolishMs { get; set; }
        public double WalkMs { get; set; }
        public double DefectMs { get; set; }
        public long Lifts { get; set; }
        public long ModularHits { get; set; }
        public long SatRuns { get; set; }
        public long SatGains { get; set; }
        public long SatFailures { get; set; }
        public int? SatBest { get; set; }
        public int NumericalFailures { get; set; }
        public string? LastFailure { get; set; }
        public double[] RankBest { get; set; } = [double.MaxValue, double.MaxValue];
        public long[] Records { get; set; } = new long[2];
        public long Imported { get; set; }
        public bool CatalogSeeded { get; set; }
        public long CatalogImports { get; set; }
        public long[] OrbitBatches { get; set; } = new long[2];
        public double OrbitMs { get; set; }
        public Dictionary<string, double[]> OrbitLeaders { get; set; } = [];
        private readonly Dictionary<string, LiveTemplate> templates = [];
        public string[] Attempted { get; set; } = [];
        private readonly Dictionary<string, LiveQR.Session>[] sessions = [new(), new()];
        private readonly Task<RefinementResult>?[] refine = new Task<RefinementResult>?[2];
        private readonly Task<Recovery>?[] recovery = new Task<Recovery>?[2];
        private readonly Task<SatResult>?[] sat = new Task<SatResult>?[Primes.Length];
        internal void InjectFaultedSatTaskForTest(int slot, Exception exception) =>
            sat[slot] = Task.FromException<SatResult>(exception);
        internal bool HasPendingSatTaskForTest(int slot) => sat[slot] != null;
        internal Action InjectDeferredNoOpSatTaskForTest(int slot, int p, int[] values)
        {
            var tcs = new TaskCompletionSource<SatResult>(TaskCreationOptions.RunContinuationsAsynchronously);
            sat[slot] = tcs.Task;
            return () => tcs.SetResult(new SatResult(slot, p, values, Original: 1, Errors: 1, Changed: false, Variants: [], Island: -1));
        }
        internal void InjectCompletedRefineProofForTest(int slot, string key, int[] proof) =>
            refine[slot] = Task.FromResult(new RefinementResult(key, new Stream(new double[proof.Length], null, 0, 0), null, proof));
        internal bool HasPendingRefineForTest(int slot) => refine[slot] != null;
        internal bool SuppressNewBackgroundCpuForTest
        {
            get => suppressNewBackgroundCpu;
            set => suppressNewBackgroundCpu = value;
        }
        internal string directory = "";
        private readonly LiveSatClient[] solvers = Primes.Select(_ => new LiveSatClient()).ToArray();
        public void Dispose()
        {
            Walk.Graph.Dispose();
            foreach (var solver in solvers)
                solver.Dispose();
        }
        private const string AuditRoot = "results/discovery-audit";
        private const int Steps = 768;
        private sealed record RefinementResult(string Key, Stream Value, Candidate? Parent, int[]? Proof);
        private sealed record Recovery(double[] Refined, Candidate Parent, int[]? Exact);
        private sealed record SatResult(int Slot, int P, int[] Values, int Original, int Errors, bool Changed, int[][] Variants,
            int Island, string? PrimeOrigin = null, int Partial = -1, int LoopIndex = -1,
            int[]? LoopZ = null, int[]? LoopSectors = null, int LoopTensorErrors = 4097);

        // Checkpoint the field endpoint before Lift records its deduplication key. Only a caller
        // that can deliver the returned proof to the solution writer may consume the endpoint.
        public sealed record WorkerHit(int P, int[] Factors);
        public Queue<WorkerHit> PendingWorkerHits { get; set; } = new();
        internal int liveLiftCeiling = 48;
        internal void QueueWorkerHit(int[] factors, int p)
        {
            var hit = CompactHit(factors);
            if (hit.Length == 0 || FieldResidual(hit, p).Any(v => v != 0))
                throw new InvalidDataException("Bad prime worker endpoint");
            PendingWorkerHits.Enqueue(new(p, hit));
        }

        internal void QueueUniqueWorkerHit(int[] factors, int p)
        {
            var hit = CompactHit(factors);
            if (hit.Length == 0 || FieldResidual(hit, p).Any(v => v != 0))
                throw new InvalidDataException("Bad prime worker endpoint");
            foreach (var existing in PendingWorkerHits)
                if (existing.P == p && existing.Factors.AsSpan().SequenceEqual(hit))
                    return;
            PendingWorkerHits.Enqueue(new(p, hit));
        }

        internal void QueueVerifiedProof(int[]? proof)
        {
            if (proof == null)
                return;
            if (!Exact(proof))
                throw new InvalidDataException("Invalid exact live identity");
            foreach (var existing in PendingWorkerHits)
                if (existing.P == 0 && existing.Factors.AsSpan().SequenceEqual(proof))
                    return;
            if (PendingWorkerHits.Count == 0)
            {
                PendingWorkerHits.Enqueue(new(0, proof));
                return;
            }
            var items = new List<WorkerHit>(PendingWorkerHits.Count + 1);
            while (PendingWorkerHits.TryDequeue(out var existing))
                items.Add(existing);
            items.Add(new(0, proof));
            // Keep verified proofs (P == 0) ahead of unverified raw hits and ordered by ascending rank
            // so both checkpoint serialization and TakeWorkerProof deliver the lowest rank first.
            foreach (var item in items.OrderBy(static h => h.P == 0 ? 0 : 1).ThenBy(static h => h.Factors.Length))
                PendingWorkerHits.Enqueue(item);
        }
        private bool suppressNewBackgroundCpu;

        internal bool HasPendingBackgroundCpuWork()
        {
            if (tightLoopWork != null || pendingSigned != null)
                return true;
            lock (cleanPolishGate)
            {
                if (cleanPolishWorker is { IsCompleted: false } || cleanPolishFaulted.Count > 0 || cleanPolishPending.Count > 0 || !cleanPolishDone.IsEmpty)
                    return true;
            }
            lock (crossTransferGate)
            {
                if (crossTransferWorker is { IsCompleted: false } || crossTransferFaulted.Count > 0 || crossTransferPending.Count > 0 || !crossTransferDone.IsEmpty)
                    return true;
            }
            lock (flatGate)
            {
                if (flatWorker is { IsCompleted: false } || flatPending.Count > 0)
                    return true;
            }
            lock (flatRepairsGate)
            {
                return flatDelivered < flatRepairs.Count;
            }
        }

        private double ClaimPendingPrimeReward()
        {
            double r = pendingPrimeReward;
            pendingPrimeReward = 0;
            return r;
        }

        private void FlushPendingPrimeReward()
        {
            if (pendingPrimeReward <= 0)
                return;
            Allocation.Signal[PrimeEngine] += pendingPrimeReward;
            Allocation.LifetimeReward[PrimeEngine] += pendingPrimeReward;
            pendingPrimeReward = 0;
        }

        private double ClaimPendingSignedReward()
        {
            double r = pendingSignedReward;
            pendingSignedReward = 0;
            return r;
        }

        private void FlushPendingSignedReward()
        {
            if (pendingSignedReward <= 0)
                return;
            Allocation.Signal[SignedEngine] += pendingSignedReward;
            Allocation.LifetimeReward[SignedEngine] += pendingSignedReward;
            pendingSignedReward = 0;
        }

        internal void CollectPrimeWorkers(bool finish, bool? drainBackgroundCpu = null, int ceiling = 0)
        {
            bool drainCpu = drainBackgroundCpu ?? finish;
            List<Exception>? drainExceptions = null;
            // A batch still on the thread pool is committed before anything freezes the state.
            if (finish)
            {
                if (drainCpu)
                    DrainStep(this, static s => s.Defect.DrainStagedJoint(s), ref drainExceptions);
                else
                    DrainStep(this, static s => s.Defect.PeekExactStagedJoint(s), ref drainExceptions);
                DrainStep((live: this, ceiling), static s =>
                {
                    try
                    {
                        s.live.FinishPendingPrime(s.ceiling);
                    }
                    finally
                    {
                        s.live.FlushPendingPrimeReward();
                    }
                }, ref drainExceptions);
                DrainStep((live: this, ceiling), static s =>
                {
                    try
                    {
                        s.live.CollectPendingSigned(finish: true, ceiling: s.ceiling);
                    }
                    finally
                    {
                        s.live.FlushPendingSignedReward();
                    }
                }, ref drainExceptions);
            }
            else
            {
                DrainStep((live: this, ceiling), static s => s.live.CollectPendingSigned(finish: false, ceiling: s.ceiling), ref drainExceptions);
            }
            if (!drainCpu)
            {
                DrainStep(this, static s => s.CollectTightLoopStep(false), ref drainExceptions);
                DrainStep(this, static s => s.CollectCleanCpuPolish(false), ref drainExceptions);
                DrainStep(this, static s => s.CollectCrossPrimeTransfers(false), ref drainExceptions);
                DrainStep(this, static s => s.CollectExactFlats(false), ref drainExceptions);
                RethrowDrainExceptions(drainExceptions);
                return;
            }

            // Accepting a tight-loop, CPU polish, or cross-prime transfer gain can enqueue follow-up
            // background work; drain iteratively until all worker tasks and completion queues are idle,
            // capturing any worker fault so sibling background tasks still finish draining before rethrow.
            bool prevSuppress = suppressNewBackgroundCpu;
            try
            {
                for (int pass = 0; pass < 16; pass++)
                {
                    if (pass >= 4)
                        suppressNewBackgroundCpu = true;
                    DrainStep(this, static s => s.CollectTightLoopStep(true), ref drainExceptions);
                    DrainStep(this, static s => s.CollectCleanCpuPolish(true), ref drainExceptions);
                    DrainStep(this, static s => s.CollectCrossPrimeTransfers(true), ref drainExceptions);
                    DrainStep(this, static s => s.CollectExactFlats(true), ref drainExceptions);
                    if (!HasPendingBackgroundCpuWork())
                        break;
                }
            }
            finally
            {
                suppressNewBackgroundCpu = prevSuppress;
            }
            FlushPendingPrimeReward();
            FlushPendingSignedReward();
            RethrowDrainExceptions(drainExceptions);

            static void DrainStep<T>(T self, Action<T> step, ref List<Exception>? errors)
            {
                try
                {
                    step(self);
                }
                catch (Exception ex)
                {
                    errors ??= [];
                    errors.Add(ex);
                }
            }

            static void RethrowDrainExceptions(List<Exception>? errors)
            {
                if (errors is { Count: 1 })
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(errors[0]).Throw();
                if (errors is { Count: > 1 })
                    throw new AggregateException(errors);
            }
        }

        private bool HasEligibleWorkerHit(int ceiling, bool rawOnly = false)
        {
            foreach (var hit in PendingWorkerHits)
            {
                if (hit.Factors.Length < ceiling * Width && (!rawOnly || hit.P != 0))
                    return true;
            }
            return false;
        }

        private int CountEligibleVerifiedWorkerProofs(int ceiling)
        {
            int effCeiling = ceiling > 0 ? ceiling : liveLiftCeiling;
            int count = 0;
            foreach (var hit in PendingWorkerHits)
            {
                if (hit.P == 0 && hit.Factors.Length < effCeiling * Width)
                    count++;
            }
            return count;
        }

        private int[]? ProcessPendingWorkerHits(int ceiling, bool popLowestVerified)
        {
            int effCeiling = ceiling > 0 ? ceiling : liveLiftCeiling;
            if (!HasEligibleWorkerHit(effCeiling, rawOnly: !popLowestVerified))
                return null;

            var snapshot = new List<WorkerHit>(PendingWorkerHits.Count);
            while (PendingWorkerHits.TryDequeue(out var item))
                snapshot.Add(item);

            var ordered = snapshot
                .OrderBy(static h => h.Factors.Length)
                .ThenBy(static h => h.P == 0 ? 0 : 1)
                .ToList();
            var verified = new List<int[]>();
            var deferred = new List<WorkerHit>();
            int index = 0;
            try
            {
                for (; index < ordered.Count; index++)
                {
                    var hit = ordered[index];
                    if (hit.P == 0)
                    {
                        if (!Exact(hit.Factors))
                            throw new InvalidDataException("Invalid exact live identity");
                        if (hit.Factors.Length < effCeiling * Width)
                            AddUniqueVerified(verified, hit.Factors);
                        else
                            AddUniqueDeferred(deferred, hit);
                    }
                    else if (hit.Factors.Length >= effCeiling * Width)
                    {
                        if (hit.Factors.Length < liveLiftCeiling * Width)
                            AddUniqueDeferred(deferred, hit);
                    }
                    else if (Lift(hit.Factors, hit.P, effCeiling) is { } proof)
                    {
                        AddUniqueVerified(verified, proof);
                        deferred.RemoveAll(d => d.P == 0 && d.Factors.AsSpan().SequenceEqual(proof));
                    }
                }

                verified.Sort(static (a, b) => a.Length.CompareTo(b.Length));
                if (!popLowestVerified || verified.Count == 0)
                    return null;
                int[] best = verified[0];
                verified.RemoveAt(0);
                return best;
            }
            finally
            {
                verified.Sort(static (a, b) => a.Length.CompareTo(b.Length));
                for (int i = 0; i < verified.Count; i++)
                    PendingWorkerHits.Enqueue(new(0, verified[i]));
                for (int i = index; i < ordered.Count; i++)
                    PendingWorkerHits.Enqueue(ordered[i]);
                for (int i = 0; i < deferred.Count; i++)
                    PendingWorkerHits.Enqueue(deferred[i]);
            }

            static void AddUniqueVerified(List<int[]> list, int[] candidate)
            {
                for (int i = 0; i < list.Count; i++)
                {
                    if (list[i].AsSpan().SequenceEqual(candidate))
                        return;
                }
                list.Add(candidate);
            }

            static void AddUniqueDeferred(List<WorkerHit> list, WorkerHit candidate)
            {
                for (int i = 0; i < list.Count; i++)
                {
                    if (list[i].P == candidate.P && list[i].Factors.AsSpan().SequenceEqual(candidate.Factors))
                        return;
                }
                list.Add(candidate);
            }
        }

        internal int[]? TakeWorkerProof(int ceiling = 0) =>
            ProcessPendingWorkerHits(ceiling, popLowestVerified: true);

        private void LiftPendingRawWorkerHits(int ceiling = 0) =>
            _ = ProcessPendingWorkerHits(ceiling, popLowestVerified: false);
        public LiveState Freeze()
        {
            CollectPrimeWorkers(finish: true);
            return JsonSerializer.Deserialize<LiveState>(JsonSerializer.SerializeToUtf8Bytes(this))!;
        }
        private RankLiveUsage? usage;
        public object Summary() => new
        {
            usage = usage?.Sample(Device.Sum(), TimeSpan.FromTicks(solvers.Sum(s => s.CpuTime.Ticks))),
            research = ResearchSummary(),
            scheduler = ScheduleSummary(),
            complex = ComplexSummary(),
            modularOrbits = Modular.Summary(),
            FirstRound,
            Imported,
            rankOrder = new[] { 47, 46 },
            Visits,
            Elapsed,
            Polished,
            Improvements,
            PolishMs,
            Iterations,
            Starts,
            ScheduleTrials,
            ScheduleGains,
            GaugeTrials,
            Projections,
            WalkMs,
            DefectMs,
            Lifts,
            ModularHits,
            SatRuns,
            SatGains,
            SatFailures,
            SatBest,
            NumericalFailures,
            LastFailure,
            Records,
            OrbitBatches,
            OrbitMs,
            CatalogImports,
            LabSeeded,
            orbitRelative = OrbitLeaders.ToDictionary(k => k.Key, k => Math.Sqrt(Loss(k.Value)) / 8),
            bestRelative = RankBest.Select(x => x == double.MaxValue ? (double?)null : Math.Sqrt(x) / 8),
            streams = Streams.ToDictionary(x => x.Key, x => new { x.Value.Relative, x.Value.Ridge }),
            defects = Defect.Summary(),
            walk = Walk.Summary()
        };

        public void Initialize(Candidate[][] population, int round, string path, int? verifiedRank = null)
        {
            InitializeState(population, round, path);
            if (!Skip47 && verifiedRank == null)
                SeedLab(population, round);
            usage = new RankLiveUsage(Device.Sum());
        }

        // Independent of Seeded so that established live runs get the same
        // starting points once. Validate the entire set before changing state.
        internal void SeedLab(Candidate[][] population, int round)
        {
            if (LabSeeded)
                return;
            var seeds = new List<Candidate>();
            foreach (int cap in new[] { 3300, 3900, 4096 })
            {
                string path = $"tools/Rank47/Lab/curve/trial-{cap}.json";
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                seeds.Add(LabCandidate(doc.RootElement, cap, round));
            }
            // SelectPopulation may drop close points. Offer each one to the
            // matched cap and trajectory tables before discarding any.
            Remember(0, seeds);
            population[0] = SelectPopulation(population[0].Concat(seeds));
            Imported += seeds.Count;
            LabSeeded = true;
        }

        internal static Candidate LabCandidate(JsonElement trial, int cap, int round)
        {
            var factors = trial.GetProperty("corrected").Deserialize<double[]>();
            if (trial.GetProperty("cap").GetInt32() != cap || factors?.Length != 47 * Width ||
                !(NormRatio(factors) <= cap))
                throw new InvalidDataException($"Invalid rank-47 Lab factors at cap {cap}");
            var point = Make(factors, round, null, $"Rank47 Lab curve trial-{cap}");
            double expected = trial.GetProperty("error").GetDouble();
            if (!(expected > 0 && point.Loss > 0 && Math.Abs(Math.Sqrt(point.Loss) / 8 - expected) <= 1e-12))
                throw new InvalidDataException($"Rank-47 Lab error mismatch at cap {cap}");
            return point;
        }

        private void InitializeState(Candidate[][] population, int round, string path)
        {
            directory = path;
            InitializeSchedule(population, round);
            if (!Skip47)
                Defect.ImportStarts();
            ImportOrbits();
            // A new checkout has no historical orbit or GPU populations.
            if (!CatalogSeeded && Directory.Exists(AuditRoot + "/ModularCatalog"))
            {
                foreach (string filename in Directory.EnumerateFiles(AuditRoot + "/ModularCatalog", "*.json").Order(StringComparer.Ordinal))
                {
                    using var doc = JsonDocument.Parse(File.ReadAllBytes(filename));
                    var e = doc.RootElement;
                    if (e.ValueKind != JsonValueKind.Object || !e.TryGetProperty("Blocks", out var blocks) ||
                        !e.TryGetProperty("P", out var prime) || prime.GetInt32() is not (5 or 7 or 101) ||
                        e.GetProperty("Rank").GetInt32() is not (46 or 47) || e.GetProperty("Fifth").GetBoolean())
                        continue;
                    if (Skip47 && e.GetProperty("Rank").GetInt32() == 47)
                        continue;
                    int p = prime.GetInt32();
                    int[] x = blocks.EnumerateArray().SelectMany(b => b.GetProperty("Factors").Deserialize<int[]>()!
                        .Select((v, i) => i % 48 < 16 ? v * b.GetProperty("Weight").GetInt32() % p : v)).ToArray();
                    if (!HasProducts(x))
                        continue;
                    if (CountFieldErrors(x, p) != e.GetProperty("Errors").GetInt32())
                        throw new InvalidDataException(filename);
                    Defect.Seed(x, p);
                    CatalogImports++;
                }
                CatalogSeeded = true;
            }
            if (Seeded)
                return;
            FirstRound = round;
            foreach (int rank in new[] { 47, 46 })
            {
                if (Skip47 && rank == 47)
                    continue;
                int slot = 47 - rank;
                var current = population[slot];
                var imported = new List<Candidate>();
                foreach (int group in new[] { 2, 3 })
                {
                    string input = $"{AuditRoot}/Gpu/long-cross/best-{rank}-1-{group}.json";
                    if (!File.Exists(input))
                        continue;
                    using var j = JsonDocument.Parse(File.ReadAllBytes(input));
                    double[] f = j.RootElement.GetProperty("factors").Deserialize<double[]>()!;
                    if (f.Length != 48 * rank || !double.IsFinite(Loss(f)) || Math.Abs(Loss(f) - j.RootElement.GetProperty("loss").GetDouble()) > 1e-9)
                        throw new InvalidDataException(input);
                    imported.Add(Make(f, round, null, group == 2 ? "real QR seed" : "complex QR real part"));
                }
                population[slot] = SelectPopulation(current.Concat(imported));
                Remember(slot, population[slot]);
                Imported += imported.Count;
                foreach (int p in new[] { 3, 5, 101 })
                {
                    foreach (string tag in new[] { "confirm", "extra-9422", "extra-9423" })
                        foreach (bool projection in new[] { true, false })
                        {
                            string input = $"{AuditRoot}/Gpu/{tag}/search-{p}-{rank}-{projection}.json";
                            if (!File.Exists(input))
                                continue;
                            using var json = JsonDocument.Parse(File.ReadAllBytes(input));
                            var parents = json.RootElement.GetProperty("parents").Deserialize<int[][]>()!;
                            var final = json.RootElement.GetProperty("final").Deserialize<int[]>()!;
                            foreach (int i in Enumerable.Range(0, parents.Length).OrderBy(j => final[j] / 32).Take(2).Append(0).Distinct())
                            {
                                if (!HasProducts(parents[i]))
                                    continue;
                                Defect.Seed(parents[i], p);
                            }
                        }
                    foreach (var row in CutRows().Take(4))
                    {
                        int[] f = row.Take(rank * 48).Select(c => c == '2' ? p - 1 : c - '0').ToArray();
                        Defect.Seed(f, p);
                    }
                }
            }
            if (!Skip47)
                Defect.Seed(File.ReadAllText("tools/Discovery/Sat/F3Two.txt").Trim().Select(c => c - '0').ToArray(), 3);
            Seeded = true;
        }
        private static Candidate Make(double[] f, int round, Candidate? parent, string name) =>
            Link(new(f.Length / 48, round, -1, 0, 0, "jacobian", Loss(f), f), parent, name);
        private static string Key(int rank, int lane) => $"{rank}-{lane}";
        private void Failure(Exception e)
        {
            LastFailure = e.GetBaseException().Message;
            Console.Error.WriteLine($"Live search: {LastFailure}");
        }
        private int[]? Lift(int[]? x, int p, int ceiling)
        {
            if (x == null || x.Length >= ceiling * 48)
                return null;
            if (p == 0)
                return Exact(x) ? x : throw new Exception("Invalid exact live identity");
            if (FieldResidual(x, p).Any(v => v != 0))
                throw new InvalidDataException("Bad modular endpoint");
            long prevModularHits = ModularHits;
            long prevLifts = Lifts;
            long prevMod4 = Mod4Obstructed;
            long prevCrtLifts = MultiPrimeCrtLifts;
            string[] prevAttempted = Attempted;
            string key = ComputeModularEndpointKey(x, p);
            bool trackCrt = p > 2 && p != 4 && x.Length % Width == 0;
            SavedModularEndpoint[]? prevCrtEndpoints = trackCrt ? SnapshotStoredModularEndpoints() : null;
            bool hadStoredEndpoint = trackCrt && HasStoredModularEndpoint(x.Length / Width, p, key);
            try
            {
                ModularHits++;
                if (prevAttempted.Contains(key))
                {
                    if (trackCrt && !hadStoredEndpoint &&
                        RememberAndTryMultiPrimeCrtLift(x, p, key) is { } resumedCrtProof)
                    {
                        Lifts++;
                        return resumedCrtProof;
                    }
                    return null;
                }
                if (!string.IsNullOrEmpty(directory))
                    Program.Save(Path.Combine(directory, $"field-{p}-{ModularHits}.json"), new { p, x });
                Attempted = prevAttempted.TakeLast(31).Append(key).ToArray();
                if (p == 2 && !RankBinary.Liftable(x, 4, out _, out _))
                {
                    Mod4Obstructed++;
                    Walk.Graph.Reject(x);
                    return null;
                }
                Lifts++;
                if (trackCrt && RememberAndTryMultiPrimeCrtLift(x, p, key) is { } crtProof)
                    return crtProof;
                var proof = LiftField(x, p == 4 ? 2 : p, out _, fromMod4: p == 4, publish: Publish);
                if (proof != null && !Exact(proof))
                    throw new InvalidDataException("Bad lift");
                return proof;
            }
            catch
            {
                ModularHits = prevModularHits;
                Lifts = prevLifts;
                Mod4Obstructed = prevMod4;
                MultiPrimeCrtLifts = prevCrtLifts;
                Attempted = prevAttempted;
                if (prevCrtEndpoints != null)
                    RestoreStoredModularEndpoints(prevCrtEndpoints);
                throw;
            }
        }

        private int[]? CollectRefineSlot(int slot, int round, List<Candidate> candidates, bool finish)
        {
            if (refine[slot] is not { } q || (!finish && !q.IsCompleted))
                return null;
            refine[slot] = null;
            try
            {
                var item = q.GetAwaiter().GetResult();
                var s = item.Value;
                Iterations[slot] += Steps;
                if (!double.IsFinite(s.Relative) || !double.IsFinite(Loss(s.Real)))
                    throw new ArithmeticException("Nonfinite QR");
                if (item.Proof != null)
                    return item.Proof;
                if (s.Imaginary != null)
                    ComplexGauges[slot]++;
                if (CombinedNorm(s) <= 4096)
                {
                    Streams[item.Key] = s;
                    // Recompute the real projection independently. Only the complex stream
                    // uses the complex residual and both coefficient arrays.
                    candidates.Add(Make(s.Real, round, item.Parent, s.Imaginary == null ? "QR projection" : "complex gauge projection"));
                }
                else
                {
                    Streams.Remove(item.Key);
                    sessions[slot].Remove(item.Key);
                    NormRejects++;
                }
            }
            catch (ArithmeticException e)
            {
                NumericalFailures++;
                Failure(e);
            }
            return null;
        }

        private int[]? CollectRecoverySlot(int slot, int round, List<Candidate> candidates, bool finish)
        {
            if (recovery[slot] is not { } g || (!finish && !g.IsCompleted))
                return null;
            recovery[slot] = null;
            try
            {
                var result = g.GetAwaiter().GetResult();
                var c = Make(result.Refined, round, result.Parent, "schedule refinement");
                ScheduleTrials[slot]++;
                GaugeTrials[slot]++;
                if (c.Loss < result.Parent.Loss && NormRatio(c.Factors) <= 4096)
                {
                    ScheduleGains[slot]++;
                    candidates.Add(c);
                }
                if (result.Exact != null)
                {
                    if (!Exact(result.Exact))
                        throw new InvalidDataException("Bad gauge output");
                    return result.Exact;
                }
            }
            catch (ArithmeticException e)
            {
                NumericalFailures++;
                Failure(e);
            }
            return null;
        }

        private int[]? CollectSatSlot(int j, bool finish, bool queueHitsOnly = false, int ceiling = 48)
        {
            if (sat[j] is not { } task || (!finish && !task.IsCompleted))
                return null;
            sat[j] = null;
            SatResult result;
            try
            {
                result = task.GetAwaiter().GetResult();
            }
            catch (Exception e) when (e is IOException or TimeoutException or JsonException)
            {
                SatFailures++;
                Failure(e);
                return null;
            }
            SatRuns++;
            int index = result.Slot;
            Repairs[index]++;
            int rank = result.Values.Length / Width;
            string route = $"F{result.P}/R{rank}";
            SatRoutes[route] = SatRoutes.GetValueOrDefault(route) + 1;
            if (result.Values.Length == 46 * Width)
                Sat46++;
            if (result.Values.Length < 47 * Width)
                SatLower++;
            if (result.P != 2 || result.Changed)
                RepairBest[index] = Math.Min(result.Errors, RepairBest[index]);
            if (result.P == 3)
                SatBest = Math.Min(result.Errors, SatBest ?? 4097);
            foreach (var variant in result.Variants)
            {
                BinaryVariants++;
                if (Walk.Graph.Observe(-1, variant, true))
                    QueueWorkerHit(variant, 2);
            }
            if (!result.Changed)
                return queueHitsOnly ? null : TakeWorkerProof(ceiling);
            if (result.Errors < result.Original)
                SatGains++;
            else if (result.Errors == result.Original)
                RepairTies[index]++;
            if (result.Errors == 0)
            {
                QueueWorkerHit(result.Values, result.P == 2 ? 4 : result.P);
                return queueHitsOnly ? null : TakeWorkerProof(ceiling);
            }
            if (result.P != 2 && HasProducts(result.Values))
            {
                if (result.LoopIndex >= 0 && result.LoopZ != null && result.LoopSectors != null)
                {
                    if (ApplyLoopSat(result.LoopIndex, result.LoopZ, result.LoopSectors, result.Errors, result.Values, result.LoopTensorErrors) is { } satProof)
                        QueueVerifiedProof(satProof);
                }
                else if (result.Partial >= 0)
                {
                    Defect.ReturnPartial(result.Partial, result.Values, result.Errors);
                }
                else if (result.PrimeOrigin != null)
                {
                    var pLane = PrimeLanes.Find(l => l.P == result.P && l.Rank == rank && l.Origin == result.PrimeOrigin);
                    if (pLane != null)
                    {
                        AcceptJointFeasible(pLane, result.Values, result.Errors, out bool satFeasRec);
                        if ((satFeasRec || result.Errors < result.Original) && result.P == 7 && rank >= 46 && result.Errors <= 64)
                            Defect.Seed(result.Values, result.P);
                    }
                    else if (result.Errors <= result.Original)
                    {
                        if (result.Errors <= 20)
                        {
                            if (OfferOrbit(result.P, result.PrimeOrigin, result.Values, result.Errors, queueHitsOnly, ceiling) is { } orbitProof)
                                QueueVerifiedProof(orbitProof);
                        }
                        else
                        {
                            AddPrime(result.P, result.PrimeOrigin, result.Values, result.Errors);
                        }
                    }
                }
                else
                {
                    if (result.Island >= 0)
                        Defect.ReturnStart(result.Island, result.Values, result.Errors);
                    Defect.Seed(result.Values, result.P);
                    if (!Skip47 && result.Errors == 1 && !Walk.Offers.Any(o => o.P == result.P))
                        Walk.Offer(result.P, result.Values);
                }
            }
            return queueHitsOnly ? null : TakeWorkerProof(ceiling);
        }

        internal int[]? Collect(int slot, int round, List<Candidate> candidates, bool finish, int ceiling = 0)
        {
            int effCeiling = ceiling > 0 ? ceiling : liveLiftCeiling;
            CollectPrimeWorkers(finish, ceiling: effCeiling);
            if (TakeWorkerProof(effCeiling) is { } workerHit)
                return workerHit;
            if (CollectLoops(finish, ceiling: effCeiling) is { } loopHit)
                return loopHit;
            int beforeGpu = candidates.Count;
            var gpu = CollectGpu(slot, round, candidates, finish);
            if (candidates.Count > beforeGpu)
            {
                // Completed projections belong to their original dispatch, even
                // when a different engine happens to collect the replay.
                double gain = Remember(slot, candidates.Skip(beforeGpu), 5);
                double reward = Math.Min(2, Math.Log(1 + 100 * gain));
                Allocation.Signal[5] += reward;
                Allocation.LifetimeReward[5] += reward;
            }
            if (gpu != null)
            {
                if (gpu.Length < effCeiling * Width)
                    return gpu;
                QueueVerifiedProof(gpu);
            }
            CollectAnalysis(slot, round, candidates, finish);
            if (CollectResearch(slot, finish, ceiling: effCeiling) is { } found)
                return found;
            if (CollectExploration(slot, round, candidates, finish) is { } exact)
            {
                if (exact.Length < effCeiling * Width)
                    return exact;
                QueueVerifiedProof(exact);
            }
            if (CollectRefineSlot(slot, round, candidates, finish) is { } refined)
            {
                if (refined.Length < effCeiling * Width)
                    return refined;
                QueueVerifiedProof(refined);
            }
            if (CollectRecoverySlot(slot, round, candidates, finish) is { } recovered)
            {
                if (recovered.Length < effCeiling * Width)
                    return recovered;
                QueueVerifiedProof(recovered);
            }
            for (int j = 0; j < sat.Length; j++)
            {
                if (CollectSatSlot(j, finish, ceiling: effCeiling) is { } satHit)
                    return satHit;
            }
            return null;
        }

        private static readonly int[] Primes = [3, 5, 2, 7];
        public long[] RepairTies { get; set => field = UpgradeRepairs(value); } = new long[4];
        public long[] TrapRepairs { get; set => field = UpgradeRepairs(value); } = new long[4];
        private static long[] UpgradeRepairs(long[] counts) => counts.Length == 3 ? [.. counts, 0] : counts;

        public long Sat46 { get; set; }
        public long SatLower { get; set; }
        public Dictionary<string, long> SatRoutes { get; set; } = [];
        public long ExtraRequests { get; set; }
        public long PartialRequests { get; set; }

        // Admit each rank's structural, super-rank, near-covered, and exact-block frontiers
        // plus a guaranteed diversity floor of >=4 distinct lanes per rank, scheduled by
        // decayed recent-window activity so historical visit backlogs never monopolise a rank.
        internal static PrimeLane? LowerRepairLane(IReadOnlyList<PrimeLane> lanes, long request,
            HashSet<PrimeLane>? picked, bool sat)
        {
            int rank = LowerRank(request);
            bool Eligible(PrimeLane l) => l.Rank is >= 40 and <= 46 && l.P is 7 or 11 or 13 &&
                l.FeasibleBest.Length == l.Rank * Width && l.FeasibleErrors is > 0 and <= 4096;
            bool Available(PrimeLane l) => Eligible(l) && (picked == null || !picked.Contains(l));
            // Joint visits commit only when a batch launches. A pick advances its rank's
            // turn provisionally and excludes that lane without removing its history.
            long rankReq = 0;
            for (int i = 0; i < lanes.Count; i++)
            {
                var lane = lanes[i];
                lane.EnsureSessionBaselines();
                if (lane.Rank != rank || !Eligible(lane))
                    continue;
                rankReq += sat ? lane.SessionSatRequests : lane.JointVisits;
                if (picked?.Contains(lane) == true)
                    rankReq++;
            }
            var atRank = lanes.Where(l => l.Rank == rank && Available(l)).ToArray();
            if (atRank.Length == 0)
                return lanes.Where(Available).MinBy(l => ((sat ? l.RecentSatRequests : l.RecentJointVisits) / l.EffectiveRecentWeight,
                    l.BlockBestDeficient, l.FeasibleErrors, l.P));

            // Reserve every 6th cycle at each rank across ALL eligible lanes at that rank by unweighted session visits
            // so neglected lanes outside the tight qualified set still receive Joint and CP-SAT exploration.
            bool exploreDiversity = rankReq % 6 == 5;
            if (exploreDiversity)
                return atRank.MinBy(l => (sat ? l.SessionSatRequests : l.SessionJointVisits,
                    sat ? l.SatRequests : l.JointVisits, l.FeasibleErrors, l.P));

            int best = atRank.Min(l => l.FeasibleErrors);
            int bestDef = atRank.Min(l => Math.Min(l.FeasibleDeficientBlocks, l.BlockBestDeficient));
            int limit = Math.Max(48 + 4 * (46 - rank), best + 16);
            int blockCeil = BlockErrorCeiling(rank);
            var qualified = atRank.Where(l =>
                l.FeasibleErrors <= limit ||
                l.HasActiveProtectedClean ||
                l.FeasibleNonlinearCover <= 3 ||
                (l.BlockBest.Length == l.Rank * Width && l.BlockBestErrors <= blockCeil &&
                    (l.BlockBestDeficient == 0 || l.BlockBestDeficient <= Math.Max(8, bestDef + 4))) ||
                (l.CrossBest.Length == l.Rank * Width && l.CrossBestMinRank >= l.Rank + 3) ||
                l.ExactBlockBestCount >= 16).ToList();

            if (qualified.Count < Math.Min(6, atRank.Length))
            {
                foreach (var extra in atRank
                    .OrderBy(l => l.FeasibleErrors + 2 * Math.Min(l.FeasibleDeficientBlocks, l.BlockBestDeficient)
                        - 4 * Math.Max(0, l.CrossBestMinRank - l.Rank) - l.ExactBlockBestCount))
                {
                    if (!qualified.Contains(extra))
                        qualified.Add(extra);
                    if (qualified.Count >= Math.Min(6, atRank.Length))
                        break;
                }
            }

            return qualified.MinBy(l => ((sat ? l.RecentSatRequests : l.RecentJointVisits) / l.EffectiveRecentWeight,
                l.HasActiveProtectedClean || (l.BlockBestDeficient == 0 && l.BlockBestSpanDeficient == 0) ? 0 : l.BlockBestDeficient == 0 ? 1 : 2,
                l.BlockBestDeficient,
                l.BlockBestSpanDeficient,
                Math.Min(l.FeasibleNonlinearCover, 8),
                l.FeasibleErrors, l.P));
        }

        // Bound partial-identity work separately (initial sweep of 12 partials,
        // then ~7.1% steady-state share). Within the prime pool every eligible
        // origin gets an initial visit without starvation, then milestone-crossing
        // priority frontiers receive 3x weighted coverage across FeasibleBest,
        // BlockBest, CrossBest, RepairBest, ParetoFrontier, and Best.
        internal (int P, int[] X, string? Origin, int Partial)? NextExtra(bool lowerOnly)
        {
            long request = ExtraRequests++;
            bool runPartial = !Skip47 && !lowerOnly && Defect.Targets.Length > 0 &&
                (PartialRequests < Defect.Targets.Length ? request % 4 == 3 : request % 14 == 13);
            if (runPartial)
            {
                int k = (int)(PartialRequests++ % Defect.Targets.Length);
                var t = Defect.Targets[k];
                return (t.P, Array.ConvertAll(t.Leader.Factors, v => (int)v), null, k);
            }
            var lane = Skip47 ? LowerRepairLane(PrimeLanes, request, null, sat: true) :
                PrimeLanes.Where(l => l.Rank is >= 40 and <= 47 && (!lowerOnly || l.Rank <= 46) &&
                l.P is 7 or 11 or 13 &&
                ((l.Errors is > 0 and <= 24 && l.Best.Length == l.Rank * Width) ||
                 (l.FeasibleErrors is > 0 and <= 40 && l.FeasibleBest.Length == l.Rank * Width) ||
                 (l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient == 0 && l.BlockBestErrors is > 0 and <= 64)))
                .MinBy(l => (l.SatRequests == 0 ? 0L : 1L + (l.SatRequests - 1) / l.FrontierWeight,
                    l.Errors is > 0 and <= 24 ? 0 : 1,
                    l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient < l.FeasibleDeficientBlocks ? 0 : 1,
                    l.IsPriorityFrontier ? 0 : 1,
                    l.FeasibleBest.Length > 0 ? 0 : 1,
                    l.FeasibleBest.Length > 0 ? l.FeasibleErrors : l.Errors, l.Rank, l.P));
            if (lane == null)
                return null;
            long req = lane.SatRequests++;
            lane.RecentSatRequests++;
            if ((ExtraRequests & 127) == 0)
                foreach (var pl in PrimeLanes)
                    pl.RecentSatRequests >>= 1;
            bool canFeasible = lane.FeasibleBest.Length == lane.Rank * Width &&
                (Skip47 || lane.FeasibleErrors <= 40 || (lane.BlockBest.Length == lane.Rank * Width && lane.BlockBestDeficient == 0 && lane.BlockBestErrors <= 64));
            bool canRaw = lane.Best.Length == lane.Rank * Width && lane.Errors is > 0 and <= 24 &&
                (!canFeasible || !lane.Best.AsSpan().SequenceEqual(lane.FeasibleBest));
            int[] chosenFactors = !canFeasible ? lane.Best
                : canRaw && req % 5 == 4 ? lane.Best
                : lane.SelectFeasibleParent(canRaw ? req - req / 5 : req).Factors;
            return (lane.P, chosenFactors.ToArray(), lane.Origin, -1);
        }
        public long BinaryVariants { get; set; }
        private void RepairWindow(int seed, int index, bool lowerOnly)
        {
            if ((index == 3 && Repairs[index] % 6 == 2 || index is 0 or 1 && Repairs[index] % 8 == 5) && StartLoopRepair(index, seed))
                return;
            int prime = Primes[index], island = -1, partial = -1;
            string? primeOrigin = null;
            int[] x;
            bool routeExtra = (index == 3 && (lowerOnly ? Repairs[index] % 16 != 0 : Repairs[index] % 6 != 0)) ||
                (index is 0 or 1 && (lowerOnly ? Repairs[index] % 16 != 0 : Repairs[index] % 8 is 1 or 2 or 3 or 6 or 7)) ||
                (index == 2 && (lowerOnly || Repairs[index] % 2 == 1));
            if (routeExtra && NextExtra(lowerOnly) is { } extra)
            {
                (prime, x, primeOrigin, partial) = extra;
            }
            else if (prime == 2)
            {
                if (lowerOnly)
                    return;
                x = Walk.Graph.RepairParent(seed);
            }
            else
            {
                var banks = Defect.Pools.Where(s => s.P == prime &&
                    (s.Archive.Length + s.Pending.Count + s.Starts.Length) > 0).ToArray();
                if (banks.Length == 0)
                    return;
                int target = lowerOnly || Repairs[index] % 4 == 3 ? 46 : 47;
                if (lowerOnly && !banks.Any(s => s.Rank == 46))
                    return;
                var pool = banks.FirstOrDefault(s => s.Rank == target) ?? banks[0];
                var all = pool.Archive.Concat(pool.Pending).OrderBy(e => e.Errors).ToArray();
                if (all.Length == 0 && pool.Starts.Length == 0)
                    return;
                var diverse = all.Where(e => !e.Demoted).Take(12).ToArray();
                var traps = all.Where(e => e.Trap).Take(6).ToArray();
                if (prime == 7 && (all.Length == 0 || Repairs[index] % 3 == 1) && pool.Starts.Length > 0)
                    island = (int)(Repairs[index] / 3 % pool.Starts.Length);
                var entry = island >= 0 ? pool.Starts[island] :
                    traps.Length > 0 && Repairs[index] % 5 == 0 ? traps[seed % traps.Length] :
                    diverse.Length == 0 || Repairs[index] % 5 == 2 ? all[seed % all.Length] : diverse[seed % diverse.Length];
                if (entry.Trap)
                    TrapRepairs[index]++;
                x = Array.ConvertAll(entry.Factors, b => (int)b);
            }
            bool isPrimeReq = primeOrigin != null && partial < 0 && prime is 7 or 11 or 13;
            int satRank = x.Length / Width;
            var satLane = isPrimeReq
                ? PrimeLanes.Find(l => l.P == prime && l.Rank == satRank && l.Origin == primeOrigin)
                : null;
            var satSub = isPrimeReq ? Evaluate216(x, prime, satLane?.BasisInv) : default;
            bool useBlockExplore = isPrimeReq && Repairs[index] % 3 == 1 &&
                (satSub.DeficientBlocks > 0 || satSub.SpanDeficientBlocks > 0);
            bool useCleanGuard = isPrimeReq && !useBlockExplore &&
                satSub.DeficientBlocks == 0 && satSub.SpanDeficientBlocks == 0 &&
                satSub.PairedDeficientBlocks == 0 && satSub.LocalRankSumDeficientBlocks == 0;
            RepairRequests++;
            var solver = solvers[index];
            sat[index] = Task.Run(() =>
            {
                int m = prime == 2 ? 4 : prime;
                int errors = CountFieldErrors(x, m);
                var y = solver.Repair(x, prime, seed, 3000, blockExplore: useBlockExplore, cleanGuard: useCleanGuard);
                bool changed = !x.AsSpan().SequenceEqual(y);
                int after = changed ? CountFieldErrors(y, m) : errors;
                return new SatResult(index, prime, y, errors, after, changed, solver.TakeBinaryVariants(), island, primeOrigin, partial);
            });
        }

        internal static double CombinedNorm(Stream s)
        {
            if (s.Imaginary == null)
                return NormRatio(s.Real);
            double sum = 0;
            for (int i = 0; i < s.Real.Length; i += Width)
            {
                double product = 1;
                for (int j = i; j < i + Width; j += 16)
                {
                    double norm = 0;
                    for (int k = j; k < j + 16; k++)
                        norm += s.Real[k] * s.Real[k] + s.Imaginary[k] * s.Imaginary[k];
                    product *= norm;
                }
                sum += Math.Sqrt(product);
            }
            return sum / 8;
        }

        private void Launch(int slot, int seed, Candidate[] parents, bool allowSat, bool lowerOnly)
        {
            if (allowSat)
                for (int i = 0; i < sat.Length; i++)
                    if (sat[i] == null && (Skip47 || !lowerOnly || Primes[i] != 2))
                        RepairWindow(seed ^ (i * 0x1ab23c7), i, lowerOnly);
            StartResearch(slot, seed);
            if (parents.Length == 0)
                return;
            StartExploration(slot, seed ^ 0x29be71d, parents);
            int rank = 47 - slot;
            if (refine[slot] == null)
            {
                int lane = (int)(Starts[slot]++ % 5);
                string key = Key(rank, lane);
                bool complex = lane is 1 or 3;
                double ridge = lane switch { 0 => 1e-9, 1 => 1e-8, 2 => 1e-7, 3 => 1e-6, _ => 1e-5 };
                var parent = parents[seed % parents.Length];
                bool keep = Streams.TryGetValue(key, out var current) && current.Ridge == ridge &&
                    complex == (current.Imaginary != null) && CombinedNorm(current) <= 4096 &&
                    LaneAges[slot * 5 + lane] < (lane == 4 ? 1 : lane < 2 ? 32 : 8);
                if (!keep)
                {
                    var random = new Random(seed);
                    double[] real = (double[])parent.Factors.Clone();
                    double[]? im = complex ? new double[real.Length] : null;
                    for (int j = 0; j < real.Length; j++)
                    {
                        double amplitude = lane == 4 ? .025 : .001;
                        real[j] += amplitude * (random.NextDouble() - .5);
                        if (im != null)
                            im[j] = .02 * (random.NextDouble() - .5);
                    }
                    current = new(real, im, ridge, 0);
                    StreamParents[key] = parent;
                    if (!(CombinedNorm(current) <= 4096))
                    {
                        for (int j = 0; j < real.Length; j++)
                            real[j] = .5 * (random.NextDouble() - .5);
                    }
                    LaneAges[slot * 5 + lane] = 0;
                    sessions[slot].Remove(key);
                    Restarts[slot]++;
                }
                LaneAges[slot * 5 + lane]++;
                var input = current!;
                var origin = StreamParents.GetValueOrDefault(key);
                refine[slot] = Task.Run(() =>
                {
                    var cache = sessions[slot];
                    try
                    {
                        if (!cache.TryGetValue(key, out var session))
                            cache[key] = session = new LiveQR.Session(input.Real, input.Imaginary, input.Ridge);
                        var v = session.Advance(Steps);
                        if (!complex)
                            return new RefinementResult(key, new(v.Real, null, ridge, v.Relative), origin, null);
                        var adjusted = LiveComplex.Recover(v.Real, v.Imaginary);
                        return new RefinementResult(key, new(adjusted.Real, adjusted.Imaginary, ridge, adjusted.Relative),
                            origin, adjusted.Proof);
                    }
                    catch
                    {
                        cache.Remove(key);
                        throw;
                    }
                });
            }
            if (recovery[slot] == null)
            {
                Candidate item = (ScheduleTrials[slot] % 5) switch
                {
                    0 when ExploreParents[slot] is { } projected => projected,
                    1 when Leaders[slot * Caps.Length + Array.IndexOf(Caps, 768)] is { } bounded => bounded,
                    _ => parents[(seed / 13) % parents.Length]
                };
                recovery[slot] = Task.Run(() =>
                {
                    var refined = LiveSchedule.Refine((double[])item.Factors.Clone(), seed);
                    var exact = LiveGauge.Recover(Loss(refined) < item.Loss && NormRatio(refined) <= 4096 ? refined : item.Factors);
                    return new Recovery(refined, item, exact);
                });
            }
        }

        internal void DrainIntoQueue(Candidate[][] population, Progress[] history, int round, out List<Exception>? drainErrors)
        {
            drainErrors = null;

            static void RunDrainStep(Action step, ref List<Exception>? errors)
            {
                try
                {
                    step();
                }
                catch (Exception ex)
                {
                    errors ??= [];
                    errors.Add(ex);
                }
            }

            bool prevDeferCerts = deferCertificateFlush;
            deferCertificateFlush = true;
            try
            {
                RunDrainStep(() => Defect.DrainStagedJoint(this), ref drainErrors);
                if (!Skip47)
                {
                    RunDrainStep(() =>
                    {
                        while (Walk.ShadowProofs.TryDequeue(out var shadow))
                            QueuePendingCertificate(shadow);
                    }, ref drainErrors);
                    RunDrainStep(() => Walk.Graph.Survey(round, true, Walk.Pending), ref drainErrors);
                    RunDrainStep(() => _ = Walk.Graph.WideTick(round, true, Walk.Pending), ref drainErrors);
                    RunDrainStep(() => _ = Walk.Graph.BeamTick(round, true, Walk.Pending), ref drainErrors);
                    while (Walk.Pending.Count > 0)
                    {
                        RunDrainStep(() =>
                        {
                            var factors = Walk.Step(0, 1, out int field);
                            if (factors == null)
                                return;
                            if (field == 0)
                                QueueVerifiedProof(factors);
                            else if (!FieldResidual(factors, field).Any(v => v != 0))
                                QueueWorkerHit(factors, field);
                        }, ref drainErrors);
                    }
                }
                RunDrainStep(() => CollectPrimeWorkers(finish: true), ref drainErrors);
                RunDrainStep(() => _ = CollectLoops(finish: true, queueHitsOnly: true), ref drainErrors);

                for (int slot = Skip47 ? 1 : 0; slot < 2; slot++)
                {
                    int curSlot = slot;
                    List<Candidate> last = [];
                    CollectGpuForDrain(curSlot, round, last, ref drainErrors);
                    RunDrainStep(() => CollectAnalysis(curSlot, round, last, finish: true), ref drainErrors);
                    CollectResearchForDrain(curSlot, ref drainErrors);
                    RunDrainStep(() =>
                    {
                        if (CollectExploration(curSlot, round, last, finish: true) is { } exact)
                            QueueVerifiedProof(exact);
                    }, ref drainErrors);
                    RunDrainStep(() =>
                    {
                        if (CollectRefineSlot(curSlot, round, last, finish: true) is { } refined)
                            QueueVerifiedProof(refined);
                    }, ref drainErrors);
                    RunDrainStep(() =>
                    {
                        if (CollectRecoverySlot(curSlot, round, last, finish: true) is { } recovered)
                            QueueVerifiedProof(recovered);
                    }, ref drainErrors);
                    for (int j = 0; j < sat.Length; j++)
                    {
                        int satIdx = j;
                        RunDrainStep(() => _ = CollectSatSlot(satIdx, finish: true, queueHitsOnly: true), ref drainErrors);
                    }
                    RunDrainStep(() =>
                    {
                        foreach (var c in last)
                        {
                            if (Reconstruct(c.Factors) is { } exact && Exact(exact))
                                QueueVerifiedProof(exact);
                        }
                        Remember(curSlot, last);
                        if (last.Count > 0 && (uint)curSlot < (uint)population.Length && (uint)curSlot < (uint)history.Length)
                            population[curSlot] = SelectPopulation(population[curSlot].Concat(last), history[curSlot]);
                    }, ref drainErrors);
                }
                // A late SAT or orbit result can enqueue fresh polish during the slot collectors.
                RunDrainStep(() => CollectPrimeWorkers(finish: true), ref drainErrors);
            }
            finally
            {
                deferCertificateFlush = prevDeferCerts;
            }
            RunDrainStep(() => FlushPendingCertificates(), ref drainErrors);
            // Lift all remaining raw endpoints inside RunDrainStep so an I/O failure on a late endpoint
            // never discards already-verified proofs from PendingWorkerHits.
            RunDrainStep(() => LiftPendingRawWorkerHits(), ref drainErrors);
        }

        public List<int[]> Drain(Candidate[][] population, Progress[] history, int round)
        {
            DrainIntoQueue(population, history, round, out var drainErrors);
            if (drainErrors is { Count: > 0 })
            {
                if (drainErrors.Count == 1)
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(drainErrors[0]).Throw();
                throw new AggregateException(drainErrors);
            }
            List<int[]> proofs = [];
            while (TakeWorkerProof() is { } proof)
                proofs.Add(proof);
            return proofs;
        }
    }
}
