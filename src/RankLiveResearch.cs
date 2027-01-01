using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        private LiveModularOrbit? workspace;
        private Task<(int P, int[] X)>? modularJob;
        private readonly Task<(LiveBorder.Fit Fit, string? Certificate)>?[] borderJobs = new Task<(LiveBorder.Fit Fit, string? Certificate)>?[2];
        internal readonly Task<string?>?[] recoverJobs = new Task<string?>?[2];
        public LiveBorder.Fit?[] Border { get; set; } = new LiveBorder.Fit?[6];
        public long[] BorderTrials { get; set; } = new long[6];
        public long[] ReconstructionTrials { get; set; } = new long[2];
        public Dictionary<string, int> Certificates { get; set; } = [];
        public ulong[][] Recovered { get; set; } = [[], []];

        public sealed record PendingCertificate(string Json, string? BorderLabel = null);
        public List<PendingCertificate> PendingCertificates { get; set; } = [];
        private bool deferCertificateFlush;

        public long[] DegreeVisits { get; set; } = new long[2];
        public Dictionary<string, string> BorderProofs { get; set; } = [];
        internal object ResearchSummary() => new
        {
            Analysis,
            Expansions,
            branches = BranchSummary(),
            trajectories = TrajectorySummary(),
            BinaryVariants,
            ReconstructionTrials,
            Certificates,
            BorderTrials,
            BorderProofs,
            border = Border.Select(f => f == null ? null : LiveBorder.Summary(f))
        };

        // The four one-hour controls are also available in a clean checkout.
        // A stronger checkpoint trajectory always wins over an imported seed.
        internal void ImportOrbits()
        {
            using var doc = JsonDocument.Parse(File.ReadAllBytes("tools/Rank47/Corrections/orbit-starts.json"));
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                var factors = row.GetProperty("factors");
                if (Skip47 && factors.GetArrayLength() >= 47 * Width)
                    continue;
                OfferOrbit(7, "orbit/" + row.GetProperty("name").GetString(),
                    factors.Deserialize<int[]>()!, row.GetProperty("errors").GetInt32());
            }
            BridgeOrbits();
        }

        internal void BridgeOrbits(bool queueHitsOnly = false, int ceiling = 48)
        {
            foreach (var lane in Modular.Lanes.Where(l => l.P is 7 or 11 or 13 && l.Rank is >= 40 and <= 47 &&
                (!Skip47 || l.Rank < 47) && l.BestErrors > 0 && l.BestErrors <= OrbitLimit(l.Rank)))
            {
                string name = "orbit/" + lane.Name;
                if (PrimeLanes.Any(l => l.Rank == lane.Rank && l.P == lane.P && l.Origin == name &&
                    l.OrbitErrors > 0 && l.OrbitErrors <= lane.BestErrors))
                    continue;
                var x = lane.Leader.SelectMany(b => b.Factors.Select((v, i) => i % Width < 16 ? Mod(v * b.Weight, lane.P) : Mod(v, lane.P))).ToArray();
                if (HasProducts(x))
                    OfferOrbit(lane.P, name, x, lane.BestErrors, queueHitsOnly, ceiling);
            }
        }

        private int[]? OfferOrbit(int p, string name, int[] x, int initial, bool queueHitsOnly = false, int ceiling = 48)
        {
            int rank = x.Length / Width;
            var (sparse, errors, basisInv) = SparseOrbitWithFrame(x, p, initial, maxSteps: initial > 64 ? 48 : 64);
            int absorbed = 0;
            if (errors > 0 && (name.StartsWith("loop/", StringComparison.Ordinal) || name.StartsWith("tied/", StringComparison.Ordinal)))
                (sparse, errors, absorbed) = AbsorbAndRefill(sparse, p);
            if (errors == 0)
            {
                QueueWorkerHit(sparse, p);
                return queueHitsOnly ? null : TakeWorkerProof(ceiling);
            }
            AddPrime(p, name, sparse, errors, basisInv);
            var start = PrimeLanes.Single(l => l.P == p && l.Rank == rank && l.Origin == name);
            start.Absorptions += absorbed;
            if (start.OrbitErrors == 0 || initial < start.OrbitErrors)
            {
                start.OrbitErrors = initial;
                start.BasisErrors = errors;
            }
            if (p == 7 && rank >= 46 && errors <= 64)
            {
                Defect.Seed(initial <= 64 ? x : sparse, 7);
                Defect.Protect(name, sparse, errors, queue: false);
            }
            return null;
        }

        internal int[]? OfferOrbitForTest(int p, string name, int[] x, int initial) =>
            OfferOrbit(p, name, x, initial);

        internal static (int Rank, int P) ModularRoute(int slot, long visit)
        {
            // Every eighth background job starts directly at a smaller rank.
            // Rotate primes independently of rank across complete cycles.
            if (visit % 8 == 7)
            {
                long turn = visit / 8;
                return (40 + (int)((turn + 3 * slot) % 6), ((turn / 6 + slot) % 3) switch { 0 => 7, 1 => 11, _ => 13 });
            }
            return (47 - slot, (visit % 8) switch { 0 => 5, 1 => 101, 3 => 11, 5 => 13, _ => 7 });
        }

        public long FractionalVisits { get; set; }
        private void StartModular(int slot, int seed)
        {
            if (modularJob != null)
                return;
            workspace ??= JsonSerializer.Deserialize<LiveModularOrbit>(JsonSerializer.SerializeToUtf8Bytes(Modular))!;
            long visit = ModularVisits[slot]++;
            if (visit % 16 == 6)
            {
                long turn = FractionalVisits++;
                modularJob = Task.Run(() => workspace.FractionalStep(turn, seed));
                return;
            }
            var (rank, p) = ModularRoute(slot, visit);
            modularJob = Task.Run(() => (p, workspace.Step(rank, p, seed)));
        }

        private void StartResearch(int slot, int seed)
        {
            bool needAnalysis = analysisJobs[slot] == null && Visits[slot] >= Analysis[slot].NextVisit;
            bool needBorder = borderJobs[slot] == null && Visits[slot] % 12 == 1;
            bool needRecover = recoverJobs[slot] == null && Visits[slot] % 4 == 1;
            if (!needAnalysis && !needBorder && !needRecover)
                return;
            var leaders = Leaders.Skip(slot * Caps.Length).Take(Caps.Length).OfType<Candidate>()
                .DistinctBy(c => Fingerprint(c.Factors)).ToArray();
            if (leaders.Length == 0)
                return;
            if (needAnalysis)
                StartAnalysis(slot, seed, leaders);
            if (needBorder)
            {
                int degree = 1 + (int)(DegreeVisits[slot]++ % 3);
                int index = (degree - 1) * 2 + slot;
                var basis = leaders[seed % leaders.Length];
                var prior = BorderTrials[index] % 7 == 0 ? null : Border[index];
                borderJobs[slot] = Task.Run(() =>
                {
                    var fit = LiveBorder.Search(basis.Factors, prior, seed, sweeps: degree == 1 ? 12 : 5, degree: degree);
                    return (fit, ReferenceEquals(fit, prior) ? null : LiveBorder.Certificate(fit));
                });
            }
            if (recoverJobs[slot] != null || Visits[slot] % 4 != 1)
                return;
            var streams = new[] { ComplexBest[slot], WideFits[slot] }.OfType<Stream>()
                .Concat(GpuCapBest.Skip(slot * Caps.Length).Take(Caps.Length).OfType<Stream>())
                .Concat(leaders.Select(c => new Stream(c.Factors, null, 0, 0)))
                .Concat(Recent[slot].Take(1).Select(c => new Stream(c.Factors, null, 0, 0)));
            foreach (var item in streams)
            {
                ulong key = Fingerprint(item.Real) ^ (item.Imaginary == null ? 0 : System.Numerics.BitOperations.RotateLeft(Fingerprint(item.Imaginary), 17));
                if (Recovered[slot].Contains(key))
                    continue;
                Recovered[slot] = [.. Recovered[slot].TakeLast(127), key];
                recoverJobs[slot] = Task.Run(() => LiveReconstruction.Recover(item.Real, item.Imaginary));
                break;
            }
        }

        internal void QueuePendingCertificate(string json, string? borderLabel = null)
        {
            for (int i = 0; i < PendingCertificates.Count; i++)
            {
                if (PendingCertificates[i].BorderLabel == borderLabel && PendingCertificates[i].Json == json)
                    return;
            }
            PendingCertificates.Add(new(json, borderLabel));
        }

        internal void FlushPendingCertificates()
        {
            while (PendingCertificates.Count > 0)
            {
                var entry = PendingCertificates[0];
                if (entry.BorderLabel is { } label)
                {
                    string? extractedJson;
                    try
                    {
                        LiveReconstruction.ValidateBorderCertificateJson(entry.Json, out extractedJson);
                    }
                    catch (Exception ex) when (ex is JsonException or InvalidDataException or InvalidOperationException or FormatException or OverflowException or KeyNotFoundException)
                    {
                        PendingCertificates.RemoveAt(0);
                        throw new InvalidDataException($"Rejected invalid pending border certificate '{label}'.", ex);
                    }

                    string folder = Path.Combine(directory, "certificates", "formal");
                    Directory.CreateDirectory(folder);
                    string path = Path.Combine(folder, label + ".json");
                    File.WriteAllText(path + ".tmp", entry.Json);
                    File.Move(path + ".tmp", path, true);
                    BorderProofs[label] = path;
                    if (extractedJson != null)
                    {
                        PendingCertificates[0] = new(extractedJson, null);
                        continue;
                    }
                    PendingCertificates.RemoveAt(0);
                    continue;
                }

                int rank;
                bool rational;
                string tag;
                try
                {
                    LiveReconstruction.ValidateCertificateJson(entry.Json, out rank, out rational, out tag);
                }
                catch (Exception ex) when (ex is JsonException or InvalidDataException or InvalidOperationException or FormatException or OverflowException or KeyNotFoundException)
                {
                    PendingCertificates.RemoveAt(0);
                    throw new InvalidDataException("Rejected invalid pending certificate before publication.", ex);
                }

                PublishValidatedCertificate(entry.Json, rank, rational, tag);
                PendingCertificates.RemoveAt(0);
            }
        }

        private void PublishValidatedCertificate(string json, int rank, bool rational, string tag)
        {
            if (rank >= Certificates.GetValueOrDefault(tag, int.MaxValue))
                return;
            string folder = Path.Combine(directory, "certificates", tag, rank.ToString());
            Directory.CreateDirectory(folder);
            string path = Path.Combine(folder, $"improvement-{rank}.json");
            File.WriteAllText(path + ".tmp", json);
            File.Move(path + ".tmp", path, true);
            if (rational)
                DyadicGpuSearch.Verify(folder);
            Certificates[tag] = rank;
            Console.WriteLine($"Verified {tag} formula of rank {rank} saved in {path}");
        }

        private void Publish(string json)
        {
            QueuePendingCertificate(json);
            if (!deferCertificateFlush)
                FlushPendingCertificates();
        }

        public void PromoteResearch(int round, Candidate[][] population, Progress[] history,
            ref int? verifiedRank, ref double[]? source)
        {
            if (!Certificates.TryGetValue("rational", out int rank) || rank >= (verifiedRank ?? 48))
                return;
            if (rank < 34)
                throw new InvalidDataException("Discovery outside the portfolio");
            var parent = ImportResearchIdentity(directory, rank);
            verifiedRank = rank;
            source = Promote(parent, round, population, history, true);
            Console.WriteLine($"Promoted verified rational rank {rank} at round {round}");
        }

        private void PublishBorder(string certificate, string label)
        {
            QueuePendingCertificate(certificate, label);
            if (!deferCertificateFlush)
                FlushPendingCertificates();
        }

        internal int[]? CollectResearch(int slot, bool finish, bool queueHitsOnly = false, int ceiling = 48)
        {
            if (borderJobs[slot] is { } job && (finish || job.IsCompleted))
            {
                borderJobs[slot] = null;
                var (result, certificate) = job.GetAwaiter().GetResult();
                int index = (result.Degree - 1) * 2 + slot;
                BorderTrials[index]++;
                if (result.Loss < (Border[index]?.Loss ?? double.MaxValue))
                    Border[index] = result;
                if (certificate != null)
                    PublishBorder(certificate, $"border-{47 - slot}-{result.Degree}");
            }
            if (recoverJobs[slot] is { } task && (finish || task.IsCompleted))
            {
                recoverJobs[slot] = null;
                ReconstructionTrials[slot]++;
                if (task.GetAwaiter().GetResult() is { } json)
                    Publish(json);
            }
            if (modularJob is { } pending && (finish || pending.IsCompleted))
            {
                modularJob = null;
                var (p, x) = pending.GetAwaiter().GetResult();
                Modular = workspace!.ShallowSnapshot();
                if (p is 7 or 11 or 13)
                    BridgeOrbits(queueHitsOnly, ceiling);
                if (!FieldResidual(x, p).Any(v => v != 0))
                {
                    QueueWorkerHit(x, p);
                    return queueHitsOnly ? null : TakeWorkerProof(ceiling);
                }
                if (x.Length / Width is 46 or 47 && p is not (11 or 13) && HasProducts(x))
                    Defect.Seed(x, p);
            }
            return null;
        }

        private void CollectResearchForDrain(int slot, ref List<Exception>? errors)
        {
            if (borderJobs[slot] is { } job)
            {
                borderJobs[slot] = null;
                try
                {
                    var (result, certificate) = job.GetAwaiter().GetResult();
                    int index = (result.Degree - 1) * 2 + slot;
                    BorderTrials[index]++;
                    if (result.Loss < (Border[index]?.Loss ?? double.MaxValue))
                        Border[index] = result;
                    if (certificate != null)
                        PublishBorder(certificate, $"border-{47 - slot}-{result.Degree}");
                }
                catch (Exception ex)
                {
                    errors ??= [];
                    errors.Add(ex);
                }
            }
            if (recoverJobs[slot] is { } task)
            {
                recoverJobs[slot] = null;
                try
                {
                    ReconstructionTrials[slot]++;
                    if (task.GetAwaiter().GetResult() is { } json)
                        Publish(json);
                }
                catch (Exception ex)
                {
                    errors ??= [];
                    errors.Add(ex);
                }
            }
            if (modularJob is { } pending)
            {
                modularJob = null;
                try
                {
                    var (p, x) = pending.GetAwaiter().GetResult();
                    Modular = workspace!.ShallowSnapshot();
                    if (p is 7 or 11 or 13)
                        BridgeOrbits(queueHitsOnly: true);
                    if (!FieldResidual(x, p).Any(v => v != 0))
                        QueueWorkerHit(x, p);
                    else if (x.Length / Width is 46 or 47 && p is not (11 or 13) && HasProducts(x))
                        Defect.Seed(x, p);
                }
                catch (Exception ex)
                {
                    errors ??= [];
                    errors.Add(ex);
                }
            }
        }
    }
}
