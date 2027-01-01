using System.Diagnostics;
using System.Runtime.InteropServices;

internal static partial class DyadicGpuSearch
{
    [LibraryImport("kernel32.dll")]
    private static partial uint SetThreadExecutionState(uint flags);

    internal static uint AuditSample(uint seed, long audit, int walks) =>
        (uint)((seed + audit % walks * 104729L) % walks);

    internal static void Run(string[] args)
    {
        int walks = 4096, steps = 1024, capacity = 4096, magnitude = 2, denominator = 8, restartBatches = 128;
        long batchLimit = long.MaxValue;
        double minutes = 15;
        double portfolioPeriodSeconds = 600;
        uint seed = 20261212;
        int policy = 2;
        string directory = "results/dyadic-gpu";
        string? startWitness = null;
        for (int index = 1; index < args.Length; index++)
        {
            string option = args[index];
            if (index + 1 >= args.Length)
                throw new ArgumentException($"Missing value for {option}");
            string value = args[++index];
            switch (option)
            {
                case "--walks":
                    walks = int.Parse(value);
                    break;
                case "--steps":
                    steps = int.Parse(value);
                    break;
                case "--capacity":
                    capacity = int.Parse(value);
                    break;
                case "--magnitude":
                    magnitude = int.Parse(value);
                    break;
                case "--denominator":
                    denominator = int.Parse(value);
                    break;
                case "--restart-batches":
                    restartBatches = int.Parse(value);
                    break;
                case "--batches":
                    batchLimit = long.Parse(value);
                    break;
                case "--minutes":
                    minutes = double.Parse(value);
                    break;
                case "--portfolio-period-seconds":
                    portfolioPeriodSeconds = double.Parse(value);
                    break;
                case "--seed":
                    seed = uint.Parse(value);
                    break;
                case "--policy":
                    policy = value switch { "explore" => 0, "guided" => 1, "mixed" => 2, "portfolio" => 5, "bridge-tabu" => 4, "bridge" => 3, _ => throw new ArgumentException("Policy must be explore, guided, mixed, bridge, bridge-tabu or portfolio") };
                    break;
                case "--output":
                    directory = value;
                    break;
                case "--start-witness":
                    startWitness = Path.GetFullPath(value);
                    break;
                default:
                    throw new ArgumentException($"Unknown dyadic GPU option {option}");
            }
        }
        if (walks < 1 || walks > 8192 || steps < 1 || steps > 8192 || capacity < 49 || capacity > 8192 || magnitude < 1 || magnitude > 64 ||
            denominator < 1 || denominator > 512 || (denominator & (denominator - 1)) != 0 || restartBatches < 1 || (long)restartBatches * steps > 1048576 ||
            batchLimit < 0 || !double.IsFinite(minutes) || minutes < 0 || minutes > 1440 || !double.IsFinite(portfolioPeriodSeconds) || portfolioPeriodSeconds < 2 || portfolioPeriodSeconds > 3600)
            throw new ArgumentOutOfRangeException(nameof(args));
        directory = Path.GetFullPath(directory);
        Directory.CreateDirectory(directory);
        using FileStream runLock = new(Path.Combine(directory, "run.lock"), FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);
        if (File.Exists(Path.Combine(directory, "settings.json")))
            throw new InvalidOperationException("Use a fresh dyadic GPU output directory; device-state resume is not implemented");
        DyadicBounds bounds = new(capacity, magnitude, denominator);
        DyadicTerm[] initial;
        string seedOrigin;
        if (startWitness == null)
        {
            initial = DyadicReachability.StartingFormula();
            seedOrigin = "Integer rank-49 formula; no published rank-48 target used";
        }
        else
        {
            var (witness, sha256) = DyadicGpu.ReplayWitness(startWitness);
            initial = witness.Candidate;
            seedOrigin = $"Verified candidate from {startWitness}; SHA256={sha256}";
            Program.Save(Path.Combine(directory, "seed-witness.json"), witness);
        }
        if (policy is 3 or 4 && initial.Length > 64)
            throw new ArgumentException("Bridge supports at most 64 initial terms");
        _ = new DyadicState(initial, 4, bounds);
        DyadicTerm[] best = initial, episodeInitial = initial;
        DyadicRules.Check(initial, 4);
        long Score(DyadicTerm[] terms) => terms.LongLength * 1000000 + terms.Sum(term => (long)term.U.Count(value => value != 0) + term.V.Count(value => value != 0) + term.W.Count(value => value != 0));
        long bestScore = Score(best), batches = 0, proposals = 0, improvements = 0, audits = 0;
        long[] accepted = new long[6];
        int peakSlots = initial.Length, guidedPeakSlots = 0;
        long rankReductions = 0, localRestarts = 0, skippedCandidates = 0;
        long episodes = 0;
        int episodeBatches = 0, episodePolicy = -1;
        uint episodeSeed = seed;
        long[] policySteps = new long[5];
        double[] policySeconds = new double[5];
        DyadicGpuBatch? latest = null;
        double? firstImprovementSeconds = null;
        double gpuMilliseconds = 0, lastBatchMilliseconds = 0, nextReport = 0;
        using var stop = new SearchStop(Path.Combine(directory, "stop"));
        Stopwatch timer = Stopwatch.StartNew();
        DateTime startedUtc = DateTime.UtcNow;
        bool keepAwake = false;
        string phase = "running";
        string? failure = null;
        void SaveStatus(string? error = null)
        {
            Program.Save(Path.Combine(directory, "status.json"), new
            {
                phase,
                pid = Environment.ProcessId,
                updatedUtc = DateTime.UtcNow,
                batches,
                proposals,
                accepted = DyadicGpu.Kinds.Select((kind, index) => (kind, count: accepted[index])).ToDictionary(entry => entry.kind, entry => entry.count),
                rejected = proposals - localRestarts - accepted.Sum(),
                moveProposals = proposals - localRestarts,
                bestRank = best.Length,
                bestNonzeroCoefficients = bestScore % 1000000,
                improvements,
                audits,
                peakSlots,
                policy = PolicyName(policy),
                guidedPeakSlots,
                rankReductions,
                localRestarts,
                skippedCandidates,
                meanCurrentSlots = latest?.MeanSlots,
                meanCurrentRank = latest?.MeanRank,
                walksAtOwnBestRank = latest?.AtBestRank,
                walksAtCapacity = latest?.AtCapacity,
                exploratoryWalks = latest?.ExploratoryWalks,
                firstImprovementSeconds,
                improvementsPerGpuHour = improvements * 3600000 / Math.Max(1, gpuMilliseconds),
                activePolicy = episodePolicy < 0 ? null : PolicyName(episodePolicy),
                policySteps = Enumerable.Range(0, 5).ToDictionary(PolicyName, index => policySteps[index]),
                policySeconds = Enumerable.Range(0, 5).ToDictionary(PolicyName, index => policySeconds[index]),
                seconds = timer.Elapsed.TotalSeconds,
                proposalsPerSecond = proposals / Math.Max(.001, timer.Elapsed.TotalSeconds),
                gpuMilliseconds,
                lastBatchMilliseconds,
                walks,
                steps,
                bounds,
                restartBatches,
                startedUtc,
                requestedFinishUtc = startedUtc.AddMinutes(minutes),
                keepAwake,
                episode = Math.Max(0, episodes - 1),
                episodeBatches,
                error = error ?? failure,
                initialRank = initial.Length,
                seedOrigin,
                scope = "Exact dyadic CUDA search from the recorded verified seed; finite random search has no rank-reduction guarantee"
            });
        }
        string dyadicLibrary = OperatingSystem.IsWindows() ? "matrix_dyadic.dll" : "libmatrix_dyadic.so";
        string[] sources =
        [
            "native/dyadic.cu", "src/DyadicGpu.cs", "src/DyadicGpuSearch.cs", "src/DyadicRules.cs",
            "src/IndependentVerifier.cs", Path.Combine(AppContext.BaseDirectory, dyadicLibrary),
            Path.Combine(AppContext.BaseDirectory, "MatrixSearch.dll")
        ];
        Program.Save(Path.Combine(directory, "settings.json"), new
        {
            version = 2,
            seed,
            walks,
            steps,
            bounds,
            restartBatches,
            batchLimit,
            minutes,
            portfolioPeriodSeconds,
            grid = DyadicRules.Grid,
            policy = PolicyName(policy),
            initialRank = initial.Length,
            seedOrigin,
            backend = "CUDA exact scaled int32 with int64 intermediates",
            startedUtc,
            sourceSha256 = sources.ToDictionary(path => path, FileInput.Sha256),
            score = "nonzero rank first, then nonzero coefficient count; legal proposed worsening accepted; no addition or runtime claim",
            restartParent = "Three of four episodes start from the best verified formula; every fourth starts from the recorded initial seed",
            policyDescription = "Bridge-tabu skips split and flip alternatives found in a 1024-entry direct-mapped per-walk formula hash cache. Bridge scans all pairs for flips and merges, splits toward existing factors and tries a paired flip, with 1/2/4 extra slots and 64/128/256/512-step restores. Guided walks prefer exact cancellation ratios, canonical rescaling and merges; split/insert proposals limited to best rank plus 0/1/2/4 slots. Stalled guided walks restore their own best state every 2048/4096/8192 steps without resetting RNG. Mixed keeps one in 32 walks exploratory. Portfolio uses guided batches for 90% of each wall-time period and exploratory batches for 10%; switches start fresh episodes."
        });
        Program.Save(Path.Combine(directory, "initial.json"), DyadicReachability.Export(initial, seedOrigin));
        Program.Save(Path.Combine(directory, "best.json"), DyadicReachability.Export(best, "Initial formula; no improvement yet"));
        Program.Save(Path.Combine(directory, "best-witness.json"), new DyadicGpuWitness(512, seed, 0, 0, bounds, initial, best, policy == 5 ? 1 : policy));
        SaveStatus();
        try
        {
            if (OperatingSystem.IsWindows())
            {
                if (SetThreadExecutionState(0x80000001) == 0)
                    throw new InvalidOperationException("Could not prevent idle sleep during the GPU search");
                keepAwake = true;
            }
            while (batches < batchLimit && timer.Elapsed.TotalMinutes < minutes && !stop.IsRequested)
            {
                int activePolicy = policy == 5 ? (timer.Elapsed.TotalSeconds % portfolioPeriodSeconds < portfolioPeriodSeconds * .9 ? 1 : 0) : policy;
                bool reset = episodeBatches == 0 || episodeBatches >= restartBatches || activePolicy != episodePolicy, audit = batches % 8 == 0;
                if (reset)
                {
                    episodeInitial = episodes % 4 == 0 ? initial : best;
                    episodeSeed = unchecked(seed + (uint)episodes);
                    episodeBatches = 0;
                    episodePolicy = activePolicy;
                    episodes++;
                }
                Stopwatch batchTimer = Stopwatch.StartNew();
                uint sample = AuditSample(seed, audits, walks);
                DyadicGpuBatch batch = DyadicGpu.Batch(episodeInitial, bounds, walks, steps, unchecked(episodeSeed + (uint)episodeBatches), reset, audit, policy: activePolicy, auditSample: sample);
                latest = batch;
                gpuMilliseconds += batch.Milliseconds;
                peakSlots = Math.Max(peakSlots, batch.PeakSlots);
                guidedPeakSlots = Math.Max(guidedPeakSlots, batch.GuidedPeakSlots);
                rankReductions += batch.RankReductions;
                localRestarts += batch.Restarts;
                skippedCandidates += batch.SkippedCandidates;
                for (int index = 0; index < accepted.Length; index++)
                    accepted[index] += batch.Accepted[index];
                batches++;
                episodeBatches++;
                proposals += (long)walks * steps;
                policySteps[activePolicy] += (long)walks * steps;
                for (int slot = 0; slot < 4; slot++)
                {
                    DyadicTerm[] candidate = batch.Selected[slot];
                    if (batch.Walks[slot] < 0 || candidate.Length == 0 || Score(candidate) >= bestScore)
                        continue;
                    DyadicRules.Check(candidate, 4);
                    best = candidate;
                    bestScore = Score(best);
                    improvements++;
                    firstImprovementSeconds ??= timer.Elapsed.TotalSeconds;
                    DyadicGpuWitness witness = new(512, episodeSeed, batch.Walks[slot], batch.Steps[slot], bounds, episodeInitial, best, activePolicy);
                    Program.Save(Path.Combine(directory, $"improvement-{improvements:D6}.json"), witness);
                    Program.Save(Path.Combine(directory, "best-witness.json"), witness);
                    Program.Save(Path.Combine(directory, "best.json"),
                        DyadicReachability.Export(best, $"Blind CUDA walk seed={episodeSeed}, walk={batch.Walks[slot]}, steps={batch.Steps[slot]}"));
                    Console.WriteLine($"Improvement {improvements}: rank {best.Length}, {bestScore % 1000000} nonzero coefficients, batch {batches}");
                }
                if (audit)
                {
                    if (batch.Walks[4] != sample)
                        throw new InvalidOperationException("CUDA returned an unexpected audit index");
                    DyadicRules.Check(batch.Selected[4], 4);
                    audits++;
                    Program.Save(Path.Combine(directory, "audit.json"),
                        DyadicReachability.Export(batch.Selected[4], $"Current-state audit: batch={batches}, seed={episodeSeed}, walk={batch.Walks[4]}"));
                }
                lastBatchMilliseconds = batchTimer.Elapsed.TotalMilliseconds;
                policySeconds[activePolicy] += lastBatchMilliseconds / 1000;
                if (timer.Elapsed.TotalSeconds >= nextReport)
                {
                    SaveStatus();
                    nextReport = timer.Elapsed.TotalSeconds + 5;
                    Console.WriteLine($"{proposals:N0} proposals, {accepted.Sum():N0} accepted, best rank {best.Length}, mean current rank {batch.MeanRank:F1}, guided peak {guidedPeakSlots} slots, {proposals / timer.Elapsed.TotalSeconds:N0} proposals/s");
                }
            }
            phase = "verifying";
            SaveStatus();
            DyadicGpu.ReplayWitness(Path.Combine(directory, "best-witness.json"));
            Verify(directory);
            phase = stop.IsRequested ? "stopped" : "completed";
            SaveStatus();
            Console.WriteLine($"CUDA dyadic search {phase}: {proposals:N0} proposals, best rank {best.Length}; independent Fraction verification passed");
        }
        catch (Exception exception)
        {
            phase = "failed";
            failure = exception.ToString();
            SaveStatus();
            throw;
        }
        finally
        {
            if (keepAwake)
            {
                SetThreadExecutionState(0x80000000);
                keepAwake = false;
                SaveStatus();
            }
        }
    }

    private static string PolicyName(int policy) => policy switch { 0 => "explore", 1 => "guided", 2 => "mixed", 3 => "bridge", 4 => "bridge-tabu", _ => "portfolio" };

    internal static void Verify(string directory) =>
        IndependentVerifier.VerifyDyadicGpu(directory);
}
