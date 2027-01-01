using System.Diagnostics;

internal static partial class RankGpu
{
    // A single invocation can resume an earlier population and move from live search
    // to the ordinary portfolio when a verified identity changes the target rank.
    private sealed partial class SearchRun
    {
        private readonly RunArguments request;
        private readonly string directory;
        private readonly Options settings;
        private readonly LiveState? live;
        private readonly bool skip47;
        private readonly Budget budget;
        private readonly Candidate[][] population;
        private readonly Progress[] history;
        private readonly int[] order;
        private readonly int[] scheduledRanks;
        private readonly Progress[] scheduledHistory;
        private readonly int initialRounds;
        private readonly double initialSeconds;
        private readonly Stopwatch timer = new();
        private DateTime started;
        private double minutes;
        private double nextReport;
        private double nextCoreStatus;
        private int completed;
        private int? verifiedRank;
        private bool verifiedControl;
        private double[]? source;
        private SymmetryTrial? trial;
        private RecordStore? records;

        private bool Finished => verifiedRank != null && (!settings.Portfolio || verifiedRank <= OrdinaryFloor);
        private Candidate? Best(int slot) => population[slot].FirstOrDefault();

        internal SearchRun(RunArguments request, Checkpoint checkpoint, string sourceCopy, bool fallback)
        {
            this.request = request;
            directory = request.Directory;
            this.fallback = fallback;
            initialSeconds = checkpoint.Seconds;
            initialRounds = completed = checkpoint.Rounds;
            settings = checkpoint.Options;
            live = checkpoint.Live;
            skip47 = live?.Allocation.Skip47 == true;
            live?.ConfigureFieldTrials(
                Environment.GetEnvironmentVariable("MATRIX_LOWER_TRIAL_SCALE"),
                Environment.GetEnvironmentVariable("MATRIX_LOWER_PRIME_TRIAL_SCALE"),
                Environment.GetEnvironmentVariable("MATRIX_LOWER_JOINT_TRIAL_SCALE"));
            budget = checkpoint.Schedule ?? new();
            if (settings.Portfolio)
                budget.Restore(checkpoint.Rounds - (checkpoint.History?.FirstOrDefault()?.Core?.Rounds ?? 0));
            source = settings.Source == null ? null : Load(sourceCopy);
            if (request.SymmetrySeconds > 0 && (!settings.Portfolio || !settings.Explore || source?.Length != 48 * Width))
                throw new ArgumentException("Symmetry trials require the exploratory portfolio and a rank-48 source");
            population = checkpoint.Elites.Select(group => group.OfType<Candidate>().OrderBy(item => item.Loss).ToArray()).ToArray();
            history = RestoreRunHistory(checkpoint, directory, request.Core);
            if (request.Injections.Length > 0)
                InjectCandidates(request.Injections);

            order = Enumerable.Range(0, settings.Ranks.Length).OrderByDescending(slot => settings.Ranks[slot]).ToArray();
            scheduledRanks = settings.Portfolio ? settings.Ranks[..OrdinarySlots] : settings.Ranks;
            scheduledHistory = settings.Portfolio ? history[..OrdinarySlots] : history;
            double[]? recovered = settings.Portfolio ? RestoreIdentity(directory, checkpoint.Solved) : null;
            verifiedRank = recovered?.Length / Width;
            if (recovered != null)
                source = Promote(recovered, completed, population, history, verifiedRank != checkpoint.Solved);
        }

        private void InjectCandidates(string[] paths)
        {
            Candidate[][] extra = ImportWarmStarts(paths, settings.Ranks, settings.Ranks.Select(_ => new Progress()).ToArray(), false);
            for (int slot = 0; slot < population.Length; slot++)
            {
                if (extra[slot].Length == 0)
                    continue;
                if (settings.Ranks[slot] == 48)
                    throw new ArgumentException("Rank 48 cannot receive injected candidates");
                Inject(population, history, slot, extra[slot]);
            }
        }

        private void RestoreRecords(Checkpoint checkpoint, string checkpointPath, StartIndex? archive)
        {
            if (!request.Resume || archive != null && checkpoint.Archive == null)
            {
                Program.SaveCheckpoint(checkpointPath, checkpoint with { Archive = archive?.Mark, History = history, Elites = population });
                if (archive != null)
                    File.Delete(Path.Combine(directory, StartIndex.FileName + ".import"));
            }
            if (!settings.Portfolio || archive == null)
                return;

            records = new(directory, archive.Mark.Id, settings.Seed);
            foreach (int slot in order)
            {
                int r = settings.Ranks[slot];
                if (r >= (verifiedRank ?? 48) || (skip47 && r == 47))
                    continue;
                population[slot] = records.Recover(r, population[slot], history[slot]);
                records.CaptureRank(r, completed, population[slot], history[slot]);
            }
        }

        internal void Execute(Checkpoint checkpoint, string checkpointPath) =>
            ExecuteCore(checkpoint, checkpointPath, skipNativePrecheck: false);

        internal void ExecuteCore(Checkpoint checkpoint, string checkpointPath, bool skipNativePrecheck)
        {
            using StartIndex? archive = settings.Explore ? new(directory, checkpoint.Archive, settings.Ranks, history) : null;
            RestoreRecords(checkpoint, checkpointPath, archive);
            using CheckpointWriter writer = new(checkpointPath, completed);
            live?.Initialize(population, completed, directory, verifiedRank);
            using var stop = new SearchStop(Path.Combine(directory, "stop"));
            timer.Start();
            if (request.Resume && settings.Ranks.Contains(48) && File.Exists(Path.Combine(directory, "best.json")))
            {
                if (settings.Ranks.Length == 1)
                    throw new InvalidOperationException("This run already saved an exact control");
                DyadicGpuSearch.Verify(directory);
                verifiedControl = true;
            }
            started = DateTime.UtcNow;
            trial = request.SymmetrySeconds > 0 && verifiedRank == null ? new(started, request.SymmetrySeconds) : null;
            minutes = request.DeadlineUtc is DateTime until ? Math.Max(0, (until - started).TotalMinutes) : request.Minutes;
            int rejectedAtStart = live?.RejectedCertificates.Count ?? 0;

            try
            {
                var audits = new ReleaseWorker();
                // Resume queued endpoints and pending certificates even if the restored rank or a stop file prevents another live round.
                if (live != null)
                {
                    live.FlushPendingCertificates();
                    while (live.TakeWorkerProof(verifiedRank ?? 48) is { } pendingProof)
                        PromoteLiveOrRequeue(live, pendingProof);
                    live.PromoteResearch(completed, population, history, ref verifiedRank, ref source);
                }
                if (!skipNativePrecheck && !Finished && completed - initialRounds < request.Rounds && timer.Elapsed.TotalMinutes < minutes &&
                    (request.DeadlineUtc == null || DateTime.UtcNow < request.DeadlineUtc) && !stop.IsRequested)
                {
                    NativeArtifacts.EnsureForSearch(requireLiveSat: live != null);
                }
                Status(writer, archive, "running");
                while (!Finished && completed - initialRounds < request.Rounds && timer.Elapsed.TotalMinutes < minutes &&
                    (request.DeadlineUtc == null || DateTime.UtcNow < request.DeadlineUtc) && !stop.IsRequested)
                {
                    RunRound(audits, writer, archive);
                }

                if (live != null)
                {
                    var drained = live.Drain(population, history, completed);
                    for (int i = 0; i < drained.Count; i++)
                    {
                        try
                        {
                            if (!PromoteLive(drained[i]))
                                live.QueueVerifiedProof(drained[i]);
                        }
                        catch
                        {
                            for (int j = i; j < drained.Count; j++)
                                live.QueueVerifiedProof(drained[j]);
                            throw;
                        }
                    }
                    live.PromoteResearch(completed, population, history, ref verifiedRank, ref source);
                }
                audits.Tick(history, settings.Ranks, verifiedRank ?? (skip47 ? 47 : 48), true);
                trial?.End(directory);
                string phase = Finished ? "verified" : stop.IsRequested ? "stopped" : "completed";
                SaveCheckpoint(writer, archive, final: true);
                Status(writer, archive, phase);
                Console.WriteLine($"Rank search {phase} after {completed} complete rounds. Exact solution: {verifiedRank.HasValue}");
            }
            catch (Exception exception)
            {
                if (live != null)
                {
                    int? beforeVerified = verifiedRank;
                    live.DrainIntoQueue(population, history, completed, out _);
                    bool promotedOnFault = false;
                    while (true)
                    {
                        int[]? emergencyProof;
                        try
                        {
                            emergencyProof = live.TakeWorkerProof(verifiedRank ?? 48);
                        }
                        catch
                        {
                            break;
                        }
                        if (emergencyProof == null)
                            break;
                        try
                        {
                            if (PromoteLive(emergencyProof))
                                promotedOnFault = true;
                            else
                                live.QueueVerifiedProof(emergencyProof);
                        }
                        catch
                        {
                            live.QueueVerifiedProof(emergencyProof);
                            break;
                        }
                    }
                    try
                    {
                        live.PromoteResearch(completed, population, history, ref verifiedRank, ref source);
                    }
                    catch
                    {
                        // Preserve the primary round exception below after persisting any verified proofs.
                    }
                    // Persist quarantine even when rejecting the last entry emptied the retry queue.
                    if (promotedOnFault || verifiedRank != beforeVerified || live.RejectedCertificates.Count != rejectedAtStart ||
                        live.PendingWorkerHits.Count > 0 || live.PendingCertificates.Count > 0 || live.Walk.Pending.Count > 0)
                    {
                        try
                        {
                            SaveCheckpoint(writer, archive, final: true);
                        }
                        catch
                        {
                            // Keep the original round exception primary.
                        }
                    }
                }
                Status(writer, archive, "failed", exception.Message);
                throw;
            }
            finally
            {
                live?.Dispose();
            }
        }

        private void SaveCheckpoint(CheckpointWriter writer, StartIndex? archive, bool final)
        {
            Checkpoint state = new(settings, completed, population, initialSeconds + timer.Elapsed.TotalSeconds,
                history, settings.Portfolio ? budget : null, archive?.Mark, settings.Portfolio ? verifiedRank : null, live);
            writer.Save(state, final);
        }

        private void RunRound(ReleaseWorker audits, CheckpointWriter writer, StartIndex? archive)
        {
            int? previousRank = verifiedRank;
            LiveState? scheduler = previousRank is null or 47 ? live : null;
            (CoreArm Arm, double? Loss)? core = null;
            if (scheduler != null)
                RunLiveRound(scheduler, archive);
            else
            {
                if (settings.Explore)
                    audits.Tick(history, settings.Ranks, verifiedRank ?? 48);
                bool focused = trial is { EndedUtc: null } && DateTime.UtcNow < trial.UntilUtc && verifiedRank == null;
                if (!focused)
                    trial?.End(directory);

                // Arm 4 spends its share on the ordinary numerical search.
                bool coreActive = live == null && !focused && verifiedRank == null && history[0].Core != null;
                int coreIndex = coreActive ? NextCore(history[0].Core!) : 4;
                if (coreIndex == 4)
                    RunNumericalRound(focused, coreActive ? timer.Elapsed.TotalMilliseconds : null, archive);
                else
                    core = RunCoreSearch(coreIndex);
            }

            // Save only complete rounds. A promotion must reach disk before searching the next rank.
            completed++;
            bool promoted = previousRank != verifiedRank;
            long tSave = Phases.Mark();
            SaveCheckpoint(writer, archive, final: promoted);
            Phases.Named("run.saveCheckpoint", tSave);
            if (scheduler != null)
            {
                if (timer.Elapsed.TotalSeconds < nextReport && !promoted)
                    return;
                long tStatus = Phases.Mark();
                Status(writer, archive, "running");
                Phases.Named("run.status", tStatus);
                Console.WriteLine($"Round {completed}, live visits {string.Join('/', scheduler.Visits)}, walks {scheduler.Walk.Walks}");
            }
            else if (core is { } result)
            {
                if (timer.Elapsed.TotalSeconds >= nextCoreStatus || promoted)
                {
                    Status(writer, archive, "running");
                    nextCoreStatus = timer.Elapsed.TotalSeconds + 1;
                }
                if (timer.Elapsed.TotalSeconds < nextReport)
                    return;
                Console.WriteLine($"Round {completed}, core {result.Arm.Name}, {result.Arm.Starts} starts, best full loss {result.Loss:G8}");
            }
            else
            {
                if (live == null || timer.Elapsed.TotalSeconds >= nextReport || promoted)
                    Status(writer, archive, "running");
                if (timer.Elapsed.TotalSeconds < nextReport)
                    return;
                var losses = order.Where(slot => Best(slot) != null).Select(slot => $"r{settings.Ranks[slot]}={Best(slot)!.Loss:G7}");
                Console.WriteLine($"Round {completed}, best squared errors: {string.Join(", ", losses)}");
            }
            nextReport = timer.Elapsed.TotalSeconds + 5;
        }

        private void RunLiveRound(LiveState scheduler, StartIndex? archive)
        {
            trial?.End(directory);
            int slot = scheduler.NextSlot(verifiedRank);
            int rank = settings.Ranks[slot];
            double start = timer.Elapsed.TotalMilliseconds;
            long roundTotal = Phases.Mark();
            List<Candidate> additions = [];
            var result = scheduler.Round(slot, completed, settings, history[slot], population[slot], additions, verifiedRank);
            bool proofPromoted = result.Proof == null;
            try
            {
                long tPop = Phases.Mark();
                if (additions.Count > 0)
                {
                    population[slot] = SelectPopulation(population[slot].Concat(additions), history[slot]);
                    records?.CaptureRank(rank, completed, population[slot], history[slot]);
                }
                Phases.Named("run.population", tPop);
                long tCommit = Phases.Mark();
                archive?.Commit();
                Phases.Named("run.archiveCommit", tCommit);
                budget.Record(slot, skip47 || verifiedRank == 47 ? [0, 100, 0, 0, 0, 0] : [60, 40, 0, 0, 0, 0], result.DeviceMs);
                if (result.Proof is { } proof)
                {
                    if (!PromoteLive(proof))
                        scheduler.QueueVerifiedProof(proof);
                    proofPromoted = true;
                }
            }
            catch
            {
                if (!proofPromoted && result.Proof != null)
                    scheduler.QueueVerifiedProof(result.Proof);
                throw;
            }
            long tPromote = Phases.Mark();
            scheduler.PromoteResearch(completed, population, history, ref verifiedRank, ref source);
            Phases.Named("run.promoteResearch", tPromote);
            scheduler.Elapsed[slot] += timer.Elapsed.TotalMilliseconds - start;
            Phases.Named("run.roundTotal", roundTotal);
        }

        private void PromoteLiveOrRequeue(LiveState scheduler, int[] proof)
        {
            try
            {
                if (!PromoteLive(proof))
                    scheduler.QueueVerifiedProof(proof);
            }
            catch
            {
                scheduler.QueueVerifiedProof(proof);
                throw;
            }
        }

        private bool PromoteLive(int[] proof)
        {
            int rank = proof.Length / Width;
            if (rank >= (verifiedRank ?? 48))
                return false;
            SaveLiveSolution(directory, completed, proof);
            verifiedRank = rank;
            source = Promote(proof, completed, population, history, true);
            Console.WriteLine($"Verified rank {rank} at round {completed}");
            return true;
        }

        private (CoreArm Arm, double? Loss) RunCoreSearch(int coreIndex)
        {
            long improvements = history[0].Core!.Projection.Improvements;
            var proof = RunCoreRound(history[0], coreIndex, settings.Seed, completed, 4096, history, population[0]);
            var arm = history[0].Core!.Arms[coreIndex];
            bool released = arm.ReleasedLoss is { } freeLoss && (arm.Best == null || freeLoss < arm.Best);
            var bestCore = released ? arm.Released : arm.Leader;
            double? coreLoss = released ? arm.ReleasedLoss : arm.Best;
            if (proof != null)
            {
                var identity = new Candidate(47, completed, -1, 0, 0, "core-" + arm.Name, 0, Array.ConvertAll(proof, x => x / (double)Scale));
                SaveSolution(directory, identity, proof);
                verifiedRank = 47;
                source = Promote(proof, completed, population, history, true);
                Console.WriteLine($"Verified rank 47 from {arm.Name} at round {completed}");
            }
            else if (coreIndex == 19 && history[0].Core!.Projection.Improvements > improvements)
            {
                var bounded = history[0].Core!.Projection.Champions.OfType<Candidate>();
                population[0] = SelectPopulation(population[0].Concat(bounded), history[0]);
                records?.CaptureRank(47, completed, population[0], history[0]);
            }
            else if (bestCore != null && coreLoss < (Best(0)?.Loss ?? double.MaxValue))
            {
                var leader = Link(new(47, completed, -1, 0, 0, "rebuild", coreLoss!.Value, bestCore), null, "core-" + arm.Name);
                population[0] = SelectPopulation(population[0].Append(leader), history[0]);
                records?.CaptureRank(47, completed, population[0], history[0]);
            }
            return (arm, coreLoss);
        }
    }

    internal static void ExecuteSearchRunForTest(RunArguments request, Checkpoint checkpoint, string checkpointPath)
    {
        var run = new SearchRun(request, checkpoint, sourceCopy: "", fallback: false);
        run.ExecuteCore(checkpoint, checkpointPath, skipNativePrecheck: true);
    }
}
