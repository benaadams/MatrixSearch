internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        public long[] GpuFits { get; set; } = new long[2];
        public long[] RealFits { get; set; } = new long[2];
        public double?[] GpuRelative { get; set; } = new double?[2];
        public long[] GpuRejected { get; set; } = new long[2];
        public Stream?[] WideFits { get; set; } = new Stream?[2];

        // Same rank-major indexing as Leaders. Older checkpoints start empty.
        public Stream?[] GpuCapBest { get; set; } = new Stream?[2 * Caps.Length];
        public long[] GpuReplayed { get; set; } = new long[2];

        internal const int ComplexCount = 188;
        internal sealed record StartsBatch(LiveGpuComplex.Batch Data, Candidate?[] Donors,
            int[] Seeds, int[] Caps, bool Real, int Steps);
        internal sealed record GpuWinner(Stream Fit, Candidate? Parent, int Seed, int Cap, double Norm);
        internal sealed record GpuRecovery(Stream Fit, Candidate? Parent, int Cap, int[]? Proof);
        internal readonly Task<StartsBatch>?[] prepared = new Task<StartsBatch>?[2];
        internal readonly Queue<Task<GpuRecovery[]>>[] gpuRecoveries = [new(), new()];
        private readonly Queue<int[]>[] gpuProofs = [new(), new()];
        internal void EnqueueGpuProofForTest(int slot, int[] proof) => gpuProofs[slot].Enqueue(proof);
        internal int PendingGpuProofCountForTest(int slot) => gpuProofs[slot].Count;

        private Task<StartsBatch> Prepare(int slot, int seed, Candidate[] parents, long visit)
        {
            const int count = ComplexCount;
            int rank = 47 - slot, n = rank * Width;
            bool real = visit % 6 == 1, wide = visit % 8 == 4, tier = !real && !wide && visit % 3 == 0;
            int[] caps = wide ? [65536] : tier ? [768] : real ? [64, 128, 256, 512] : [768, 1024, 1536, 4096, 2048, 3072];
            int steps = real || wide ? 16 : !tier && visit % 8 == 2 ? 128 : 64;

            // Snapshot references on the scheduler thread. Published factors
            // are immutable, but collection can replace leaders during seeding.
            int first = slot * Caps.Length;
            var leaders = Leaders.AsSpan(first, Caps.Length).ToArray();
            var alternate = Alternate.ToArray();
            var streams = GpuCapBest.AsSpan(first, Caps.Length).ToArray();
            var continuation = wide ? WideFits[slot] ?? ComplexBest[slot] : ComplexBest[slot];
            double continuationNorm = continuation == null ? double.PositiveInfinity : CombinedNorm(continuation);
            return Task.Run(() =>
            {
                var re = new double[count * n];
                var im = new double[count * n];
                var donors = new Candidate?[count];
                var ridges = new double[count];
                var random = new Random(seed);
                int[] seeds = Enumerable.Range(0, count).Select(i => visit == 0 ? 22400 + rank + 83 * i : random.Next()).ToArray();
                Parallel.For(0, count, new ParallelOptions { MaxDegreeOfParallelism = 6 }, i =>
                {
                    int cap = caps[i % caps.Length], sample = i / caps.Length;
                    int index = Array.IndexOf(Caps, wide ? 4096 : cap);
                    var stream = wide ? continuation : streams[index] ?? (continuationNorm <= cap ? continuation : null);
                    // Rotate within each tier, so every cap gets continuations.
                    bool diversify = slot == 0 && sample % 4 == 3;
                    bool useStream = !diversify && !tier && sample % 3 == 0 && stream != null &&
                        (!real || stream.Imaginary == null || !stream.Imaginary.AsSpan().ContainsAnyExcept(0d));
                    var parent = diversify ? alternate[index] : useStream ? null : leaders[index] ?? (parents.Length == 0 ? null : parents[i % parents.Length]);
                    donors[i] = parent;
                    var source = useStream ? stream!.Real : parent?.Factors;
                    if (source == null)
                    {
                        source = new double[n];
                        Scatter(source, null, new Random(seeds[i]), .6);
                    }
                    int variant = LiveGpuComplex.StartVariant(i, caps.Length, tier);
                    var start = LiveComplexExplore.Start(source, useStream ? stream!.Imaginary : null, seeds[i],
                        variant, wide ? cap : cap * 1.02);
                    start.Real.CopyTo(re, i * n);
                    if (!real)
                        start.Imaginary.CopyTo(im, i * n);
                    ridges[i] = LiveGpuComplex.TierRidge(rank, cap, tier ? 0 : sample);
                });
                // Validate the completed buffers here, before the GPU needs them.
                var batch = new LiveGpuComplex.Batch(re, im, rank, count, ridges[0], ridges);
                return new StartsBatch(batch, donors, seeds, caps, real, steps);
            });
        }

        internal double GpuExplore(int slot, int round, int seed, Candidate[] parents, List<Candidate> fresh, out int[]? hit)
        {
            long visit = Batches[10 + slot];
            var pending = prepared[slot] ?? Prepare(slot, seed, parents, visit);
            prepared[slot] = null;
            var batch = pending.GetAwaiter().GetResult();
            prepared[slot] = Prepare(slot, seed ^ 0x71aced, parents, visit + 1);
            var scores = new LiveGpuComplex.Metrics[batch.Data.Count];
            double ms = batch.Data.Run(batch.Steps, scores);
            GpuFits[slot] += scores.Length;
            if (batch.Real)
                RealFits[slot] += scores.Length;

            // Copy only the winners. A slow CPU recovery never owns the full batch.
            var winners = SelectGpuWinners(batch, scores, out int rejected);
            GpuRejected[slot] += rejected;
            var jobs = gpuRecoveries[slot];
            if (winners.Length != 0)
            {
                // Apply backpressure only if two previous batches are still outstanding.
                if (jobs.Count >= 2)
                    AcceptGpu(slot, round, fresh, jobs.Dequeue().GetAwaiter().GetResult());
                jobs.Enqueue(Task.Run(() => RecoverGpu(winners)));
            }
            hit = gpuProofs[slot].TryDequeue(out var proof) ? proof : null;
            return ms;
        }

        internal static GpuWinner[] SelectGpuWinners(StartsBatch batch, LiveGpuComplex.Metrics[] scores, out int rejected)
        {
            int[] best = new int[batch.Caps.Length];
            Array.Fill(best, -1);
            rejected = 0;
            for (int i = 0; i < scores.Length; i++)
            {
                var score = scores[i];
                if (!(score.Sse >= 0 && double.IsFinite(score.Sse) &&
                    score.NormRatio >= 0 && double.IsFinite(score.NormRatio)))
                {
                    rejected++;
                    continue;
                }
                // A start's nominal cap only controls its initialization and
                // ridge. Classify its result by the measured combined norm.
                bool eligible = false;
                for (int group = 0; group < best.Length; group++)
                {
                    if (score.NormRatio > batch.Caps[group])
                        continue;
                    eligible = true;
                    if (best[group] < 0 || score.Sse < scores[best[group]].Sse)
                        best[group] = i;
                }
                if (!eligible)
                    rejected++;
            }
            int n = batch.Data.Rank * Width;
            return best.Where(i => i >= 0).Distinct().Select(i =>
            {
                int offset = i * n;
                var fit = new Stream(batch.Data.Real[offset..(offset + n)], batch.Data.Imaginary[offset..(offset + n)],
                    batch.Data.RidgeAt(i), scores[i].Relative);
                int cap = batch.Caps.Where((_, group) => best[group] == i).Min();
                return new GpuWinner(fit, batch.Donors[i], batch.Seeds[i], cap, scores[i].NormRatio);
            }).ToArray();
        }

        internal static GpuRecovery[] RecoverGpu(GpuWinner[] winners)
        {
            var results = new GpuRecovery[winners.Length];
            Parallel.For(0, winners.Length, new ParallelOptions { MaxDegreeOfParallelism = 3 }, i =>
            {
                var item = winners[i];
                var raw = item.Fit;
                double relative = LiveQR.Replay(raw.Real, raw.Imaginary!);
                double norm = CombinedNorm(raw);
                if (!(Math.Abs(relative - raw.Relative) <= 1e-10 * Math.Max(1, relative) &&
                    Math.Abs(norm - item.Norm) <= 1e-12 * Math.Max(1, norm)))
                    throw new InvalidDataException("GPU complex lane disagrees with independent replay");

                var adjusted = LiveComplexExplore.Recover(raw.Real, raw.Imaginary!, item.Seed);
                if (adjusted.Proof is { } proof && (proof.Length != raw.Real.Length || !Exact(proof)))
                    throw new InvalidDataException("Bad GPU gauge proof");
                if (!(Math.Abs(adjusted.Relative - relative) <= 1e-10 * Math.Max(1, relative)))
                    throw new InvalidDataException("Complex gauge replay mismatch");
                var fit = new Stream(adjusted.Real, adjusted.Imaginary, raw.Ridge, adjusted.Relative);
                // A gauge change near a boundary can move the measured norm.
                if (!(CombinedNorm(fit) <= item.Cap))
                    fit = raw with { Relative = relative };
                results[i] = new(fit, item.Parent, item.Cap, adjusted.Proof);
            });
            return results;
        }

        private void AcceptGpu(int slot, int round, List<Candidate> fresh, GpuRecovery[] results)
        {
            foreach (var item in results)
            {
                GpuReplayed[slot]++;
                // Proofs are independent of the numerical leaderboard. Queue
                // every verified certificate for the single-result caller.
                if (item.Proof != null)
                    gpuProofs[slot].Enqueue(item.Proof);
                var fit = item.Fit;
                double norm = CombinedNorm(fit);
                if (!(norm <= item.Cap))
                {
                    GpuRejected[slot]++;
                    continue;
                }
                if (item.Cap == 65536 && fit.Relative < (WideFits[slot]?.Relative ?? double.MaxValue))
                    WideFits[slot] = fit;
                if (norm <= 4096)
                {
                    for (int i = 0; i < Caps.Length; i++)
                    {
                        int k = slot * Caps.Length + i;
                        if (norm <= Caps[i] && fit.Relative < (GpuCapBest[k]?.Relative ?? double.MaxValue))
                            GpuCapBest[k] = fit;
                    }
                    if (fit.Relative < (GpuRelative[slot] ?? double.MaxValue))
                        GpuRelative[slot] = fit.Relative;
                    if (fit.Relative < (ComplexBest[slot]?.Relative ?? double.MaxValue))
                        ComplexBest[slot] = fit;
                }
                // A real projection has its own loss and norm, even for a wide fit.
                if (!(NormRatio(fit.Real) <= 4096))
                    continue;
                var candidate = Make(fit.Real, round, item.Parent, "GPU complex projection");
                if (!double.IsFinite(candidate.Loss))
                    throw new InvalidDataException("Invalid GPU projection");
                fresh.Add(candidate);
                if (candidate.Loss < (ExploreParents[slot]?.Loss ?? double.MaxValue))
                    ExploreParents[slot] = candidate;
                double projected = Math.Sqrt(candidate.Loss) / 8;
                if (projected < (ProjectedBest[slot] ?? double.MaxValue))
                    ProjectedBest[slot] = projected;
            }
        }

        internal int[]? CollectGpu(int slot, int round, List<Candidate> fresh, bool finish)
        {
            var jobs = gpuRecoveries[slot];
            while (jobs.TryPeek(out var job) && (finish || job.IsCompleted))
                AcceptGpu(slot, round, fresh, jobs.Dequeue().GetAwaiter().GetResult());
            if (finish && prepared[slot] is { } unused)
            {
                prepared[slot] = null;
                unused.GetAwaiter().GetResult();
            }
            return gpuProofs[slot].TryDequeue(out var proof) ? proof : null;
        }

        private void CollectGpuForDrain(int slot, int round, List<Candidate> fresh, ref List<Exception>? errors)
        {
            while (gpuProofs[slot].TryDequeue(out var preQueued))
                QueueVerifiedProof(preQueued);
            int beforeGpu = fresh.Count;
            var jobs = gpuRecoveries[slot];
            while (jobs.TryDequeue(out var job))
            {
                try
                {
                    AcceptGpu(slot, round, fresh, job.GetAwaiter().GetResult());
                }
                catch (Exception ex)
                {
                    errors ??= [];
                    errors.Add(ex);
                }
            }
            if (prepared[slot] is { } unused)
            {
                prepared[slot] = null;
                try
                {
                    unused.GetAwaiter().GetResult();
                }
                catch (Exception ex)
                {
                    errors ??= [];
                    errors.Add(ex);
                }
            }
            while (gpuProofs[slot].TryDequeue(out var proof))
                QueueVerifiedProof(proof);
            if (fresh.Count > beforeGpu)
            {
                try
                {
                    double gain = Remember(slot, fresh.Skip(beforeGpu), 5);
                    double reward = Math.Min(2, Math.Log(1 + 100 * gain));
                    Allocation.Signal[5] += reward;
                    Allocation.LifetimeReward[5] += reward;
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
