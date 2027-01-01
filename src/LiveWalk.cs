using System.Buffers;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveWalk
    {
        // A route keeps its own rank, field and grid across restarts.
        internal static readonly (int P, int Rank)[] Routes =
            [(2, 47), (3, 48), (0, 48), (2, 49), (5, 48), (3, 49), (7, 48), (0, 49), (5, 49), (7, 49)];
        // Keep the ten checkpoint slots. Route 3 also draws fresh binary
        // rank-48 starts, independent of the graph and its retained parents.
        internal const int DiverseSlot = 14;
        internal static readonly int[] Schedule = [0, 1, 2, 3, 4, 3, 6, 0, 5, 6, 7, 4, 3, 8, 0, 6];

        public sealed record Parent(byte[] Data, int Changed, int? Failures);
        public sealed record Hit(int P, int Denominator, int[] Factors);
        public LiveWalk() { }
        public LiveQuotient Graph { get; set; } = new();
        public void InitializeGraph()
        {
            if (!Graph.IsReady)
                Graph.Initialize(Binary.Value);
        }
        public long Batches { get; set; }
        public long[] Visits { get; set; } = new long[Routes.Length];
        public List<Parent>[] Pools { get; set; } = Routes.Select(_ => new List<Parent>()).ToArray();
        public Queue<ulong> Recent { get; set; } = [];
        public HashSet<string> Hits { get; set; } = [];
        public Queue<Hit> Pending { get; set; } = [];
        internal int maxPendingWalkRank = 47;
        public long Walks { get; set; }
        public long Flips { get; set; }
        public long Splits { get; set; }
        public long Merges { get; set; }
        public long Rejected { get; set; }
        public long Sandwiches { get; set; }
        public long Exchanges { get; set; }
        public long Aligned { get; set; }
        public long Meta { get; set; }
        public long Sampled { get; set; }
        public long Scored { get; set; }
        public long Segments { get; set; }
        public long Reinforced { get; set; }
        public long Known { get; set; }
        public long Repeats { get; set; }
        public int Minimum { get; set; } = 65;
        public double KernelMs { get; set; }
        public long[] DepthBatches { get; set; } = new long[3];
        public int LastSteps { get; set; }
        public int LastLimit { get; set; }
        public int LastDescent { get; set; }
        public long CircuitTests { get; set; }
        public long[] Circuits { get; set; } = new long[3];
        public long CircuitDrops { get; set; }
        public uint MaxCircuit { get; set; }
        public long[] LongBatches { get; set; } = new long[3];
        public long[] CompletedLanes { get; set; } = new long[3];
        public long TerminalLanes { get; set; }
        public double PeakSegmentMs { get; set; }
        public long DistinctReturns { get; set; }

        public object Summary() => new
        {
            Batches,
            Walks,
            Flips,
            Splits,
            Merges,
            Rejected,
            KernelMs,
            Sandwiches,
            Exchanges,
            Aligned,
            Meta,
            Sampled,
            Scored,
            Segments,
            Reinforced,
            Minimum,
            Known,
            Repeats,
            Novel = Hits.Count,
            Pending = Pending.Count,
            quotient = Graph.Summary(),
            CircuitTests,
            Circuits,
            CircuitDrops,
            MaxCircuit,
            LongBatches,
            CompletedLanes,
            TerminalLanes,
            PeakSegmentMs,
            ShadowSamples,
            ShadowBridges,
            ShadowReturns,
            ShadowShears,
            ShadowSplits,
            ShadowDrops,
            ShadowRecovered,
            ShadowRejected,
            ShadowHits,
            ShadowResumes,
            ShadowPending = ShadowParents.Count,
            ShadowMs,
            SupportSearch,
            Binary48Starts,
            Binary49Starts,
            Square48Starts,
            Independent48 = Square48.Count,
            BlockStarts,
            BlockSeeds,
            BlockFallbacks,
            BlockDuplicates,
            BlockDependent,
            BlockCaptures,
            BlockAccepted,
            Block48Starts,
            BlockParents = Block48.Count,
            BlockVariants,
            DefectSent,
            DefectPending = ToDefect.Count,
            EarlyVerified,
            EarlyDefect,
            BasisMoves,
            SquareCaptures,
            SquareAccepted,
            BandBatches,
            BandBlocked,
            BandResident,
            BandBudget,
            Recorded,
            ReplaySamples = Transitions.Count,
            ReplayEndpoints = Endpoints.Count,
            Sources,
            LastSource,
            DivertedSquares,
            MatchedBatches,
            ProbeRates,
            PreferredPeriod,
            FreshProbe,
            Reduction,
            DepthBatches,
            LastSteps,
            LastLimit,
            LastDescent,
            DistinctReturns,
            AffineBatches,
            AffineSamples,
            AffineDrops,
            CurveSamples,
            CurvePoles,
            ChartStarts,
            LaurentStarts,
            CompletionStarts,
            Offered,
            OfferedPending = Offers.Count,
            Routes = Routes.Select((route, i) => new
            {
                route.P,
                route.Rank,
                Visits = Visits[i],
                Parents = Pools[i].Select(x => new { Rank = x.Data.Length / Width, x.Changed, x.Failures })
            })
        };

        internal static sbyte[] Pack(int[] f) => Array.ConvertAll(f, x => checked((sbyte)x));
        internal static int[] Expand(ReadOnlySpan<sbyte> bytes)
        {
            int[] f = new int[bytes.Length];
            for (int i = 0; i < bytes.Length; i++)
                f[i] = bytes[i];
            return f;
        }

        internal static void Verify(int[] f, int p, int den)
        {
            if (f.Length % Width != 0 || f.Length / Width is < 2 or > 64 ||
                f.AsSpan().ContainsAnyExceptInRange(p == 0 ? -127 : 0, p == 0 ? 127 : p - 1) || !HasProducts(f))
                throw new InvalidDataException("Invalid walk factors");
            // 64 * 127^3 + 16^3 fits in Int32. Reduce once per tensor entry.
            foreach (int r in GridResidual(f, den))
                if (p == 0 ? r != 0 : r % p != 0)
                    throw new InvalidDataException("Walk tensor mismatch");
        }

        // Exact multiset keys, including multiplicities. Pack the binary
        // returns since almost every short excursion revisits a known seed.
        internal static string Key(ReadOnlySpan<sbyte> data, int p)
        {
            int n = data.Length / Width;
            if (p == 2)
            {
                if (data.ContainsAnyExceptInRange((sbyte)0, (sbyte)1))
                    throw new InvalidDataException("Binary residue");
                Span<ulong> terms = stackalloc ulong[n];
                for (int t = 0; t < n; t++)
                {
                    ulong word = 0;
                    for (int h = 0; h < Width; h++)
                        word |= (ulong)(byte)data[t * Width + h] << h;
                    terms[t] = word;
                }
                terms.Sort();
                return Convert.ToBase64String(MemoryMarshal.AsBytes(terms));
            }
            if (p is 3 or 5 or 7)
                return Convert.ToBase64String(LiveDefect.CanonicalProducts(MemoryMarshal.AsBytes(data).ToArray(), p));
            var keys = new string[n];
            for (int i = 0; i < n; i++)
                keys[i] = Convert.ToBase64String(MemoryMarshal.AsBytes(data.Slice(i * Width, Width)));
            Array.Sort(keys, StringComparer.Ordinal);
            return string.Concat(keys);
        }

        internal void Inspect(ReadOnlySpan<sbyte> data, int p, int den, int source, bool sampledKnown = false,
            HashSet<string>? observed = null, Journal? journal = null)
        {
            string key = Key(data, p);
            bool reference = p == 2 && Obstructed.Value.Contains(key);
            key = $"{p}/{den}/{key}";
            bool repeat = Hits.Contains(key);
            bool record = p == 2 && observed != null && observed.Add(key);
            if (!sampledKnown && (reference || repeat))
            {
                if (reference)
                    Known++;
                else
                    Repeats++;
                if (!record)
                    return;
            }
            if (sampledKnown && !record)
                return;
            int[] f = Expand(data);
            Verify(f, p, den);
            bool lift = p != 2 || ObserveBinary(source, f, true, reference || repeat || sampledKnown ? null : journal);
            if (record)
                DistinctReturns++;
            if (reference || repeat)
                return;
            Hits.Add(key);
            if (p != 2)
                journal?.Descent(f.Length / Width);
            if (p > 2 && f.Length == 47 * Width)
                RememberOffer(p, f);
            if (lift || f.Length < 47 * Width)
                Pending.Enqueue(new Hit(p, den, f));
        }

        internal static int Changed(int[] input, int[] output)
        {
            ulong matched = 0;
            int changed = 0;
            for (int i = 0; i < input.Length; i += Width)
            {
                int j = 0;
                for (; j < output.Length; j += Width)
                {
                    ulong bit = 1UL << (j / Width);
                    if ((matched & bit) != 0 || !input.AsSpan(i, Width).SequenceEqual(output.AsSpan(j, Width)))
                        continue;
                    matched |= bit;
                    break;
                }
                if (j == output.Length)
                    changed++;
            }
            return changed;
        }

        // A bounded, checkpointable churn filter for restarts only. Low-rank
        // hits always use the full key, independent of this history.
        private bool Remember(string key, int p, int den)
        {
            ulong hash = (ulong)(p * 32 + den);
            foreach (char c in key)
                hash = unchecked((hash ^ c) * 1099511628211UL);
            if (Recent.Contains(hash))
                return false;
            if (Recent.Count >= 512)
                Recent.Dequeue();
            Recent.Enqueue(hash);
            return true;
        }

        [LibraryImport("matrix_discovery", EntryPoint = "discover_walk")]
        internal static unsafe partial int DiscoverWalk(int p, int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known);

        [LibraryImport("matrix_discovery", EntryPoint = "discover_walk_binary")]
        internal static unsafe partial int DiscoverBinary(int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known, int rows);

        [LibraryImport("matrix_discovery", EntryPoint = "discover_walk_plan")]
        internal static unsafe partial int DiscoverPlan(int p, int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known,
            int rows, int offset, int descent);

        [LibraryImport("matrix_discovery", EntryPoint = "discover_walk_circuits")]
        internal static unsafe partial int DiscoverCircuits(int p, int rank, int limit, int steps, int mode, int count,
            int seeds, uint random, sbyte* input, sbyte* output, Stats* stats, out float ms, int* index, ulong* known,
            int rows, int offset, int descent, uint* metrics);

        [StructLayout(LayoutKind.Sequential)]
        internal struct Stats
        {
            public int Rank, Flips, Splits, Merges, Rejected, Minimum, Known, Hit, Start;
        }

        // Sample the lowest ranks in 16 buckets plus 16 evenly spaced walks.
        // Score binary candidates before selecting the next segment's parents.
        private Parent? Feedback(int route, int[][] seeds, int den, sbyte[] output, Stats[] stats, int[] index,
            List<Parent> continuations, int source, HashSet<string> observed, Journal journal, bool guide, out bool guided)
        {
            guided = false;
            int p = Routes[route].P;
            var pool = Pools[route];
            var seen = seeds.Select(f => Key(Pack(f), p)).ToHashSet();
            foreach (var parent in pool)
                seen.Add(Key(MemoryMarshal.Cast<byte, sbyte>(parent.Data), p));
            var fresh = new List<Parent>();
            for (int slot = 0; slot < 32; slot++)
            {
                int id = index[slot + 1];
                if (id < 0)
                    continue;
                var data = output.AsSpan(slot * 64 * Width, stats[id].Rank * Width);
                string key = Key(data, p);
                if (!seen.Add(key) || !Remember(key, p, den))
                    continue;
                int[] f = Expand(data);
                Verify(f, p, den);
                fresh.Add(new Parent(MemoryMarshal.AsBytes(data).ToArray(), Changed(seeds[id % seeds.Length], f), null));
                journal.Track(fresh[^1], id);
                Sampled++;
            }
            if (fresh.Count == 0)
                return null;
            Parent? target = ReduceSamples(route, fresh, source, observed, continuations, journal);
            if (p is 3 or 5 or 7)
                Bridge(p, fresh);
            if (journal.Independent)
            {
                journal.Profile.Feedback48 += fresh.Count(x => x.Data.Length == 48 * Width);
                KeepIndependentReturns(fresh, journal.Profile, x =>
                {
                    ObserveBinary(-1, Unpack(x), false, journal);
                    journal.ParentSample(x, journal.ReturnKind);
                }, journal.IsBlock);
            }
            var low = fresh.OrderBy(x => x.Data.Length).ThenByDescending(x => x.Changed).First();
            var far = fresh.MaxBy(x => x.Changed)!;
            if (p == 0 && Routes[route].Rank != 48)
                ProbeShadow(Unpack(low), den, new Random(unchecked((int)Segments)));
            if (p != 2)
            {
                guided = target != null;
                var retained = new[] { target ?? low, low, far }.Distinct();
                if (Routes[route].Rank == 49)
                    retained = retained.Where(x => x.Data.Length <= 49 * Width);
                Pools[route] = [.. retained];
                return target ?? low;
            }

            // Compare a mix of low-rank and diverse samples. Only a zero
            // obstruction count is independent of the elimination order.
            var candidates = fresh.OrderBy(x => x.Data.Length).Take(4)
                .Concat(fresh.OrderByDescending(x => x.Changed)).Distinct().Take(8).ToArray();
            Parallel.For(0, candidates.Length, new ParallelOptions { MaxDegreeOfParallelism = 4 }, i =>
            {
                var parent = candidates[i];
                int[] f = Expand(MemoryMarshal.Cast<byte, sbyte>(parent.Data));
                int failures = RankBinary.Obstructions(f, 4, out _, out _);
                candidates[i] = parent with { Failures = failures };
            });
            Scored += candidates.Length;
            continuations.AddRange(candidates.Where(x => x.Data.Length <= 54 * Width));
            var winner = candidates.OrderBy(x => x.Failures).ThenBy(x => x.Data.Length).First();
            var best = pool.Where(x => x.Failures.HasValue).Append(winner)
                .OrderBy(x => x.Failures).ThenBy(x => x.Data.Length).First();
            low = candidates.MinBy(x => x.Data.Length)!;
            far = candidates.MaxBy(x => x.Changed)!;
            Pools[route] = [.. new[] { best, winner, low, far, target ?? winner }.DistinctBy(x => x.Data)];
            guided = target != null && guide;
            return guided ? target : winner;
        }

        private void ObserveParents(int source, List<Parent> parents, HashSet<string> observed, Journal journal)
        {
            if (parents.Count == 0)
                return;
            var best = parents.OrderBy(x => x.Failures).ThenBy(x => x.Data.Length).First();
            int[] first = Unpack(best);
            if (observed.Add(Key(Pack(first), 2)))
            {
                ObserveBinary(source, first, false, journal);
                journal.ParentSample(best);
            }
            // Symmetric multiset difference counts additions and deletions
            // even when the two temporary ranks differ.
            int distance = 0;
            Parent? far = null;
            foreach (var candidate in parents)
            {
                if (candidate == best)
                    continue;
                int[] other = Unpack(candidate);
                int delta = 2 * Changed(first, other) + (other.Length - first.Length) / Width;
                if (delta > distance)
                {
                    distance = delta;
                    far = candidate;
                }
            }
            if (far != null && observed.Add(Key(MemoryMarshal.Cast<byte, sbyte>(far.Data), 2)))
            {
                ObserveBinary(source, Unpack(far), false, journal);
                journal.ParentSample(far);
            }
        }

        public int[]? Step(int seed, int count, out int p, bool affine = false)
        {
            if (count is < 1 or > 65536)
                throw new ArgumentOutOfRangeException(nameof(count));
            if (Pending.Count == 0)
                Batch(seed, count, affine);
            p = 0;
            if (!Pending.TryDequeue(out var hit))
                return null;
            p = hit.P;
            if (p == 0 && hit.Denominator == Scale)
            {
                if (hit.Factors.Length % Width != 0 || hit.Factors.Length / Width is < 2 ||
                    hit.Factors.Length / Width > maxPendingWalkRank ||
                    !HasProducts(hit.Factors) || !Exact(hit.Factors))
                    throw new InvalidDataException("Invalid rational walk hit");
                return hit.Factors;
            }
            if (hit.Factors.Length > maxPendingWalkRank * Width || hit.Denominator is not (1 or 16) ||
                p is not (0 or 2 or 3 or 5 or 7) || (p != 0 && hit.Denominator != 1))
                throw new InvalidDataException("Invalid queued walk hit");
            Verify(hit.Factors, p, hit.Denominator);
            return p == 0 ? Array.ConvertAll(hit.Factors, x => x * (Scale / hit.Denominator)) : hit.Factors;
        }

        internal unsafe void Batch(int seed, int count, bool affine = false)
        {
            int signedRoute = (AffineBatches % 3) switch { 0 => 6, 1 => 4, _ => 1 };
            var (route, visit, diverse, diverted) = affine
                ? (signedRoute, AffineBatches / 3, false, false) : NextRoute();
            var (p, rank) = Routes[route];
            int den = p == 0 && rank == 48 ? 16 : 1;
            bool freshSeven = !affine && p == 7 && (Batches - AffineBatches) % Schedule.Length == Schedule.Length - 1;
            PreferredPeriod = 256;
            var random = new Random(seed);
            var pool = Pools[route];
            if (p != 2 && rank == 49)
                pool.RemoveAll(x => x.Data.Length > 49 * Width);
            if (p == 2)
                InitializeGraph();
            int source = -1;
            int[]? representative = null;
            int[][] seeds;
            SquareStart[]? starts = null;
            BlockStart[]? blocks = null;
            int depth = (visit % 8) switch { 3 or 6 => 1, 7 => 2, _ => 0 };
            SquarePlan plan = default;
            string origin;
            var offer = diverse || freshSeven || p == 7 && visit % 4 != 0 ? null : Offers.FirstOrDefault(x => x.P == p && (x.Factors.Length == rank * Width ||
                rank == 48 && x.Factors.Length == 47 * Width));
            if (affine)
            {
                origin = $"P{p}Affine48";
                seeds = AffineStarts(p, count, random);
                offer = null;
            }
            else if (offer != null)
            {
                origin = $"F{p}Completion";
                seeds = [offer.Factors];
                // A completion may be isolated under ordinary flips. Keep
                // fresh exact starts beside it, preserving the common rank.
                if (p is 3 or 5 or 7 && rank == 48 && offer.Factors.Length == 48 * Width && count > 1)
                    seeds = [offer.Factors, .. Fresh(p, rank, count - 1, visit * 2, random)];
                CompletionStarts++;
            }
            else if (p == 2 && rank == 47 && (diverse || visit % 3 != 0))
            {
                // Keep one origin across every segment. Feedback branches
                // from this batch only, never from a historical pool winner.
                origin = diverse ? "BinaryDiverse" : "BinaryGraph";
                (source, representative) = diverse ? Graph.DiverseStart(seed, DiversityRate) : Graph.Select(seed);
                if (source < 0 || representative.Length is < 47 * Width or > 54 * Width)
                    throw new InvalidDataException("Invalid graph start rank");
                seeds = [representative];
            }
            else if (p == 2 && rank == 49 && visit % 3 == 1)
            {
                bool block = Block48.Count > 0 && (Square48.Count == 0 || Binary48Starts % 2 == 0);
                var parents = block ? Block48 : Square48;
                origin = block ? "Block48" : parents.Count == 0 ? "Binary48" : "Square48";
                int[][] bank = parents.Count == 0 ? Binary48.Value : parents.Select(Unpack).ToArray();
                if (block)
                    Block48Starts++;
                else if (parents.Count != 0)
                    Square48Starts++;
                int size = Math.Min(count, Math.Min(bank.Length, 8));
                long pass = block ? Block48Starts - 1 : parents.Count > 0 ? Square48Starts - 1 : visit / 3;
                seeds = Enumerable.Range(0, size).Select(i => bank[(int)((pass * size + i) % bank.Length)]).ToArray();
                Binary48Starts++;
            }
            else if (route == 3 && BlockRows(visit) is > 0 and var rows &&
                PrepareBlocks(rows, count, ref seed, ref depth, out seeds, out blocks))
            {
                origin = BlockName(blocks![0]);
                random = new Random(seed);
            }
            else if (!freshSeven && !(p == 7 && visit % 4 == 1) && visit % 3 != 0 && pool.Count > 0)
            {
                origin = p == 2 ? "BinaryPool" : $"P{p}Pool{rank}";
                int size = pool[(int)((visit - visit / 3 - 1) % pool.Count)].Data.Length;
                seeds = pool.Where(x => x.Data.Length == size)
                    .Select(x => Expand(MemoryMarshal.Cast<byte, sbyte>(x.Data))).ToArray();
                if (visit % 3 == 2 && p != 0 && size < 54 * Width)
                    for (int i = 0; i < seeds.Length; i++)
                        seeds[i] = Exchange(seeds[i], p, random);
                Meta++;
            }
            else if (p == 2 && rank == 49)
            {
                plan = SquarePlan.For(Binary49Starts);
                seeds = PrepareSquares(count, random, plan, out starts);
                origin = plan.Name;
                Binary49Starts++;
            }
            else
            {
                origin = p == 2 ? "Binary47" : $"P{p}Fresh{rank}";
                long pass = visit / 3;
                if (p is 3 or 5 or 7 && rank == 48)
                    pass *= 2;
                if (p == 7)
                    pass = 2 * visit;
                seeds = Fresh(p, rank, count, pass, random);
            }
            bool independent = starts != null || blocks != null;
            int n = seeds[0].Length / Width;
            if (source >= 0)
                depth = Graph.SuggestedDepth(source);
            int segments = (p == 2 ? 4 : 16) << depth;
            int steps = segments * 1024;
            int descent = depth switch { 0 => steps / 3, 1 => steps / 2, _ => steps * 3 / 4 };
            int limit = Math.Min(64, depth switch
            {
                0 => n + random.Next(1, 3),
                1 => Math.Max(n + 2, 54),
                _ => Math.Max(n + 4, random.Next(58, 65))
            });
            bool band = p == 2 && !independent && n <= 51 && (rank == 47 ? visit % 2 == 1 : visit % 3 == 1);
            if (starts != null)
                limit = plan.Ceiling;
            else if (blocks != null)
                limit = blocks[0].Rows == 2 ? 54 : 56;
            else if (band)
                limit = 51;
            int oddFlags = p == 7 ? SevenBasis | Wide256 : 0;
            var probe = freshSeven ? FreshProbe : null;
            var returns = freshSeven ? seeds.Select(f => Key(Pack(f), 7)).ToHashSet() : null;
            int flags = ProfileFlag | oddFlags | (band ? BandFlag : 0) | (plan.Delay ? DelayFlag : 0);
            if (!Sources.TryGetValue(origin, out var profile))
                Sources[origin] = profile = new SourceStats();
            var journal = new Journal(this, seed, route, source, count, den, limit, descent, band, seeds,
                origin, starts, plan.Delay, profile, blocks, oddFlags);
            var minima = new byte[count];
            Array.Fill(minima, (byte)n);
            double priorMs = KernelMs;
            long priorSent = DefectSent;
            var initial = new sbyte[seeds.Length * n * Width];
            for (int i = 0; i < seeds.Length; i++)
            {
                Verify(seeds[i], p, den);
                Pack(seeds[i]).CopyTo(initial, i * n * Width);
            }
            if (p == 0 && rank != 48)
            {
                var shadow = new Random(seed);
                if (ShadowParents.TryDequeue(out int[]? parent))
                {
                    if (parent.Length % Width != 0 || parent.Length / Width is < 48 or > 54 ||
                        !HasProducts(parent) || !Exact(parent))
                        throw new InvalidDataException("Invalid shadow parent");
                    ProbeShadow(parent, Scale, shadow);
                    ShadowResumes++;
                }
                ProbeShadow(seeds[0], den, shadow);
            }
            var output = ArrayPool<sbyte>.Shared.Rent((count + 32) * 64 * Width);
            var stats = ArrayPool<Stats>.Shared.Rent(count);
            var index = ArrayPool<int>.Shared.Rent(count + 34);
            int[] events = new int[count + 34 + ProfileWords];
            long earlyBefore = EarlyDefect;
            sbyte[]? snapshots = p is 2 or 3 or 5 or 7 ? new sbyte[32 * 48 * Width] : null;
            try
            {
                List<Parent> continuations = [];
                var observed = new HashSet<string>();
                if (representative?.Length > 47 * Width)
                {
                    var parent = new Parent(MemoryMarshal.AsBytes(initial.AsSpan()).ToArray(), 0, null);
                    ReduceSamples(route, [parent], source, observed, continuations);
                }
                ulong[]? catalogue = p == 2 ? Catalogue(representative) : null;
                Parent? winner = null;
                bool guided = false;
                uint* metrics = stackalloc uint[6];
                for (int segment = 0; segment < segments; segment++)
                {
                    int rows = (catalogue?.Length ?? 0) / 48;
                    int required = count + 33 + (rows + 31) / 32;
                    if (index.Length < required)
                    {
                        var grown = ArrayPool<int>.Shared.Rent(required);
                        ArrayPool<int>.Shared.Return(index);
                        index = grown;
                    }
                    // Only binary walks branch. Every other active lane
                    // resumes its own factors, RNG and reduction scan.
                    int counters = count + 34 + rows;
                    if (events.Length < counters + ProfileWords)
                        events = new int[counters + ProfileWords];
                    // Leave capacity for late returns and CPU reductions.
                    if (p is 3 or 5 or 7 && (EarlyDefect - earlyBefore >= 4 || ToDefect.Count(h => h.P == p) >= 8))
                        snapshots = null;
                    int mode = segment == 0 ? 1 : winner == null ? 2 : 3;
                    int start = winner == null ? n : winner.Data.Length / Width;
                    ReadOnlySpan<sbyte> input = winner == null ? initial : MemoryMarshal.Cast<byte, sbyte>(winner.Data);
                    uint rng = (uint)random.Next();
                    journal.Begin(rng, winner, catalogue);
                    fixed (sbyte* x = input, y = output, early = snapshots)
                    fixed (Stats* z = stats)
                    fixed (int* slots = index, detail = events)
                    fixed (ulong* known = catalogue)
                    {
                        int inputs = winner == null ? seeds.Length : 1;
                        int rc = DiscoverCapture(p, start, limit, 1024, mode, count, inputs, rng, x, y, z, out float ms,
                            slots, known, rows, segment * 1024, descent, metrics, flags, -1, detail, early, null);
                        if (rc != 0)
                            throw new InvalidOperationException($"GPU walk error {rc}");
                        KernelMs += ms;
                        PeakSegmentMs = Math.Max(PeakSegmentMs, ms);
                        CircuitTests += metrics[0];
                        for (int axis = 0; axis < 3; axis++)
                            Circuits[axis] += metrics[1 + axis];
                        CircuitDrops += metrics[4];
                        MaxCircuit = Math.Max(MaxCircuit, metrics[5]);
                    }
                    Segments++;
                    profile.Drops49To48 += events[counters];
                    profile.DropsAbove49To48 += events[counters + 1];
                    profile.DelayedSteps += events[counters + 2];
                    if (band)
                    {
                        BandBlocked += events[0];
                        BandResident += events[1];
                        BandBudget += 1024L * count;
                    }
                    if (p is 3 or 5 or 7)
                        BasisMoves += events[0];
                    if (snapshots != null)
                        Capture48(p, count, seeds, snapshots, events, journal);
                    if (mode == 3)
                        Reinforced += (count + 3) / 4;
                    if (mode == 3 && guided)
                        Reduction.Reinforced += (count + 3) / 4;
                    int hits = 0;
                    for (int i = 0; i < count; i++)
                    {
                        ref readonly var s = ref stats[i];
                        if (s.Rank < 2 || s.Rank > limit || s.Rank != s.Start + s.Splits - s.Merges ||
                            s.Minimum > s.Rank || (s.Rank <= 47 && s.Hit == 0 && (p != 2 || s.Rank != 47)))
                            throw new InvalidDataException("Walk rank accounting");
                        Flips += s.Flips;
                        Splits += s.Splits;
                        Merges += s.Merges;
                        Rejected += s.Rejected;
                        Minimum = Math.Min(Minimum, s.Minimum);
                        if (s.Minimum < minima[i])
                            minima[i] = checked((byte)s.Minimum);
                        Known += s.Known;
                        if (s.Hit == 1)
                            hits++;
                        else if (s.Hit != 0 && (p == 2 || s.Hit != 2 || s.Rank > 47))
                            throw new InvalidDataException("Invalid walk terminal state");
                        if (p != 2 && segment + 1 == segments)
                        {
                            if (s.Hit == 0)
                                CompletedLanes[depth]++;
                            else
                                TerminalLanes++;
                        }
                    }
                    if (index[0] != hits || hits > count)
                        throw new InvalidDataException("Walk hit count");
                    int before = Hits.Count;
                    for (int i = 0; i < hits; i++)
                    {
                        int id = index[33 + i];
                        if ((uint)id >= count || stats[id].Hit != 1 || stats[id].Rank > 47)
                            throw new InvalidDataException("Walk hit index");
                        var bytes = output.AsSpan((32 + i) * 64 * Width, stats[id].Rank * Width);
                        int prior = Hits.Count;
                        Inspect(bytes, p, den, source, observed: observed, journal: journal);
                        if (probe != null && returns!.Add(Key(bytes, p)))
                            probe.Endpoints++;
                        int elapsed = events[34 + rows + id];
                        if (Hits.Count > prior && elapsed > 0)
                            journal.Save("endpoint", id, elapsed, MemoryMarshal.AsBytes(bytes).ToArray());
                        if (p == 2 && stats[id].Rank < 47)
                            journal.Restart(id);
                        stats[id].Hit = 0;
                    }
                    if (catalogue != null)
                    {
                        for (int row = 0; row < rows; row++)
                        {
                            if ((index[count + 33 + row / 32] & (1 << (row % 32))) == 0)
                                continue;
                            var terms = catalogue.AsSpan(row * 48 + 1, 47).ToArray();
                            var knownData = Pack(RankBinary.Expand(terms));
                            long edges = Graph.NewEdges;
                            Inspect(knownData, p, den, source, sampledKnown: true, observed: observed);
                            if (!journal.KnownRecorded || Graph.NewEdges != edges)
                            {
                                int pos = events[34 + row];
                                journal.Save("known", pos & 65535, pos >> 16, MemoryMarshal.AsBytes(knownData.AsSpan()).ToArray());
                                journal.KnownRecorded = true;
                            }
                        }
                    }
                    if (segment + 1 == segments)
                    {
                        if (probe != null)
                            for (int slot = 0; slot < 32; slot++)
                            {
                                int id = index[slot + 1];
                                if (id < 0 || stats[id].Rank != 48)
                                    continue;
                                var sample = output.AsSpan(slot * 64 * Width, 48 * Width);
                                if (!returns!.Add(Key(sample, 7)))
                                    continue;
                                Verify(Expand(sample), 7, 1);
                                probe.Parents++;
                            }
                        // Retain one full-length continuation, preferring a
                        // lane that did not take any reinforcement branches.
                        // Independent lanes never branch. Prefer a chain witness
                        // when compaction has retained an eligible lane.
                        int selected = -1;
                        for (int slot = 0; slot < 32; slot++)
                        {
                            int lane = index[slot + 1];
                            if (lane < 0 || !independent && p == 2 && count > 1 && lane % 4 == 0)
                                continue;
                            if (selected == -1)
                                selected = slot;
                            if (starts == null)
                                break;
                            var root = starts[lane % starts.Length];
                            if (root.Before is not { Length: > 0 } && root.After is not { Length: > 0 })
                                continue;
                            selected = slot;
                            break;
                        }
                        if (selected >= 0)
                        {
                            int id = index[selected + 1];
                            var sample = output.AsSpan(selected * 64 * Width, stats[id].Rank * Width);
                            Verify(Expand(sample), p, den);
                            journal.Save("sample", id, 1024, MemoryMarshal.AsBytes(sample).ToArray());
                        }
                    }
                    winner = null;
                    int interval = segments / 4;
                    if ((segment + 1) % interval == 0)
                        winner = Feedback(route, seeds, den, output, stats, index, continuations, source, observed, journal,
                            ((segment + 1) / interval) % 2 != 0, out guided);
                    // Independent lanes retain their original construction.
                    if (p != 2 || independent)
                        winner = null;
                    if (catalogue != null && before != Hits.Count && segment + 1 < segments)
                        catalogue = Catalogue(representative);
                }
                if (band)
                    BandBatches++;
                if (p == 2)
                    ObserveParents(source, continuations, observed, journal);
                if (offer != null)
                    Offers.Remove(offer);
                if (probe != null)
                {
                    probe.Batches++;
                    probe.KernelMs += KernelMs - priorMs;

                }
                profile.Complete(minima, limit, KernelMs - priorMs, n, journal.NovelDescents);
                if (diverted)
                    DivertedSquares++;
                profile.DefectSent += DefectSent - priorSent;
                LastSource = origin;
                LastSteps = steps;
                LastLimit = limit;
                LastDescent = descent;
                DepthBatches[depth]++;
                if (p != 2)
                    LongBatches[depth]++;
                Walks += count;
                if (affine)
                    AffineBatches++;
                Visits[route]++;
                Batches++;
            }
            finally
            {
                ArrayPool<sbyte>.Shared.Return(output);
                ArrayPool<Stats>.Shared.Return(stats);
                ArrayPool<int>.Shared.Return(index);
            }
        }
    }
}
