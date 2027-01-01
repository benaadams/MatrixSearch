using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        private const int ExactBatch = 32, CachedBatch = 8, WriteLimit = 4;
        private Task<Expansion[]>? reducing;
        private Expansion[]? exactReady;
        private int consumed;
        public double CacheMs { get; set; }
        public double ExactDeviceMs { get; set; }
        private long nextWide;
        // Preserve the sampled-search counters across old checkpoints.
        public long SupportTests { get; set; }
        public long JoinedTests { get; set; }
        public long RankOneSupports { get; set; }
        public long WidePivots { get; set; }
        public long ExtendedPivots { get; set; }
        public long JoinedPivots { get; set; }
        public long NoLocalRoots { get; set; }
        public long Escapes { get; set; }
        public long WideExits { get; set; }
        public double CircuitMs { get; set; }
        public long ExactBatches { get; set; }
        public long ExactSupportsFound { get; set; }
        public long TriplePivots { get; set; }
        public long ChainAttempts { get; set; }
        public long ChangedSpaces { get; set; }
        public long ChainExits { get; set; }
        public long ChainOnly { get; set; }
        public int LongestChain { get; set; }
        public long DeviceFallbacks { get; set; }
        public double ExpansionMs { get; set; }
        public long CachedPasses { get; set; }
        public long CachedPivots { get; set; }
        public long ExhaustedParents { get; set; }
        public long DuplicateDrops { get; set; }
        public long RelationDrops { get; set; }
        public long ClassificationHits { get; set; }
        public long[] PivotWidths { get; set; } = new long[49];

        private object WideSummary() => new
        {
            WideRoots,
            wideSize,
            SupportTests,
            JoinedTests,
            RankOneSupports,
            WidePivots,
            ExtendedPivots,
            JoinedPivots,
            NoLocalRoots,
            Escapes,
            WideExits,
            CircuitMs,
            spanKinds,
            NewSpanProfiles,
            WalkSpanProfiles,
            SpanStarts,
            exactCount,
            pending = Math.Max(0, wideSize - exactCount),
            ExactBatches,
            ExactSupportsFound,
            TriplePivots,
            ChainAttempts,
            ChangedSpaces,
            ChainExits,
            ChainOnly,
            LongestChain,
            DeviceFallbacks,
            ExpansionMs,
            CacheMs,
            ExactDeviceMs,
            CachedPasses,
            CachedPivots,
            ExhaustedParents,
            DuplicateDrops,
            RelationDrops,
            ClassificationHits,
            PivotWidths,
            diversity = DiversitySummary(),
            beam = BeamSummary()
        };

        // Reduced vertices stay resident. Reuse only literal sorted endpoints,
        // never a profile or hash alone. Bound retained endpoint storage.
        private readonly Dictionary<(int, ulong[]), long> wideClasses = new(new ReachedComparer());

        private void Consume(Expansion result, Queue<LiveWalk.Hit> pending)
        {
            var input = result.Root;
            bool cached = input.Cached != null;
            if (!cached)
            {
                SampleWalkSpan();
                TrackSpan(result.Profile, input.Id);
            }
            foreach (var (key, terms) in result.Starts)
                if (TrackSpan(key, 0, terms))
                    NewSpanProfiles++;
            HashSet<long> direct = [], all = [];
            HashSet<(long, int)> routes = [];
            if (cached && result.Exits.Count != 0)
            {
                using var known = Query("SELECT b FROM exact_paths WHERE a=$p0 AND n=1", input.Id);
                using var rows = known.ExecuteReader();
                while (rows.Read())
                    routes.Add((rows.GetInt64(0), 1));
            }
            int inserted = 0;
            foreach (var hit in result.Exits)
            {
                var key = (0, hit.Leave.End);
                if (!wideClasses.TryGetValue(key, out long to))
                {
                    to = ClassOf(hit.Leave.End, pending);
                    if (wideClasses.Count >= 4096)
                        wideClasses.Clear();
                    wideClasses.Add(key, to);
                }
                else
                    ClassificationHits++;
                int n = hit.Path.Length;
                if (!routes.Add((to, n)))
                    continue;
                all.Add(to);
                var steps = hit.Path.Concat(hit.Leave.Steps).ToArray();
                // Replay every stored witness from the archived parent. The
                // final representative may differ by an allowed basis change.
                var state = input.Terms;
                foreach (var move in steps)
                    state = PairCircuit.Apply(state, move);
                if (!state.SequenceEqual(hit.Leave.End))
                    throw new InvalidDataException("Exact path replay");
                using var save = Query("INSERT OR IGNORE INTO exact_paths VALUES($p0,$p1,$p2,$p3)",
                    input.Id, to, n, JsonSerializer.Serialize(steps));
                if (save.ExecuteNonQuery() == 0)
                    continue;
                inserted++;
                if (n > 1)
                {
                    ChainExits++;
                    continue;
                }
                direct.Add(to);
                var op = hit.Path[0];
                using var legacy = Query("INSERT OR IGNORE INTO wide_exits VALUES($p0,$p1,$p2,$p3,$p4,$p5)",
                    input.Id, to, op.Axis, (long)op.Mask, op.I, JsonSerializer.Serialize(hit.Leave.Steps));
                WideExits += legacy.ExecuteNonQuery();
            }
            SaveCoverage(result);
            WidePivots += result.Pivots;
            ExtendedPivots += result.Extended;
            TriplePivots += result.Triple;
            for (int w = 2; w <= 48; w++)
                PivotWidths[w] += result.Widths[w];
            DuplicateDrops += result.Drops;
            RelationDrops += result.Collapses;
            if (result.Remaining == 0)
                ExhaustedParents++;
            if (cached)
            {
                CachedPasses++;
                CachedPivots += result.Pivots;
                if (inserted != 0)
                {
                    using var update = Query("""
                        UPDATE exact_roots SET exits=(SELECT count(DISTINCT b) FROM exact_paths WHERE a=$p0)
                        WHERE id=$p0
                        """, input.Id);
                    update.ExecuteNonQuery();
                }
                return;
            }
            using var cache = Query("INSERT INTO exact_roots VALUES($p0,$p1,$p2,$p3)",
                input.Id, result.Packed.Length, all.Count, MemoryMarshal.AsBytes(result.Packed.AsSpan()).ToArray());
            cache.ExecuteNonQuery();
            using var done = Query("UPDATE wide_queue SET visits=visits+1,complete=1 WHERE id=$p0 AND complete=0", input.Id);
            if (done.ExecuteNonQuery() != 1)
                throw new InvalidDataException("Duplicate exact parent");
            WideRoots++;
            RankOneSupports += result.Packed.Length;
            ExactSupportsFound += result.Packed.Length;
            ChainAttempts += result.Chains;
            ChangedSpaces += result.Changed;
            LongestChain = Math.Max(LongestChain, result.Longest);
            ChainOnly += all.Count - direct.Count;
            if (result.Isolated)
            {
                NoLocalRoots++;
                if (all.Count > 0)
                    Escapes++;
            }
        }

        private long launched;
        private void Complete(Queue<LiveWalk.Hit> pending, bool finish)
        {
            if (reducing is { } task)
            {
                reducing = null;
                exactReady = task.GetAwaiter().GetResult();
                ExpansionMs += Stopwatch.GetElapsedTime(launched).TotalMilliseconds;
                consumed = 0;
            }
            if (exactReady == null)
                return;
            // Bound synchronous classification and SQLite work. The GPU
            // uses a larger batch so that most warps have work to do.
            long start = Stopwatch.GetTimestamp();
            int end = finish ? exactReady.Length : Math.Min(consumed + WriteLimit, exactReady.Length);
            using var tx = db!.BeginTransaction();
            for (int j = consumed; j < end; j++)
                Consume(exactReady[j], pending);
            tx.Commit();
            for (int j = consumed; j < end; j++)
                if (exactReady[j].Root.Cached == null)
                    exactCount++;
            consumed = end;
            if (end == exactReady.Length)
            {
                if (exactReady[0].Root.Cached == null)
                    ExactBatches++;
                exactReady = null;
            }
            CacheMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }

        // Enumeration runs on the dispatch thread. Bound the asynchronous
        // CPU work and keep the sole SQLite writer on that same thread.
        public (double Ms, double Wall, double Reward) WideTick(long round, bool finish, Queue<LiveWalk.Hit> pending)
        {
            if (db == null || (!finish && (round < nextWide && reducing == null && exactReady == null || reducing is { IsCompleted: false })))
                return default;
            long start = Stopwatch.GetTimestamp(), prior = NewEndpoints, diverse = NewSpanProfiles;
            double ms = 0;
            Complete(pending, finish);
            if (!finish && exactReady == null && round >= nextWide)
            {
                nextWide = round + 48;
                var batch = NextWide(ExactBatch);
                var cached = CachedWide();
                if (batch.Length + cached.Length > 0)
                {
                    long fallbacks = LiveCircuitDevice.Fallbacks;
                    var output = LiveCircuitDevice.Enumerate(batch.Select(r => r.Terms).ToArray());
                    ms = output.Ms;
                    CircuitMs += ms;
                    ExactDeviceMs += ms;
                    DeviceFallbacks += LiveCircuitDevice.Fallbacks - fallbacks;
                    launched = Stopwatch.GetTimestamp();
                    reducing = Task.Run(() =>
                    {
                        var results = new Expansion[batch.Length + cached.Length];
                        Parallel.For(0, results.Length, new ParallelOptions { MaxDegreeOfParallelism = 3 },
                            i => results[i] = Explore(i < batch.Length ? batch[i] : cached[i - batch.Length], output.Masks, 3 * i));
                        return results;
                    });
                }
            }
            return (ms, Stopwatch.GetElapsedTime(start).TotalMilliseconds,
                2 * (NewEndpoints - prior) + (NewSpanProfiles > diverse ? .002 : 0));
        }
    }
}
