using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Data.Sqlite;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        public long Surveys { get; set; }
        public long ReverseSurveys { get; set; }
        public long Limited { get; set; }
        public long Enumerated { get; set; }
        public long Reductions { get; set; }
        public long StoredPaths { get; set; }
        public long Connections { get; set; }
        public long Meetings { get; set; }
        public int PolicyVersion { get; set; }

        internal sealed record Candidate(LiveEquivalence Descriptor, byte[] Packed, long Key, byte[] Back);
        internal sealed record Prepared(long Origin, Neighborhood.Survey Visit, Candidate[] Index, long Watermark,
            int Returns = 0, int Virtual = 0);
        internal sealed record SurveyBatch(Prepared[] Pages, double WorkerMs);
        internal enum Direction { Forward, Reverse, Alternative }
        public sealed class SurveyRate
        {
            public long Batches { get; set; }
            public long Roots { get; set; }
            public long Last { get; set; }
            public double Gain { get; set; }
            public double Seconds { get; set; }
            public double HomeFraction { get; set; }
            public int DryBatches { get; set; }
            public double Rate => Gain / Math.Max(.001, Seconds);
        }
        public SurveyRate[] SurveyRates { get; set; } = [new(), new(), new()];
        public long SourceReturns { get; set; }
        public long VirtualReverse { get; set; }
        public long DetourFlips { get; set; }
        internal Direction direction;
        internal Task<SurveyBatch>? job;
        internal SurveyBatch? readySurvey;
        internal int page, cursor, orientation, goalOrientation;
        private double batchGain, batchMs;
        internal long origin, target, scan, reversePass;
        private long nextSurvey, nextReverse;
        internal long resolved;
        internal long legacyConnections, legacyPaths, witnessedPaths;

        internal long Scalar(string sql)
        {
            using var cmd = Query(sql);
            return (long)cmd.ExecuteScalar()!;
        }

        private void CountVerifiedConnections()
        {
            Connections = Scalar("""
                SELECT count(*) FROM (
                  SELECT a,b FROM witnessed_bridges UNION SELECT a,b FROM circuit_bridges)
                """);
        }

        private void PreparePaths()
        {
            // Legacy paths lack an independently verified return sequence.
            // Keep both them and observed reachability separate from proofs.
            using var cmd = Query("""
                CREATE TABLE IF NOT EXISTS circuit_roots(id INTEGER PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS circuit_bridges(
                  a INTEGER,b INTEGER,via INTEGER,proof TEXT,PRIMARY KEY(a,b,via)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS surveys(id INTEGER PRIMARY KEY,reverse INTEGER,depth INTEGER,layers TEXT,
                    reducible TEXT,drops INTEGER,truncated INTEGER);
                CREATE TABLE IF NOT EXISTS paths(a INTEGER,b INTEGER,reverse INTEGER,steps TEXT,
                    PRIMARY KEY(a,b,reverse)) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS destination ON paths(b,reverse);
                CREATE INDEX IF NOT EXISTS rankindex ON vertices(r);
                CREATE INDEX IF NOT EXISTS arrival ON edges(b);
                CREATE TABLE IF NOT EXISTS bridges(a INTEGER,b INTEGER,PRIMARY KEY(a,b)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS survey_queue(id INTEGER PRIMARY KEY,r INTEGER,low INTEGER,near INTEGER,
                    done INTEGER NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS survey_priority ON survey_queue(done,low DESC,near DESC,r,id);
                CREATE INDEX IF NOT EXISTS circuit_priority ON survey_queue(r,low DESC,id);
                CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY,origin INTEGER,target INTEGER,orientation INTEGER,
                    reverse INTEGER,depth INTEGER,root BLOB,layers TEXT,truncated INTEGER);
                CREATE INDEX IF NOT EXISTS scan_pass ON scans(reverse,id) WHERE layers IS NOT NULL;
                CREATE TABLE IF NOT EXISTS witnesses(a INTEGER,b INTEGER,reverse INTEGER,scan INTEGER,
                    steps BLOB,back BLOB,PRIMARY KEY(a,b,reverse)) WITHOUT ROWID;
                CREATE INDEX IF NOT EXISTS witness_arrival ON witnesses(b,reverse,a);
                CREATE TABLE IF NOT EXISTS witnessed_bridges(a INTEGER,b INTEGER,via INTEGER,inverse INTEGER,
                    PRIMARY KEY(a,b)) WITHOUT ROWID;
                """);
            cmd.ExecuteNonQuery();
            // Populate the priority queue once for pre-index archives. New
            // observed exits maintain both counts incrementally in Record.
            if (Scalar("SELECT NOT EXISTS(SELECT 1 FROM survey_queue)") != 0)
            {
                using var init = Query("""
                    INSERT INTO survey_queue
                    SELECT v.id,v.r,sum(w.r=47),sum(w.r=48),s.id IS NOT NULL
                    FROM edges e JOIN vertices v ON e.a=v.id JOIN vertices w ON e.b=w.id
                    LEFT JOIN surveys s ON s.id=v.id WHERE v.r BETWEEN 48 AND 54 GROUP BY v.id
                    """);
                init.ExecuteNonQuery();
            }
            PrepareDescents();
            reversePass = Scalar("SELECT count(*) FROM scans WHERE reverse=1 AND layers IS NOT NULL");
            legacyConnections = Scalar("SELECT count(*) FROM bridges");
            legacyPaths = Scalar("SELECT count(*) FROM paths");
            witnessedPaths = Scalar("SELECT count(*) FROM witnesses");
            StoredPaths = legacyPaths + witnessedPaths;
            Meetings = Scalar("SELECT count(*) FROM witnessed_bridges");
            RefreshCircuits();
            if (PolicyVersion < 2)
            {
                foreach (var n in Nodes)
                    n.Reward = 0;
                Array.Clear(Trials);
                Array.Clear(Yield);
                PolicyVersion = 2;
            }
            if (PolicyVersion < 3)
            {
                // Historic gain includes credit for every trivial split.
                foreach (var stats in SurveyRates)
                    stats.Gain = stats.Seconds = 0;
                PolicyVersion = 3;
            }
        }

        // Each move starts with axis (bit 2 = split, bit 3 = mask), I
        // and J (-1 = 255), then an optional little-endian ushort or ulong.
        internal static byte[] EncodeSteps(Neighborhood.Move[] moves)
        {
            using MemoryStream stream = new();
            using BinaryWriter writer = new(stream);
            foreach (var m in moves)
            {
                writer.Write((byte)(m.Axis | (m.Split != 0 ? 4 : m.Mask != 0 ? 8 : 0)));
                writer.Write((byte)m.I);
                writer.Write(unchecked((byte)m.J));
                if (m.Split != 0)
                    writer.Write(m.Split);
                else if (m.Mask != 0)
                    writer.Write(m.Mask);
            }
            return stream.ToArray();
        }

        internal static Neighborhood.Move[] DecodeSteps(byte[] bytes)
        {
            using BinaryReader reader = new(new MemoryStream(bytes));
            List<Neighborhood.Move> steps = [];
            while (reader.BaseStream.Position < bytes.Length)
            {
                int tag = reader.ReadByte(), i = reader.ReadByte(), j = reader.ReadSByte();
                if ((tag & 3) == 3 || tag >= 12)
                    throw new InvalidDataException("Invalid move tag");
                steps.Add(new(tag & 3, i, j, (tag & 8) != 0 ? reader.ReadUInt64() : 0,
                    (tag & 4) != 0 ? reader.ReadUInt16() : (ushort)0));
            }
            return steps.ToArray();
        }

        private static int GoalOrientation(int seed, int pass)
        {
            int value = (int)(unchecked((uint)seed * 2654435761u) & 0x7fffffff);
            return value == pass ? (value ^ 0x40000000) : value;
        }

        // The worker owns its WAL reader. No graph objects or writer
        // commands are shared. The live thread rechecks only later inserts.
        internal static Prepared PrepareSurvey(string file, long source, int[] start, int[]? opposite, int depth, int pass, int seed)
        {
            int[] oriented = Neighborhood.Orient(start, pass);
            ulong[]? goal = opposite == null ? null : RankBinary.Pack(Neighborhood.Orient(opposite, GoalOrientation(seed, pass)));
            var visit = Neighborhood.Search(oriented, true, depth, goal, seed);
            using SqliteConnection reader = new(new SqliteConnectionStringBuilder
            {
                DataSource = file,
                Mode = SqliteOpenMode.ReadOnly,
                Pooling = false
            }.ToString());
            reader.Open();
            using var latest = Command(reader, "SELECT coalesce(max(id),0) FROM vertices");
            long watermark = (long)latest.ExecuteScalar()!;
            using var lookup = Command(reader, "SELECT id,f FROM vertices WHERE s=$p0 AND id<=$p1", "", watermark);
            using var known = Command(reader, "SELECT 1 FROM witnesses WHERE a=$p0 AND b=$p1 AND reverse=1", source, 0L);
            using var meeting = Command(reader, """
                SELECT 1 FROM witnesses WHERE b=$p1 AND reverse=1 AND a<>$p0
                UNION ALL SELECT 1 FROM witnesses w JOIN vertices v ON v.id=w.b
                    WHERE w.a=$p1 AND w.reverse=0 AND w.b<>$p0 AND v.r=47 LIMIT 1
                """, source, 0L);
            Dictionary<string, List<LiveEquivalence>> classes = [];
            List<Neighborhood.Path> unique = [];
            List<Candidate> candidates = [];
            int[] scratch = new int[start.Length + Width];
            int virtualCount = 0;
            foreach (var path in visit.Results)
            {
                bool structural = path.Steps.Length >= 4 && Neighborhood.Changed(visit.Root, path.Terms) >= 3;
                if (!structural)
                    virtualCount++;
                for (int t = 0; t < path.Terms.Length; t++)
                    for (int j = 0; j < Width; j++)
                        scratch[t * Width + j] = (int)(path.Terms[t] >> j) & 1;
                var eq = new LiveEquivalence(scratch);
                if (!classes.TryGetValue(eq.Signature, out var bucket))
                    classes.Add(eq.Signature, bucket = []);
                if (bucket.Any(prior => prior.Equivalent(eq)))
                    continue;
                var bytes = MemoryMarshal.AsBytes(path.Terms.AsSpan()).ToArray();
                long key = Lookup(lookup, bytes, eq);
                if (key != 0)
                {
                    known.Parameters[1].Value = key;
                    if (known.ExecuteScalar() != null)
                    {
                        bucket.Add(eq);
                        continue;
                    }
                }
                // Keep the full prefix in every descendant proof. A
                // shallow prefix merits its own row only at a real join.
                if (!structural)
                {
                    if (key == 0)
                        continue;
                    meeting.Parameters[1].Value = key;
                    if (meeting.ExecuteScalar() == null)
                        continue;
                    virtualCount--;
                }
                bucket.Add(eq);
                byte[] back = EncodeSteps(Neighborhood.Inverse(visit.Root, path));
                candidates.Add(new(eq, bytes, key, back));
                unique.Add(path);
            }
            return new(source, visit with { Results = unique.ToArray() }, candidates.ToArray(), watermark, Virtual: virtualCount);
        }

        internal static Prepared Forward(long key, int[] factors, int depth, int seed, LiveEquivalence? source,
            bool alternative = false, List<ulong[]>? predecessors = null)
        {
            var visit = Neighborhood.Search(factors, false, depth, null, seed, alternative ? 512 : 12000, alternative, predecessors);
            if (source == null)
                return new(key, visit, [], 0);
            // A split almost always has a cheap way home. Suppress only
            // certified matches to this root's own endpoint. A distinct
            // known endpoint can still complete a directed bridge.
            List<Neighborhood.Path> exits = [];
            List<LiveEquivalence> seen = [];
            int returns = 0;
            foreach (var path in visit.Results)
            {
                var eq = new LiveEquivalence(RankBinary.Expand(path.Terms));
                if (source.Equivalent(eq))
                {
                    returns++;
                    continue;
                }
                if (seen.Any(previous => previous.Equivalent(eq)))
                    continue;
                seen.Add(eq);
                exits.Add(path);
            }
            return new(key, visit with { Results = exits.ToArray() }, [], 0, returns);
        }

        private static Prepared[] AlternativeDescents(string file, int depth)
        {
            using SqliteConnection reader = new(new SqliteConnectionStringBuilder
            {
                DataSource = file,
                Mode = SqliteOpenMode.ReadOnly,
                Pooling = false
            }.ToString());
            reader.Open();
            // Interleave old and deep entries, even when a slow batch
            // stops early. Both queries seek partial indexes.
            List<(long Key, long Source)> Read(string sql)
            {
                using var cmd = Command(reader, sql);
                using var rows = cmd.ExecuteReader();
                List<(long, long)> result = [];
                while (rows.Read())
                    result.Add((rows.GetInt64(0), rows.GetInt64(1)));
                return result;
            }
            var oldest = Read("""
                SELECT id,source FROM descent_queue INDEXED BY structural_fifo
                WHERE span>=14 AND done BETWEEN 0 AND 8 ORDER BY id LIMIT 32
                """);
            var deep = Read("""
                SELECT id,source FROM descent_queue INDEXED BY structural_deep
                WHERE span>=14 AND done BETWEEN 0 AND 8 ORDER BY span DESC,id DESC LIMIT 32
                """);
            var inputs = oldest.Zip(deep).SelectMany(pair => new[] { pair.First, pair.Second }).Distinct();
            using var cmd = Command(reader, """
                SELECT s.root,w.steps,w.back FROM witnesses w JOIN scans s ON s.id=w.scan
                WHERE w.a=$p0 AND w.b=$p1 AND w.reverse=1 AND s.origin=w.a
                """, 0L, 0L);
            Dictionary<long, LiveEquivalence> sources = [];
            List<Prepared> pages = [];
            long start = Stopwatch.GetTimestamp();
            foreach (var (key, source) in inputs)
            {
                // Work in the witness basis, which can differ from the
                // archived representative. Block the exact incoming chain
                // so the search cannot just walk the same flips backwards.
                cmd.Parameters[0].Value = source;
                cmd.Parameters[1].Value = key;
                using var row = cmd.ExecuteReader();
                if (!row.Read())
                    throw new InvalidDataException("Missing reverse proof");
                var root = MemoryMarshal.Cast<byte, ulong>((byte[])row[0]).ToArray();
                var steps = DecodeSteps((byte[])row[1]);
                var back = DecodeSteps((byte[])row[2]);
                row.Close();
                var terms = root;
                List<ulong[]> prior = [];
                foreach (var move in steps)
                {
                    if (terms != root)
                        prior.Add(terms);
                    terms = Neighborhood.Apply(terms, move);
                }
                Neighborhood.Replay(terms, new(root, back));
                if (Neighborhood.Changed(root, terms) < 3)
                {
                    // Older proofs can be long but only rearrange two
                    // products. Record that this root was skipped.
                    pages.Add(new(key, new(terms, false, 0, [0], [0], 0, false, []), [], 0, Virtual: 1));
                }
                else
                {
                    if (!sources.TryGetValue(source, out var eq))
                        sources.Add(source, eq = new(RankBinary.Expand(root)));
                    pages.Add(Forward(key, RankBinary.Expand(terms), depth, (int)(key & int.MaxValue), eq, true, prior));
                }
                if (pages.Count >= 2 && Stopwatch.GetElapsedTime(start).TotalMilliseconds >= 80)
                    break;
            }
            return pages.ToArray();
        }

        private void Launch(Direction kind, Func<Prepared[]> prepare)
        {
            direction = kind;
            job = Task.Run(() =>
            {
                long start = Stopwatch.GetTimestamp();
                var pages = prepare();
                return new SurveyBatch(pages, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            });
        }

        internal double Priority(Direction kind, bool backlog)
        {
            var stats = SurveyRates[(int)kind];
            long age = SurveyRates.Sum(s => s.Batches) - stats.Last;
            if (stats.Batches == 0)
                return double.PositiveInfinity;
            double repeats = stats.HomeFraction;
            if (age >= 5 + (int)(5 * repeats))
                return 1e12 + age;
            if (backlog && kind == Direction.Alternative && age >= 1 + (int)(5 * repeats))
                return 1e10 + age;
            return (stats.Rate + .01 * age) / (1 + 8 * repeats + stats.DryBatches);
        }

        private void ScheduleSurvey(long round)
        {
            string file = db!.DataSource;
            origin = scan = target = orientation = goalOrientation = 0;
            bool backlog = Scalar("""
                SELECT EXISTS(SELECT 1 FROM descent_queue INDEXED BY structural_fifo
                    WHERE span>=14 AND done BETWEEN 0 AND 8 LIMIT 1 OFFSET 511)
                """) != 0;
            foreach (var kind in Enum.GetValues<Direction>().OrderByDescending(k => Priority(k, backlog)))
            {
                long turn = SurveyRates[(int)kind].Batches;
                if (kind == Direction.Forward)
                {
                    // Reserve one turn in four for the oldest pending root.
                    using var cmd = Query(turn % 4 == 3 ? """
                        SELECT id FROM survey_queue INDEXED BY survey_fifo WHERE done=0 ORDER BY id LIMIT 1
                        """ : """
                        SELECT id FROM survey_queue WHERE done=0 ORDER BY low DESC,near DESC,r,id LIMIT 1
                        """);
                    if (cmd.ExecuteScalar() is not long key)
                        continue;
                    origin = key;
                    using var get = Query("SELECT f FROM vertices WHERE id=$p0", key);
                    int[] start = Decode((byte[])get.ExecuteScalar()!);
                    int depth = 4 + (int)(turn % 4);
                    Launch(kind, () => [Forward(key, start, depth, (int)(key & int.MaxValue), null)]);
                }
                else if (kind == Direction.Alternative)
                {
                    if (Scalar("SELECT EXISTS(SELECT 1 FROM structural_descents)") == 0)
                        continue;
                    int depth = 9 + (int)(turn % 4);
                    Launch(kind, () => AlternativeDescents(file, depth));
                }
                else if (round < nextReverse || !ScheduleReverse(file))
                    continue;
                return;
            }
        }

        internal bool ScheduleReverse(string file)
        {
            // Sweep the endpoints once per depth. Change both the relative
            // basis and the partner before returning to the same source.
            var endpoints = Nodes.Where(n => n.Rank == 47).OrderBy(n => n.Key).ToArray();
            int n = endpoints.Length;
            if (n == 0)
                return false;
            long cycle = reversePass / n;
            int left = (int)(reversePass % n);
            int right = n == 1 ? left : (left + 1 + (int)((cycle % 6 + cycle / 6) % (n - 1))) % n;
            int depth = 6 + (int)(cycle % 6);
            int pass = orientation = (int)(reversePass % int.MaxValue);
            int seed = 1 + (int)(reversePass % (int.MaxValue - 1));
            long source = origin = endpoints[left].Key;
            int[] root = endpoints[left].Expand();
            int[]? opposite = null;
            if (n > 1)
            {
                target = endpoints[right].Key;
                goalOrientation = GoalOrientation(seed, pass);
                opposite = endpoints[right].Expand();
            }
            Launch(Direction.Reverse, () => [PrepareSurvey(file, source, root, opposite, depth, pass, seed)]);
            return true;
        }

        // a -> via is always a split/flip sequence. via -> b is either a
        // forward descent, or the checked inverse of b's split/flip sequence.
        // At via the two concrete representatives can differ by equivalence.
        internal void JoinWitness(long key, bool reverse, int rank)
        {
            if (!reverse && rank != 47)
                return;
            using var join = Query(reverse ? """
                INSERT OR IGNORE INTO witnessed_bridges
                SELECT $p0,a,$p1,1 FROM witnesses WHERE b=$p1 AND reverse=1 AND a<>$p0
                UNION ALL SELECT a,$p0,$p1,1 FROM witnesses WHERE b=$p1 AND reverse=1 AND a<>$p0
                UNION ALL SELECT $p0,w.b,$p1,0 FROM witnesses w JOIN vertices v ON v.id=w.b
                    WHERE w.a=$p1 AND w.reverse=0 AND v.r=47 AND w.b<>$p0
                """ : """
                INSERT OR IGNORE INTO witnessed_bridges
                SELECT a,$p1,$p0,0 FROM witnesses WHERE b=$p0 AND reverse=1 AND a<>$p1
                """, origin, key);
            int added = join.ExecuteNonQuery();
            if (added != 0)
                CountVerifiedConnections();
            Meetings += added;
        }

        private void StorePage(Prepared batch, bool finish, Queue<LiveWalk.Hit> pending)
        {
            var visit = batch.Visit;
            origin = batch.Origin;
            active = -1;
            int id = Nodes.FindIndex(n => n.Key == origin);
            if (id < 0)
                id = Resolve(RankBinary.Expand(visit.Root), -1, out _);
            if (cursor == 0 && !finish)
                CircuitSurvey(id, origin, visit.Root, pending);
            if (scan == 0)
            {
                using var begin = Query("""
                    INSERT INTO scans(origin,target,orientation,reverse,depth,root)
                    VALUES($p0,$p1,$p2,$p3,$p4,$p5) RETURNING id
                    """, origin, target, orientation, visit.Reverse ? 1 : 0, visit.Depth,
                    MemoryMarshal.AsBytes(visit.Root.AsSpan()).ToArray());
                scan = (long)begin.ExecuteScalar()!;
            }
            do
            {
                using var transaction = db!.BeginTransaction();
                long before = Connections, endpoints = NewEndpoints;
                var clock = Stopwatch.GetTimestamp();
                using var recent = Query("SELECT id,f FROM vertices WHERE s=$p0 AND id>$p1", "", batch.Watermark);
                using var vertex = VertexInsert();
                using var insert = Query("INSERT OR IGNORE INTO witnesses VALUES($p0,$p1,$p2,$p3,$p4,$p5)",
                    origin, 0L, visit.Reverse ? 1 : 0, scan, Array.Empty<byte>(), Array.Empty<byte>());
                int limit = Math.Min(cursor + (visit.Reverse ? 32 : 4), visit.Results.Length);
                while (cursor < limit)
                {
                    int index = cursor++;
                    var path = visit.Results[index];
                    long key;
                    bool fresh = false;
                    byte[] back = [];
                    if (visit.Reverse)
                    {
                        // Keep the cold frontier on disk, outside Nodes and
                        // the checkpoint. Recall promotes it on demand.
                        var entry = batch.Index[index];
                        key = entry.Key;
                        if (key == 0)
                            key = Lookup(recent, entry.Packed, entry.Descriptor);
                        if (key == 0)
                        {
                            key = AddVertex(vertex, path.Terms.Length, entry.Descriptor, entry.Packed);
                            fresh = true;
                        }
                        back = entry.Back;
                    }
                    else
                    {
                        int[] f = RankBinary.Expand(path.Terms);
                        if (Observe(id, f, f.Length <= 47 * Width))
                            pending.Enqueue(new(2, 1, f));
                        key = resolved;
                    }
                    insert.Parameters[1].Value = key;
                    insert.Parameters[4].Value = EncodeSteps(path.Steps);
                    insert.Parameters[5].Value = back;
                    if (insert.ExecuteNonQuery() != 0)
                    {
                        StoredPaths++;
                        witnessedPaths++;
                        // Reward new structures once. Intermediate
                        // splits count less than verified descents.
                        batchGain += visit.Reverse ? (fresh ? .002 : 0) : path.Terms.Length <= 47 ? .25 : .01;
                        if (!fresh)
                            JoinWitness(key, visit.Reverse, path.Terms.Length);
                    }
                    if (!finish && Stopwatch.GetElapsedTime(clock).TotalMilliseconds >= 1)
                        break;
                }
                if (Connections > before)
                    Nodes[id].Reward += .5;
                batchGain += 16 * (Connections - before) + 32 * (NewEndpoints - endpoints);
                transaction.Commit();
            } while (finish && cursor < visit.Results.Length);
            if (cursor == visit.Results.Length)
            {
                using var done = Query("INSERT OR IGNORE INTO surveys VALUES($p0,$p1,$p2,$p3,$p4,$p5,$p6)",
                    origin, visit.Reverse ? 1 : 0, visit.Depth, JsonSerializer.Serialize(visit.Layers),
                    JsonSerializer.Serialize(visit.Reducible), visit.Drops, visit.Truncated ? 1 : 0);
                done.ExecuteNonQuery();
                using var complete = Query("""
                    UPDATE scans SET layers=$p1,truncated=$p2 WHERE id=$p0;
                    UPDATE survey_queue SET done=1 WHERE id=$p3;
                    """, scan, JsonSerializer.Serialize(visit.Layers), visit.Truncated ? 1 : 0, origin);
                complete.ExecuteNonQuery();
            }
        }

        private void CompleteBatch(SurveyBatch batch, long round)
        {
            long start = Stopwatch.GetTimestamp();
            if (direction == Direction.Alternative)
            {
                // Mark a root only after all its exits have been committed.
                // Replaying a partially committed batch is idempotent.
                using var transaction = db!.BeginTransaction();
                using var mark = Query("UPDATE descent_queue SET done=$p1 WHERE id=$p0", 0L, 0);
                foreach (var item in batch.Pages)
                {
                    mark.Parameters[0].Value = item.Origin;
                    mark.Parameters[1].Value = item.Virtual > 0 ? -1 : item.Visit.Depth;
                    mark.ExecuteNonQuery();
                }
                transaction.Commit();
            }
            foreach (var item in batch.Pages)
            {
                VirtualReverse += item.Virtual;
                if (direction == Direction.Alternative && item.Virtual > 0)
                    continue;
                Surveys++;
                if (item.Visit.Reverse)
                {
                    ReverseSurveys++;
                    reversePass++;
                }
                if (item.Visit.Truncated)
                    Limited++;
                Enumerated += item.Visit.Layers.Sum();
                Reductions += item.Visit.Drops;
                SourceReturns += item.Returns;
                DetourFlips += item.Visit.DetourFlips;
            }
            var stats = SurveyRates[(int)direction];
            if (direction == Direction.Alternative && batch.Pages.Length > 0)
            {
                int repeats = batch.Pages.Count(p => p.Returns > 0 && p.Visit.Results.Length == 0);
                stats.HomeFraction = .75 * stats.HomeFraction + .25 * repeats / batch.Pages.Length;
            }
            stats.Batches++;
            stats.DryBatches = batchGain > 0 ? 0 : Math.Min(8, stats.DryBatches + 1);
            // A finite collection of interacting splits can saturate.
            // Back off that direction alone while other queues progress.
            if (direction == Direction.Reverse)
                nextReverse = round + (4L << stats.DryBatches);
            stats.Roots += batch.Pages.Length;
            stats.Last = SurveyRates.Sum(s => s.Batches);
            stats.Gain = .8 * stats.Gain + batchGain;
            stats.Seconds = .8 * stats.Seconds + batchMs / 1000 + Stopwatch.GetElapsedTime(start).TotalSeconds;
            readySurvey = null;
            nextSurvey = round + (direction == Direction.Alternative ? 1 : 4);
        }

        public void Survey(long round, bool finish, Queue<LiveWalk.Hit> pending)
        {
            if (db == null)
                return;
            if (job is { } task && (finish || task.IsCompleted))
            {
                job = null;
                readySurvey = task.GetAwaiter().GetResult();
                page = cursor = 0;
                batchGain = 0;
                batchMs = readySurvey.WorkerMs;
            }
            if (readySurvey is { } batch)
            {
                long start = Stopwatch.GetTimestamp();
                while (page < batch.Pages.Length)
                {
                    var item = batch.Pages[page];
                    // Most alternative roots lead only home. Do not churn
                    // the hot frontier or store empty scans for them.
                    if (direction != Direction.Alternative || item.Visit.Results.Length != 0)
                        StorePage(item, finish, pending);
                    if (cursor != item.Visit.Results.Length)
                        break;
                    page++;
                    scan = cursor = 0;
                    if (!finish && Stopwatch.GetElapsedTime(start).TotalMilliseconds >= 1)
                        break;
                }
                batchMs += Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                if (page == batch.Pages.Length)
                    CompleteBatch(batch, round);
            }
            if (!finish && job == null && readySurvey == null && round >= nextSurvey)
            {
                nextSurvey = round + 16;
                ScheduleSurvey(round);
            }
        }

        private object BridgeSummary() => new
        {
            Surveys,
            ReverseSurveys,
            Limited,
            Enumerated,
            Reductions,
            StoredPaths,
            Meetings,
            Connections,
            LegacyConnections = legacyConnections,
            LegacyPaths = legacyPaths,
            WitnessedPaths = witnessedPaths,
            Origin = origin,
            Target = target,
            Orientation = orientation,
            GoalOrientation = goalOrientation,
            SourceReturns,
            VirtualReverse,
            DetourFlips,
            Direction = direction.ToString(),
            Forward = SurveyRates[0],
            Reverse = SurveyRates[1],
            Alternative = SurveyRates[2],
            CircuitStatus = CircuitSummary()
        };
    }
}
