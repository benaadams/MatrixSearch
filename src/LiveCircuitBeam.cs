using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveQuotient
    {
        internal const int BeamWidth = 6, BeamSlice = 4, BeamDelay = 2, BeamInterval = 12;
        internal const int BeamSample = 24, BeamPairBudget = 32;
        internal sealed record BeamNode(ulong[] Terms, PairCircuit.Move[] Steps, string[] Profiles,
            int LastChange, double Score, int Pairs = 0, int Triples = 0, int Quads = 0);
        internal sealed record BeamState
        {
            public long Root { get; set; }
            public long Runs { get; set; }
            public int Destinations { get; set; }
            public long Candidates { get; set; }
            public long SaturatedCandidates { get; set; }
            public long UncoveredStarts { get; set; }
            public long FewStarts { get; set; }
            public long SaturatedStarts { get; set; }
            public long PairAttempts { get; set; }
            public long PairedMoves { get; set; }
            public long PairedWitnesses { get; set; }
            public long TripleAttempts { get; set; }
            public long TripleMoves { get; set; }
            public long TripleWitnesses { get; set; }
            public long QuadAttempts { get; set; }
            public long QuadMoves { get; set; }
            public long QuadWitnesses { get; set; }
            public long QueueCursor { get; set; }
            public long Scanned { get; set; }
            public long Selections { get; set; }
            public long RemoteCandidates { get; set; }
            public long RemoteStarts { get; set; }
            public long NoKnownSeedReturnStarts { get; set; }
            public BeamEvidence? LastRemoteStart { get; set; }
            public long FirstStarts { get; set; }
            public long ZeroQuotaHits { get; set; }
            public long FewQuotaHits { get; set; }
            public long UnrestrictedStarts { get; set; }
            public long FallbackStarts { get; set; }
            public long Quarantines { get; set; }
            public long ReleasedStarts { get; set; }
            public long IdleSelections { get; set; }
            public int Depth { get; set; }
            public BeamNode[] Frontier { get; set; } = [];
            public string[] Home { get; set; } = [];
            public long Slices { get; set; }
            public long Exchanges { get; set; }
            public long Ascents { get; set; }
            public long Reductions { get; set; }
            public long Penalized { get; set; }
            public long KnownReturns { get; set; }
            public int PeakRank { get; set; }
            public long At8 { get; set; }
            public long At16 { get; set; }
            public long At32 { get; set; }
            public long Witnesses { get; set; }
            public long Endpoints { get; set; }
            public double WorkerMs { get; set; }
        }

        internal sealed record BeamInput(BeamState State, ulong[] Root, ulong[] Masks, List<ulong[]> Known);
        internal sealed record BeamResult(BeamState State, BeamNode[] Exits);
        internal BeamState? beam;
        internal Task<BeamResult>? beamTask;
        private long nextBeam;

        public object BeamSummary()
        {
            var s = beam ?? new BeamState();
            return new
            {
                width = BeamWidth,
                slice = BeamSlice,
                delay = BeamDelay,
                active = beamTask != null,
                sample = BeamSample,
                pairBudget = BeamPairBudget,
                s.Destinations,
                s.Candidates,
                s.SaturatedCandidates,
                s.UncoveredStarts,
                s.FewStarts,
                s.SaturatedStarts,
                s.PairAttempts,
                s.PairedMoves,
                s.PairedWitnesses,
                s.TripleAttempts,
                s.TripleMoves,
                s.TripleWitnesses,
                s.QuadAttempts,
                s.QuadMoves,
                s.QuadWitnesses,
                page = BeamPage,
                quarantine = BeamQuarantine,
                quotas = new { zero = 5, few = 2, unrestricted = 1 },
                s.QueueCursor,
                s.Scanned,
                s.Selections,
                s.FirstStarts,
                s.ZeroQuotaHits,
                s.FewQuotaHits,
                s.RemoteCandidates,
                s.RemoteStarts,
                s.NoKnownSeedReturnStarts,
                s.LastRemoteStart,
                s.UnrestrictedStarts,
                s.FallbackStarts,
                s.Quarantines,
                s.ReleasedStarts,
                s.IdleSelections,
                s.Root,
                s.Depth,
                frontier = s.Frontier.Length,
                s.Runs,
                s.Slices,
                s.Exchanges,
                s.Ascents,
                s.Reductions,
                s.PeakRank,
                s.Penalized,
                s.KnownReturns,
                s.At8,
                s.At16,
                s.At32,
                s.Witnesses,
                s.Endpoints,
                s.WorkerMs
            };
        }

        internal void OpenBeam()
        {
            using var setup = Query("""
                CREATE TABLE IF NOT EXISTS beam_checkpoint(id INTEGER PRIMARY KEY, state TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS beam_paths(
                    a INTEGER,b INTEGER,n INTEGER,steps TEXT,PRIMARY KEY(a,b,n)) WITHOUT ROWID;
                SELECT state FROM beam_checkpoint WHERE id=1;
                """);
            beam = setup.ExecuteScalar() is string json
                ? JsonSerializer.Deserialize<BeamState>(json) ?? throw new InvalidDataException("Empty beam checkpoint")
                : new();
            if (beam.Depth is < 0 or >= 32 || beam.Depth % BeamSlice != 0 ||
                beam.Frontier.Length > BeamWidth || (beam.Depth == 0) != (beam.Frontier.Length == 0))
                throw new InvalidDataException("Invalid beam checkpoint");
        }

        // Each ledger is ordered by (a,b,...). Different depths and ledgers
        // can certify the same destination. Older archives may lack a ledger.
        private string[] BeamLedgers()
        {
            using var tables = Query("""
                SELECT name FROM sqlite_master WHERE type='table'
                AND name IN ('exact_paths','wide_exits','beam_paths')
                """);
            using var rows = tables.ExecuteReader();
            List<string> sources = [];
            while (rows.Read())
                sources.Add(rows.GetString(0));
            return sources.ToArray();
        }

        internal string BeamDestinations() => string.Join(" UNION ", BeamLedgers().Select(table =>
            $"SELECT b FROM (SELECT DISTINCT b FROM {table} WHERE a=$p0 ORDER BY b LIMIT 5)")) + " LIMIT 5";

        internal BeamInput? PrepareBeam(long round)
        {
            var state = beam! with { };
            ulong[] masks = [];
            List<ulong[]> known = [];
            if (state.Depth == 0)
            {
                var rng = new Random(unchecked((int)(round + 1640531527 * state.Runs)));
                if (Scalar("SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name='exact_roots')") == 0)
                    return null;
                string destinations = BeamDestinations();
                state.Root = BeamParent(rng, state, destinations);
                if (state.Root == 0)
                {
                    state.IdleSelections++;
                    WriteBeam(state);
                    beam = state;
                    return null;
                }
                state.Runs++;
                using var read = Query("""
                    SELECT supports,length(masks),substr(masks,1+8*($p1 % max(1,supports-1023)),8192)
                    FROM exact_roots WHERE id=$p0
                    """, state.Root, rng.Next());
                using var row = read.ExecuteReader();
                if (!row.Read() || row.GetInt64(1) != 8 * row.GetInt64(0))
                    throw new InvalidDataException("Invalid cached beam masks");
                masks = MemoryMarshal.Cast<byte, ulong>((byte[])row[2]).ToArray();
                row.Close();
                // Freeze the reference profiles for this trajectory so concurrent
                // archive growth cannot change a resumed search.
                foreach (var n in Nodes.Where(n => n.Rank == 47 && n.Obstructed).Take(5))
                    known.Add(RankBinary.Pack(n.Expand()));
                using var exits = Query($"SELECT f FROM vertices WHERE id IN ({destinations})", state.Root);
                using var reader = exits.ExecuteReader();
                while (reader.Read())
                    known.Add(MemoryMarshal.Cast<byte, ulong>((byte[])reader[0]).ToArray());
            }
            using var get = Query("SELECT f FROM vertices WHERE id=$p0 AND r=48", state.Root);
            if (get.ExecuteScalar() is not byte[] bytes || bytes.Length != 48 * sizeof(ulong))
                throw new InvalidDataException("Missing beam root");
            var root = MemoryMarshal.Cast<byte, ulong>(bytes).ToArray();
            Array.Sort(root);
            return new(state, root, masks, known);
        }

        internal double SaveBeam(BeamResult result, Queue<LiveWalk.Hit> pending)
        {
            // The worker result stays unchanged until the whole slice commits.
            var state = result.State with { };
            var exits = new (int[] Factors, int Id, bool Added)[result.Exits.Length];
            using var tx = db!.BeginTransaction();
            int firstNewNode = Nodes.Count;
            long archived = Archived[47], reentries = Reentries;
            try
            {
                for (int i = 0; i < exits.Length; i++)
                {
                    var exit = result.Exits[i];
                    // Resolve only appends nodes at rank 47, so rollback never needs to restore a recycled slot.
                    if (exit.Terms.Length != 47)
                        throw new InvalidDataException("Invalid beam exit rank");
                    int[] factors = RankBinary.Expand(exit.Terms);
                    int id = Resolve(factors, -1, out bool added);
                    exits[i] = (factors, id, added);
                    if (added)
                        state.Endpoints++;
                    using var save = Query("INSERT OR IGNORE INTO beam_paths VALUES($p0,$p1,$p2,$p3)",
                        state.Root, Nodes[id].Key, state.Depth, JsonSerializer.Serialize(exit.Steps));
                    int inserted = save.ExecuteNonQuery();
                    state.Witnesses += inserted;
                    if (exit.Pairs > 0)
                        state.PairedWitnesses += inserted;
                    if (exit.Triples > 0)
                        state.TripleWitnesses += inserted;
                    if (exit.Quads > 0)
                        state.QuadWitnesses += inserted;
                }
                if (beam!.Depth == 0)
                    CommitBeamStart(state);
                else if (state.Selections > 0 && exits.Length > 0 && state.Destinations < 5)
                    RefreshBeamRoot(state);
                if (state.Depth == 32 || state.Frontier.Length == 0)
                {
                    state.Depth = 0;
                    state.Frontier = [];
                    state.Home = [];
                }
                WriteBeam(state);
                tx.Commit();
            }
            catch
            {
                Archived[47] = archived;
                Reentries = reentries;
                // Drop cached keys for vertices that SQLite rolls back with the paths.
                for (int i = Nodes.Count - 1; i >= firstNewNode; i--)
                {
                    Unindex(i);
                    Nodes.RemoveAt(i);
                }
                throw;
            }
            beam = state;
            foreach (var exit in exits)
            {
                if (ObserveResolved(-1, exit.Id, exit.Added, true))
                    pending.Enqueue(new(2, 1, exit.Factors));
            }
            return 2 * (state.Endpoints - result.State.Endpoints);
        }

        private void WriteBeam(BeamState state)
        {
            using var write = Query("INSERT OR REPLACE INTO beam_checkpoint VALUES(1,$p0)", JsonSerializer.Serialize(state));
            write.ExecuteNonQuery();
        }

        // Only the dispatch thread touches SQLite, graph classes or the hit queue.
        // Drain commits the in-flight slice without starting the next one.
        public (double Wall, double Reward) BeamTick(long round, bool finish, Queue<LiveWalk.Hit> pending)
        {
            if (db == null || (beamTask == null && (finish || round < nextBeam)) ||
                (!finish && beamTask is { IsCompleted: false }))
                return default;
            long start = Stopwatch.GetTimestamp();
            double reward = 0;
            if (beamTask is { } task)
            {
                BeamResult result;
                try
                {
                    result = task.GetAwaiter().GetResult();
                }
                catch
                {
                    beamTask = null;
                    throw;
                }
                // A failed write leaves the completed task available for the shutdown drain.
                reward = SaveBeam(result, pending);
                beamTask = null;
            }
            if (!finish && round >= nextBeam)
            {
                nextBeam = round + BeamInterval;
                if (beam == null)
                    OpenBeam();
                if (PrepareBeam(round) is { } input)
                    beamTask = Task.Run(() => AdvanceBeam(input));
            }
            return (Stopwatch.GetElapsedTime(start).TotalMilliseconds, reward);
        }
    }
}
