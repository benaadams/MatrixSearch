using System.Text.Json;

internal static partial class RankGpu
{
    // A vertex represents a class of exact binary sums. Next and edges
    // record observations. Only replayed moves enter the witness index.
    internal sealed partial class LiveQuotient
    {
        public sealed class Node
        {
            public required byte[] Factors { get; init; }
            public bool Obstructed { get; set; }
            public long Starts { get; set; }
            public long Arrivals { get; set; }
            public long LastUse { get; set; }
            public double Reward { get; set; }
            public Dictionary<int, long> Next { get; set; } = [];
            internal long Key;
            internal int Rank => Factors.Length / Width;
            internal int[] Expand() => Array.ConvertAll(Factors, x => (int)x);
        }

        public List<Node> Nodes { get; set; } = [];
        public int InitialClasses { get; set; }
        public bool Imported { get; set; }
        public long Imports { get; set; }
        public long Selections { get; set; }
        public long Observations { get; set; }
        public long Transitions { get; set; }
        public long NewEdges { get; set; }
        public long Returns { get; set; }
        public long Equivalents { get; set; }
        public long Suppressed { get; set; }
        public long NewEndpoints { get; set; }
        public long Descents { get; set; }
        public long FreshExits { get; set; }
        public long FreshDescents { get; set; }
        public long Replacements { get; set; }
        private const int Frontier = 256;
        private readonly Dictionary<string, List<int>> buckets = [];
        private readonly Dictionary<int, LiveEquivalence> descriptors = [];
        private bool ready;
        internal bool IsReady => ready;

        public object Summary() => new
        {
            InitialClasses,
            Imports,
            Selections,
            Observations,
            Transitions,
            NewEdges,
            Returns,
            Equivalents,
            Suppressed,
            NewEndpoints,
            Descents,
            FreshExits,
            FreshDescents,
            Replacements,
            neighborhood = BridgeSummary(),
            archive = new
            {
                vertices = Archived.Sum(),
                edges = ArchivedEdges,
                Reentries,
                Recalled,
                ranks = Archived.Select((count, rank) => new { rank, count }).Where(x => x.count > 0),
                Trials,
                Yield
            },
            vertices = Nodes.Count,
            edges = Nodes.Sum(x => x.Next.Count),
            ranks = Nodes.GroupBy(x => x.Rank).OrderBy(g => g.Key).Select(g => new { rank = g.Key, count = g.Count() }),
            endpoints = Nodes.Select((n, id) => new { id, rank = n.Rank, n.Starts, n.Arrivals, n.Obstructed, outgoing = n.Next.Count })
                .Where(n => n.rank <= 47).Take(32)
        };

        private void Index(int id, LiveEquivalence eq)
        {
            if (!buckets.TryGetValue(eq.Signature, out var ids))
                buckets.Add(eq.Signature, ids = []);
            ids.Add(id);
            descriptors.Add(id, eq);
        }

        private void Unindex(int id)
        {
            string key = descriptors[id].Signature;
            buckets[key].Remove(id);
            if (buckets[key].Count == 0)
                buckets.Remove(key);
            descriptors.Remove(id);
        }

        internal static void Verify(int[] x)
        {
            if (x.Length % Width != 0 || x.Length / Width is < 2 or > 64 ||
                x.Any(v => (uint)v > 1) || !HasProducts(x) || FieldResidual(x, 2).Any(v => v != 0))
                throw new InvalidDataException("Invalid binary graph representative");
        }

        public void Initialize(int[][] seeds)
        {
            if (ready)
                return;
            for (int i = 0; i < Nodes.Count; i++)
            {
                var node = Nodes[i];
                var x = node.Expand();
                Verify(x);
                if (node.Next.Any(e => (uint)e.Key >= Nodes.Count || e.Value <= 0) ||
                    node.Obstructed && (node.Rank != 47 || RankBinary.Liftable(x, 4, out _, out _)))
                    throw new InvalidDataException("Invalid binary graph checkpoint");
                Index(i, new(x));
            }
            foreach (var x in seeds)
            {
                int id = Resolve(x, -1, out _);
                if (Nodes[id].Obstructed)
                    continue;
                if (Nodes[id].Rank != 47 || RankBinary.Liftable(x, 4, out _, out _))
                    throw new InvalidDataException("Expected obstructed binary reference");
                Nodes[id].Obstructed = true;
            }
            if (InitialClasses == 0)
                InitialClasses = Nodes.Count;
            ready = true;
        }

        public void Import(string directory)
        {
            if (Imported)
                return;
            foreach (string path in Directory.EnumerateFiles(directory, "field-2-*.json").Order(StringComparer.Ordinal))
            {
                using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
                var x = doc.RootElement.GetProperty("x").Deserialize<int[]>()!;
                if (x.Length != 47 * Width)
                    continue;
                int id = Resolve(x, -1, out _);
                if (!Nodes[id].Obstructed)
                    Nodes[id].Obstructed = !RankBinary.Liftable(x, 4, out _, out _);
                Imports++;
            }
            Imported = true;
        }

        private int Resolve(int[] x, int source, out bool added)
        {
            Verify(x);
            LiveEquivalence eq = new(x);
            if (buckets.TryGetValue(eq.Signature, out var ids))
            {
                foreach (int id in ids)
                    if (descriptors[id].Equivalent(eq))
                    {
                        added = false;
                        return id;
                    }
            }
            added = true;
            long keyId = db == null ? 0 : Intern(x, eq, out added);
            if (!added)
            {
                Reentries++;
                int existing = Nodes.FindIndex(n => n.Key == keyId);
                if (existing >= 0)
                    return existing;
            }
            int target = Nodes.Count;
            if (x.Length > 47 * Width && Nodes.Count(n => n.Rank > 47) >= Frontier)
            {
                // Retain every reduced formula. Recycle only intermediate vertices,
                // removing all incident edges before their index is reused.
                target = Enumerable.Range(0, Nodes.Count).Where(i => i != source && Nodes[i].Rank > 47)
                    .MinBy(i => Nodes[i].LastUse + 4 * Math.Min(16, Nodes[i].Reward));
                Unindex(target);
                foreach (var node in Nodes)
                    node.Next.Remove(target);
                Replacements++;
            }
            Node n = new() { Key = keyId, Factors = Array.ConvertAll(x, v => (byte)v), LastUse = Observations };
            if (target == Nodes.Count)
                Nodes.Add(n);
            else
                Nodes[target] = n;
            Index(target, eq);
            return target;
        }

        // Only skip an endpoint once its entire orbit has a proven obstruction.
        // Invertible binary basis maps lift to invertible maps modulo four.
        public bool Observe(int source, int[] factors, bool endpoint)
        {
            if (source < -1 || source >= Nodes.Count)
                throw new ArgumentOutOfRangeException(nameof(source));
            if (factors.Length > 54 * Width && !endpoint)
                return false;
            int id = Resolve(factors, source, out bool added);
            return ObserveResolved(source, id, added, endpoint);
        }

        private bool ObserveResolved(int source, int id, bool added, bool endpoint)
        {
            Observations++;
            Node child = Nodes[id];
            resolved = child.Key;
            child.Arrivals++;
            child.LastUse = Observations;
            if (!added)
                Equivalents++;
            if (added && child.Rank <= 47)
                NewEndpoints++;
            if (source >= 0)
            {
                var parent = Nodes[source];
                long previous = parent.Next.GetValueOrDefault(id);
                parent.Next[id] = previous + 1;
                bool unseen = db == null ? previous == 0 : Record(parent, child, 1);
                if (id == source)
                    Returns++;
                else
                {
                    Transitions++;
                    if (unseen)
                        NewEdges++;
                    if (child.Rank < parent.Rank)
                        Descents++;
                    if (unseen && !child.Obstructed)
                    {
                        FreshExits++;
                        if (child.Rank < parent.Rank)
                            FreshDescents++;
                        double gain = added && child.Rank <= 47 ? 8 : 0;
                        parent.Reward += gain;
                        if (source == active)
                            Yield[arm] += gain;
                    }
                }
            }
            if (endpoint && child.Obstructed)
            {
                Suppressed++;
                return false;
            }
            return endpoint;
        }

        public void Reject(int[] binary)
        {
            if (binary.Length == 47 * Width)
                Nodes[Resolve(binary, -1, out _)].Obstructed = true;
        }

        public (int Id, int[] Factors) Select(int seed)
        {
            // Alternate exploration from small formulas with excursions from
            // intermediate vertices. Favor new exits and paths back to lower rank.
            bool reduced = Selections++ % 3 == 0;
            int choice = -1;
            double high = double.NegativeInfinity;
            var random = new Random(seed);
            if (!reduced && Selections % 5 == 0)
                choice = SpanStart();
            if (choice < 0 && !reduced && Selections % 7 == 0)
                choice = Recall(random);
            bool recalled = choice >= 0;
            for (int i = 0; !recalled && i < Nodes.Count; i++)
            {
                var n = Nodes[i];
                if (n.Rank < 47 || n.Rank > 54 || reduced && n.Rank != 47)
                    continue;
                double score = Math.Min(1, n.Reward / (n.Starts + 1)) + Math.Sqrt(2 * Math.Log(Selections + 1) / (n.Starts + 1))
                    - .16 * (n.Rank - 47) - .1 * Math.Log(1 + n.Arrivals) + .15 * random.NextDouble();
                if (score > high)
                {
                    high = score;
                    choice = i;
                }
            }
            if (choice < 0)
                throw new InvalidOperationException("Missing quotient seeds");
            var selected = Nodes[choice];
            ChooseDepth(choice, random);
            selected.Starts++;
            selected.LastUse = Observations;
            return (choice, selected.Expand());
        }

        public int[] RepairParent(int seed)
        {
            var eligible = Nodes.Where(n => n.Rank == 47 && n.Obstructed).ToArray();
            return eligible[seed % eligible.Length].Expand();
        }
    }
}
