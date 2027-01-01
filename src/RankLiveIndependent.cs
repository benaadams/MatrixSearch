using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        // Joint and SAT job rotation, also used for Prime warm-up:
        // R46: 28%, R45: 22%, R44: 20%, R42: 18%, R43: 5%, R41: 5%, R40: 2% (R47: 0%).
        // Low-discrepancy Bresenham interleaving bounds every 16-slot Prime wave to <=5 per rank
        // and every 6-slot Joint wave to <=3 per rank so batches never exhaust distinct lanes.
        private static readonly int[] LowerCycle =
        [
            46,45,44,42,46,45,44,42,46,43,41,45,46,44,42,45,46,44,42,46,
            45,44,46,40,45,42,46,44,45,46,42,43,44,41,46,45,42,46,44,45,
            46,42,44,45,46,42,44,45,46,43,41,46,45,44,42,46,45,44,42,46,
            45,46,44,42,45,46,44,43,42,46,45,41,44,46,45,42,46,44,40,45,
            46,42,44,46,45,42,46,44,45,43,46,42,44,45,41,46,42,44,45,46,
        ];
        internal static int LowerRank(long turn) => LowerCycle[(int)(turn % LowerCycle.Length)];
        private int OrbitLimit(int rank) => Skip47 ? 20 + 2 * (47 - rank) : 20;

        public long PrimeDispatches { get; set; }
        public long SignedDispatches { get; set; }
        // Count skipped positions separately so TiedVisits measures only dispatched solves.
        // Older checkpoints resume at TiedVisits with no accumulated skips.
        public long TiedSkipped { get; set; }
        public List<PrimeLane> SignedLanes { get; set; } = [];

        private static int[] CompactHit(int[] x) => x.Chunk(Width)
            .Where(t => HasProducts(t)).SelectMany(t => t).ToArray();

        // Partition the 64 trace cells into singletons and disjoint pairs.
        // Each pair must differ in at least two indices. With a shared
        // vertex the cyclic product has trace two and need not be idempotent.
        internal static int[] TraceStart(int rank, int p, Random rng, bool balanced)
        {
            if (rank is < 40 or > 47)
                throw new ArgumentOutOfRangeException(nameof(rank));
            int[] cells = Enumerable.Range(0, 64).ToArray();
            rng.Shuffle(cells);
            int[] f = new int[rank * Width];
            for (int t = 0; t < rank; t++)
            {
                int a = cells[t], b = t + rank;
                if (b < 64)
                {
                    int k = b;
                    while (k < 64 && Differences(a, cells[k]) < 2)
                        k++;
                    if (k == 64)
                    {
                        // The as-yet unused singles outnumber the nine
                        // cells differing from a in just one vertex.
                        k = 64 - rank;
                        while (Differences(a, cells[k]) < 2)
                            k++;
                    }
                    (cells[b], cells[k]) = (cells[k], cells[b]);
                }
                Put(a);
                if (b < 64)
                    Put(cells[b]);
                if (!balanced)
                    for (int i = 0; i < 3; i++)
                        f[t * Width + rng.Next(Width)] = rng.Next(1, p);

                void Put(int h)
                {
                    int i = h >> 4, j = h >> 2 & 3, k = h & 3;
                    f[t * Width + 4 * i + j] = f[t * Width + 16 + 4 * j + k] = f[t * Width + 32 + 4 * k + i] = 1;
                }
            }
            return f;

            static int Differences(int a, int b) =>
                Math.Sign((a ^ b) & 48) + Math.Sign((a ^ b) & 12) + Math.Sign((a ^ b) & 3);
        }

        private void InitializeIndependent()
        {
            ImportLower();
            using var file = File.OpenRead("fixtures/orbits/signed.json");
            using var controls = JsonDocument.Parse(file);
            foreach (int p in new[] { 7, 11, 13 })
            {
                foreach (int rank in Skip47 ? new[] { 40, 41, 42, 43, 44, 45, 46 } : new[] { 44, 45, 46, 47 })
                {
                    if (PrimeLanes.Any(l => l.P == p && l.Rank == rank && l.Origin == "trace"))
                        continue;
                    var x = TraceStart(rank, p, new Random(47 * p + rank), true);
                    AddPrime(p, "trace", x, CountFieldErrors(x, p));
                }
                foreach (string name in new[] { "H2", "H4" })
                {
                    var known = SignedLanes.Find(l => l.P == p && l.Origin == name);
                    if (known != null)
                    {
                        if (!PrimeLanes.Any(l => l.P == p && l.Rank == known.Rank && l.Origin == "orbit/" + name))
                            OfferOrbit(p, "orbit/" + name, known.Best, known.Errors);
                        continue;
                    }
                    var x = SignedStart(name, p, new Random(46 * p + name[1]));
                    if (!HasProducts(x))
                        throw new InvalidDataException("Empty signed orbit");
                    var row = controls.RootElement.EnumerateArray().Single(r =>
                        r.GetProperty("P").GetInt32() == p && r.GetProperty("Origin").GetString() == name);
                    int[] best = Array.ConvertAll(row.GetProperty("Factors").GetBytesFromBase64(), b => (int)b);
                    int errors = row.GetProperty("Errors").GetInt32();
                    if (best.Length != x.Length || !HasProducts(best) || best.Any(v => v >= p) ||
                        CountFieldErrors(best, p) != errors)
                        throw new InvalidDataException("Signed control replay");
                    SignedLanes.Add(new() { P = p, Rank = x.Length / Width, Origin = name, Best = best, Current = x, Errors = errors });
                    OfferOrbit(p, "orbit/" + name, best, errors);
                }
            }
        }

        private void ImportLower()
        {
            using var file = File.OpenRead("fixtures/orbits/lower.json");
            using var controls = JsonDocument.Parse(file);
            foreach (var row in controls.RootElement.EnumerateArray()
                .Where(r => r.GetProperty("Rank").GetInt32() <= 46 &&
                    r.GetProperty("Errors").GetInt32() <= OrbitLimit(r.GetProperty("Rank").GetInt32()))
                .OrderBy(r => r.GetProperty("Errors").GetInt32()))
            {
                int p = row.GetProperty("P").GetInt32();
                string name = "orbit/" + row.GetProperty("Origin").GetString();
                int rank = row.GetProperty("Rank").GetInt32();
                if (PrimeLanes.Any(l => l.Rank == rank && l.P == p && l.Origin == name))
                    continue;
                int[] x = Array.ConvertAll(row.GetProperty("Factors").GetBytesFromBase64(), b => (int)b);
                OfferOrbit(p, name, x, row.GetProperty("Errors").GetInt32());
            }
        }

        private PrimeLane ChoosePrime(int rank, HashSet<PrimeLane>? exclude = null)
        {
            long disp = PrimeDispatches;
            Span<int> rankOffsets = stackalloc int[8];
            rankOffsets.Clear();
            var lane = ChoosePrimeAt(rank, exclude, ref disp, null, rankOffsets);
            PrimeDispatches = disp;
            return lane;
        }

        private void EnsurePrimeSessionBaselines()
        {
            for (int i = 0; i < PrimeLanes.Count; i++)
                PrimeLanes[i].EnsureSessionBaselines();
        }

        // Zero-allocation rank-bucketed lower-rank Prime selector:
        //   mode == 0 (25%): guaranteed per-rank neglect / exploration floor by unweighted SessionPrimeVisits,
        //   mode == 1 (25%): reserved active 0/0/0/0 clean-lane rotation by SessionPrimeVisits,
        //   mode >= 2 (50%): recent/session weighted merit ((SessionPrimeVisits + softInFlightPenalty) / EffectiveRecentWeight),
        //                    preventing two-deep pipeline reservation from flattening merit across small-lane ranks (R41..R45).
        private PrimeLane ChooseLowerPrimeFast(int maxRank, ReadOnlySpan<bool> pickedMask, ReadOnlySpan<bool> inFlightMask,
            ReadOnlySpan<long> baseRankSessionVisits, ref long simDispatches,
            Span<int> simRankOffsets, Span<int> wave, ReadOnlySpan<int> issued,
            ReadOnlySpan<int> stagedVisits = default, ReadOnlySpan<int> stagedBursts = default,
            ReadOnlySpan<bool> uncommittedPipelineMask = default)
        {
            var lower = cachedLowerPrimeLanes!;
            int maxIdx = Math.Clamp(Math.Min(maxRank, 46) - 40, 0, 6);
            long request = simDispatches++;
            int requested = LowerRank(request);
            if (LowerGpu.PrimeSlots >= 400 && simRankOffsets.Length >= 7)
            {
                int available = 0, ready = 0;
                for (int ri = 0; ri <= maxIdx; ri++)
                {
                    var bucket = lower[ri];
                    bool hasAvail = false, hasReady = false;
                    for (int i = 0; i < bucket.Length; i++)
                    {
                        int idx = bucket[i].CachedLaneIndex;
                        if ((uint)idx < (uint)pickedMask.Length && pickedMask[idx])
                            continue;
                        hasAvail = true;
                        if ((uint)idx >= (uint)inFlightMask.Length || !inFlightMask[idx])
                        {
                            hasReady = true;
                            break;
                        }
                    }
                    if (hasAvail)
                        available |= 1 << ri;
                    if (hasReady)
                        ready |= 1 << ri;
                }
                requested = LowerGpu.Choose(request, ready != 0 ? ready : available, simRankOffsets, wave);
            }

            int rIdx = Math.Clamp(requested - 40, 0, maxIdx);
            long rankSessionTurn = simRankOffsets.Length > rIdx ? simRankOffsets[rIdx]++ : 0;
            if (issued.Length > rIdx)
                rankSessionTurn -= issued[rIdx];
            if (wave.Length > rIdx)
                wave[rIdx]++;
            rankSessionTurn += baseRankSessionVisits[rIdx];
            long mode = rankSessionTurn & 3;

            PrimeLane? best = SelectBestInRankBucket(lower[rIdx], mode, pickedMask, inFlightMask,
                stagedVisits, stagedBursts, uncommittedPipelineMask, out bool bestDepBurst);
            if (best != null && !bestDepBurst)
                return best;

            PrimeLane? fallback = best;
            for (int ri = maxIdx; ri >= 0; ri--)
            {
                if (ri == rIdx)
                    continue;
                var candidate = SelectBestInRankBucket(lower[ri], mode, pickedMask, inFlightMask,
                    stagedVisits, stagedBursts, uncommittedPipelineMask, out bool candDepBurst);
                if (candidate != null)
                {
                    if (!candDepBurst)
                        return candidate;
                    fallback ??= candidate;
                }
            }
            if (fallback != null)
                return fallback;
            throw new InvalidOperationException("No distinct lower-rank field lane");

            static PrimeLane? SelectBestInRankBucket(PrimeLane[] bucket, long turnMode,
                ReadOnlySpan<bool> picked, ReadOnlySpan<bool> inFlight,
                ReadOnlySpan<int> stVisits, ReadOnlySpan<int> stBursts,
                ReadOnlySpan<bool> uncommittedPipeline, out bool chosenDependentBurst)
            {
                PrimeLane? chosen = null;
                chosenDependentBurst = false;
                (int DepBurst, int K0, int K1, int K2, long K3, int K4, int K5, long K6) bestKey = default;
                for (int i = 0; i < bucket.Length; i++)
                {
                    var l = bucket[i];
                    int idx = l.CachedLaneIndex;
                    if ((uint)idx < (uint)picked.Length && picked[idx])
                        continue;
                    int busy = (uint)idx < (uint)inFlight.Length && inFlight[idx] ? 1 : 0;
                    bool uncommitted = (uint)idx < (uint)uncommittedPipeline.Length && uncommittedPipeline[idx];
                    int stVis = (uint)idx < (uint)stVisits.Length ? stVisits[idx] : 0;
                    int stBurst = (uint)idx < (uint)stBursts.Length ? stBursts[idx] : 0;
                    // Never prioritize or interleave a second sequential burst visit while an earlier pipeline
                    // visit on that lane remains uncommitted; select an available idle lane instead.
                    int depBurst = uncommitted && l.PendingBurst > 0 ? 1 : 0;
                    int notBurst = depBurst == 0 && l.PendingBurst - stBurst > 0 ? 0 : 1;
                    long sessVis = l.SessionPrimeVisits + stVis;
                    long effVis = l.Visits + stVis;
                    int visitedFlag = effVis == 0 ? 0 : 1;
                    (int DepBurst, int K0, int K1, int K2, long K3, int K4, int K5, long K6) key;

                    if (turnMode == 0)
                    {
                        key = (depBurst, busy, notBurst, 0, sessVis, visitedFlag, l.FeasibleErrors, effVis);
                    }
                    else if (turnMode == 1)
                    {
                        int notClean = l.HasActiveProtectedClean ? 0 : 1;
                        int cleanScore = l.HasActiveProtectedClean ? l.CleanBestErrors : l.FeasibleErrors;
                        key = (depBurst, busy, notBurst, notClean, sessVis, 0, cleanScore, effVis);
                    }
                    else
                    {
                        bool unvisitedTurn = turnMode == 2 && sessVis == 0;
                        bool focused = unvisitedTurn ||
                            l.FeasibleErrors <= 36 + 8 * (47 - l.Rank) ||
                            l.HasActiveProtectedClean ||
                            l.BlockBestDeficient == 0 ||
                            l.CrossBestMinRank >= l.Rank + 3 ||
                            l.ExactBlockBestCount >= 16;
                        int tier = unvisitedTurn ? 0 : focused ? 1 : 2;
                        int subBusy = unvisitedTurn ? busy : 0;
                        int weight = l.EffectiveRecentWeight;
                        // Soft virtual-visit penalty (+16 visits) prefers idle lanes when merit is close,
                        // without blocking high-weight frontier leaders behind two-deep pipeline reservation.
                        long meritRatio = unvisitedTurn ? 0L : (sessVis + (busy != 0 ? 16L : 0L)) / weight;
                        key = (depBurst, notBurst, tier, subBusy, meritRatio, visitedFlag, l.FeasibleErrors, unvisitedTurn ? effVis : sessVis);
                    }

                    if (chosen == null || key.CompareTo(bestKey) < 0)
                    {
                        chosen = l;
                        bestKey = key;
                        chosenDependentBurst = depBurst != 0;
                    }
                }
                return chosen;
            }
        }

        private PrimeLane ChoosePrimeAt(int rank, HashSet<PrimeLane>? exclude, ref long simDispatches,
            HashSet<PrimeLane>? inFlightLanes = null, Span<int> simRankOffsets = default,
            Span<int> wave = default, ReadOnlySpan<int> issued = default,
            ReadOnlySpan<int> stagedVisits = default, ReadOnlySpan<int> stagedBursts = default,
            bool hasUncommittedPipeline = false)
        {
            if (Skip47)
            {
                EnsurePrimeLaneIndex();
                EnsurePrimeSessionBaselines();
                int n = PrimeLanes.Count;
                Span<bool> pickedMask = n <= 512 ? stackalloc bool[n] : new bool[n];
                Span<bool> inFlightMask = n <= 512 ? stackalloc bool[n] : new bool[n];
                pickedMask.Clear();
                inFlightMask.Clear();
                if (exclude != null)
                    foreach (var ex in exclude)
                        if ((uint)ex.CachedLaneIndex < (uint)n)
                            pickedMask[ex.CachedLaneIndex] = true;
                if (inFlightLanes != null)
                    foreach (var inf in inFlightLanes)
                        if ((uint)inf.CachedLaneIndex < (uint)n)
                            inFlightMask[inf.CachedLaneIndex] = true;
                Span<long> baseSums = stackalloc long[7];
                baseSums.Clear();
                var lower = cachedLowerPrimeLanes!;
                for (int ri = 0; ri < 7; ri++)
                {
                    var arr = lower[ri];
                    long s = 0;
                    for (int i = 0; i < arr.Length; i++)
                        s += arr[i].SessionPrimeVisits;
                    baseSums[ri] = s;
                }
                return ChooseLowerPrimeFast(rank, pickedMask, inFlightMask, baseSums, ref simDispatches, simRankOffsets, wave, issued,
                    stagedVisits, stagedBursts, hasUncommittedPipeline ? inFlightMask : default);
            }
            PrimeLane? bestUrgent = null;
            (int Errors, long Visits) bestUrgentKey = default;
            for (int i = 0; i < PrimeLanes.Count; i++)
            {
                var l = PrimeLanes[i];
                if ((exclude != null && exclude.Contains(l)) || l.Rank > rank || (rank - l.Rank) % 2 != 0)
                    continue;
                if (hasUncommittedPipeline && inFlightLanes != null && inFlightLanes.Contains(l))
                    continue;
                int lIdx = l.CachedLaneIndex;
                int stBurst = (uint)lIdx < (uint)stagedBursts.Length ? stagedBursts[lIdx] : 0;
                if (l.PendingBurst - stBurst <= 0)
                    continue;
                int stVis = (uint)lIdx < (uint)stagedVisits.Length ? stagedVisits[lIdx] : 0;
                var uKey = (l.Errors, l.Visits + stVis);
                if (bestUrgent == null || uKey.CompareTo(bestUrgentKey) < 0)
                {
                    bestUrgent = l;
                    bestUrgentKey = uKey;
                }
            }
            if (bestUrgent != null)
                return bestUrgent;
            // Retire stagnant donors from the fast rotation. A periodic
            // revisit reseeds their trajectory without losing any record.
            long turn = simDispatches++;
            if ((turn & 7) == 0)
            {
                int r = rank - (((turn >> 3) & 1) == 0 ? 0 : 2);
                var traceLane = PrimeLanes.Where(l => (exclude == null || !exclude.Contains(l)) &&
                    l.Origin == "trace" && l.Rank == r).MinBy(l => l.Visits);
                if (traceLane != null)
                    return traceLane;
            }
            var pool = PrimeLanes.Where(l => (exclude == null || !exclude.Contains(l)) &&
                l.Origin != "trace" && l.Rank <= rank && (rank - l.Rank) % 2 == 0).ToArray();
            if (pool.Length == 0)
                return PrimeLanes.Where(l => exclude == null || !exclude.Contains(l)).MinBy(l => l.Visits)
                    ?? PrimeLanes.First(l => l.Rank == rank);
            if (pool.FirstOrDefault(l => l.Visits == 0) is { } unvisited)
                return unvisited;
            if ((turn & 7) is 1 or 2 or 3)
            {
                var feasibleFocus = pool.Where(l => l.P is 7 or 11 && l.FeasibleBest.Length > 0 && l.FeasibleErrors <= 36)
                    .MinBy(l => (l.Visits / (4 * l.FrontierWeight), l.IsPriorityFrontier ? 0 : 1, l.FeasibleErrors + l.FeasibleCrossFloor, l.Visits));
                if (feasibleFocus != null)
                    return feasibleFocus;
            }
            var active = pool.Where(l => l.Visits - l.LastGain < 48 || l.Visits - l.LastReseed < 12).ToArray();
            if ((turn & 15) == 15 && active.Length < pool.Length)
                pool = pool.Except(active).ToArray();
            else if (active.Length > 0)
                pool = active;
            return pool.MinBy(l => l.Visits)!;
        }

        internal static int[] SignedStart(string name, int p, Random rng)
        {
            int[][] images = LiveModularOrbit.SignedColumns(name, p);
            int rank = name == "H2" ? 46 : 44;
            int[] x = new int[rank * Width];
            for (int attempt = 0; attempt < 24; attempt++)
            {
                Array.Clear(x);
                // Draw sparse products through a random target cell. A second
                // coefficient in a leg breaks the matrix-unit deletion pattern.
                for (int t = 0; t < x.Length; t += images[0].Length)
                {
                    int i = rng.Next(4), j = rng.Next(4), k = rng.Next(4);
                    foreach (int c in new[] { 4 * i + j, 16 + 4 * j + k, 32 + 4 * k + i })
                    {
                        int other = c / 16 * 16 + (c + 1 + rng.Next(15)) % 16;
                        int scale = attempt == 0
                            ? (rng.Next(3) == 0 ? rng.Next(1, p) : 0)
                            : (rng.Next(2) == 0 ? 1 : 0);
                        for (int h = 0; h < images[c].Length; h++)
                            x[t + h] = (x[t + h] + images[c][h] + scale * images[other][h]) % p;
                    }
                }
                if (HasProducts(x) && MinMatrixRankSum(x, p) >= 64)
                    return x;
            }
            return x;
        }

        private (PrimeLane Lane, int[] Input, int[][] Images, int[] Terms, int[] Axes, int MinSum) AdvanceSignedInput(int seed)
        {
            var lane = SignedLanes[(int)(SignedDispatches++ % SignedLanes.Count)];
            int p = lane.P;
            var rng = new Random(seed);
            long age = lane.Visits - Math.Max(lane.LastReseed, lane.LastGain);
            if (age >= 24)
            {
                lane.Current = SignedStart(lane.Origin, p, rng);
                lane.Reseeds++;
                lane.LastReseed = lane.Visits;
            }
            else if (age == 12)
            {
                lane.Current = lane.FeasibleBest.Length > 0 ? lane.FeasibleBest : lane.Best;
            }
            int[][] images = LiveModularOrbit.SignedColumns(lane.Origin, p);
            int n = lane.Current.Length / images[0].Length;
            var terms = Enumerable.Range(0, n).Select(i => i * images[0].Length).ToArray();
            int axis = (int)(lane.Visits++ % 3);
            var axes = terms.Select(_ => rng.Next(3) == 0 ? rng.Next(3) : axis).ToArray();
            int floor = Math.Min(64, MinMatrixRankSum(lane.Current, p));
            return (lane, lane.Current, images, terms, axes, floor);
        }

        private (int[]? Hit, double Reward) CommitSignedResult(PrimeLane lane, int[] x, int errors, float ms, bool queueHitsOnly = false)
        {
            int p = lane.P;
            lane.KernelMs += ms;
            if (errors == 0)
            {
                QueueWorkerHit(x, p);
                return (queueHitsOnly ? null : TakeWorkerProof(), 4);
            }
            if (!HasProducts(x))
                return (null, 0);
            lane.Current = x;
            double reward = UpdateFeasibleChampions(lane, x, errors, out bool feasRecord);
            if (feasRecord && errors <= 128 && OfferOrbit(p, "orbit/" + lane.Origin, x, errors, queueHitsOnly) is { } bridgedFeas)
                return (bridgedFeas, 4);
            if (errors < lane.Errors)
            {
                reward = Math.Max(reward, Math.Log((lane.Errors + 1.0) / (errors + 1)));
                lane.Errors = errors;
                lane.Best = x;
                lane.LastGain = lane.Visits;
                lane.Gains++;
                if (OfferOrbit(p, "orbit/" + lane.Origin, x, errors, queueHitsOnly) is { } bridged)
                    return (bridged, 4);
            }
            return (null, reward);
        }

        internal (int[]? Hit, double Ms, double Reward) SignedStep(int seed, int trials = 2048)
        {
            var (lane, input, images, terms, axes, floor) = AdvanceSignedInput(seed);
            int p = lane.P;
            var (x, errors, ms) = JointStep(input, p, terms, axes, images, seed, trials,
                accept: y => MinMatrixRankSum(y, p) >= floor, maxDistinct: 128);
            var (hit, reward) = CommitSignedResult(lane, x, errors, ms);
            return (hit, ms, reward);
        }

        internal sealed record SignedPairPlan(
            PrimeLane SignedLane,
            int[] SignedBase,
            int[] SignedAnchor,
            long SignedVisit,
            bool SignedReseed,
            bool SignedUseAnchor,
            int SignedSeed,
            PrimeLane TiedLane,
            int[] TiedBase,
            bool TiedReseed,
            int TiedSeed);

        internal sealed record SignedBatchPlan(
            int Pairs,
            int SignedTrials,
            int TiedTrials,
            long Skipped,
            SignedPairPlan[] Items);

        internal sealed record PreparedSignedBatch(
            SignedBatchPlan Plan,
            JointPrepared[] Preps,
            TiedColumnWorkspace[]? Workspaces = null);

        private const int SignedEngine = 8;
        private sealed record SignedPendingBatch(
            SignedBatchPlan Plan,
            JointAsyncPending GpuWork,
            TiedColumnWorkspace[]? Workspaces = null);
        private Task<PreparedSignedBatch>? stagedSigned;
        private SignedPendingBatch? pendingSigned;
        private bool launchingSigned;
        private double pendingSignedReward;
        private TiedColumnWorkspace[]? spareSignedWorkspaces;

        internal SignedBatchPlan PlanSignedJobsReadOnly(int seed, int pairs, int signedTrials, int tiedTrials)
        {
            int pairCount = Math.Clamp(pairs, 1, 6);
            var items = new SignedPairPlan[pairCount];
            var simSignedVisits = new Dictionary<PrimeLane, (long Visits, long LastReseed)>(pairCount);
            var simTiedVisits = new Dictionary<PrimeLane, long>(pairCount);
            long sDisp = SignedDispatches, tiedStart = TiedVisits + TiedSkipped, tDisp = tiedStart;

            for (int k = 0; k < pairCount; k++)
            {
                int sSeed = unchecked(seed + (2 * k) * 1000000007) & int.MaxValue;
                var sLane = SignedLanes[(int)(sDisp++ % SignedLanes.Count)];
                if (!simSignedVisits.TryGetValue(sLane, out var sState))
                    sState = (sLane.Visits, sLane.LastReseed);
                long age = sState.Visits - Math.Max(sState.LastReseed, sLane.LastGain);
                bool sReseed = age >= 24;
                bool sUseAnchor = !sReseed && age == 12;
                long nextLastReseed = sReseed ? sState.Visits : sState.LastReseed;
                simSignedVisits[sLane] = (sState.Visits + 1, nextLastReseed);
                int[] sAnchor = sLane.FeasibleBest.Length > 0 ? sLane.FeasibleBest : sLane.Best;

                int tSeed = unchecked(seed + (2 * k + 1) * 1000000007) & int.MaxValue;
                PrimeLane tLane;
                long tVis;
                while (true)
                {
                    long pos = tDisp++;
                    tLane = TiedLanes[(int)(pos % TiedLanes.Count)];
                    if (!simTiedVisits.TryGetValue(tLane, out tVis))
                        tVis = tLane.Visits;
                    // Admit every new lane once, then rank 40 on one full sweep in eight.
                    if (!Skip47 || tLane.Rank != 40 || tVis == 0 || ((pos / TiedLanes.Count) & 7) == 0)
                        break;
                }
                bool tReseed = tVis % 18 == 0 || tLane.Current.Length != tLane.Rank * Width;
                simTiedVisits[tLane] = tVis + 1;

                items[k] = new SignedPairPlan(
                    sLane,
                    sLane.Current,
                    sAnchor,
                    sState.Visits,
                    sReseed,
                    sUseAnchor,
                    sSeed,
                    tLane,
                    tLane.Current,
                    tReseed,
                    tSeed);
            }

            return new SignedBatchPlan(pairCount, signedTrials, tiedTrials, tDisp - tiedStart - pairCount, items);
        }

        private PreparedSignedBatch BuildPreparedSignedBatch(SignedBatchPlan plan)
        {
            int pairCount = plan.Pairs, total = 2 * pairCount;
            var preps = new JointPrepared[total];
            // A prefetch can overlap a live solve. Transfer the spare buffers as a unit.
            // A failed or discarded batch owns ordinary arrays and needs no pool cleanup.
            var workspaces = Interlocked.Exchange(ref spareSignedWorkspaces, null);
            if (workspaces == null || workspaces.Length < total)
                workspaces = new TiedColumnWorkspace[total];
            Parallel.For(0, total, idx =>
            {
                var workspace = workspaces[idx] ??= new();
                var item = plan.Items[idx / 2];
                if ((idx & 1) == 0)
                {
                    var lane = item.SignedLane;
                    int p = lane.P;
                    var rng = new Random(item.SignedSeed);
                    int[] input = item.SignedReseed
                        ? SignedStart(lane.Origin, p, rng)
                        : item.SignedUseAnchor ? item.SignedAnchor : item.SignedBase;
                    int[][] images = LiveModularOrbit.SignedColumns(lane.Origin, p);
                    int n = input.Length / images[0].Length;
                    var terms = Enumerable.Range(0, n).Select(i => i * images[0].Length).ToArray();
                    int axis = (int)(item.SignedVisit % 3);
                    var axes = terms.Select(_ => rng.Next(3) == 0 ? rng.Next(3) : axis).ToArray();
                    int floor = Math.Min(64, MinMatrixRankSum(input, p));
                    preps[idx] = PrepareJoint(input, p, terms, axes, images, item.SignedSeed, plan.SignedTrials,
                        accept: y => MinMatrixRankSum(y, p) >= floor, maxDistinct: 128, workspace: workspace);
                }
                else
                {
                    var tLane = item.TiedLane;
                    var tPlan = new LiveModularOrbit.TiedPlan(tLane.Origin, tLane.P, tLane.Rank);
                    int[] tInput = item.TiedReseed ? tPlan.Draw(new Random(item.TiedSeed)) : item.TiedBase;
                    preps[idx] = tPlan.Prepare(tInput, item.TiedSeed, plan.TiedTrials, workspace);
                }
            });
            return new PreparedSignedBatch(plan, preps, workspaces);
        }

        internal bool HasStagedSignedForTest => stagedSigned != null;
        internal bool HasSpareSignedWorkspacesForTest => spareSignedWorkspaces != null;

        internal void StageSyntheticPendingSignedForTest(
            SignedBatchPlan plan, (int[] X, int Errors, float Ms)[] results, double processMs,
            Task? work = null, TiedColumnWorkspace[]? workspaces = null)
        {
            var gpuPending = new JointAsyncPending(results.Length, batchMs: 1.5f)
            {
                ProcessMs = processMs,
                Work = work ?? Task.CompletedTask,
            };
            results.CopyTo(gpuPending.Results, 0);
            pendingSigned = new(plan, gpuPending, workspaces);
        }

        internal void StageSignedBatch(int seed, int pairs = 6, int signedTrials = 4096, int tiedTrials = 4096)
        {
            if (stagedSigned != null || pendingSigned != null || launchingSigned || SignedLanes.Count == 0 || TiedLanes.Count == 0)
                return;
            var plan = PlanSignedJobsReadOnly(seed, pairs, signedTrials, tiedTrials);
            stagedSigned = Task.Run(() => BuildPreparedSignedBatch(plan));
        }

        internal void CollectPendingSigned(bool finish, int ceiling = 0)
        {
            if (pendingSigned is not { } pending || (!finish && !pending.GpuWork.Work.IsCompleted))
                return;
            pendingSigned = null;
            pending.GpuWork.Work.GetAwaiter().GetResult();
            if (pending.Workspaces != null)
                Interlocked.Exchange(ref spareSignedWorkspaces, pending.Workspaces);
            Phases.Add(SignedEngine, Phases.Process, pending.GpuWork.ProcessMs);
            _ = CommitSignedBatchResults(pending.Plan, pending.GpuWork.Results, retainAllInQueue: true, ceiling: ceiling);
        }

        private (int[]? Hit, double Reward) CommitSignedBatchResults(
            SignedBatchPlan plan, (int[] X, int Errors, float Ms)[] solved, bool retainAllInQueue = false, int ceiling = 0)
        {
            long commitStart = Phases.Mark();
            int total = 2 * plan.Pairs;
            double totalReward = 0;
            for (int idx = 0; idx < total; idx++)
            {
                var (x, errors, ms) = solved[idx];
                if (Skip47)
                {
                    var pair = plan.Items[idx / 2];
                    var charged = (idx & 1) == 0 ? pair.SignedLane : pair.TiedLane;
                    LowerGpu.SymmetryMs[charged.Rank - 40] += ms;
                }
                if ((idx & 1) == 0)
                {
                    var sLane = plan.Items[idx / 2].SignedLane;
                    if (errors == 0)
                    {
                        // Queue every zero-error Signed/Tied endpoint before lifting so an I/O fault on one slot
                        // never drops sibling hits in the same batch.
                        sLane.KernelMs += ms;
                        QueueWorkerHit(x, sLane.P);
                        totalReward += 4;
                        continue;
                    }
                    var (sHit, sRew) = CommitSignedResult(sLane, x, errors, ms, queueHitsOnly: true);
                    totalReward += sRew;
                    QueueVerifiedProof(sHit);
                }
                else
                {
                    var lane = plan.Items[idx / 2].TiedLane;
                    lane.KernelMs += ms;
                    if (errors == 0)
                    {
                        QueueWorkerHit(x, lane.P);
                        totalReward += 4;
                        continue;
                    }
                    lane.Current = x;
                    double reward = UpdateFeasibleChampions(lane, x, errors, out bool feasRecord);
                    if (feasRecord && errors <= 160 && OfferOrbit(lane.P, "tied/" + lane.Origin, x, errors, queueHitsOnly: true) is { } bridgedFeas)
                    {
                        QueueVerifiedProof(bridgedFeas);
                        totalReward += 4;
                        continue;
                    }
                    if (errors >= lane.Errors)
                    {
                        totalReward += reward;
                        continue;
                    }
                    reward = Math.Max(reward, lane.Errors == 4097 ? 0 : Math.Log((lane.Errors + 1.0) / (errors + 1)));
                    lane.Errors = errors;
                    lane.Best = x;
                    lane.Gains++;
                    totalReward += reward;
                    if (errors <= 256 && OfferOrbit(lane.P, "tied/" + lane.Origin, x, errors, queueHitsOnly: true) is { } bridged)
                    {
                        QueueVerifiedProof(bridged);
                        totalReward += 4;
                    }
                }
            }
            Phases.Add(SignedEngine, Phases.Commit, commitStart);
            pendingSignedReward += totalReward;
            if (retainAllInQueue)
            {
                LiftPendingRawWorkerHits(ceiling);
                return (null, totalReward);
            }
            return (TakeWorkerProof(ceiling), totalReward);
        }

        internal (int[]? Hit, double Ms, double Reward) ConsumeOrRunSignedBatch(int seed, int pairs = 6,
            int signedTrials = 4096, int tiedTrials = 4096, Action? beforeLaunch = null, int ceiling = 0)
        {
            CollectPendingSigned(finish: true, ceiling: ceiling);
            if (TakeWorkerProof(ceiling) is { } priorHit)
                return (priorHit, 0, ClaimPendingSignedReward());
            if (stagedSigned is { } task)
            {
                stagedSigned = null;
                long waitStart = Phases.Mark();
                var prepared = task.GetAwaiter().GetResult();
                Phases.Add(Phases.Stage, waitStart);
                if (prepared.Plan.Pairs == Math.Clamp(pairs, 1, 6) &&
                    prepared.Plan.SignedTrials == signedTrials &&
                    prepared.Plan.TiedTrials == tiedTrials)
                {
                    return CommitAndExecuteSignedBatch(prepared, beforeLaunch, asyncPostProcess: directory.Length > 0, ceiling: ceiling);
                }
            }
            return SignedAndTiedBatchStep(seed, pairs, signedTrials, tiedTrials, beforeLaunch, asyncPostProcess: directory.Length > 0, ceiling: ceiling);
        }

        internal (int[]? Hit, double Ms, double Reward) SignedAndTiedBatchStep(int seed, int pairs = 4,
            int signedTrials = 2048, int tiedTrials = 2048, Action? beforeLaunch = null, bool asyncPostProcess = false, int ceiling = 0)
        {
            CollectPendingSigned(finish: true, ceiling: ceiling);
            long syncStart = Phases.Mark();
            var plan = PlanSignedJobsReadOnly(seed, pairs, signedTrials, tiedTrials);
            var prepared = BuildPreparedSignedBatch(plan);
            Phases.Add(Phases.Rebuild, syncStart);
            return CommitAndExecuteSignedBatch(prepared, beforeLaunch, asyncPostProcess, ceiling);
        }

        internal void CommitSignedInputs(PreparedSignedBatch batch)
        {
            var plan = batch.Plan;
            var preps = batch.Preps;
            SignedDispatches += plan.Pairs;
            TiedVisits += plan.Pairs;
            TiedSkipped += plan.Skipped;
            for (int k = 0; k < plan.Pairs; k++)
            {
                var item = plan.Items[k];
                var sLane = item.SignedLane;
                long sVis = sLane.Visits++;
                if (item.SignedReseed)
                {
                    sLane.Reseeds++;
                    sLane.LastReseed = sVis;
                }
                sLane.Current = preps[2 * k].X;

                var tLane = item.TiedLane;
                tLane.Visits++;
                if (item.TiedReseed)
                    tLane.Reseeds++;
                tLane.Current = preps[2 * k + 1].X;
            }
        }

        private (int[]? Hit, double Ms, double Reward) CommitAndExecuteSignedBatch(
            PreparedSignedBatch batch, Action? beforeLaunch, bool asyncPostProcess = false, int ceiling = 0)
        {
            long inputStart = Phases.Mark();
            CommitSignedInputs(batch);
            Phases.Add(Phases.Commit, inputStart);
            var plan = batch.Plan;
            var preps = batch.Preps;

            if (asyncPostProcess)
            {
                JointAsyncPending gpuPending;
                launchingSigned = true;
                try
                {
                    gpuPending = LaunchJointBatchAsync(preps, SignedEngine, beforeLaunch);
                }
                finally
                {
                    launchingSigned = false;
                }
                pendingSigned = new(plan, gpuPending, batch.Workspaces);
                int[]? priorHit = TakeWorkerProof(ceiling);
                return (priorHit, gpuPending.BatchMs, ClaimPendingSignedReward());
            }

            var solved = JointBatchStep(preps, beforeLaunch);
            Interlocked.Exchange(ref spareSignedWorkspaces, batch.Workspaces);
            double totalMs = 0;
            for (int idx = 0; idx < 2 * plan.Pairs; idx++)
                totalMs += solved[idx].Ms;
            var (hit, _) = CommitSignedBatchResults(plan, solved, ceiling: ceiling);
            return (hit, totalMs, ClaimPendingSignedReward());
        }
    }
}
