using System.Buffers;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Exact re-decomposition of a drop set. Dropping the k products of a set S leaves
        // G_S = residual + sum of the dropped products, and a repair that keeps the other products
        // exists iff rank(G_S) <= k. Let k* be the largest dimension of a mode span of G_S:
        // rank(G_S) >= k*, and when two modes reach k* the mode-1 and mode-2 legs of every k*-term
        // decomposition are bases, so its blocks along the directions of mode 0 are unique and are
        // computed here over F_p instead of searched. The tensor is read at the pivot coordinates of
        // its three mode spans (its Tucker core) and a pencil recursion runs on the core:
        // T(v) = sum_i v_i G[i, :, :]; with T(x) of full row rank, M = T(y) T(x)^+ is diagonal in the
        // basis of mode-1 legs, so the spectral projectors of M split the products into blocks, each
        // either one mode-0 direction times a matrix of rank t or the same problem with fewer terms.
        // Once T(x) has full row rank, a pencil that is not diagonalizable over the field, or a block
        // that is not reproduced, proves rank(G_S) > k*. When no such x is found over F_p, bivariate
        // projective evaluation (d_0 <= 2) and Wong's shrunk-subspace sequence first look for an
        // exact deterministic proof that det T(x) == 0 everywhere (proving rank(G_S) > k* without an
        // extension run). Otherwise, because a form of degree k* >= p + 1 can vanish on all of
        // F_p^{d_0} without being zero, the run is repeated over an extension with at least 25
        // elements, where a form of degree at most 16 cannot vanish everywhere. The direction blocks
        // of a decomposition are the same over both fields, so products in F_p give the repair and a
        // direction outside F_p proves that F_p admits no decomposition into k* products. When no x
        // of full rank is found over the extension either and no shrunk subspace certifies det T == 0,
        // the determinant is zero with probability at least 1 - (16/25)^200 > 1 - 10^-39; with
        // k* = k such a set gets the diagnostic verdict singular, counted apart and not pruned from
        // the exact replacement bound.
        //
        // The replacement bound code screens candidate drop sets on the scheduler's critical path,
        // so verdicts are cached by candidate, set and prime: known ones are applied at once, unknown
        // ones are settled inline within a small time budget or queued for the worker, and the bound
        // of a candidate tightens on a later call once all its subsets are settled. Joint windows go
        // through the same cache when they are prepared. The cache and the worker belong to the
        // process; each search delivers a found repair once.

        internal enum FlatVerdict : byte { Queued, Undecided, Dead, Singular, Live }

        // What the pencil recursion established about a core with t terms. NoContraction means that
        // no x with T(x) of full row rank was found in the draws; the others need one.
        private enum FlatOutcome : byte { Inconclusive, NoContraction, ExceedsRank, Solved }

        // Verdicts kept before the cache starts over.
        internal static int FlatVerdictCapacity { get; set; } = 1 << 18;
        private const int FlatQueueCapacity = 1024;
        private const double FlatInlineBudgetMs = 2;
        // Multi-order Koszul / compound exterior flattenings on the Tucker core certify rank > k
        // up to ceil(35 * 16 / 20) - 1 = 27 products, while Kruskal pencils run up to k* <= 16.
        internal const int FlatMaxProducts = 27;
        // Smallest field size used for extension runs so a nonzero determinant of degree at most 16
        // vanishes at a random point with probability at most 16/25, below 10^-39 across 200 draws.
        private const int FlatMinFieldSize = 25;
        private const int FlatDraws = 200;
        private const int FlatPrimeDraws = 64;
        private static readonly ConcurrentDictionary<ulong, FlatVerdict> flatVerdicts = [];
        private static readonly ConcurrentDictionary<int, FlatField> flatPrimes = [];
        private static readonly ConcurrentDictionary<int, FlatField?> flatExtensions = [];
        private static readonly Queue<(int[] Factors, ulong Set, int P, ulong Key)> flatPending = new();
        private static readonly object flatGate = new();
        private static Task? flatWorker;
        private static readonly object flatRepairsGate = new();
        private static readonly List<(int P, int[] Factors)> flatRepairs = [];
        private int flatDelivered;
        internal static long FlatExactQueued, FlatExactTried, FlatExactDead, FlatExactUndecided, FlatExactLive, FlatExactFailed, FlatExactPruned;
        // Singular pencils certified dead by a shrunk subspace or bivariate exhaustion; decisive runs
        // over an extension; uncertified singular runs over an extension and diagnostic verdicts.
        internal static long FlatExactShrunk, FlatExactExtended, FlatExactSingular, FlatExactSingularVerdicts;
        internal static long FlatWindowTried, FlatWindowDead, FlatWindowUndecided, FlatWindowLive, FlatWindowSingular, FlatWindowCoreExchanged;

        // A search delivers the repairs found from its creation on.
        public LiveState()
        {
            lock (flatRepairsGate)
                flatDelivered = flatRepairs.Count;
        }

        // Exact check of a joint window, whose products are at `starts`: can they be replaced, all
        // legs free, by as many new products? A live verdict is an exact endpoint and is delivered
        // as a worker hit. Dead, singular and undecided verdicts only count: a window that cannot be
        // closed still serves the single-leg passes, which descend without closing.
        internal static FlatVerdict CheckJointWindow(int[] x, int p, int[] starts)
        {
            ulong set = 0;
            foreach (int start in starts)
                set |= 1UL << (start / Width);
            // Dead needs k* = k and a mode span has at most 16 dimensions, so more products are never
            // dead; their repair would have at most 16 terms, a collapse of several ranks.
            if (BitOperations.PopCount(set) > FlatMaxProducts)
                return FlatVerdict.Undecided;
            ulong key = FlatKey(HashFactors64(x), set, p);
            if (!flatVerdicts.TryGetValue(key, out FlatVerdict verdict))
            {
                if (!flatVerdicts.TryAdd(key, FlatVerdict.Queued))
                    return FlatVerdict.Queued;
                verdict = SettleExactFlat(x, set, p, key);
            }
            if (verdict == FlatVerdict.Queued)
                return verdict;
            Interlocked.Increment(ref FlatWindowTried);
            if (verdict == FlatVerdict.Dead)
                Interlocked.Increment(ref FlatWindowDead);
            else if (verdict == FlatVerdict.Live)
                Interlocked.Increment(ref FlatWindowLive);
            else if (verdict == FlatVerdict.Singular)
                Interlocked.Increment(ref FlatWindowSingular);
            else
                Interlocked.Increment(ref FlatWindowUndecided);
            return verdict;
        }

        // Constructive Tucker-core window exchange: when G_S = (T_4 - P) + sum_{s in S} P_s is certified
        // dead by exterior compound / Koszul or Kruskal-pencil screening, find outside products t not in S
        // whose legs already lie inside the Tucker mode spans (U_S, V_S, W_S) of G_S and overlap G_S,
        // and swap out boundary products s in S with fewest residual touches so G_{S'} compresses or cancels rank.
        internal static bool TryExchangeDeadJointWindowByTuckerCore(
            int[] x, int p, ReadOnlySpan<int> curIds, ulong strictNonlinearMask, Random rng, out int[] viableIds) =>
            TryExchangeDeadJointWindowByTuckerCore(x, p, curIds, strictNonlinearMask, rng, out viableIds, out _);

        internal static bool TryExchangeDeadJointWindowByTuckerCore(
            int[] x, int p, ReadOnlySpan<int> curIds, ulong strictNonlinearMask, Random rng,
            out int[] viableIds, out FlatVerdict settledVerdict, Func<ulong, bool>? acceptMask = null)
        {
            viableIds = [];
            settledVerdict = FlatVerdict.Dead;
            int k = curIds.Length, n = x.Length / Width;
            if (k < 2 || k >= n || n > 64 || k > FlatMaxProducts || !PrimeFieldSimd.IsSmallPrime(p))
                return false;

            ulong mask = 0;
            for (int i = 0; i < k; i++)
            {
                int id = curIds[i];
                if ((uint)id >= (uint)n)
                    return false;
                mask |= 1UL << id;
            }

            var tbl = PrimeFieldSimd.GetSmallTable(p);
            int[] resArr = ArrayPool<int>.Shared.Rent(4096);
            int[] goalArr = ArrayPool<int>.Shared.Rent(4096);
            byte[] spanArr = ArrayPool<byte>.Shared.Rent(256 * 16);
            byte[] rrefFlat = ArrayPool<byte>.Shared.Rent(3 * 256);
            Span<int> res = resArr.AsSpan(0, 4096);
            Span<int> goal = goalArr.AsSpan(0, 4096);
            Span<byte> spanBytes = spanArr.AsSpan(0, 256 * 16);

            FieldResidual(x, p, res);
            res.CopyTo(goal);
            for (int i = 0; i < k; i++)
                FlatAddTerm(goal, x, curIds[i], p);

            ushort resCoord0 = 0, resCoord1 = 0, resCoord2 = 0;
            for (int idx = 0; idx < 4096; idx++)
            {
                if (res[idx] == 0)
                    continue;
                resCoord0 |= (ushort)(1 << (idx >> 8));
                resCoord1 |= (ushort)(1 << ((idx >> 4) & 15));
                resCoord2 |= (ushort)(1 << (idx & 15));
            }

            InlineBuf4<int> dims = default;
            InlineBuf48<int> pivCols = default;
            InlineBuf16<int> pivots = default;
            for (int a = 0; a < 3; a++)
            {
                if (a == 0)
                {
                    for (int h = 0; h < 256; h++)
                    {
                        int dst = h << 4;
                        for (int i = 0; i < 16; i++)
                            spanBytes[dst + i] = (byte)goal[(i << 8) | h];
                    }
                }
                else if (a == 1)
                {
                    for (int h = 0; h < 256; h++)
                    {
                        int dst = h << 4;
                        int hi = (h & 15) << 8, lo = h >> 4;
                        for (int i = 0; i < 16; i++)
                            spanBytes[dst + i] = (byte)goal[hi | (i << 4) | lo];
                    }
                }
                else
                {
                    PrimeFieldSimd.NarrowCanonicalIntsToBytes(goal, spanBytes);
                }
                int dim = PrimeFieldSimd.RrefBytesBy16(spanBytes, 256, tbl, pivots);
                dims[a] = dim;
                spanBytes[..(dim << 4)].CopyTo(rrefFlat.AsSpan(a << 8, dim << 4));
                for (int idx = 0; idx < dim; idx++)
                    pivCols[(a << 4) + idx] = pivots[idx];
            }

            // Score outside products by 2-leg/3-leg coordinate overlap with supp(T_4 - P) (capturing partially
            // overlapping donor products that vanish on one restricted leg) plus containment in (U_S, V_S, W_S).
            InlineBuf64<int> outIds = default;
            InlineBuf64<int> outScores = default;
            int outCount = 0;
            InlineBuf16<int> vec = default;
            ulong blockedOutMask = mask | strictNonlinearMask;
            for (int t = 0; t < n; t++)
            {
                if (((blockedOutMask >> t) & 1UL) != 0)
                    continue;
                int legsInSpan = 0;
                for (int a = 0; a < 3; a++)
                {
                    int dim = dims[a];
                    if (dim == 16)
                    {
                        legsInSpan++;
                        continue;
                    }
                    int off = Width * t + (a << 4);
                    for (int c = 0; c < 16; c++)
                        vec[c] = Mod(x[off + c], p);
                    int bOff = a << 8, pOff = a << 4;
                    for (int r = 0; r < dim; r++)
                    {
                        int pc = pivCols[pOff + r];
                        int f = vec[pc];
                        if (f == 0)
                            continue;
                        int mult = p - f;
                        int rowOff = bOff + (r << 4);
                        for (int c = pc; c < 16; c++)
                            vec[c] = (vec[c] + mult * rrefFlat[rowOff + c]) % p;
                    }
                    bool zero = true;
                    for (int c = 0; c < 16; c++)
                        if (vec[c] != 0)
                        {
                            zero = false;
                            break;
                        }
                    if (zero)
                        legsInSpan++;
                }

                int o0 = Width * t, o1 = o0 + 16, o2 = o0 + 32;
                int m0 = 0, m1 = 0, m2 = 0;
                for (int c = 0; c < 16; c++)
                {
                    if (Mod(x[o0 + c], p) != 0 && ((resCoord0 >> c) & 1) != 0)
                        m0++;
                    if (Mod(x[o1 + c], p) != 0 && ((resCoord1 >> c) & 1) != 0)
                        m1++;
                    if (Mod(x[o2 + c], p) != 0 && ((resCoord2 >> c) & 1) != 0)
                        m2++;
                }
                int activeAxes = (m0 > 0 ? 1 : 0) + (m1 > 0 ? 1 : 0) + (m2 > 0 ? 1 : 0);
                if (activeAxes < 2)
                    continue;
                outIds[outCount] = t;
                outScores[outCount] = -(256 * activeAxes + 64 * legsInSpan + 16 * (m0 + m1 + m2) + rng.Next(8));
                outCount++;
            }

            // Score removable products inside S by weakest mode-coordinate overlap with supp(T_4 - P).
            InlineBuf64<int> remSlots = default;
            InlineBuf64<int> remScores = default;
            int remCount = 0;
            for (int idx = 0; idx < k; idx++)
            {
                int s = curIds[idx];
                if (((strictNonlinearMask >> s) & 1UL) != 0)
                    continue;
                int o0 = Width * s, o1 = o0 + 16, o2 = o0 + 32;
                int m0 = 0, m1 = 0, m2 = 0;
                for (int c = 0; c < 16; c++)
                {
                    if (Mod(x[o0 + c], p) != 0 && ((resCoord0 >> c) & 1) != 0)
                        m0++;
                    if (Mod(x[o1 + c], p) != 0 && ((resCoord1 >> c) & 1) != 0)
                        m1++;
                    if (Mod(x[o2 + c], p) != 0 && ((resCoord2 >> c) & 1) != 0)
                        m2++;
                }
                int activeAxes = (m0 > 0 ? 1 : 0) + (m1 > 0 ? 1 : 0) + (m2 > 0 ? 1 : 0);
                remSlots[remCount] = idx;
                remScores[remCount] = 256 * activeAxes + 16 * (m0 + m1 + m2) + rng.Next(8);
                remCount++;
            }

            ArrayPool<byte>.Shared.Return(rrefFlat);
            ArrayPool<byte>.Shared.Return(spanArr);
            ArrayPool<int>.Shared.Return(goalArr);
            ArrayPool<int>.Shared.Return(resArr);

            if (outCount == 0 || remCount == 0)
                return false;

            ((Span<int>)outScores)[..outCount].Sort(((Span<int>)outIds)[..outCount]);
            ((Span<int>)remScores)[..remCount].Sort(((Span<int>)remSlots)[..remCount]);

            int[] trialStarts = new int[k];
            for (int i = 0; i < k; i++)
                trialStarts[i] = curIds[i] * Width;

            int maxOut = Math.Min(outCount, 4);
            int maxRem = Math.Min(remCount, 3);
            int probes = 0;
            for (int oi = 0; oi < maxOut && probes < 6; oi++)
            {
                int inProd = outIds[oi];
                for (int ri = 0; ri < maxRem && probes < 6; ri++)
                {
                    int slot = remSlots[ri];
                    ulong swappedMask = (mask & ~(1UL << curIds[slot])) | (1UL << inProd);
                    if (acceptMask != null && !acceptMask(swappedMask))
                        continue;
                    int origStart = trialStarts[slot];
                    trialStarts[slot] = inProd * Width;
                    probes++;
                    var verdict = CheckJointWindow(x, p, trialStarts);
                    if (verdict != FlatVerdict.Dead)
                    {
                        viableIds = curIds.ToArray();
                        viableIds[slot] = inProd;
                        settledVerdict = verdict;
                        Interlocked.Increment(ref FlatWindowCoreExchanged);
                        return true;
                    }
                    trialStarts[slot] = origStart;
                }
            }
            return false;
        }

        // Applies the proven verdicts to the subsets a screen kept. Only proven-dead ones leave, so
        // the replacement bound stays deterministic. Unknown subsets are settled inline while that
        // stays within a small time budget; the rest are queued for the worker, so the bound of a
        // candidate with many subsets tightens on a later call.
        private static void ResolveExactFlats(int[] x, int p, List<ulong> viable,
            long? budgetStartTimestamp = null, double? budgetMs = null) =>
            ResolveExactFlats(x, p, viable, out _, budgetStartTimestamp, budgetMs);

        [ThreadStatic]
        internal static bool SettleExactFlatsSynchronously;

        internal static void DrainBackgroundExactFlats()
        {
            Task? worker;
            lock (flatGate)
                worker = flatWorker;
            worker?.GetAwaiter().GetResult();
        }

        private static void ResolveExactFlats(int[] x, int p, List<ulong> viable,
            out bool anyUnsettled, long? budgetStartTimestamp = null, double? budgetMs = null)
        {
            anyUnsettled = false;
            long phaseStart = Stopwatch.GetTimestamp();
            long checkStart = budgetStartTimestamp ?? phaseStart;
            double maxInlineMs = budgetMs ?? FlatInlineBudgetMs;
            bool syncAll = SettleExactFlatsSynchronously;
            ulong candidate = HashFactors64(x);
            for (int i = viable.Count - 1; i >= 0; i--)
            {
                ulong set = viable[i];
                if (BitOperations.PopCount(set) > FlatMaxProducts)
                    continue;
                ulong key = FlatKey(candidate, set, p);
                if (!flatVerdicts.TryGetValue(key, out FlatVerdict verdict))
                {
                    if (!flatVerdicts.TryAdd(key, FlatVerdict.Queued))
                    {
                        if (!syncAll)
                        {
                            anyUnsettled = true;
                            continue;
                        }
                        DrainBackgroundExactFlats();
                        if (!flatVerdicts.TryGetValue(key, out verdict) || verdict == FlatVerdict.Queued)
                            verdict = SettleExactFlat(x, set, p, key);
                    }
                    else if (!syncAll && Stopwatch.GetElapsedTime(checkStart).TotalMilliseconds > maxInlineMs)
                    {
                        QueueExactFlat(x, p, set, key);
                        anyUnsettled = true;
                        continue;
                    }
                    else
                    {
                        verdict = SettleExactFlat(x, set, p, key);
                    }
                }
                else if (syncAll && verdict == FlatVerdict.Queued)
                {
                    DrainBackgroundExactFlats();
                    if (!flatVerdicts.TryGetValue(key, out verdict) || verdict == FlatVerdict.Queued)
                        verdict = SettleExactFlat(x, set, p, key);
                }
                if (verdict == FlatVerdict.Queued)
                {
                    anyUnsettled = true;
                    continue;
                }
                if (verdict != FlatVerdict.Dead)
                    continue;
                viable.RemoveAt(i);
                Interlocked.Increment(ref FlatExactPruned);
            }
            Phases.Named("flat.resolve", phaseStart);
        }

        private static ulong FlatKey(ulong candidate, ulong set, int p)
        {
            ulong key = unchecked(candidate ^ (set * 0x9E3779B97F4A7C15UL) ^ ((ulong)p * 0xBF58476D1CE4E5B9UL));
            return key == 0 ? 1 : key;
        }

        private static void QueueExactFlat(int[] x, int p, ulong set, ulong key)
        {
            lock (flatGate)
            {
                // A full queue forgets the key, so a later call asks again.
                if (flatPending.Count >= FlatQueueCapacity)
                {
                    flatVerdicts.TryRemove(key, out _);
                    return;
                }
                flatPending.Enqueue((x.ToArray(), set, p, key));
                Interlocked.Increment(ref FlatExactQueued);
                flatWorker ??= Task.Run(RunExactFlatLoop);
            }
        }

        private static void RunExactFlatLoop()
        {
            while (true)
            {
                (int[] Factors, ulong Set, int P, ulong Key) item;
                lock (flatGate)
                {
                    // Retire under the producer lock so a concurrent enqueue always has a consumer.
                    if (!flatPending.TryDequeue(out item))
                    {
                        flatWorker = null;
                        return;
                    }
                }
                SettleExactFlat(item.Factors, item.Set, item.P, item.Key);
            }
        }

        // Decides one drop set, records the verdict, publishes a repair for the searches to deliver
        // and returns the verdict. The cache may start over inside, so the verdict is not read back.
        private static FlatVerdict SettleExactFlat(int[] x, ulong set, int p, ulong key)
        {
            FlatVerdict verdict;
            int[]? repair;
            try
            {
                verdict = DecideExactFlat(x, set, p, out repair);
            }
            catch (Exception)
            {
                // A fault in this refinement must not take the search down; the subset stays undecided.
                verdict = FlatVerdict.Undecided;
                repair = null;
                Interlocked.Increment(ref FlatExactFailed);
            }
            flatVerdicts[key] = verdict;
            if (verdict == FlatVerdict.Live)
            {
                Interlocked.Increment(ref FlatExactLive);
                lock (flatRepairsGate)
                    flatRepairs.Add((p, repair!));
            }
            else if (verdict == FlatVerdict.Dead)
                Interlocked.Increment(ref FlatExactDead);
            else if (verdict == FlatVerdict.Singular)
                Interlocked.Increment(ref FlatExactSingularVerdicts);
            else
                Interlocked.Increment(ref FlatExactUndecided);
            Interlocked.Increment(ref FlatExactTried);
            if (flatVerdicts.Count > FlatVerdictCapacity)
                flatVerdicts.Clear();
            return verdict;
        }

        // Repairs found since this search last looked; the caller delivers them to Lift.
        private void CollectExactFlats(bool finish)
        {
            Exception? workerFault = null;
            // A drop set still on the thread pool is settled before anything freezes the state.
            if (finish)
            {
                Task? worker;
                lock (flatGate)
                    worker = flatWorker;
                if (worker != null)
                {
                    try
                    {
                        worker.GetAwaiter().GetResult();
                    }
                    catch (Exception ex)
                    {
                        workerFault = ex;
                    }
                    finally
                    {
                        lock (flatGate)
                        {
                            if (ReferenceEquals(flatWorker, worker) && flatPending.Count == 0)
                                flatWorker = null;
                        }
                    }
                }
            }
            (int P, int[] Factors)[] fresh;
            lock (flatRepairsGate)
            {
                fresh = flatRepairs.GetRange(flatDelivered, flatRepairs.Count - flatDelivered).ToArray();
                flatDelivered = flatRepairs.Count;
            }
            foreach (var (p, factors) in fresh)
                QueueWorkerHit(factors, p);
            if (workerFault != null)
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(workerFault).Throw();
        }

        // Verdict on dropping the products of `set` from `x`. A live verdict comes with the full
        // candidate: the kept products followed by the replacement products, which may be fewer
        // than the dropped ones.
        internal static FlatVerdict DecideExactFlat(int[] x, ulong set, int p, out int[]? repair)
        {
            repair = null;
            int k = BitOperations.PopCount(set);
            int n = x.Length / Width;
            int[] goalArr = ArrayPool<int>.Shared.Rent(4096);
            Span<int> goal = goalArr.AsSpan(0, 4096);
            FieldResidual(x, p, goal);
            for (ulong it = set; it != 0; it &= it - 1)
                FlatAddTerm(goal, x, BitOperations.TrailingZeroCount(it), p);
            int kept = n - k;
            if (!goal.ContainsAnyExcept(0))
            {
                repair = new int[kept * Width];
                FlatKeepProducts(x, set, repair, 0);
                FieldResidual(repair, p, goal);
                bool valid = !goal.ContainsAnyExcept(0);
                ArrayPool<int>.Shared.Return(goalArr);
                if (valid)
                    return FlatVerdict.Live;
                repair = null;
                return FlatVerdict.Undecided;
            }
            FlatField prime = FlatField.Prime(p);
            int[] basisFlat = ArrayPool<int>.Shared.Rent(3 * 256);
            InlineBuf48<int> pivotColumnsFlat = default;
            InlineBuf4<int> dims = default;
            InlineBuf16<int> pivots = default;

            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                byte[] spanBytesArr = ArrayPool<byte>.Shared.Rent(256 * 16);
                Span<byte> spanBytes = spanBytesArr.AsSpan(0, 256 * 16);
                for (int a = 0; a < 3; a++)
                {
                    if (a == 0)
                    {
                        for (int h = 0; h < 256; h++)
                        {
                            int dst = h << 4;
                            for (int i = 0; i < 16; i++)
                                spanBytes[dst + i] = (byte)goal[(i << 8) | h];
                        }
                    }
                    else if (a == 1)
                    {
                        for (int h = 0; h < 256; h++)
                        {
                            int dst = h << 4;
                            int hi = (h & 15) << 8;
                            int lo = h >> 4;
                            for (int i = 0; i < 16; i++)
                                spanBytes[dst + i] = (byte)goal[hi | (i << 4) | lo];
                        }
                    }
                    else
                    {
                        PrimeFieldSimd.NarrowCanonicalIntsToBytes(goal, spanBytes);
                    }
                    int dim = PrimeFieldSimd.RrefBytesBy16(spanBytes, 256, tbl, pivots);
                    dims[a] = dim;
                    int bBase = a << 8;
                    int bCount = dim << 4;
                    for (int idx = 0; idx < bCount; idx++)
                        basisFlat[bBase + idx] = spanBytes[idx];
                    int pBase = a << 4;
                    for (int idx = 0; idx < dim; idx++)
                        pivotColumnsFlat[pBase + idx] = pivots[idx];
                }
                ArrayPool<byte>.Shared.Return(spanBytesArr);
            }
            else
            {
                int[] spanArr = ArrayPool<int>.Shared.Rent(256 * 16);
                for (int a = 0; a < 3; a++)
                {
                    for (int h = 0; h < 256; h++)
                        for (int i = 0; i < 16; i++)
                            spanArr[h * 16 + i] = goal[Index47(a, i, h)];
                    int dim = FlatRref(prime, spanArr, 256, 16, pivots);
                    dims[a] = dim;
                    Array.Copy(spanArr, 0, basisFlat, a << 8, dim << 4);
                    int pBase = a << 4;
                    for (int idx = 0; idx < dim; idx++)
                        pivotColumnsFlat[pBase + idx] = pivots[idx];
                }
                ArrayPool<int>.Shared.Return(spanArr);
            }

            int kStar = Math.Max(dims[0], Math.Max(dims[1], dims[2]));
            if (kStar > k)
            {
                ArrayPool<int>.Shared.Return(basisFlat);
                ArrayPool<int>.Shared.Return(goalArr);
                return FlatVerdict.Dead;
            }
            // Each mode whose other two spans have dimension k* is contracted in turn until one run is
            // decisive. The draws of a run depend on the drop set alone, so a verdict replays.
            var random = new Random(unchecked((int)FlatKey(HashFactors64(x), set, p)));
            FlatField? extension = FlatField.Extension(p);
            var products = new List<int[]>();
            FlatOutcome outcome = FlatOutcome.Inconclusive;
            bool noContraction = false, failed = false;
            int m0 = 0, b = 0, c = 0, d0 = 0;
            for (int mode = 0; mode < 3; mode++)
            {
                int first = -1, second = -1;
                for (int a = 0; a < 3; a++)
                {
                    if (a == mode || dims[a] != kStar)
                        continue;
                    if (first < 0)
                        first = a;
                    else
                        second = a;
                }
                if (second < 0)
                    continue;
                int width = dims[mode];
                var core = new int[width * kStar * kStar];
                int pModeBase = mode << 4, pFirstBase = first << 4, pSecondBase = second << 4;
                int sMode = 8 - 4 * mode, sFirst = 8 - 4 * first, sSecond = 8 - 4 * second;
                for (int i = 0; i < width; i++)
                    for (int j = 0; j < kStar; j++)
                        for (int l = 0; l < kStar; l++)
                            core[(i * kStar + j) * kStar + l] = goal[(pivotColumnsFlat[pModeBase + i] << sMode) +
                                (pivotColumnsFlat[pFirstBase + j] << sFirst) + (pivotColumnsFlat[pSecondBase + l] << sSecond)];
                products.Clear();
                outcome = FlatSolve(prime, core, width, kStar, kStar, null, random, extension == null ? FlatDraws : FlatPrimeDraws, products);
                if (outcome == FlatOutcome.NoContraction && extension != null)
                    outcome = FlatExtend(extension, core, width, kStar, random, products, p);
                noContraction |= outcome == FlatOutcome.NoContraction;
                failed |= outcome == FlatOutcome.Inconclusive;
                if (outcome != FlatOutcome.Solved && outcome != FlatOutcome.ExceedsRank)
                    continue;
                // Lift the core coordinates with the mode bases; the verdict is read off the full candidate.
                m0 = mode;
                b = first;
                c = second;
                d0 = width;
                break;
            }
            // With k* < k the tensor may still have rank k* + 1 .. k with dependent legs.
            FlatVerdict unresolved = kStar < k ? FlatVerdict.Undecided : FlatVerdict.Dead;
            if (outcome == FlatOutcome.ExceedsRank && unresolved == FlatVerdict.Dead)
            {
                ArrayPool<int>.Shared.Return(basisFlat);
                ArrayPool<int>.Shared.Return(goalArr);
                return FlatVerdict.Dead;
            }
            if (outcome != FlatOutcome.Solved)
            {
                // When fewer than two modes reach k*, k* < k (including 17 <= k <= 27), or a
                // singular pencil had no shrunk subspace, test deterministic polarized compound-2,
                // multi-order Koszul exterior (m = 3, 5, 7), and rank-one slice substitution bounds
                // directly on the d_0 x d_1 x d_2 Tucker core before leaving the set unresolved.
                var fullCore = new int[dims[0] * dims[1] * dims[2]];
                for (int i = 0; i < dims[0]; i++)
                    for (int j = 0; j < dims[1]; j++)
                        for (int l = 0; l < dims[2]; l++)
                            fullCore[(i * dims[1] + j) * dims[2] + l] =
                                goal[(pivotColumnsFlat[i] << 8) + (pivotColumnsFlat[16 + j] << 4) + pivotColumnsFlat[32 + l]];
                ArrayPool<int>.Shared.Return(basisFlat);
                ArrayPool<int>.Shared.Return(goalArr);
                int coreSeed = unchecked((int)FlatKey(HashFactors64(x), set, p));
                if (FlatCertifyCoreCompoundDead(fullCore, dims[0], dims[1], dims[2], p, k, coreSeed))
                    return FlatVerdict.Dead;

                // No x of full rank over a field with more than 16 elements, in every contraction: a
                // singular pencil, which has a rank above k*. Not a proof, so it has a verdict of its own.
                return outcome != FlatOutcome.ExceedsRank && noContraction && !failed && kStar == k
                    ? FlatVerdict.Singular
                    : FlatVerdict.Undecided;
            }
            var candidate = new int[(kept + products.Count) * Width];
            FlatKeepProducts(x, set, candidate, 0);
            var basisM0 = basisFlat.AsSpan(m0 << 8, 256);
            var basisB = basisFlat.AsSpan(b << 8, 256);
            var basisC = basisFlat.AsSpan(c << 8, 256);
            for (int s = 0; s < products.Count; s++)
            {
                var product = products[s];
                FlatExpandLeg(product, 0, d0, basisM0, candidate.AsSpan((kept + s) * Width + 16 * m0, 16), p);
                FlatExpandLeg(product, d0, kStar, basisB, candidate.AsSpan((kept + s) * Width + 16 * b, 16), p);
                FlatExpandLeg(product, d0 + kStar, kStar, basisC, candidate.AsSpan((kept + s) * Width + 16 * c, 16), p);
            }
            ArrayPool<int>.Shared.Return(basisFlat);
            FieldResidual(candidate, p, goal);
            bool anyErr = goal.ContainsAnyExcept(0);
            ArrayPool<int>.Shared.Return(goalArr);
            if (anyErr)
                return unresolved;
            repair = candidate;
            return FlatVerdict.Live;
        }

        // The run over the extension after F_p yielded no contraction of full rank, counted by how it
        // ended. A decomposition with a direction outside F_p is turned into a proof: a decomposition
        // into k* products over F_p would have the same direction blocks, so there is none.
        private static FlatOutcome FlatExtend(FlatField extension, int[] core, int width, int kStar, Random random, List<int[]> products, int p)
        {
            products.Clear();
            FlatOutcome outcome = FlatSolve(extension, core, width, kStar, kStar, null, random, FlatDraws, products);
            if (outcome == FlatOutcome.NoContraction)
            {
                // No contraction of full rank in any draw. Over an extension that is the mark of a
                // singular pencil, whose determinant is identically zero: a nonzero determinant of
                // degree at most 16 is missed with probability below 10^-39.
                Interlocked.Increment(ref FlatExactSingular);
            }
            else if (outcome != FlatOutcome.Inconclusive)
            {
                Interlocked.Increment(ref FlatExactExtended);
                if (outcome == FlatOutcome.Solved && !FlatInPrimeField(products, p))
                {
                    // A direction outside F_p rules out a decomposition into k* products over F_p. The
                    // proof stands on the products, so they are checked against the core first.
                    if (!FlatReproduces(extension, core, width, kStar, products))
                    {
                        // Out of reach while the solver is right; the set stays undecided.
                        Interlocked.Increment(ref FlatExactFailed);
                        return FlatOutcome.Inconclusive;
                    }
                    outcome = FlatOutcome.ExceedsRank;
                }
            }
            return outcome;
        }

        // Whether the products, read as legs over the field, sum to the core.
        private static bool FlatReproduces(FlatField f, int[] core, int d0, int t, List<int[]> products)
        {
            int size = f.Size;
            int[] add = f.Sums, mul = f.Products;
            var sum = new int[core.Length];
            foreach (int[] product in products)
            {
                if (product.Length != d0 + 2 * t)
                    return false;
                for (int j = 0; j < t; j++)
                    for (int l = 0; l < t; l++)
                    {
                        int bg = mul[product[d0 + j] * size + product[d0 + t + l]];
                        if (bg == 0)
                            continue;
                        for (int i = 0; i < d0; i++)
                        {
                            if (product[i] == 0)
                                continue;
                            int index = (i * t + j) * t + l;
                            sum[index] = add[sum[index] * size + mul[product[i] * size + bg]];
                        }
                    }
            }
            return sum.AsSpan().SequenceEqual(core);
        }

        // Every entry of the products is an element of the prime field. The legs of a block are read
        // off an F_p tensor by row reduction, so a direction in F_p brings its whole product into F_p.
        private static bool FlatInPrimeField(List<int[]> products, int p)
        {
            foreach (int[] product in products)
                foreach (int value in product)
                    if (value >= p)
                        return false;
            return true;
        }

        private static void FlatKeepProducts(int[] x, ulong set, int[] destination, int offset)
        {
            for (int t = 0; t < x.Length / Width; t++)
            {
                if ((set >> t & 1) != 0)
                    continue;
                Array.Copy(x, t * Width, destination, offset, Width);
                offset += Width;
            }
        }

        // Y is d0 x t x d2 ([i, j, l]) with t independent mode-1 legs. A t-term decomposition of Y
        // with independent mode-1 legs, if it exists, is appended as core products
        // (alpha: d0 | beta: t | gamma: d2). NoContraction is returned when no x with T(x) of full
        // row rank is found in the draws. A run that had one ends in Solved or in ExceedsRank: by
        // Theorem 1(4) every failure of the construction then proves a rank above t.
        private static FlatOutcome FlatSolve(FlatField f, int[] y, int d0, int t, int d2, int[]? regularX, Random random, int draws, List<int[]> products)
        {
            if (t == 1)
            {
                for (int i = 0; i < d0; i++)
                    for (int l = 0; l < d2; l++)
                        if (y[i * d2 + l] != 0)
                        {
                            int inv = f.Inverse[y[i * d2 + l]];
                            var one = new int[d0 + 1 + d2];
                            for (int ii = 0; ii < d0; ii++)
                                one[ii] = f.Products[y[ii * d2 + l] * f.Size + inv];
                            one[d0] = 1;
                            Array.Copy(y, i * d2, one, d0 + 1, d2);
                            products.Add(one);
                            return FlatOutcome.Solved;
                        }
                return FlatOutcome.Inconclusive;
            }
            int size = f.Size;
            int[] add = f.Sums, mul = f.Products;
            var right = new int[d2 * t];
            var tx = new int[t * d2];
            if (regularX == null)
            {
                bool regular = false;
                if (d0 == 1)
                {
                    regularX = [1];
                    regular = FlatRightInverse(f, FlatContract(f, y, d0, t, d2, regularX, tx), t, d2, out _, right);
                    if (!regular)
                    {
                        Interlocked.Increment(ref FlatExactShrunk);
                        return FlatOutcome.ExceedsRank;
                    }
                }
                else if (d0 == 2)
                {
                    // In a plane, T(0, 1) and T(1, alpha) for min(size, t) values of alpha either find
                    // an invertible contraction or, once size >= t, prove det T(x_0, x_1) == 0 by Lemma 1.
                    int limit = Math.Min(size, t);
                    var candidateX = new int[2];
                    int bestRank = -1;
                    int[]? bestTx = null;
                    for (int step = 0; step <= limit && !regular; step++)
                    {
                        candidateX[0] = step == 0 ? 0 : 1;
                        candidateX[1] = step == 0 ? 1 : step - 1;
                        FlatContract(f, y, d0, t, d2, candidateX, tx);
                        regular = FlatRightInverse(f, tx, t, d2, out int rk, right);
                        if (regular)
                            regularX = candidateX;
                        else if (rk > bestRank)
                        {
                            bestRank = rk;
                            bestTx = (int[])tx.Clone();
                        }
                    }
                    if (!regular)
                    {
                        if (size >= t || (t == d2 && bestTx != null && FlatCertifyShrunk(f, y, d0, t, bestTx)))
                        {
                            Interlocked.Increment(ref FlatExactShrunk);
                            return FlatOutcome.ExceedsRank;
                        }
                        return FlatOutcome.NoContraction;
                    }
                }
                else
                {
                    // T(x) has full row rank off the union of the hyperplanes x . alpha_r = 0. Over a
                    // small field k* hyperplanes can cover the whole space, so finding none proves
                    // nothing unless Wong's second sequence exhibits a shrunk subspace F of f^t whose
                    // joint image sum_i Y[i, :, :] F has dimension strictly below dim F.
                    int bestRank = -1;
                    int[]? bestTx = null;
                    for (int attempt = 0; attempt < draws && !regular; attempt++)
                    {
                        regularX = FlatRandom(d0, f, random);
                        FlatContract(f, y, d0, t, d2, regularX, tx);
                        regular = FlatRightInverse(f, tx, t, d2, out int rk, right);
                        if (!regular && rk > bestRank)
                        {
                            bestRank = rk;
                            bestTx = (int[])tx.Clone();
                        }
                    }
                    if (!regular)
                    {
                        if (t == d2 && bestTx != null && FlatCertifyShrunk(f, y, d0, t, bestTx))
                        {
                            Interlocked.Increment(ref FlatExactShrunk);
                            return FlatOutcome.ExceedsRank;
                        }
                        return FlatOutcome.NoContraction;
                    }
                }
            }
            else if (!FlatRightInverse(f, FlatContract(f, y, d0, t, d2, regularX, tx), t, d2, out _, right))
                return FlatOutcome.ExceedsRank;
            // One mode-0 direction is the single block: a matrix of rank t, factored.
            if (FlatRank(f, y, d0, t * d2) == 1)
            {
                var (alpha, h) = FlatRankOne(f, y, d0, t, d2);
                var factors = FlatFactor(f, h, t, d2);
                if (factors.Count != t)
                    return FlatOutcome.ExceedsRank;
                foreach (var (xs, ys) in factors)
                    products.Add([.. alpha, .. xs, .. ys]);
                return FlatOutcome.Solved;
            }
            // y = e_i gives the product r the eigenvalue (x . alpha_r)^-1 alpha_r[i], so it separates two
            // products unless their normalized mode-0 legs agree in coordinate i. Some coordinate does
            // separate, because the legs span at least two directions.
            var probe = new int[d0];
            for (int draw = 0; draw < d0 + 8; draw++)
            {
                if (draw < d0)
                {
                    Array.Clear(probe);
                    probe[draw] = 1;
                }
                else
                    probe = FlatRandom(d0, f, random);
                int[] ty = FlatContract(f, y, d0, t, d2, probe, new int[t * d2]);
                var m = new int[t * t];
                for (int i = 0; i < t; i++)
                    for (int j = 0; j < t; j++)
                    {
                        int s = 0;
                        for (int l = 0; l < d2; l++)
                            s = add[s * size + mul[ty[i * d2 + l] * size + right[l * t + j]]];
                        m[i * t + j] = s;
                    }
                if (!FlatEigenvalues(f, m, t, out int[] roots))
                    return FlatOutcome.ExceedsRank;
                if (roots.Length < 2)
                    continue;
                var local = new List<int[]>();
                int covered = 0;
                foreach (int lambda in roots)
                {
                    int[] block = FlatApply(f, FlatProjector(f, m, t, roots, lambda), t, y, d0, d2);
                    int tl = FlatMode1Space(f, block, d0, t, d2, out int[] blockBasis, out int[] blockPivots);
                    // A diagonalizable pencil gives every eigenvalue between one and t - 1 products;
                    // a block of another shape contradicts Theorem 1(4).
                    if (tl == 0 || tl >= t)
                        return FlatOutcome.ExceedsRank;
                    covered += tl;
                    if (FlatRank(f, block, d0, t * d2) == 1)
                    {
                        var (alpha, h) = FlatRankOne(f, block, d0, t, d2);
                        var factors = FlatFactor(f, h, t, d2);
                        if (factors.Count != tl)
                            return FlatOutcome.ExceedsRank;
                        foreach (var (xs, ys) in factors)
                            local.Add([.. alpha, .. xs, .. ys]);
                    }
                    else
                    {
                        // Coordinates of the block in the reduced basis of its mode-1 span: a vector of
                        // that span has its coordinates at the pivot entries.
                        var child = new int[d0 * tl * d2];
                        for (int i = 0; i < d0; i++)
                            for (int r = 0; r < tl; r++)
                                Array.Copy(block, (i * t + blockPivots[r]) * d2, child, (i * tl + r) * d2, d2);
                        var sub = new List<int[]>();
                        switch (FlatSolve(f, child, d0, tl, d2, regularX, random, draws, sub))
                        {
                            case FlatOutcome.ExceedsRank:
                                return FlatOutcome.ExceedsRank;
                            case FlatOutcome.Inconclusive:
                            case FlatOutcome.NoContraction:
                                return FlatOutcome.Inconclusive;
                        }
                        foreach (var product in sub)
                        {
                            var beta = new int[t];
                            for (int s = 0; s < tl; s++)
                            {
                                int coefficient = product[d0 + s];
                                if (coefficient == 0)
                                    continue;
                                for (int j = 0; j < t; j++)
                                    beta[j] = add[beta[j] * size + mul[coefficient * size + blockBasis[s * t + j]]];
                            }
                            local.Add([.. product.AsSpan(0, d0).ToArray(), .. beta, .. product.AsSpan(d0 + tl, d2).ToArray()]);
                        }
                    }
                }
                if (covered != t)
                    return FlatOutcome.ExceedsRank;
                products.AddRange(local);
                return FlatOutcome.Solved;
            }
            return FlatOutcome.ExceedsRank;
        }

        private static int[] FlatRandom(int n, FlatField f, Random random)
        {
            var v = new int[n];
            do
            {
                for (int i = 0; i < n; i++)
                    v[i] = random.Next(f.Size);
            }
            while (!v.AsSpan().ContainsAnyExcept(0));
            return v;
        }

        // T(v)[j, l] = sum_i v[i] Y[i, j, l].
        private static int[] FlatContract(FlatField f, int[] y, int d0, int t, int d2, int[] v, int[] result)
        {
            int size = f.Size;
            int[] add = f.Sums, mul = f.Products;
            Array.Clear(result);
            for (int i = 0; i < d0; i++)
            {
                int vi = v[i];
                if (vi == 0)
                    continue;
                for (int j = 0; j < t; j++)
                    for (int l = 0; l < d2; l++)
                        result[j * d2 + l] = add[result[j * d2 + l] * size + mul[vi * size + y[(i * t + j) * d2 + l]]];
            }
            return result;
        }

        // Fills `right` with a d2 x t matrix R satisfying T R = I_t; false when T has rank below t,
        // reporting T's exact rank from the pivots lying in the leading d2 columns.
        private static bool FlatRightInverse(FlatField f, int[] matrix, int t, int d2, out int matrixRank, int[] right)
        {
            int cols = d2 + t;
            int[] aug = ArrayPool<int>.Shared.Rent(t * cols);
            Array.Clear(aug, 0, t * cols);
            for (int i = 0; i < t; i++)
            {
                Array.Copy(matrix, i * d2, aug, i * cols, d2);
                aug[i * cols + d2 + i] = 1;
            }
            InlineBuf16<int> pivots = default;
            int totalRank = FlatRref(f, aug, t, cols, pivots);
            matrixRank = 0;
            while (matrixRank < totalRank && pivots[matrixRank] < d2)
                matrixRank++;
            // The identity block makes the augmented matrix full rank; T itself is full rank only when
            // every pivot sits in one of its columns.
            if (matrixRank < t)
            {
                ArrayPool<int>.Shared.Return(aug);
                return false;
            }
            Array.Clear(right);
            for (int s = 0; s < t; s++)
                Array.Copy(aug, s * cols + d2, right, pivots[s] * t, t);
            ArrayPool<int>.Shared.Return(aug);
            return true;
        }

        // Certifies that T(x) = sum_i x_i Y[i, :, :] is singular for every x over every field extension
        // by exhibiting a shrunk subspace on the columns or on the rows.
        private static bool FlatCertifyShrunk(FlatField f, int[] y, int d0, int t, int[] a0)
        {
            if (FlatHasShrunkSubspace(f, y, d0, t, a0))
                return true;
            var yT = new int[y.Length];
            var a0T = new int[t * t];
            for (int j = 0; j < t; j++)
                for (int l = 0; l < t; l++)
                {
                    a0T[l * t + j] = a0[j * t + l];
                    for (int i = 0; i < d0; i++)
                        yT[(i * t + l) * t + j] = y[(i * t + j) * t + l];
                }
            return FlatHasShrunkSubspace(f, yT, d0, t, a0T);
        }

        // Wong's second sequence from a contraction a0 of rank r < t: starts at V = ker(a0) and
        // iterates W = sum_i Y[i, :, :] V, V = a0^-1(W). Returning true means the RREF-verified
        // subspace V satisfies dim(sum_i Y[i, :, :] V) < dim V, which forces rank(T(x)) < t everywhere.
        private static bool FlatHasShrunkSubspace(FlatField f, int[] y, int d0, int t, int[] a0)
        {
            int size = f.Size;
            int[] add = f.Sums, sub = f.Differences, mul = f.Products;
            var rrefA = (int[])a0.Clone();
            Span<int> pivA = stackalloc int[16];
            int r = FlatRref(f, rrefA, t, t, pivA);
            if (r >= t)
                return false;
            Span<bool> isPivot = stackalloc bool[16];
            for (int s = 0; s < r; s++)
                isPivot[pivA[s]] = true;

            int kerDim = t - r;
            var ker = new int[kerDim * t];
            int kr = 0;
            for (int col = 0; col < t; col++)
            {
                if (isPivot[col])
                    continue;
                ker[kr * t + col] = 1;
                for (int s = 0; s < r; s++)
                    ker[kr * t + pivA[s]] = sub[rrefA[s * t + col]];
                kr++;
            }

            var vBasis = (int[])ker.Clone();
            int dimV = kerDim;
            Span<int> pivots = stackalloc int[16];
            for (int step = 0; step <= t; step++)
            {
                int wRows = d0 * dimV;
                var wMat = new int[wRows * t];
                int row = 0;
                for (int vIdx = 0; vIdx < dimV; vIdx++)
                {
                    int vOff = vIdx * t;
                    for (int i = 0; i < d0; i++)
                    {
                        int gOff = i * t * t;
                        for (int j = 0; j < t; j++)
                        {
                            int s = 0;
                            for (int l = 0; l < t; l++)
                                s = add[s * size + mul[y[gOff + j * t + l] * size + vBasis[vOff + l]]];
                            wMat[row * t + j] = s;
                        }
                        row++;
                    }
                }
                int dimW = FlatRref(f, wMat, wRows, t, pivots);
                if (dimW < dimV)
                    return true;

                int cols = t + dimW;
                var aug = new int[t * cols];
                for (int j = 0; j < t; j++)
                {
                    Array.Copy(a0, j * t, aug, j * cols, t);
                    for (int s = 0; s < dimW; s++)
                        aug[j * cols + t + s] = wMat[s * t + j];
                }
                int rkAug = FlatRref(f, aug, t, cols, pivots);
                if (rkAug > r || (r > 0 && pivots[r - 1] >= t))
                    return false;

                int nextRows = kerDim + dimW;
                var nextMat = new int[nextRows * t];
                Array.Copy(ker, nextMat, ker.Length);
                for (int s = 0; s < dimW; s++)
                    for (int pr = 0; pr < r; pr++)
                        nextMat[(kerDim + s) * t + pivA[pr]] = aug[pr * cols + t + s];
                int dimNext = FlatRref(f, nextMat, nextRows, t, pivots);
                if (dimNext <= dimV)
                    return false;
                vBasis = nextMat[..(dimNext * t)];
                dimV = dimNext;
            }
            return false;
        }

        // The eigenvalues of M in the field, which is returned diagonalizable over the field exactly
        // when the nullities of M - lambda I add up to its size. Every eigenvalue is found, none is
        // assumed.
        private static bool FlatEigenvalues(FlatField f, int[] m, int t, out int[] roots)
        {
            int size = f.Size;
            int[] sub = f.Differences;
            InlineBuf16<int> found = default;
            int foundCount = 0;
            int[] shifted = ArrayPool<int>.Shared.Rent(t * t);
            InlineBuf16<int> pivots = default;
            int covered = 0;
            for (int lambda = 0; lambda < size; lambda++)
            {
                Array.Copy(m, 0, shifted, 0, t * t);
                for (int i = 0; i < t; i++)
                    shifted[i * t + i] = sub[shifted[i * t + i] * size + lambda];
                int nullity = t - FlatRref(f, shifted, t, t, pivots);
                if (nullity == 0)
                    continue;
                found[foundCount++] = lambda;
                covered += nullity;
                if (covered == t)
                {
                    ArrayPool<int>.Shared.Return(shifted);
                    roots = ((ReadOnlySpan<int>)found)[..foundCount].ToArray();
                    return true;
                }
            }
            ArrayPool<int>.Shared.Return(shifted);
            roots = [];
            return false;
        }

        // The spectral projector of lambda: the product over the other eigenvalues mu of M - mu I,
        // divided by its scalar prod (lambda - mu) on the lambda eigenspace.
        private static int[] FlatProjector(FlatField f, int[] m, int t, int[] roots, int lambda)
        {
            int size = f.Size;
            int[] add = f.Sums, sub = f.Differences, mul = f.Products;
            var projector = new int[t * t];
            for (int i = 0; i < t; i++)
                projector[i * t + i] = 1;
            int scale = 1;
            foreach (int mu in roots)
            {
                if (mu == lambda)
                    continue;
                scale = mul[scale * size + sub[lambda * size + mu]];
                var next = new int[t * t];
                for (int i = 0; i < t; i++)
                    for (int j = 0; j < t; j++)
                    {
                        int s = 0;
                        for (int q = 0; q < t; q++)
                            s = add[s * size + mul[projector[i * t + q] * size + m[q * t + j]]];
                        next[i * t + j] = sub[s * size + mul[mu * size + projector[i * t + j]]];
                    }
                projector = next;
            }
            int inv = f.Inverse[scale];
            if (inv != 1)
                for (int h = 0; h < projector.Length; h++)
                    if (projector[h] != 0)
                        projector[h] = mul[projector[h] * size + inv];
            return projector;
        }

        // The projector applied to mode 1 of Y: the block of its eigenvalue.
        private static int[] FlatApply(FlatField f, int[] projector, int t, int[] y, int d0, int d2)
        {
            int size = f.Size;
            int[] add = f.Sums, mul = f.Products;
            var z = new int[y.Length];
            for (int i = 0; i < d0; i++)
                for (int j2 = 0; j2 < t; j2++)
                    for (int l = 0; l < d2; l++)
                    {
                        int s = 0;
                        for (int j = 0; j < t; j++)
                            s = add[s * size + mul[projector[j2 * t + j] * size + y[(i * t + j) * d2 + l]]];
                        z[(i * t + j2) * d2 + l] = s;
                    }
            return z;
        }

        // Dimension of the span of the mode-1 legs of a block, with its reduced basis (rows) and the
        // pivot columns of that basis.
        private static int FlatMode1Space(FlatField f, int[] block, int d0, int t, int d2, out int[] basis, out int[] pivots)
        {
            var m = new int[d0 * d2 * t];
            for (int i = 0; i < d0; i++)
                for (int l = 0; l < d2; l++)
                    for (int j = 0; j < t; j++)
                        m[(i * d2 + l) * t + j] = block[(i * t + j) * d2 + l];
            Span<int> columns = stackalloc int[16];
            int r = FlatRref(f, m, d0 * d2, t, columns);
            basis = m[..(r * t)];
            pivots = columns[..r].ToArray();
            return r;
        }

        private static int FlatRank(FlatField f, int[] m, int rows, int cols)
        {
            InlineBuf16<int> pivots = default;
            int len = rows * cols;
            int[] copy = ArrayPool<int>.Shared.Rent(len);
            Array.Copy(m, 0, copy, 0, len);
            int rk = FlatRref(f, copy, rows, cols, pivots);
            ArrayPool<int>.Shared.Return(copy);
            return rk;
        }

        // For a block of mode-0 rank 1: its mode-0 direction, scaled so that its first nonzero entry
        // is 1, and the matrix H with block = alpha (x) H.
        private static (int[] Alpha, int[] H) FlatRankOne(FlatField f, int[] block, int d0, int t, int d2)
        {
            int i0 = 0, h0 = 0;
            while (block[i0 * t * d2 + h0] == 0)
                if (++h0 == t * d2)
                {
                    h0 = 0;
                    i0++;
                }
            int inv = f.Inverse[block[i0 * t * d2 + h0]];
            var alpha = new int[d0];
            for (int i = 0; i < d0; i++)
                alpha[i] = f.Products[block[i * t * d2 + h0] * f.Size + inv];
            var h = new int[t * d2];
            Array.Copy(block, i0 * t * d2, h, 0, t * d2);
            return (alpha, h);
        }

        // A matrix of rank r as r rank-1 matrices X_s Y_s^T through its row space: the coordinates
        // of a row in the reduced basis are its pivot entries.
        private static List<(int[] X, int[] Y)> FlatFactor(FlatField f, int[] h, int rows, int cols)
        {
            var rref = (int[])h.Clone();
            Span<int> pivots = stackalloc int[16];
            int r = FlatRref(f, rref, rows, cols, pivots);
            var result = new List<(int[], int[])>();
            for (int s = 0; s < r; s++)
            {
                var xs = new int[rows];
                for (int i = 0; i < rows; i++)
                    xs[i] = h[i * cols + pivots[s]];
                var ys = new int[cols];
                Array.Copy(rref, s * cols, ys, 0, cols);
                result.Add((xs, ys));
            }
            return result;
        }

        private static void FlatExpandLeg(int[] product, int offset, int count, ReadOnlySpan<int> basis, Span<int> leg, int p)
        {
            leg.Clear();
            for (int r = 0; r < count; r++)
            {
                int coefficient = product[offset + r];
                if (coefficient == 0)
                    continue;
                for (int i = 0; i < 16; i++)
                    leg[i] = (leg[i] + coefficient * basis[r * 16 + i]) % p;
            }
        }

        private static void FlatAddTerm(Span<int> sum, int[] x, int t, int p)
        {
            ReadOnlySpan<int> xSpan = x;
            int baseT = Width * t;
            if (p >= 2 && p <= PrimeFieldSimd.MaxSmallModulus &&
                PrimeFieldSimd.AllInCanonicalRange(xSpan.Slice(baseT, Width), p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                byte[] mulMod = tbl.MulMod;
                byte[] modP = tbl.ModP;
                var aLeg = xSpan.Slice(baseT, 16);
                var bLeg = xSpan.Slice(baseT + 16, 16);
                var cLeg = xSpan.Slice(baseT + 32, 16);
                uint maskA = PrimeFieldSimd.NonZeroMask16(aLeg);
                if (maskA == 0)
                    return;
                uint maskB = PrimeFieldSimd.NonZeroMask16(bLeg);
                if (maskB == 0)
                    return;
                uint maskC = PrimeFieldSimd.NonZeroMask16(cLeg);
                if (maskC == 0)
                    return;
                for (uint ma = maskA; ma != 0; ma &= ma - 1)
                {
                    int i = BitOperations.TrailingZeroCount(ma);
                    int aRow = aLeg[i] << 4;
                    int iBase = i << 8;
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        int ab = mulMod[aRow | bLeg[j]];
                        if (ab == 0)
                            continue;
                        int abRow = ab << 4;
                        int ijBase = iBase | (j << 4);
                        for (uint mc = maskC; mc != 0; mc &= mc - 1)
                        {
                            int l = BitOperations.TrailingZeroCount(mc);
                            int idx = ijBase | l;
                            sum[idx] = modP[sum[idx] + mulMod[abRow | cLeg[l]]];
                        }
                    }
                }
                return;
            }
            for (int i = 0; i < 16; i++)
            {
                int a = Mod(x[baseT + i], p);
                if (a == 0)
                    continue;
                for (int j = 0; j < 16; j++)
                {
                    int b = Mod(x[baseT + 16 + j], p);
                    if (b == 0)
                        continue;
                    long ab = (long)a * b % p;
                    if (ab == 0)
                        continue;
                    for (int l = 0; l < 16; l++)
                    {
                        int c = Mod(x[baseT + 32 + l], p);
                        if (c != 0)
                            sum[256 * i + 16 * j + l] = Mod(sum[256 * i + 16 * j + l] + ab * c, p);
                    }
                }
            }
        }

        // Row-reduces m (rows x cols, row-major) in place; returns the rank and the pivot columns.
        private static int FlatRref(FlatField f, int[] m, int rows, int cols, Span<int> pivots)
        {
            int size = f.Size;
            int[] sub = f.Differences, mul = f.Products, inv = f.Inverse;
            int rank = 0;
            for (int col = 0; col < cols && rank < rows; col++)
            {
                int piv = rank;
                while (piv < rows && m[piv * cols + col] == 0)
                    piv++;
                if (piv == rows)
                    continue;
                int rankOff = rank * cols;
                if (piv != rank)
                {
                    int pivOff = piv * cols;
                    for (int j = col; j < cols; j++)
                        (m[rankOff + j], m[pivOff + j]) = (m[pivOff + j], m[rankOff + j]);
                }
                int scale = inv[m[rankOff + col]];
                if (scale != 1)
                {
                    int scaleRow = scale * size;
                    for (int j = col; j < cols; j++)
                        m[rankOff + j] = mul[scaleRow + m[rankOff + j]];
                }
                for (int i = 0; i < rows; i++)
                {
                    if (i == rank)
                        continue;
                    int iOff = i * cols;
                    int factor = m[iOff + col];
                    if (factor == 0)
                        continue;
                    int factorRow = factor * size;
                    for (int j = col; j < cols; j++)
                        m[iOff + j] = sub[m[iOff + j] * size + mul[factorRow + m[rankOff + j]]];
                }
                pivots[rank++] = col;
            }
            return rank;
        }

        // A finite field of order p^m as codes 0 .. Size - 1: the digits of the base-p expansion, the
        // least significant digit first, so the prime field is the codes below p. Every operation is
        // a table lookup, which lets the recursion run over F_p and over an extension at the same
        // speed.
        private sealed class FlatField
        {
            public readonly int Size;
            // Sums[a * Size + b] = a + b, likewise Products and Differences; Inverse[a] = a^-1 for a != 0.
            public readonly int[] Sums, Products, Differences, Inverse;

            // `modulus` is a monic polynomial over F_p by coefficients, of degree 1 for the prime field.
            private FlatField(int p, int[] modulus)
            {
                int degree = modulus.Length - 1;
                var place = new int[degree + 1];
                place[0] = 1;
                for (int d = 1; d <= degree; d++)
                    place[d] = place[d - 1] * p;
                Size = place[degree];
                Sums = new int[Size * Size];
                Products = new int[Size * Size];
                Differences = new int[Size * Size];
                Inverse = new int[Size];
                var negation = new int[Size];
                var coefficient = new int[2 * degree - 1];
                for (int a = 0; a < Size; a++)
                    for (int d = 0; d < degree; d++)
                        negation[a] += (p - a / place[d] % p) % p * place[d];
                for (int a = 0; a < Size; a++)
                {
                    for (int b = 0; b < Size; b++)
                    {
                        int sum = 0;
                        Array.Clear(coefficient);
                        for (int d = 0; d < degree; d++)
                        {
                            int ad = a / place[d] % p, bd = b / place[d] % p;
                            sum += (ad + bd) % p * place[d];
                            for (int e = 0; e < degree; e++)
                                coefficient[d + e] = (coefficient[d + e] + ad * (b / place[e] % p)) % p;
                        }
                        Sums[a * Size + b] = sum;
                        Products[a * Size + b] = Reduce(coefficient, modulus, place, p);
                    }
                    for (int b = 0; b < Size; b++)
                        Differences[a * Size + b] = Sums[a * Size + negation[b]];
                }
                // a^(q - 2) is a^-1 once every nonzero element is invertible, which holds exactly when
                // the modulus is irreducible. The tables are built once and every verdict rests on them.
                for (int a = 1; a < Size; a++)
                    Inverse[a] = Power(a, Size - 2);
                for (int a = 0; a < Size; a++)
                {
                    if (Products[a * Size + Inverse[a]] != (a == 0 ? 0 : 1))
                        throw new InvalidOperationException($"The polynomial of degree {degree} is not irreducible over F_{p}");
                    for (int b = 0; b < Size; b++)
                        if (Sums[Differences[a * Size + b] * Size + b] != a || Products[a * Size + b] != Products[b * Size + a] ||
                            Products[Products[a * Size + b] * Size + Inverse[b]] != (b == 0 ? 0 : a))
                            throw new InvalidOperationException("Inconsistent field tables");
                }
            }

            // The code of a polynomial given by coefficients of degree below twice that of the modulus,
            // reduced modulo the modulus.
            private static int Reduce(int[] coefficient, int[] modulus, int[] place, int p)
            {
                int degree = modulus.Length - 1;
                for (int d = 2 * degree - 2; d >= degree; d--)
                {
                    int c = coefficient[d];
                    coefficient[d] = 0;
                    if (c == 0)
                        continue;
                    for (int e = 0; e < degree; e++)
                        coefficient[d - degree + e] = ((coefficient[d - degree + e] - modulus[e] * c) % p + p) % p;
                }
                int code = 0;
                for (int d = 0; d < degree; d++)
                    code += coefficient[d] * place[d];
                return code;
            }

            private int Power(int a, int exponent)
            {
                int result = 1;
                while (exponent != 0)
                {
                    if ((exponent & 1) != 0)
                        result = Products[result * Size + a];
                    exponent >>= 1;
                    if (exponent != 0)
                        a = Products[a * Size + a];
                }
                return result;
            }

            public static FlatField Prime(int p) => flatPrimes.GetOrAdd(p, prime => new FlatField(prime, [0, 1]));

            // The smallest extension of F_p with at least 25 elements, or null when F_p is that large:
            // over a field of size at least 25, a form of degree at most 16 cannot vanish everywhere on
            // a space of dimension at least two and is missed by 200 draws with probability below 10^-39.
            // The modulus is the first monic polynomial of that degree, in the order of its digit code,
            // that makes the tables a field.
            public static FlatField? Extension(int p) => flatExtensions.GetOrAdd(p, prime =>
            {
                if (prime >= FlatMinFieldSize)
                    return null;
                int degree = 1, size = prime;
                while (size < FlatMinFieldSize)
                {
                    degree++;
                    size *= prime;
                }
                var place = new int[degree + 1];
                place[0] = 1;
                for (int d = 1; d <= degree; d++)
                    place[d] = place[d - 1] * prime;
                for (int code = place[degree]; code < place[degree] * prime; code++)
                {
                    var modulus = new int[degree + 1];
                    for (int d = 0; d <= degree; d++)
                        modulus[d] = code / place[d] % prime;
                    try
                    {
                        return new FlatField(prime, modulus);
                    }
                    catch (InvalidOperationException)
                    {
                        // Reducible: the constructor rejects it.
                    }
                }
                throw new InvalidOperationException($"No irreducible polynomial of degree {degree} over F_{prime}");
            });
        }
    }
}
