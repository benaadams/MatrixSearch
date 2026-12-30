using System.Buffers;
using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private readonly record struct ModeFlat(int[] Basis, int[] Pivots, int BasisCount, int[] Edited);

        private static bool TryInsertRow16(ReadOnlySpan<int> vec, int[] basis, int[] pivots, ref int count, int p, bool commit)
        {
            if (!vec.ContainsAnyExcept(0))
                return false;
            Span<int> w = stackalloc int[16];
            vec.CopyTo(w);
            for (int r = 0; r < count; r++)
            {
                int f = w[pivots[r]];
                if (f == 0)
                    continue;
                int bOff = 16 * r;
                for (int c = 0; c < 16; c++)
                    w[c] = Mod(w[c] - f * basis[bOff + c], p);
            }
            for (int c = 0; c < 16; c++)
            {
                if (w[c] == 0)
                    continue;
                if (!commit)
                    return true;
                int inv = Reciprocal(w[c], p);
                int dst = 16 * count;
                for (int j = 0; j < 16; j++)
                    basis[dst + j] = w[j] * inv % p;
                pivots[count++] = c;
                return true;
            }
            return false;
        }

        private static void ExtendModeFlat(ModeFlat mode, ulong available, int k, int p,
            HashSet<ulong> output, ref int statesUsed, int maxStates, ref bool exact)
        {
            if (!exact || mode.BasisCount > k || BitOperations.PopCount(available) < k)
                return;
            int[] workBasis = new int[16 * 16];
            int[] workPivots = new int[16];
            Array.Copy(mode.Basis, workBasis, 16 * mode.BasisCount);
            Array.Copy(mode.Pivots, workPivots, mode.BasisCount);
            int curDim = mode.BasisCount, localStates = statesUsed;
            bool localExact = exact;
            var seen = new HashSet<ulong>();

            void Visit()
            {
                if (!localExact)
                    return;
                if (++localStates > maxStates)
                {
                    localExact = false;
                    return;
                }
                ulong inside = 0;
                for (ulong it = available; it != 0; it &= it - 1)
                {
                    int idx = BitOperations.TrailingZeroCount(it);
                    if (!TryInsertRow16(mode.Edited.AsSpan(16 * idx, 16), workBasis, workPivots, ref curDim, p, commit: false))
                        inside |= 1UL << idx;
                }
                if (!seen.Add(inside))
                    return;
                if (inside == available || curDim == k)
                {
                    if (BitOperations.PopCount(inside) >= k)
                        output.Add(inside);
                    return;
                }
                for (ulong it = available & ~inside; it != 0; it &= it - 1)
                {
                    int idx = BitOperations.TrailingZeroCount(it);
                    if (!TryInsertRow16(mode.Edited.AsSpan(16 * idx, 16), workBasis, workPivots, ref curDim, p, commit: true))
                        continue;
                    Visit();
                    curDim--;
                    if (!localExact)
                        return;
                }
            }
            Visit();
            statesUsed = localStates;
            exact = localExact;
        }

        private static void TryThreeModeFlats(ModeFlat[] modes, int n, int k, int p, int maxStates,
            out List<ulong> surviving, out bool exact)
        {
            exact = true;
            int statesUsed = 0;
            var sets = new HashSet<ulong> { n == 64 ? ulong.MaxValue : (1UL << n) - 1 };
            for (int m = 0; m < 3; m++)
            {
                var next = new HashSet<ulong>();
                foreach (ulong avail in sets)
                {
                    ExtendModeFlat(modes[m], avail, k, p, next, ref statesUsed, maxStates, ref exact);
                    if (!exact)
                    {
                        surviving = [];
                        return;
                    }
                }
                sets = next;
                if (sets.Count == 0)
                {
                    surviving = [];
                    return;
                }
            }
            surviving = [.. sets];
        }

        private static bool BinomExceeds(int n, int k, int limit)
        {
            if (k < 0 || k > n)
                return false;
            k = Math.Min(k, n - k);
            long c = 1;
            for (int i = 1; i <= k; i++)
            {
                c = c * (n - k + i) / i;
                if (c > limit)
                    return true;
            }
            return false;
        }

        private static bool TryEnumerateFlatSubsets(List<ulong> flats, int k, int maxSets, out List<ulong> subsets)
        {
            foreach (ulong m in flats)
                if (BinomExceeds(BitOperations.PopCount(m), k, maxSets))
                {
                    subsets = [];
                    return false;
                }
            var seen = new HashSet<ulong>();
            bool overflow = false;
            void Recurse(ulong pool, ulong cur, int need)
            {
                if (overflow)
                    return;
                if (need == 0)
                {
                    if (seen.Add(cur) && seen.Count > maxSets)
                        overflow = true;
                    return;
                }
                while (BitOperations.PopCount(pool) >= need)
                {
                    ulong bit = pool & (~pool + 1);
                    pool ^= bit;
                    Recurse(pool, cur | bit, need - 1);
                    if (overflow)
                        return;
                }
            }
            foreach (ulong m in flats)
            {
                Recurse(m, 0, k);
                if (overflow)
                {
                    subsets = [];
                    return false;
                }
            }
            subsets = [.. seen];
            return true;
        }

        // Universal local lower bound on single-step product replacements over F_p
        // holding untouched products fixed: combines cross-flattening deficit,
        // 216 <2, 2, 2> Winograd subproblem active-product deficits,
        // paired-span quotient co-loop/girth deficit, residual quotient rank,
        // three-orientation matrix-rank flat intersection across all three legs,
        // and exhaustive Koszul/substitution/peeling screening on small surviving families.
        private static int AnalyzeThreeModeReplacementCore(int[] x, int p, int[] res, int? precomputedCfMin,
            QuotientMode[]? quotient, int[]? residualRowTouch,
            out List<ulong>? survivingFlats, out List<ulong>? guideFlats, out SubproblemSummary sub216Out,
            int screenMaxSets, LiveDefect.Entry? cachedEntry, int maxUsefulBound = 64,
            int[]? basisInv48 = null, SubproblemSummary? precomputedSub216 = null)
        {
            survivingFlats = null;
            guideFlats = null;
            int n = x.Length / Width;
            var sub216 = precomputedSub216 ?? Evaluate216(x, p, basisInv48, res);
            sub216Out = sub216;
            if (!res.AsSpan().ContainsAnyExcept(0))
                return 0;
            int cfMin = precomputedCfMin ?? CrossFlatteningRanks(x, p, res).Min();
            int bound = Math.Max(1, (64 - cfMin + 3) / 4);
            if (sub216.DeficientBlocks > 0)
                bound = Math.Max(bound, 7 - sub216.MinActive);
            if (sub216.MaxCoLoopNeed > 0)
                bound = Math.Max(bound, sub216.MaxCoLoopNeed);
            var (ancCoreMask, ancMinDrops) = DetectPartialAncestorConstraint(x, p, basisInv48);
            if (ancMinDrops > 0)
                bound = Math.Max(bound, ancMinDrops);
            // The matrices never escape this call. Keep the smaller retained bases
            // separate so parallel and nested searches can safely reuse the scratch storage.
            var modes = new ModeFlat[3];
            bool allFullPaired;
            int[] scratch = ArrayPool<int>.Shared.Rent(256 * (2 * n + 16));
            try
            {
                allFullPaired = AnalyzeReplacementModes(x, p, res, modes, scratch, ref bound,
                    quotient, residualRowTouch);
            }
            finally
            {
                ArrayPool<int>.Shared.Return(scratch);
            }

            if (bound > maxUsefulBound)
                return bound;

            if (allFullPaired)
            {
                Array.Sort(modes, (u, v) => v.BasisCount.CompareTo(u.BasisCount));
                LiveDefect.Entry? entry = cachedEntry;
                int? errCount = null;
                bool canScreen = screenMaxSets > 0 && HasProducts(x);
                var defMasks = sub216.DeficientActiveMasks;
                var coLoopCovers = sub216.CoLoopCovers;
                while (bound < n)
                {
                    if (bound > maxUsefulBound)
                        break;
                    TryThreeModeFlats(modes, n, bound, p, maxStates: 4096, out var flats, out bool exact);
                    if (!exact)
                        break;
                    if (flats.Count > 0)
                    {
                        if (coLoopCovers is { Length: > 0 })
                            flats.RemoveAll(f => Violates216CoLoopCover(coLoopCovers, f));
                        else if (defMasks.Length > 0)
                            flats.RemoveAll(f => Violates216BlockCover(defMasks, f));
                        if (ancMinDrops > 0)
                            flats.RemoveAll(f => BitOperations.PopCount(f & ancCoreMask) < ancMinDrops);
                    }
                    if (flats.Count > 0)
                    {
                        guideFlats = flats;
                        int effectiveMaxSets = bound <= 16 ? Math.Max(screenMaxSets, 512) : screenMaxSets;
                        if (canScreen && bound <= FlatMaxProducts && TryEnumerateFlatSubsets(flats, bound, effectiveMaxSets, out var subsets))
                        {
                            errCount ??= res.Count(v => v != 0);
                            entry ??= LiveDefect.Inspect(LiveDefect.Pack(x), errCount, [], p);
                            var viable = new List<ulong>(subsets.Count);
                            foreach (ulong sub in subsets)
                            {
                                if (ancMinDrops > 0 && BitOperations.PopCount(sub & ancCoreMask) < ancMinDrops)
                                    continue;
                                if (coLoopCovers is { Length: > 0 } && Violates216CoLoopCover(coLoopCovers, sub))
                                    continue;
                                if (defMasks.Length > 0 && Violates216BlockCover(defMasks, sub))
                                    continue;
                                if (!LiveDefect.Screen(entry, p, sub, out _))
                                    viable.Add(sub);
                            }
                            // Drop sets the exact solver has settled leave here; the rest are queued for it.
                            ResolveExactFlats(x, p, viable);
                            if (viable.Count == 0)
                            {
                                bound++;
                                continue;
                            }
                            survivingFlats = viable;
                            guideFlats = viable;
                            break;
                        }
                        survivingFlats = flats;
                        break;
                    }
                    bound++;
                }
            }
            return bound;
        }

        private static bool AnalyzeReplacementModes(int[] x, int p, int[] res, ModeFlat[] modes,
            Span<int> scratch, ref int bound, QuotientMode[]? quotient, int[]? residualRowTouch)
        {
            int n = x.Length / Width;
            int inv4 = Reciprocal(4 % p, p);
            int stride = n + 16;
            Span<int> aug = scratch[..(256 * stride)];
            Span<int> quot = scratch.Slice(256 * stride, 256 * n);
            Span<int> supp = stackalloc int[4];
            Span<int> qPivCol = stackalloc int[n];
            Span<int> pivToProd = stackalloc int[n];
            bool allFullPaired = n <= 62;

            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                aug.Clear();
                quot.Clear();
                for (int t = 0; t < n; t++)
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = x[Width * t + 16 * b + j];
                        if (bj == 0)
                            continue;
                        for (int k = 0; k < 16; k++)
                        {
                            int v = bj * x[Width * t + 16 * c + k] % p;
                            aug[(16 * j + k) * stride + t] = v;
                            quot[(16 * j + k) * n + t] = v;
                        }
                    }
                for (int h = 0; h < 256; h++)
                    for (int i = 0; i < 16; i++)
                        aug[h * stride + n + i] = res[Index47(a, i, h)];

                for (int i = 0; i < 16; i++)
                {
                    int sc = 0;
                    for (int h = 0; h < 256; h++)
                        if (TargetTensor4[Index47(a, i, h)] != 0)
                            supp[sc++] = h;
                    for (int t = 0; t < n; t++)
                    {
                        int dot = (quot[supp[0] * n + t] + quot[supp[1] * n + t] + quot[supp[2] * n + t] + quot[supp[3] * n + t]) * inv4 % p;
                        if (dot == 0)
                            continue;
                        for (int q = 0; q < 4; q++)
                            quot[supp[q] * n + t] = Mod(quot[supp[q] * n + t] - dot, p);
                    }
                }

                int rkM = 0;
                for (int col = 0; col < n && rkM < 256; col++)
                {
                    int piv = rkM;
                    while (piv < 256 && aug[piv * stride + col] == 0)
                        piv++;
                    if (piv == 256)
                        continue;
                    if (piv != rkM)
                        for (int j = col; j < stride; j++)
                            (aug[rkM * stride + j], aug[piv * stride + j]) = (aug[piv * stride + j], aug[rkM * stride + j]);
                    int inv = Reciprocal(aug[rkM * stride + col], p);
                    aug[rkM * stride + col] = 1;
                    for (int j = col + 1; j < stride; j++)
                        aug[rkM * stride + j] = aug[rkM * stride + j] * inv % p;
                    for (int i = 0; i < 256; i++)
                    {
                        if (i == rkM)
                            continue;
                        int f = aug[i * stride + col];
                        if (f == 0)
                            continue;
                        aug[i * stride + col] = 0;
                        for (int j = col + 1; j < stride; j++)
                            aug[i * stride + j] = Mod(aug[i * stride + j] - f * aug[rkM * stride + j], p);
                    }
                    pivToProd[rkM++] = col;
                }

                if (residualRowTouch != null)
                {
                    for (int r = 0; r < rkM; r++)
                    {
                        int nzRhs = 0;
                        for (int i = 0; i < 16; i++)
                            if (aug[r * stride + n + i] != 0)
                                nzRhs++;
                        if (nzRhs > 0)
                            residualRowTouch[pivToProd[r]] += nzRhs;
                    }
                }

                int qa;
                if (rkM == n)
                {
                    int[] hBasis = new int[16 * 16];
                    int[] hPivots = new int[16];
                    int hCount = 0;
                    for (int row = n; row < 256 && hCount < 16; row++)
                        TryInsertRow16(aug.Slice(row * stride + n, 16), hBasis, hPivots, ref hCount, p, commit: true);
                    qa = hCount;
                    if (allFullPaired)
                    {
                        int[] edited = new int[n * 16];
                        for (int row = 0; row < n; row++)
                            for (int j = 0; j < 16; j++)
                                edited[16 * row + j] = (aug[row * stride + n + j] + x[Width * row + 16 * a + j]) % p;
                        modes[a] = new(hBasis, hPivots, hCount, edited);
                    }
                }
                else
                {
                    allFullPaired = false;
                    int rkAug = rkM;
                    for (int col = n; col < stride && rkAug < 256; col++)
                    {
                        int piv = rkAug;
                        while (piv < 256 && aug[piv * stride + col] == 0)
                            piv++;
                        if (piv == 256)
                            continue;
                        if (piv != rkAug)
                            for (int j = col; j < stride; j++)
                                (aug[rkAug * stride + j], aug[piv * stride + j]) = (aug[piv * stride + j], aug[rkAug * stride + j]);
                        int inv = Reciprocal(aug[rkAug * stride + col], p);
                        for (int j = col + 1; j < stride; j++)
                            aug[rkAug * stride + j] = aug[rkAug * stride + j] * inv % p;
                        for (int i = rkAug + 1; i < 256; i++)
                        {
                            int f = aug[i * stride + col];
                            if (f == 0)
                                continue;
                            for (int j = col + 1; j < stride; j++)
                                aug[i * stride + j] = Mod(aug[i * stride + j] - f * aug[rkAug * stride + j], p);
                        }
                        rkAug++;
                    }
                    qa = rkAug - rkM;
                }
                bound = Math.Max(bound, qa);

                int rkQ = 0;
                for (int col = 0; col < n && rkQ < 256; col++)
                {
                    int piv = rkQ;
                    while (piv < 256 && quot[piv * n + col] == 0)
                        piv++;
                    if (piv == 256)
                        continue;
                    if (piv != rkQ)
                        for (int j = col; j < n; j++)
                            (quot[rkQ * n + j], quot[piv * n + j]) = (quot[piv * n + j], quot[rkQ * n + j]);
                    int inv = Reciprocal(quot[rkQ * n + col], p);
                    quot[rkQ * n + col] = 1;
                    for (int j = col + 1; j < n; j++)
                        quot[rkQ * n + j] = quot[rkQ * n + j] * inv % p;
                    for (int i = rkQ + 1; i < 256; i++)
                    {
                        int f = quot[i * n + col];
                        if (f == 0)
                            continue;
                        quot[i * n + col] = 0;
                        for (int j = col + 1; j < n; j++)
                            quot[i * n + j] = Mod(quot[i * n + j] - f * quot[rkQ * n + j], p);
                    }
                    qPivCol[rkQ++] = col;
                }
                if (quotient != null)
                {
                    // Retain only the independent rows before the scratch matrix is reduced further.
                    int needDrop = Math.Max(0, rkQ - Math.Max(0, rkM - 16));
                    quotient[a] = new(quot[..(rkQ * n)].ToArray(), rkQ, needDrop);
                }
                int miss = Math.Max(0, 16 - (rkM - rkQ));
                bound = Math.Max(bound, miss);
                if (rkM == n && miss > 0)
                {
                    for (int r = rkQ - 1; r > 0; r--)
                    {
                        int pc = qPivCol[r];
                        for (int i = 0; i < r; i++)
                        {
                            int f = quot[i * n + pc];
                            if (f == 0)
                                continue;
                            quot[i * n + pc] = 0;
                            for (int j = pc + 1; j < n; j++)
                                quot[i * n + j] = Mod(quot[i * n + j] - f * quot[r * n + j], p);
                        }
                    }
                    int coLoops = 0;
                    for (int r = 0; r < rkQ; r++)
                    {
                        int weight = 0;
                        for (int j = 0; j < n; j++)
                            if (quot[r * n + j] != 0)
                                weight++;
                        if (weight == 1)
                            coLoops++;
                    }
                    if (coLoops < miss)
                        bound = Math.Max(bound, miss + 1);
                }
            }

            return allFullPaired;
        }

        internal static int MinReplacementBound(int[] x, int p, int[]? residual = null, int? precomputedCfMin = null,
            int[]? basisInv48 = null) =>
            AnalyzeThreeModeReplacementCore(x, p, residual ?? FieldResidual(x, p), precomputedCfMin, null, null,
                out _, out _, out _, screenMaxSets: 256, cachedEntry: null, basisInv48: basisInv48);

        internal static int MinReplacementBoundBounded(int[] x, int p, int[] residual, int precomputedCfMin, int maxUsefulBound,
            int[]? basisInv48 = null, SubproblemSummary? precomputedSub216 = null) =>
            AnalyzeThreeModeReplacementCore(x, p, residual, precomputedCfMin, null, null,
                out _, out _, out _, screenMaxSets: 256, cachedEntry: null, maxUsefulBound: maxUsefulBound,
                basisInv48: basisInv48, precomputedSub216: precomputedSub216);
    }
}
