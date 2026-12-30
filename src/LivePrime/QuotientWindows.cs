using System.Numerics;
using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        internal readonly record struct QuotientMode(int[] Rows, int Rank, int NeedDrop)
        {
            internal static readonly QuotientMode Empty = new([], 0, 0);
        }

        internal sealed record QuotientProfile(
            ulong ContentHash,
            ulong BasisHash,
            int P,
            int N,
            int[] Factors,
            int[] Residual,
            int[] ErrorCells,
            int[] Touch,
            int[] ResidualRowTouch,
            QuotientMode[] Modes,
            int ThreeModeBound,
            List<ulong>? SurvivingFlats,
            List<ulong>? GuideFlats,
            SubproblemSummary Sub216,
            ulong AncestorCoreMask,
            int AncestorMinDrops,
            int MinCrossRank = 0)
        {
            internal int CrossErrorFloor => MinCrossRank > 0 ? 64 - MinCrossRank : 0;
        }

        private static readonly ConditionalWeakTable<int[], QuotientProfile> ArrayQuotientProfiles = new();
        private static readonly ConditionalWeakTable<LiveDefect.Entry, QuotientProfile> EntryQuotientProfiles = new();

        private static ulong HashFactors(ReadOnlySpan<int> x, int p)
        {
            ulong h = 14695981039346656037UL ^ (ulong)p;
            for (int i = 0; i < x.Length; i++)
                h = unchecked((h ^ (ulong)(uint)x[i]) * 1099511628211UL);
            return h;
        }

        private static ulong ComputeBasisHash(int[]? basisInv48, int p) =>
            basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48) ? HashFactors(basisInv48, p) : 0UL;

        internal static QuotientProfile GetQuotientProfile(int[]? x, int[]? residual, int p,
            LiveDefect.Entry? cachedEntry = null, int[]? basisInv48 = null)
        {
            ulong basisHash = ComputeBasisHash(basisInv48, p);
            if (cachedEntry != null)
            {
                if (EntryQuotientProfiles.TryGetValue(cachedEntry, out var cachedProf) &&
                    cachedProf.P == p && cachedProf.BasisHash == basisHash)
                    return cachedProf;
                int[] xf = Array.ConvertAll(cachedEntry.Factors, b => (int)b);
                int[] res = FieldResidual(xf, p);
                var builtEntry = BuildQuotientProfile(xf, res, p, HashFactors(xf, p), basisHash, cachedEntry, basisInv48);
                EntryQuotientProfiles.AddOrUpdate(cachedEntry, builtEntry);
                return builtEntry;
            }
            ArgumentNullException.ThrowIfNull(x);
            ulong hash = HashFactors(x, p);
            if (ArrayQuotientProfiles.TryGetValue(x, out var existing) &&
                existing.ContentHash == hash && existing.BasisHash == basisHash && existing.P == p)
                return existing;
            int[] r = residual ?? FieldResidual(x, p);
            var built = BuildQuotientProfile(x.ToArray(), r, p, hash, basisHash, null, basisInv48);
            ArrayQuotientProfiles.AddOrUpdate(x, built);
            return built;
        }

        private static QuotientProfile BuildQuotientProfile(int[] x, int[] residual, int p, ulong hash, ulong basisHash,
            LiveDefect.Entry? cachedEntry, int[]? basisInv48)
        {
            int n = x.Length / Width;
            int[] touch = new int[n];
            int[] residualRowTouch = new int[n];
            var errCells = new List<int>(64);
            for (int u = 0; u < 4096; u++)
            {
                if (residual[u] == 0)
                    continue;
                errCells.Add(u);
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                for (int t = 0; t < n; t++)
                {
                    int m = (x[Width * t + u0] != 0 ? 1 : 0) +
                        (x[Width * t + 16 + u1] != 0 ? 1 : 0) +
                        (x[Width * t + 32 + u2] != 0 ? 1 : 0);
                    if (m >= 2)
                        touch[t] += m == 3 ? 3 : 1;
                }
            }
            int minCrossRank = CrossFlatteningRanks(x, p, residual).Min();
            QuotientMode[] modes = [QuotientMode.Empty, QuotientMode.Empty, QuotientMode.Empty];
            int threeModeBound = AnalyzeThreeModeReplacementCore(x, p, residual, minCrossRank, modes,
                residualRowTouch, out var survivingFlats, out var guideFlats, out var sub216,
                screenMaxSets: 256, cachedEntry: cachedEntry, basisInv48: basisInv48);
            var (ancMask, ancDrops) = DetectPartialAncestorConstraint(x, p, basisInv48);
            return new(hash, basisHash, p, n, x, residual, [.. errCells], touch, residualRowTouch, modes,
                threeModeBound, survivingFlats, guideFlats, sub216, ancMask, ancDrops, minCrossRank);
        }

        // Select a replacement window S combining 3-orientation matrix-rank flats,
        // 3-mode paired-span quotient cocircuits (M_a mod T_a), and residual projections.
        internal static int[] SelectQuotientWindow(int[] x, int[] residual, int p, int desiredWidth, Random rng, out int coverBound) =>
            SelectQuotientWindowCore(GetQuotientProfile(x, residual, p, null), p, desiredWidth, rng, out coverBound, diversify: false);

        internal static int[] SelectQuotientWindowCore(QuotientProfile prof, int p, int desiredWidth, Random rng,
            out int coverBound, bool diversify)
        {
            int n = prof.N;
            int width = Math.Clamp(desiredWidth, 1, n);
            int[] touch = prof.Touch;
            int[] residualRowTouch = prof.ResidualRowTouch;
            int[] x = prof.Factors;
            int[] errCells = prof.ErrorCells;

            Span<int> focusTouch = stackalloc int[n];
            focusTouch.Clear();
            if (errCells.Length > 0)
            {
                int picks = Math.Min(2, errCells.Length);
                for (int q = 0; q < picks; q++)
                {
                    int u = errCells[rng.Next(errCells.Length)];
                    int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                    for (int t = 0; t < n; t++)
                    {
                        int m = (x[Width * t + u0] != 0 ? 1 : 0) +
                            (x[Width * t + 16 + u1] != 0 ? 1 : 0) +
                            (x[Width * t + 32 + u2] != 0 ? 1 : 0);
                        if (m >= 2)
                            focusTouch[t] += m == 3 ? 6 : 2;
                    }
                }
            }

            int maxPermBase = 4;
            for (int t = 0; t < n; t++)
                maxPermBase = Math.Max(maxPermBase, 2 * residualRowTouch[t] + touch[t]);

            ulong bestCover = 0;
            int bestCoverSize = n + 1;
            int minCoverSeen = n + 1;
            var modes = prof.Modes;
            int maxRkQ = Math.Max(modes[0].Rank, Math.Max(modes[1].Rank, modes[2].Rank));
            int size = maxRkQ * n;
            Span<int> work = size <= 4096 ? stackalloc int[size] : new int[size];
            Span<int> perm = stackalloc int[n];
            Span<int> permKeys = stackalloc int[n];
            Span<ulong> cocircuits = stackalloc ulong[maxRkQ];
            Span<bool> usedRow = stackalloc bool[maxRkQ];
            Span<int> modeOrder = [0, 1, 2];
            // Preserve the three-comparison sort order on ties. The shuffled windows
            // consume random numbers in this order when replaying a checkpoint.
            for (int i = 0; i < 2; i++)
                for (int j = i + 1; j < 3; j++)
                    if (modes[modeOrder[j]].NeedDrop > modes[modeOrder[i]].NeedDrop)
                        (modeOrder[i], modeOrder[j]) = (modeOrder[j], modeOrder[i]);
            if (modes[modeOrder[0]].NeedDrop == modes[modeOrder[1]].NeedDrop && rng.Next(2) == 0)
                (modeOrder[0], modeOrder[1]) = (modeOrder[1], modeOrder[0]);

            for (int trial = 0; trial < 2; trial++)
            {
                for (int t = 0; t < n; t++)
                    perm[t] = t;
                if (trial == 1 && diversify)
                {
                    rng.Shuffle(perm);
                }
                else
                {
                    int permJitter = trial == 0
                        ? Math.Max(8, maxPermBase / 3 + 1)
                        : Math.Max(18, (maxPermBase * 2) / 3 + 6);
                    for (int t = 0; t < n; t++)
                        permKeys[t] = 2 * residualRowTouch[t] + touch[t] + focusTouch[t] + rng.Next(permJitter);
                    for (int i = 1; i < n; i++)
                    {
                        int pt = perm[i], kt = permKeys[pt], j = i - 1;
                        while (j >= 0 && permKeys[perm[j]] > kt)
                        {
                            perm[j + 1] = perm[j];
                            j--;
                        }
                        perm[j + 1] = pt;
                    }
                }

                ulong cover = 0;
                foreach (int a in modeOrder)
                {
                    var (qm, rowsA, drop) = modes[a];
                    if (drop == 0 || rowsA == 0)
                        continue;
                    for (int h = 0; h < rowsA; h++)
                        for (int col = 0; col < n; col++)
                            work[h * n + col] = qm[h * n + perm[col]];

                    int rk = 0;
                    for (int col = 0; col < n && rk < rowsA; col++)
                    {
                        int piv = rk;
                        while (piv < rowsA && work[piv * n + col] == 0)
                            piv++;
                        if (piv == rowsA)
                            continue;
                        if (piv != rk)
                            for (int j = col; j < n; j++)
                                (work[rk * n + j], work[piv * n + j]) = (work[piv * n + j], work[rk * n + j]);
                        int inv = Reciprocal(work[rk * n + col], p);
                        work[rk * n + col] = 1;
                        for (int j = col + 1; j < n; j++)
                            work[rk * n + j] = work[rk * n + j] * inv % p;
                        for (int i = 0; i < rowsA; i++)
                        {
                            if (i == rk || work[i * n + col] == 0)
                                continue;
                            int f = work[i * n + col];
                            work[i * n + col] = 0;
                            for (int j = col + 1; j < n; j++)
                                work[i * n + j] = Mod(work[i * n + j] - f * work[rk * n + j], p);
                        }
                        rk++;
                    }

                    usedRow[..rk].Clear();
                    for (int r = 0; r < rk; r++)
                    {
                        ulong mask = 0;
                        for (int col = 0; col < n; col++)
                            if (work[r * n + col] != 0)
                                mask |= 1UL << perm[col];
                        cocircuits[r] = mask;
                    }

                    int rowJitter = Math.Max(16, maxPermBase / 2 + 1);
                    for (int step = 0; step < drop && step < rk; step++)
                    {
                        int bestRow = -1, bestAdd = int.MaxValue, bestWeight = int.MinValue;
                        for (int r = 0; r < rk; r++)
                        {
                            if (usedRow[r])
                                continue;
                            int add = BitOperations.PopCount(cocircuits[r] & ~cover);
                            int w = rng.Next(rowJitter);
                            for (ulong bits = cocircuits[r]; bits != 0; bits &= bits - 1)
                            {
                                int t = BitOperations.TrailingZeroCount(bits);
                                w += 4 * residualRowTouch[t] + touch[t] + focusTouch[t];
                            }
                            if (add < bestAdd || (add == bestAdd && w > bestWeight))
                            {
                                bestAdd = add;
                                bestWeight = w;
                                bestRow = r;
                            }
                        }
                        if (bestRow < 0)
                            break;
                        usedRow[bestRow] = true;
                        cover |= cocircuits[bestRow];
                    }
                }

                int sz = BitOperations.PopCount(cover);
                if (sz < minCoverSeen)
                    minCoverSeen = sz;
                if (sz < bestCoverSize || (sz <= bestCoverSize + 1 && rng.Next(2) == 0))
                {
                    bestCoverSize = sz;
                    bestCover = cover;
                }
            }

            coverBound = Math.Max(minCoverSeen <= n ? minCoverSeen : 0,
                Math.Max(prof.ThreeModeBound, prof.AncestorMinDrops));
            var flatSource = prof.SurvivingFlats is { Count: > 0 } ? prof.SurvivingFlats : prof.GuideFlats;
            ulong flatMask = flatSource is { Count: > 0 } ? flatSource[rng.Next(flatSource.Count)] : 0UL;
            ulong donorBonusMask = prof.Sub216.DeficientBlocks > 0
                ? (prof.Sub216.WorstTwoLegDonors | prof.Sub216.WorstOneLegDonors)
                : 0UL;
            Span<int> hScores = stackalloc int[n];
            int maxH = 32;
            for (int t = 0; t < n; t++)
            {
                int hs = 48 * residualRowTouch[t] + 4 * touch[t] + 12 * focusTouch[t] +
                    (((donorBonusMask >> t) & 1UL) != 0 ? 96 : 0);
                hScores[t] = hs;
                if (hs > maxH)
                    maxH = hs;
            }
            int jitterSpan = diversify ? Math.Max(220, maxH + 64) : Math.Max(112, (maxH * 3) / 4 + 24);
            int coverBonus = diversify ? maxH / 2 + 128 : 1_000_000;
            int[] candidates = new int[n];
            Span<int> totalKeys = stackalloc int[n];
            for (int t = 0; t < n; t++)
            {
                candidates[t] = t;
                totalKeys[t] = ((flatMask & (1UL << t)) != 0 ? 2_000_000 : 0) +
                    ((bestCover & (1UL << t)) != 0 ? coverBonus : 0) +
                    hScores[t] + rng.Next(jitterSpan);
            }
            for (int i = 1; i < n; i++)
            {
                int ct = candidates[i], kt = totalKeys[ct], j = i - 1;
                while (j >= 0 && totalKeys[candidates[j]] < kt)
                {
                    candidates[j + 1] = candidates[j];
                    j--;
                }
                candidates[j + 1] = ct;
            }

            // Guarantee exact-closure windows cover both the worst <2, 2, 2> outside-donor deficit
            // and Theorem 4's minimum core-drop requirement when width permits.
            if (!diversify)
            {
                ulong winMask = 0;
                for (int i = 0; i < width; i++)
                    winMask |= 1UL << candidates[i];
                if (prof.Sub216.DeficientBlocks > 0)
                {
                    ulong worstA = prof.Sub216.WorstActiveMask;
                    int needOut = Math.Min(width, Math.Max(0, 7 - BitOperations.PopCount(worstA)));
                    int haveOut = BitOperations.PopCount(winMask & ~worstA);
                    for (int outIdx = width; haveOut < needOut && outIdx < n; outIdx++)
                    {
                        int addT = candidates[outIdx];
                        if (((worstA >> addT) & 1UL) != 0)
                            continue;
                        for (int inIdx = width - 1; inIdx >= 0; inIdx--)
                        {
                            int dropT = candidates[inIdx];
                            if (((worstA >> dropT) & 1UL) == 0)
                                continue;
                            (candidates[inIdx], candidates[outIdx]) = (candidates[outIdx], candidates[inIdx]);
                            winMask = (winMask & ~(1UL << dropT)) | (1UL << addT);
                            haveOut++;
                            break;
                        }
                    }
                }
                if (prof.AncestorMinDrops > 0 && width >= prof.AncestorMinDrops)
                {
                    ulong core = prof.AncestorCoreMask;
                    int haveCore = BitOperations.PopCount(winMask & core);
                    for (int outIdx = width; haveCore < prof.AncestorMinDrops && outIdx < n; outIdx++)
                    {
                        int addT = candidates[outIdx];
                        if (((core >> addT) & 1UL) == 0)
                            continue;
                        for (int inIdx = width - 1; inIdx >= 0; inIdx--)
                        {
                            int dropT = candidates[inIdx];
                            if (((core >> dropT) & 1UL) != 0)
                                continue;
                            (candidates[inIdx], candidates[outIdx]) = (candidates[outIdx], candidates[inIdx]);
                            winMask = (winMask & ~(1UL << dropT)) | (1UL << addT);
                            haveCore++;
                            break;
                        }
                    }
                }
            }
            return candidates[..width];
        }
    }
}
