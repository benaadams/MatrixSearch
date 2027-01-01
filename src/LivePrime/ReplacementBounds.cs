using System.Buffers;
using System.Diagnostics;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private readonly record struct ModeFlat(int[] Basis, int[] Pivots, int BasisCount, int[] Edited, byte[]? BasisBytes = null, byte[]? EditedBytes = null);

        // Precomputed 4 nonzero fibre indices of TargetTensor4 for each (axis, i) pair.
        private static readonly byte[] TargetSupport4 = BuildTargetSupport4();

        private static byte[] BuildTargetSupport4()
        {
            byte[] table = new byte[3 * 16 * 4];
            for (int a = 0; a < 3; a++)
            {
                for (int i = 0; i < 16; i++)
                {
                    int off = (a * 16 + i) * 4;
                    int sc = 0;
                    for (int h = 0; h < 256; h++)
                        if (TargetTensor4[Index47(a, i, h)] != 0)
                            table[off + sc++] = (byte)h;
                }
            }
            return table;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool TryInsertRow16Bytes(ReadOnlySpan<byte> vec, Span<byte> basis, Span<int> pivots,
            ref int count, PrimeFieldSimd.SmallModTable tbl, bool commit)
        {
            if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
            {
                var v = Vector128.Create<byte>(vec);
                if (v == Vector128<byte>.Zero)
                    return false;
                var mod128 = tbl.Mod128;
                var negLut128 = tbl.NegMulLut128;
                for (int r = 0; r < count; r++)
                {
                    int f = v.GetElement(pivots[r]);
                    if (f == 0)
                        continue;
                    var sum = v + PrimeFieldSimd.ShuffleBytes16(negLut128[f], Vector128.Create<byte>(basis.Slice(r << 4, 16)));
                    v = Vector128.Min(sum, sum - mod128);
                }
                uint nz = (~Vector128.Equals(v, Vector128<byte>.Zero).ExtractMostSignificantBits()) & 0xFFFFu;
                if (nz == 0)
                    return false;
                if (!commit)
                    return true;
                int pivCol = BitOperations.TrailingZeroCount(nz);
                int scale = tbl.Inv[v.GetElement(pivCol)];
                if (scale != 1)
                    v = PrimeFieldSimd.ShuffleBytes16(tbl.MulLut128[scale], v);
                v.CopyTo(basis.Slice(count << 4, 16));
                pivots[count++] = pivCol;
                return true;
            }

            InlineBuf16<byte> wBuf = default;
            Span<byte> w = wBuf;
            vec.CopyTo(w);
            int p = tbl.P;
            byte[] mulMod = tbl.MulMod;
            byte[] neg = tbl.Neg;
            for (int r = 0; r < count; r++)
            {
                int f = w[pivots[r]];
                if (f == 0)
                    continue;
                int nfRow = neg[f] << 4;
                int bOff = r << 4;
                for (int c = 0; c < 16; c++)
                {
                    int val = w[c] + mulMod[nfRow | basis[bOff + c]];
                    if (val >= p)
                        val -= p;
                    w[c] = (byte)val;
                }
            }
            for (int c = 0; c < 16; c++)
            {
                if (w[c] == 0)
                    continue;
                if (!commit)
                    return true;
                int invRow = tbl.Inv[w[c]] << 4;
                int dst = count << 4;
                for (int j = 0; j < 16; j++)
                    basis[dst + j] = mulMod[invRow | w[j]];
                pivots[count++] = c;
                return true;
            }
            return false;
        }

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
            if (mode.BasisBytes is { } basisB && mode.EditedBytes is { } editedB &&
                PrimeFieldSimd.IsSmallPrime(p))
            {
                ExtendModeFlatSmall(basisB, mode.Pivots, mode.BasisCount, editedB, available, k,
                    PrimeFieldSimd.GetSmallTable(p), output, ref statesUsed, maxStates, ref exact);
                return;
            }
            int[] workBasis = ArrayPool<int>.Shared.Rent(16 * 16);
            int[] workPivots = ArrayPool<int>.Shared.Rent(16);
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
            ArrayPool<int>.Shared.Return(workPivots);
            ArrayPool<int>.Shared.Return(workBasis);
            statesUsed = localStates;
            exact = localExact;
        }

        [SkipLocalsInit]
        private static void ExtendModeFlatSmall(byte[] basisSrc, int[] pivotsSrc, int basisCount, byte[] editedBytes,
            ulong available, int k, PrimeFieldSimd.SmallModTable tbl,
            HashSet<ulong> output, ref int statesUsed, int maxStates, ref bool exact)
        {
            byte[] workBasis = ArrayPool<byte>.Shared.Rent(16 * 16);
            int[] workPivots = ArrayPool<int>.Shared.Rent(16);
            Array.Copy(basisSrc, workBasis, 16 * basisCount);
            Array.Copy(pivotsSrc, workPivots, basisCount);
            int curDim = basisCount, localStates = statesUsed;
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
                    if (!TryInsertRow16Bytes(editedBytes.AsSpan(idx << 4, 16), workBasis, workPivots, ref curDim, tbl, commit: false))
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
                    if (!TryInsertRow16Bytes(editedBytes.AsSpan(idx << 4, 16), workBasis, workPivots, ref curDim, tbl, commit: true))
                        continue;
                    Visit();
                    curDim--;
                    if (!localExact)
                        return;
                }
            }
            Visit();
            ArrayPool<int>.Shared.Return(workPivots);
            ArrayPool<byte>.Shared.Return(workBasis);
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
            int[]? basisInv48 = null, SubproblemSummary? precomputedSub216 = null,
            long? flatBudgetStartTimestamp = null, double? flatInlineBudgetMs = null) =>
            AnalyzeThreeModeReplacementCore(x, p, res, precomputedCfMin, quotient, residualRowTouch,
                out survivingFlats, out guideFlats, out sub216Out, out _,
                screenMaxSets, cachedEntry, maxUsefulBound, basisInv48, precomputedSub216,
                flatBudgetStartTimestamp, flatInlineBudgetMs);

        private static int AnalyzeThreeModeReplacementCore(int[] x, int p, int[] res, int? precomputedCfMin,
            QuotientMode[]? quotient, int[]? residualRowTouch,
            out List<ulong>? survivingFlats, out List<ulong>? guideFlats, out SubproblemSummary sub216Out,
            out bool anyUnsettled,
            int screenMaxSets, LiveDefect.Entry? cachedEntry, int maxUsefulBound = 64,
            int[]? basisInv48 = null, SubproblemSummary? precomputedSub216 = null,
            long? flatBudgetStartTimestamp = null, double? flatInlineBudgetMs = null)
        {
            survivingFlats = null;
            guideFlats = null;
            anyUnsettled = false;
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
            if (PrimeFieldSimd.IsSmallOddPrime(p) && n + 16 <= 64 &&
                PrimeFieldSimd.AllInCanonicalRange(x, p) && PrimeFieldSimd.AllInCanonicalRange(res, p))
            {
                allFullPaired = AnalyzeReplacementModesSmall(x, PrimeFieldSimd.GetSmallTable(p), res, modes,
                    ref bound, quotient, residualRowTouch);
            }
            else
            {
                int[] scratch = ArrayPool<int>.Shared.Rent(256 * (2 * n + 16));
                allFullPaired = AnalyzeReplacementModes(x, p, res, modes, scratch, ref bound,
                    quotient, residualRowTouch);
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
                long? sharedFlatStart = flatBudgetStartTimestamp ?? (flatInlineBudgetMs.HasValue ? Stopwatch.GetTimestamp() : null);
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
                        int effectiveMaxSets = bound <= 16 && screenMaxSets >= 256 ? Math.Max(screenMaxSets, 512) : screenMaxSets;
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
                            ResolveExactFlats(x, p, viable, out bool stepUnsettled, sharedFlatStart, flatInlineBudgetMs);
                            if (viable.Count == 0)
                            {
                                bound++;
                                continue;
                            }
                            anyUnsettled = stepUnsettled;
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

        // Fast SIMD byte path for AnalyzeReplacementModes on odd primes 3 <= p <= 13 and n + 16 <= 64:
        // both the 256x64 augmented matrix and 256x64 quotient matrix fit in 32 KB (one Vector512<byte> per row),
        // eliminating ~1.6M scalar divisions per call.
        [SkipLocalsInit]
        private static bool AnalyzeReplacementModesSmall(int[] x, PrimeFieldSimd.SmallModTable tbl, int[] res,
            ModeFlat[] modes, ref int bound, QuotientMode[]? quotient, int[]? residualRowTouch)
        {
            int p = tbl.P;
            int n = x.Length / Width;
            int stride = n + 16;
            int inv4 = tbl.Inv[4 % p];
            byte[] mulMod = tbl.MulMod;
            byte[] modP = tbl.ModP;
            byte[] neg = tbl.Neg;
            byte[] inv = tbl.Inv;
            int rowLenAug = (stride + 15) & ~15;
            if (rowLenAug > 64)
                rowLenAug = 64;
            int rowLenQ = (n + 15) & ~15;
            if (rowLenQ > 64)
                rowLenQ = 64;

            byte[] augArr = ArrayPool<byte>.Shared.Rent(256 * 64);
            byte[] quotArr = ArrayPool<byte>.Shared.Rent(256 * 64);
            Span<byte> aug = augArr.AsSpan(0, 256 * 64);
            Span<byte> quot = quotArr.AsSpan(0, 256 * 64);
            InlineBuf64<int> qPivCol = default;
            InlineBuf64<int> pivToProd = default;
            ReadOnlySpan<int> xSpan = x;
            bool allFullPaired = n <= 62;

            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                aug.Clear();
                quot.Clear();
                for (int t = 0; t < n; t++)
                {
                    var left = xSpan.Slice(Width * t + (b << 4), 16);
                    var right = xSpan.Slice(Width * t + (c << 4), 16);
                    uint maskB = PrimeFieldSimd.NonZeroMask16(left);
                    if (maskB == 0)
                        continue;
                    uint maskC = PrimeFieldSimd.NonZeroMask16(right);
                    if (maskC == 0)
                        continue;
                    for (uint mb = maskB; mb != 0; mb &= mb - 1)
                    {
                        int j = BitOperations.TrailingZeroCount(mb);
                        int bRow = left[j] << 4;
                        int jBase = j << 4;
                        for (uint mc = maskC; mc != 0; mc &= mc - 1)
                        {
                            int k = BitOperations.TrailingZeroCount(mc);
                            byte v = mulMod[bRow | right[k]];
                            int rowOff = (jBase | k) << 6;
                            aug[rowOff + t] = v;
                            quot[rowOff + t] = v;
                        }
                    }
                }

                int shiftA = 8 - 4 * a;
                int shiftB = 8 - 4 * b;
                int shiftC = 8 - 4 * c;
                for (int h = 0; h < 256; h++)
                {
                    int rowOff = (h << 6) + n;
                    int pairOff = ((h >> 4) << shiftB) | ((h & 15) << shiftC);
                    for (int i = 0; i < 16; i++)
                        aug[rowOff + i] = (byte)res[(i << shiftA) | pairOff];
                }

                int inv4Row = inv4 << 4;
                int suppAxisBase = a * 64;
                for (int i = 0; i < 16; i++)
                {
                    int sOff = suppAxisBase + (i << 2);
                    int r0 = TargetSupport4[sOff] << 6;
                    int r1 = TargetSupport4[sOff + 1] << 6;
                    int r2 = TargetSupport4[sOff + 2] << 6;
                    int r3 = TargetSupport4[sOff + 3] << 6;
                    for (int t = 0; t < n; t++)
                    {
                        int sum4 = quot[r0 + t] + quot[r1 + t] + quot[r2 + t] + quot[r3 + t];
                        int dot = mulMod[inv4Row | modP[sum4]];
                        if (dot == 0)
                            continue;
                        int nDot = neg[dot];
                        quot[r0 + t] = modP[quot[r0 + t] + nDot];
                        quot[r1 + t] = modP[quot[r1 + t] + nDot];
                        quot[r2 + t] = modP[quot[r2 + t] + nDot];
                        quot[r3 + t] = modP[quot[r3 + t] + nDot];
                    }
                }

                int rkM = GaussJordanBytes64(aug, n, rowLenAug, tbl, pivToProd);

                if (residualRowTouch != null)
                {
                    for (int r = 0; r < rkM; r++)
                    {
                        int rOff = (r << 6) + n;
                        int nzRhs = 0;
                        for (int i = 0; i < 16; i++)
                            if (aug[rOff + i] != 0)
                                nzRhs++;
                        if (nzRhs > 0)
                            residualRowTouch[pivToProd[r]] += nzRhs;
                    }
                }

                int qa;
                if (rkM == n)
                {
                    byte[] hBasisB = new byte[16 * 16];
                    int[] hPivots = new int[16];
                    int hCount = 0;
                    for (int row = n; row < 256 && hCount < 16; row++)
                        TryInsertRow16Bytes(aug.Slice((row << 6) + n, 16), hBasisB, hPivots, ref hCount, tbl, commit: true);
                    qa = hCount;
                    if (allFullPaired)
                    {
                        byte[] editedB = new byte[n * 16];
                        for (int row = 0; row < n; row++)
                        {
                            int srcOff = (row << 6) + n;
                            int xOff = Width * row + (a << 4);
                            int dstOff = row << 4;
                            for (int j = 0; j < 16; j++)
                                editedB[dstOff + j] = modP[aug[srcOff + j] + x[xOff + j]];
                        }
                        modes[a] = new([], hPivots, hCount, [], hBasisB, editedB);
                    }
                }
                else
                {
                    allFullPaired = false;
                    int rkAug = ForwardElimBytes64(aug, rkM, n, stride, rowLenAug, tbl);
                    qa = rkAug - rkM;
                }
                bound = Math.Max(bound, qa);

                int rkQ = ForwardElimRecordBytes64(quot, n, rowLenQ, tbl, qPivCol);
                if (quotient != null)
                {
                    int needDrop = Math.Max(0, rkQ - Math.Max(0, rkM - 16));
                    int[] qRows = GC.AllocateUninitializedArray<int>(rkQ * n);
                    for (int r = 0; r < rkQ; r++)
                    {
                        int srcOff = r << 6;
                        int dstOff = r * n;
                        for (int j = 0; j < n; j++)
                            qRows[dstOff + j] = quot[srcOff + j];
                    }
                    quotient[a] = new(qRows, rkQ, needDrop);
                }
                int miss = Math.Max(0, 16 - (rkM - rkQ));
                bound = Math.Max(bound, miss);
                if (rkM == n && miss > 0)
                {
                    BackSubBytes64(quot, rkQ, rowLenQ, tbl, qPivCol);
                    int coLoops = 0;
                    for (int r = 0; r < rkQ; r++)
                    {
                        int rOff = r << 6;
                        int weight = 0;
                        for (int j = 0; j < n; j++)
                            if (quot[rOff + j] != 0)
                                weight++;
                        if (weight == 1)
                            coLoops++;
                    }
                    if (coLoops < miss)
                        bound = Math.Max(bound, miss + 1);
                }
            }

            ArrayPool<byte>.Shared.Return(quotArr);
            ArrayPool<byte>.Shared.Return(augArr);
            return allFullPaired;
        }

        private static int GaussJordanBytes64(Span<byte> matrix, int columns, int rowLen,
            PrimeFieldSimd.SmallModTable tbl, Span<int> pivToProd)
        {
            byte[] inv = tbl.Inv;
            if (Avx512BW.IsSupported)
            {
                var mod512 = tbl.Mod512;
                var mulLut512 = tbl.MulLut512;
                var negLut512 = tbl.NegMulLut512;
                var vMat = MemoryMarshal.Cast<byte, Vector512<byte>>(matrix)[..256];
                int rank = 0;
                for (int col = 0; col < columns && rank < 256; col++)
                {
                    int piv = rank;
                    while (piv < 256 && matrix[(piv << 6) + col] == 0)
                        piv++;
                    if (piv == 256)
                        continue;

                    int pv = matrix[(piv << 6) + col];
                    var vRk = vMat[piv];
                    if (piv != rank)
                        vMat[piv] = vMat[rank];
                    int scale = inv[pv];
                    if (scale != 1)
                        vRk = Avx512BW.Shuffle(mulLut512[scale], vRk);
                    vMat[rank] = vRk;

                    for (int i = 0; i < 256; i++)
                    {
                        if (i == rank)
                            continue;
                        int f = matrix[(i << 6) + col];
                        if (f == 0)
                            continue;
                        var sum = vMat[i] + Avx512BW.Shuffle(negLut512[f], vRk);
                        vMat[i] = Vector512.Min(sum, sum - mod512);
                    }
                    pivToProd[rank++] = col;
                }
                return rank;
            }

            byte[] neg = tbl.Neg;
            int rk = 0;
            for (int col = 0; col < columns && rk < 256; col++)
            {
                int piv = rk;
                while (piv < 256 && matrix[(piv << 6) + col] == 0)
                    piv++;
                if (piv == 256)
                    continue;
                var rkSpan = matrix.Slice(rk << 6, 64);
                if (piv != rk)
                    SwapRow64(ref MemoryMarshal.GetReference(rkSpan), ref MemoryMarshal.GetReference(matrix.Slice(piv << 6, 64)));
                int scale = inv[rkSpan[col]];
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref MemoryMarshal.GetReference(rkSpan), rowLen, scale, tbl);
                for (int i = 0; i < 256; i++)
                {
                    if (i == rk)
                        continue;
                    var iSpan = matrix.Slice(i << 6, 64);
                    int f = iSpan[col];
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref MemoryMarshal.GetReference(iSpan), ref MemoryMarshal.GetReference(rkSpan), rowLen, neg[f], tbl);
                }
                pivToProd[rk++] = col;
            }
            return rk;
        }

        private static int ForwardElimBytes64(Span<byte> matrix, int startRank, int startCol, int endCol,
            int rowLen, PrimeFieldSimd.SmallModTable tbl)
        {
            byte[] inv = tbl.Inv;
            if (Avx512BW.IsSupported)
            {
                var mod512 = tbl.Mod512;
                var mulLut512 = tbl.MulLut512;
                var negLut512 = tbl.NegMulLut512;
                var vMat = MemoryMarshal.Cast<byte, Vector512<byte>>(matrix)[..256];
                int rank = startRank;
                for (int col = startCol; col < endCol && rank < 256; col++)
                {
                    int piv = rank;
                    while (piv < 256 && matrix[(piv << 6) + col] == 0)
                        piv++;
                    if (piv == 256)
                        continue;
                    int pv = matrix[(piv << 6) + col];
                    var vRk = vMat[piv];
                    if (piv != rank)
                        vMat[piv] = vMat[rank];
                    int scale = inv[pv];
                    if (scale != 1)
                        vRk = Avx512BW.Shuffle(mulLut512[scale], vRk);
                    vMat[rank] = vRk;
                    for (int i = rank + 1; i < 256; i++)
                    {
                        int f = matrix[(i << 6) + col];
                        if (f == 0)
                            continue;
                        var sum = vMat[i] + Avx512BW.Shuffle(negLut512[f], vRk);
                        vMat[i] = Vector512.Min(sum, sum - mod512);
                    }
                    rank++;
                }
                return rank;
            }

            byte[] neg = tbl.Neg;
            int rk = startRank;
            for (int col = startCol; col < endCol && rk < 256; col++)
            {
                int piv = rk;
                while (piv < 256 && matrix[(piv << 6) + col] == 0)
                    piv++;
                if (piv == 256)
                    continue;
                var rkSpan = matrix.Slice(rk << 6, 64);
                if (piv != rk)
                    SwapRow64(ref MemoryMarshal.GetReference(rkSpan), ref MemoryMarshal.GetReference(matrix.Slice(piv << 6, 64)));
                int scale = inv[rkSpan[col]];
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref MemoryMarshal.GetReference(rkSpan), rowLen, scale, tbl);
                for (int i = rk + 1; i < 256; i++)
                {
                    var iSpan = matrix.Slice(i << 6, 64);
                    int f = iSpan[col];
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref MemoryMarshal.GetReference(iSpan), ref MemoryMarshal.GetReference(rkSpan), rowLen, neg[f], tbl);
                }
                rk++;
            }
            return rk;
        }

        private static int ForwardElimRecordBytes64(Span<byte> matrix, int columns, int rowLen,
            PrimeFieldSimd.SmallModTable tbl, Span<int> pivCols)
        {
            byte[] inv = tbl.Inv;
            if (Avx512BW.IsSupported)
            {
                var mod512 = tbl.Mod512;
                var mulLut512 = tbl.MulLut512;
                var negLut512 = tbl.NegMulLut512;
                var vMat = MemoryMarshal.Cast<byte, Vector512<byte>>(matrix)[..256];
                int rank = 0;
                for (int col = 0; col < columns && rank < 256; col++)
                {
                    int piv = rank;
                    while (piv < 256 && matrix[(piv << 6) + col] == 0)
                        piv++;
                    if (piv == 256)
                        continue;
                    int pv = matrix[(piv << 6) + col];
                    var vRk = vMat[piv];
                    if (piv != rank)
                        vMat[piv] = vMat[rank];
                    int scale = inv[pv];
                    if (scale != 1)
                        vRk = Avx512BW.Shuffle(mulLut512[scale], vRk);
                    vMat[rank] = vRk;
                    for (int i = rank + 1; i < 256; i++)
                    {
                        int f = matrix[(i << 6) + col];
                        if (f == 0)
                            continue;
                        var sum = vMat[i] + Avx512BW.Shuffle(negLut512[f], vRk);
                        vMat[i] = Vector512.Min(sum, sum - mod512);
                    }
                    pivCols[rank++] = col;
                }
                return rank;
            }

            byte[] neg = tbl.Neg;
            int rk = 0;
            for (int col = 0; col < columns && rk < 256; col++)
            {
                int piv = rk;
                while (piv < 256 && matrix[(piv << 6) + col] == 0)
                    piv++;
                if (piv == 256)
                    continue;
                var rkSpan = matrix.Slice(rk << 6, 64);
                if (piv != rk)
                    SwapRow64(ref MemoryMarshal.GetReference(rkSpan), ref MemoryMarshal.GetReference(matrix.Slice(piv << 6, 64)));
                int scale = inv[rkSpan[col]];
                if (scale != 1)
                    PrimeFieldSimd.RowScaleModSmall(ref MemoryMarshal.GetReference(rkSpan), rowLen, scale, tbl);
                for (int i = rk + 1; i < 256; i++)
                {
                    var iSpan = matrix.Slice(i << 6, 64);
                    int f = iSpan[col];
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref MemoryMarshal.GetReference(iSpan), ref MemoryMarshal.GetReference(rkSpan), rowLen, neg[f], tbl);
                }
                pivCols[rk++] = col;
            }
            return rk;
        }

        private static void BackSubBytes64(Span<byte> matrix, int rank, int rowLen,
            PrimeFieldSimd.SmallModTable tbl, ReadOnlySpan<int> pivCols)
        {
            if (Avx512BW.IsSupported)
            {
                var mod512 = tbl.Mod512;
                var negLut512 = tbl.NegMulLut512;
                var vMat = MemoryMarshal.Cast<byte, Vector512<byte>>(matrix)[..256];
                for (int r = rank - 1; r > 0; r--)
                {
                    int pc = pivCols[r];
                    var vR = vMat[r];
                    for (int i = 0; i < r; i++)
                    {
                        int f = matrix[(i << 6) + pc];
                        if (f == 0)
                            continue;
                        var sum = vMat[i] + Avx512BW.Shuffle(negLut512[f], vR);
                        vMat[i] = Vector512.Min(sum, sum - mod512);
                    }
                }
                return;
            }

            byte[] neg = tbl.Neg;
            for (int r = rank - 1; r > 0; r--)
            {
                int pc = pivCols[r];
                var rSpan = matrix.Slice(r << 6, 64);
                for (int i = 0; i < r; i++)
                {
                    var iSpan = matrix.Slice(i << 6, 64);
                    int f = iSpan[pc];
                    if (f == 0)
                        continue;
                    PrimeFieldSimd.RowAddMulModSmall(ref MemoryMarshal.GetReference(iSpan), ref MemoryMarshal.GetReference(rSpan), rowLen, neg[f], tbl);
                }
            }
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

        private static readonly System.Collections.Concurrent.ConcurrentDictionary<(ulong H1, ulong H2, int P, int ScreenCap), (int CheckedMaxUseful, int Bound)> repBoundCache = new();
        private const int RepBoundCacheCapacity = 65536;
        internal static long RepBoundCacheHits;

        private static (ulong H1, ulong H2) HashReplacementCandidate128(ReadOnlySpan<int> x, int[]? basisInv48)
        {
            ulong h1 = 14695981039346656037UL ^ (uint)x.Length;
            ulong h2 = 0x9E3779B97F4A7C15UL ^ ((ulong)(uint)x.Length << 32);
            for (int i = 0; i < x.Length; i++)
            {
                uint v = (uint)x[i];
                h1 = (h1 ^ v) * 1099511628211UL;
                h2 = (h2 + v + 0x9E3779B97F4A7C15UL) * 0xBF58476D1CE4E5B9UL;
            }
            if (basisInv48 is { Length: 48 })
            {
                for (int i = 0; i < 48; i++)
                {
                    uint bv = (uint)basisInv48[i];
                    h1 = (h1 ^ (bv + 0x100u)) * 1099511628211UL;
                    h2 = (h2 ^ (bv + 0x200u)) * 0x94D049BB133111EBUL;
                }
            }
            return (h1, h2);
        }

        internal static int MinReplacementBound(int[] x, int p, int[]? residual = null, int? precomputedCfMin = null,
            int[]? basisInv48 = null) =>
            AnalyzeThreeModeReplacementCore(x, p, residual ?? FieldResidual(x, p), precomputedCfMin, null, null,
                out _, out _, out _, screenMaxSets: 256, cachedEntry: null, basisInv48: basisInv48);

        internal static int MinReplacementBoundBounded(int[] x, int p, int[] residual, int precomputedCfMin, int maxUsefulBound,
            int[]? basisInv48 = null, SubproblemSummary? precomputedSub216 = null,
            long? flatBudgetStartTimestamp = null, double? flatInlineBudgetMs = null, int screenMaxSets = 256)
        {
            var (h1, h2) = HashReplacementCandidate128(x, basisInv48);
            var key = (h1, h2, p, screenMaxSets);
            if (repBoundCache.TryGetValue(key, out var cached))
            {
                if (cached.Bound <= cached.CheckedMaxUseful || cached.CheckedMaxUseful >= maxUsefulBound)
                {
                    Interlocked.Increment(ref RepBoundCacheHits);
                    return cached.Bound;
                }
            }

            int result = AnalyzeThreeModeReplacementCore(x, p, residual, precomputedCfMin, null, null,
                out _, out _, out _, out bool anyUnsettled,
                screenMaxSets: screenMaxSets, cachedEntry: null, maxUsefulBound: maxUsefulBound,
                basisInv48: basisInv48, precomputedSub216: precomputedSub216,
                flatBudgetStartTimestamp: flatBudgetStartTimestamp, flatInlineBudgetMs: flatInlineBudgetMs);

            if (!anyUnsettled)
            {
                int effChecked = result <= maxUsefulBound ? 64 : maxUsefulBound;
                if (repBoundCache.Count > RepBoundCacheCapacity)
                    repBoundCache.Clear();
                repBoundCache.AddOrUpdate(
                    key,
                    (effChecked, result),
                    (_, prev) => effChecked >= prev.CheckedMaxUseful
                        ? (effChecked, Math.Max(prev.Bound, result))
                        : prev);
            }
            return result;
        }

        internal static bool TryGetCachedReplacementBoundForTest(
            int[] x, int p, int[]? basisInv48, int screenMaxSets, out int checkedMaxUseful, out int bound)
        {
            var (h1, h2) = HashReplacementCandidate128(x, basisInv48);
            if (repBoundCache.TryGetValue((h1, h2, p, screenMaxSets), out var entry))
            {
                checkedMaxUseful = entry.CheckedMaxUseful;
                bound = entry.Bound;
                return true;
            }
            checkedMaxUseful = 0;
            bound = 0;
            return false;
        }
    }
}
