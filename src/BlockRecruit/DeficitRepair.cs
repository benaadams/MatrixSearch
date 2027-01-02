internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Summed 16D paired-column rank deficit (7 - rho_{b,a}) plus optional >=8 local 2x2 matrix-rank-sum deficit
        // across all 3 modes of a single <2, 2, 2> block.
        internal static int BlockPairedAndRankSumDeficit(ReadOnlySpan<int> x, int p, int block, bool includeRankSums, ReadOnlySpan<int> inv)
        {
            Span<int> active = stackalloc int[64];
            Span<int> mat = stackalloc int[1024];
            Span<int> sr = stackalloc int[3];
            sr.Clear();
            var coords = BlockCoords216[block];
            int n = x.Length / Width;
            int m = 0;
            for (int t = 0; t < n; t++)
            {
                int a = 0;
                for (; a < 3; a++)
                {
                    int h = Width * t + 16 * a;
                    var bc = coords[a];
                    if (x[h + bc[0]] == 0 && x[h + bc[1]] == 0 && x[h + bc[2]] == 0 && x[h + bc[3]] == 0)
                        break;
                }
                if (a < 3)
                    continue;
                active[m++] = t;
                if (includeRankSums)
                {
                    for (a = 0; a < 3; a++)
                    {
                        int h = Width * t + 16 * a;
                        var bc = coords[a];
                        int det2 = (Mod(x[h + bc[0]], p) * Mod(x[h + bc[3]], p) -
                            Mod(x[h + bc[1]], p) * Mod(x[h + bc[2]], p)) % p;
                        sr[a] += det2 == 0 ? 1 : 2;
                    }
                }
            }
            if (m < 7)
                return 21 + 3 * (7 - m);
            int dr = 0;
            for (int a = 0; a < 3; a++)
            {
                int b = (a + 1) % 3, c = (a + 2) % 3;
                var cb = coords[b];
                var cc = coords[c];
                for (int i = 0; i < m; i++)
                {
                    int offB = Width * active[i] + 16 * b, offC = Width * active[i] + 16 * c;
                    for (int j = 0; j < 4; j++)
                    {
                        int bv = Mod(x[offB + cb[j]], p);
                        int rBase = (4 * j) * m + i;
                        mat[rBase] = bv * Mod(x[offC + cc[0]], p) % p;
                        mat[rBase + m] = bv * Mod(x[offC + cc[1]], p) % p;
                        mat[rBase + 2 * m] = bv * Mod(x[offC + cc[2]], p) % p;
                        mat[rBase + 3 * m] = bv * Mod(x[offC + cc[3]], p) % p;
                    }
                }
                dr += 7 - PairedRankCap7WithCoLoops(mat.Slice(0, 16 * m), m, p, inv, active.Slice(0, m), out _);
                if (includeRankSums)
                    dr += Math.Max(0, 8 - sr[a]);
            }
            return dr;
        }

        // A single coordinate edit leaves 162 of the 216 working-frame restrictions unchanged.
        // Rank trials on the original deficient set, but include newly deficient blocks at acceptance.
        internal static int PairedDeficitGain(ReadOnlySpan<int> edited, int p, int id, bool includeRankSums,
            ReadOnlySpan<int> inv, ReadOnlySpan<int> before, bool deficientOnly)
        {
            int gain = 0;
            foreach (int b in CoordToBlocks216[id % Width])
            {
                if (deficientOnly && before[b] == 0)
                    continue;
                gain += before[b] - BlockPairedAndRankSumDeficit(edited, p, b, includeRankSums, inv);
            }
            return gain;
        }

        // Direct nonlinear opener + private-buffer constrained descent for candidates whose 216 <2,2,2> blocks
        // pass activity (>=7) and 4D local spans (=4) yet fail 16D paired-column ranks (>=7) or >=8 local 2x2 rank sums.
        // Operates in a private buffer so transient residual increases above BlockErrorCeiling can descend before archiving.
        internal static bool TryOpenPairedAndRankSumDeficits(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks,
            bool includeRankSums, int maxOpenSteps, int maxPolishSteps, Random rng,
            out int[] repairedX, out ulong editedProdsMask)
        {
            repairedX = baseX;
            editedProdsMask = 0;
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0)
                return false;

            Span<int> inv = stackalloc int[p];
            Span<int> deltas = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            for (int ei = 0; ei < lockedExactBlocks.Length; ei++)
            {
                int eb = lockedExactBlocks[ei];
                if ((uint)eb >= 216)
                    continue;
                var ebc = BlockCoords216[eb];
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 4; h++)
                        lockedCol48[16 * a + ebc[a][h]] = true;
            }

            bool hasDualFrame = evalBasis is { Length: Width } && !IsIdentityFrame48(evalBasis);
            Evaluate216FastGate(baseX, p, null, out int initCurDef, out int initCurSpan);
            int initOrigDef = 0, initOrigSpan = 0, initOrigPaired = 0, initOrigRankSum = 0;
            int[]? origBuf = null;
            if (hasDualFrame)
            {
                origBuf = UnapplyBasisFrame(baseX, evalBasis!, p);
                var origInit = Evaluate216SingleFrame(origBuf, default, fromOriginalFrame: true, p: p);
                initOrigDef = origInit.DeficientBlocks;
                initOrigSpan = origInit.SpanDeficientBlocks;
                initOrigPaired = origInit.PairedDeficientBlocks;
                initOrigRankSum = origInit.LocalRankSumDeficientBlocks;
            }
            int[] y = baseX.ToArray();
            InlineBuf256<int> deficitBuffer = default;
            Span<int> before = deficitBuffer[..216];
            var candIds = new HashSet<int>();
            var edits = new List<(double Score, int Delta, int Id, int Val)>(256);
            bool anyChanged = false;

            for (int it = 0; it < maxOpenSteps; it++)
            {
                candIds.Clear();
                for (int b = 0; b < before.Length; b++)
                {
                    before[b] = BlockPairedAndRankSumDeficit(y, p, b, includeRankSums, inv);
                    if (before[b] == 0)
                        continue;
                    var bc = BlockCoords216[b];
                    for (int a = 0; a < 3; a++)
                    {
                        int l = (a + 1) % 3, r = (a + 2) % 3;
                        var cl = bc[l];
                        var cr = bc[r];
                        var ca = bc[a];
                        for (int h = 0; h < y.Length; h += Width)
                        {
                            if (y[h + 16 * l + cl[0]] == 0 && y[h + 16 * l + cl[1]] == 0 &&
                                y[h + 16 * l + cl[2]] == 0 && y[h + 16 * l + cl[3]] == 0)
                                continue;
                            if (y[h + 16 * r + cr[0]] == 0 && y[h + 16 * r + cr[1]] == 0 &&
                                y[h + 16 * r + cr[2]] == 0 && y[h + 16 * r + cr[3]] == 0)
                                continue;
                            for (int hi = 0; hi < 4; hi++)
                            {
                                int col48 = 16 * a + ca[hi];
                                if (!lockedCol48[col48] && y[h + col48] == 0)
                                    candIds.Add(h + col48);
                            }
                        }
                    }
                }
                if (candIds.Count == 0)
                    break;

                int[] res = FieldResidual(y, p);
                edits.Clear();
                foreach (int id in candIds)
                {
                    ScoreCoordinateValues(y, p, res, id, inv, deltas);
                    for (int v = 1; v < p; v++)
                    {
                        int de = deltas[v];
                        if (de > 28)
                            continue;
                        y[id] = v;
                        int gain = PairedDeficitGain(y, p, id, includeRankSums, inv, before, deficientOnly: true);
                        y[id] = 0;
                        if (gain > 0)
                            edits.Add(((de + 0.5 + 0.12 * rng.NextDouble()) / gain, de, id, v));
                    }
                }
                if (edits.Count == 0)
                    break;
                edits.Sort();

                bool stepAccepted = false;
                foreach (var e in edits)
                {
                    int[] nextY = y.ToArray();
                    nextY[e.Id] = e.Val;
                    if (!FullFeasible(nextY, p))
                        continue;
                    Evaluate216FastGate(nextY, p, null, out int dOut, out int sOut);
                    if (dOut > initCurDef || sOut > initCurSpan)
                        continue;
                    if (PairedDeficitGain(nextY, p, e.Id, includeRankSums, inv, before, deficientOnly: false) <= 0)
                        continue;
                    if (hasDualFrame)
                    {
                        RestoreOriginalFrame(nextY, evalBasis!, p, origBuf!);
                        Evaluate216FastGate(origBuf!, p, null, out int origDef, out int origSpan);
                        if (origDef > initOrigDef || origSpan > initOrigSpan)
                            continue;
                        var origSub = Evaluate216SingleFrame(origBuf!, default, fromOriginalFrame: true, p: p);
                        if (origSub.PairedDeficientBlocks > initOrigPaired ||
                            (includeRankSums && origSub.LocalRankSumDeficientBlocks > initOrigRankSum))
                            continue;
                        initOrigDef = origSub.DeficientBlocks;
                        initOrigSpan = origSub.SpanDeficientBlocks;
                        initOrigPaired = origSub.PairedDeficientBlocks;
                        if (includeRankSums)
                            initOrigRankSum = origSub.LocalRankSumDeficientBlocks;
                    }
                    y = nextY;
                    initCurDef = dOut;
                    initCurSpan = sOut;
                    editedProdsMask |= 1UL << (e.Id / Width);
                    anyChanged = true;
                    stepAccepted = true;
                    break;
                }
                if (!stepAccepted)
                    break;
            }

            if (!anyChanged)
                return false;

            // Private-buffer constrained single-coordinate descent: recover from transient residual increases
            // while holding the improved activity, 4D span, 16D paired-rank, and local rank-sum counts non-regressing
            // independently in both the working frame and any protected restored frame.
            var curSub = Evaluate216SingleFrame(y, default, fromOriginalFrame: false, p: p);
            int capDef = curSub.DeficientBlocks;
            int capSpan = curSub.SpanDeficientBlocks;
            int capPaired = curSub.PairedDeficientBlocks;
            int capRankSum = curSub.LocalRankSumDeficientBlocks;
            int capOrigDef = initOrigDef, capOrigSpan = initOrigSpan, capOrigPaired = initOrigPaired, capOrigRankSum = initOrigRankSum;
            if (hasDualFrame)
            {
                RestoreOriginalFrame(y, evalBasis!, p, origBuf!);
                var origCur = Evaluate216SingleFrame(origBuf!, default, fromOriginalFrame: true, p: p);
                capOrigDef = origCur.DeficientBlocks;
                capOrigSpan = origCur.SpanDeficientBlocks;
                capOrigPaired = origCur.PairedDeficientBlocks;
                capOrigRankSum = origCur.LocalRankSumDeficientBlocks;
            }
            var polishMoves = new List<(int De, int Tie, int Id, int Val)>(128);

            for (int it = 0; it < maxPolishSteps; it++)
            {
                int[] res = FieldResidual(y, p);
                polishMoves.Clear();
                for (int id = 0; id < y.Length; id++)
                {
                    if (lockedCol48[id % Width])
                        continue;
                    int curV = y[id];
                    ScoreCoordinateValues(y, p, res, id, inv, deltas);
                    for (int v = 0; v < p; v++)
                    {
                        if (v == curV)
                            continue;
                        int de = deltas[v];
                        if (de < 0)
                            polishMoves.Add((de, rng.Next(8), id, v));
                    }
                }
                if (polishMoves.Count == 0)
                    break;
                polishMoves.Sort();

                bool polished = false;
                foreach (var mv in polishMoves)
                {
                    int[] nextY = y.ToArray();
                    nextY[mv.Id] = mv.Val;
                    if (!FullFeasible(nextY, p))
                        continue;
                    Evaluate216FastGate(nextY, p, null, out int dOut, out int sOut);
                    if (dOut > capDef || sOut > capSpan)
                        continue;
                    var nextSub = Evaluate216SingleFrame(nextY, default, fromOriginalFrame: false, p: p);
                    if (nextSub.PairedDeficientBlocks > capPaired)
                        continue;
                    if (includeRankSums && nextSub.LocalRankSumDeficientBlocks > capRankSum)
                        continue;
                    if (hasDualFrame)
                    {
                        RestoreOriginalFrame(nextY, evalBasis!, p, origBuf!);
                        Evaluate216FastGate(origBuf!, p, null, out int origDef, out int origSpan);
                        if (origDef > capOrigDef || origSpan > capOrigSpan)
                            continue;
                        var origNext = Evaluate216SingleFrame(origBuf!, default, fromOriginalFrame: true, p: p);
                        if (origNext.PairedDeficientBlocks > capOrigPaired ||
                            (includeRankSums && origNext.LocalRankSumDeficientBlocks > capOrigRankSum))
                            continue;
                        capOrigDef = origNext.DeficientBlocks;
                        capOrigSpan = origNext.SpanDeficientBlocks;
                        capOrigPaired = origNext.PairedDeficientBlocks;
                        capOrigRankSum = origNext.LocalRankSumDeficientBlocks;
                    }
                    y = nextY;
                    capDef = nextSub.DeficientBlocks;
                    capSpan = nextSub.SpanDeficientBlocks;
                    capPaired = nextSub.PairedDeficientBlocks;
                    capRankSum = nextSub.LocalRankSumDeficientBlocks;
                    editedProdsMask |= 1UL << (mv.Id / Width);
                    polished = true;
                    break;
                }
                if (!polished)
                    break;
            }

            repairedX = y;
            return true;
        }
    }
}
