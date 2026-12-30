using System.Buffers;
using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Shared work for all trials on one set of nonlinear products. A row describes
        // a witness (or guard), a slot chooses a product, and the orientation picks its
        // first editable leg. The 16-by-16 coefficients contract the fixed leg once.
        private sealed partial class NonlinearSystem : IDisposable
        {
            private readonly int[] baseX, res, inv;
            private readonly int p, k, m, colsB, strideG, reqCoverSlots, initialGuards;
            private readonly List<NonlinearSlot> chosen;
            private readonly List<int>[] assignedInvCells;
            private readonly int[] legNnzAll, coupling;

            internal const int MaxFeedbackRounds = 4;

            private readonly int[][] activeCaPerSlotOri, preferredCaPerSlotOri;
            private readonly ushort[] reqCaMaskOri, resHitCbOri;
            private readonly int[] slotSpillCostOri, preferredOri, witnessCaHitsOri;
            private readonly int[] matG, pivColG, homRowWork, colOrder, colKeys;
            private readonly bool[] isPivCol, isReqCbCol;
            private readonly int[] exactTargetDb, curOri, deltaA, deltaB;
            private readonly (int Cell, int Weight)[][] allGuards;
            private readonly HashSet<(ulong H1, ulong H2)> seenGuardKeys = [];
            private readonly HashSet<(ulong H1, ulong H2)> seenCouplingKeys = [];
            private int rkG, mHom;

            internal int MaxAdaptiveGuards => MaxFeedbackRounds * HomogeneousQuotient.MaxFeedback;
            internal int AddedGuards => mHom - initialGuards;
            internal ReadOnlySpan<(int Cell, int Weight)[]> ActiveGuards => allGuards.AsSpan(0, mHom);

            internal NonlinearSystem(int[] baseX, int p, int[] res, NonlinearSupport support, MultiWitnessProfile mw)
            {
                this.baseX = baseX;
                this.p = p;
                this.res = res;
                chosen = support.Slots;
                k = chosen.Count;
                assignedInvCells = support.Assignments;
                reqCoverSlots = support.RequiredCount;
                legNnzAll = support.LegCounts;
                m = mw.Witnesses.Length;
                mHom = initialGuards = mw.HomogeneousGuards?.Length ?? 0;
                inv = new int[p];
                for (int v = 1; v < p; v++)
                    inv[v] = Reciprocal(v, p);

                activeCaPerSlotOri = new int[2 * k][];
                preferredCaPerSlotOri = new int[2 * k][];
                reqCaMaskOri = new ushort[2 * k];
                resHitCbOri = new ushort[2 * k];
                slotSpillCostOri = new int[2 * k];
                preferredOri = new int[k];
                witnessCaHitsOri = new int[2 * k * 16];
                colsB = 16 * k;
                strideG = colsB + 1;
                int maxRowsG = m + initialGuards + MaxAdaptiveGuards;
                matG = new int[maxRowsG * strideG];
                pivColG = new int[maxRowsG];
                homRowWork = new int[strideG];
                isPivCol = new bool[colsB];
                isReqCbCol = new bool[colsB];
                exactTargetDb = new int[colsB];
                curOri = new int[k];
                deltaA = new int[16 * k];
                deltaB = new int[colsB];
                colOrder = new int[colsB];
                colKeys = new int[colsB];
                allGuards = new (int Cell, int Weight)[initialGuards + MaxAdaptiveGuards][];
                coupling = ArrayPool<int>.Shared.Rent(2 * k * maxRowsG * 256);
            }

            public void Dispose() => ArrayPool<int>.Shared.Return(coupling);

            internal void Initialize(MultiWitnessProfile mw, ReadOnlySpan<bool> lockedCol48)
            {
                int[] errCells = new int[res.Length - res.AsSpan().Count(0)];
                int ep = 0;
                for (int u = 0; u < res.Length; u++)
                    if (res[u] != 0)
                        errCells[ep++] = u;

                for (int sl = 0; sl < k; sl++)
                {
                    var (t, fAx, _) = chosen[sl];
                    var uList = assignedInvCells[sl];
                    for (int ori = 0; ori < 2; ori++)
                    {
                        int ko = 2 * sl + ori;
                        int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                        int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                        int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                        int offF = Width * t + 16 * fAx;
                        ushort rCa = 0, rCb = 0;
                        for (int ui = 0; ui < uList.Count; ui++)
                        {
                            int cell = uList[ui];
                            rCa |= (ushort)(1 << ((cell >> shA) & 15));
                            rCb |= (ushort)(1 << ((cell >> shB) & 15));
                        }
                        reqCaMaskOri[ko] = rCa;

                        int nnzA = legNnzAll[3 * t + aAx], nnzB = legNnzAll[3 * t + bAx], nnzF = legNnzAll[3 * t + fAx];
                        int nCa = Math.Max(1, BitOperations.PopCount(rCa));
                        int nCb = Math.Max(1, BitOperations.PopCount(rCb));
                        slotSpillCostOri[ko] = nnzF * (nCa * nnzB + nnzA * nCb + nCa * nCb);

                        ushort caMask = rCa;
                        for (int q = 0; q < m; q++)
                        {
                            int offset = SetCoupling(ko, q, mw.Witnesses[q], lockedCol48);
                            for (int ca = 0; ca < 16; ca++)
                                if (coupling.AsSpan(offset + 16 * ca, 16).IndexOfAnyExcept(0) >= 0)
                                {
                                    caMask |= (ushort)(1 << ca);
                                    witnessCaHitsOri[16 * ko + ca]++;
                                }
                        }

                        ushort resCaMask = 0, resCbMask = rCb;
                        for (int ei = 0; ei < errCells.Length; ei++)
                        {
                            int cell = errCells[ei];
                            if (Mod(baseX[offF + ((cell >> shF) & 15)], p) == 0)
                                continue;
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15;
                            if (!lockedCol48[16 * aAx + ca] && (caMask & (1 << ca)) != 0)
                                resCaMask |= (ushort)(1 << ca);
                            if (!lockedCol48[16 * bAx + cb])
                                resCbMask |= (ushort)(1 << cb);
                        }
                        resHitCbOri[ko] = resCbMask;

                        if (caMask == 0)
                            for (int c = 0; c < 16; c++)
                                if (!lockedCol48[16 * aAx + c])
                                    caMask |= (ushort)(1 << c);
                        activeCaPerSlotOri[ko] = Coordinates(caMask);
                        ushort preferred = (ushort)(caMask & resCaMask);
                        preferredCaPerSlotOri[ko] = preferred == 0 ? activeCaPerSlotOri[ko] : Coordinates(preferred);
                    }
                    preferredOri[sl] = slotSpillCostOri[2 * sl + 1] < slotSpillCostOri[2 * sl] ? 1 : 0;
                }
                for (int hi = 0; hi < initialGuards; hi++)
                {
                    var g = mw.HomogeneousGuards![hi];
                    allGuards[hi] = g;
                    if (TryHashNormalizedGuard(g, out var gKey))
                        seenGuardKeys.Add(gKey);
                    SetGuard(hi, g, lockedCol48);
                    if (TryHashNormalizedCouplingRow(m + hi, out var cKey))
                        seenCouplingKeys.Add(cKey);
                }

                static int[] Coordinates(uint mask)
                {
                    var values = new int[BitOperations.PopCount(mask)];
                    int index = 0;
                    for (; mask != 0; mask &= mask - 1)
                        values[index++] = BitOperations.TrailingZeroCount(mask);
                    return values;
                }
            }

            private bool TryHashNormalizedGuard((int Cell, int Weight)[] guard, out (ulong H1, ulong H2) key)
            {
                key = default;
                int scale = 0;
                for (int i = 0; i < guard.Length; i++)
                {
                    int w = Mod(guard[i].Weight, p);
                    if (w != 0)
                    {
                        scale = inv[w];
                        break;
                    }
                }
                if (scale == 0)
                    return false;
                ulong h1 = 14695981039346656037UL, h2 = 0x9E3779B97F4A7C15UL;
                for (int i = 0; i < guard.Length; i++)
                {
                    int w = Mod(guard[i].Weight, p) * scale % p;
                    if (w == 0)
                        continue;
                    ulong token = ((ulong)(uint)guard[i].Cell << 16) | (uint)w;
                    h1 = (h1 ^ token) * 1099511628211UL;
                    h2 ^= token + 0x9E3779B97F4A7C15UL + (h2 << 6) + (h2 >> 2);
                }
                key = (h1, h2);
                return true;
            }

            private bool TryHashNormalizedCouplingRow(int row, out (ulong H1, ulong H2) key)
            {
                key = default;
                var slice = coupling.AsSpan(row * 2 * k * 256, 2 * k * 256);
                int scale = 0;
                for (int i = 0; i < slice.Length; i++)
                {
                    int v = Mod(slice[i], p);
                    if (v != 0)
                    {
                        scale = inv[v];
                        break;
                    }
                }
                if (scale == 0)
                    return false;
                ulong h1 = 14695981039346656037UL, h2 = 0xBF58476D1CE4E5B9UL;
                for (int i = 0; i < slice.Length; i++)
                {
                    int v = Mod(slice[i], p) * scale % p;
                    if (v == 0)
                        continue;
                    ulong token = ((ulong)(uint)i << 16) | (uint)v;
                    h1 = (h1 ^ token) * 1099511628211UL;
                    h2 ^= token + 0x94D049BB133111EBUL + (h2 << 6) + (h2 >> 2);
                }
                key = (h1, h2);
                return true;
            }

            internal bool AddGuard((int Cell, int Weight)[] guard, ReadOnlySpan<bool> locks)
            {
                if (AddedGuards >= MaxAdaptiveGuards || guard.Length == 0)
                    return false;
                if (!TryHashNormalizedGuard(guard, out var gKey) || seenGuardKeys.Contains(gKey))
                    return false;
                SetGuard(mHom, guard, locks);
                if (!TryHashNormalizedCouplingRow(m + mHom, out var cKey) || !seenCouplingKeys.Add(cKey))
                {
                    coupling.AsSpan((m + mHom) * 2 * k * 256, 2 * k * 256).Clear();
                    return false;
                }
                seenGuardKeys.Add(gKey);
                allGuards[mHom++] = guard;
                return true;
            }

            internal bool AreAllEquationsAnnihilated((int Cell, int Weight)[][] witnesses, ReadOnlySpan<int> candRes)
            {
                if (CountAnnihilatedWitnesses(witnesses, candRes, p) < m)
                    return false;
                for (int hi = 0; hi < mHom; hi++)
                {
                    int dot = 0;
                    var g = allGuards[hi];
                    for (int j = 0; j < g.Length; j++)
                        dot = (dot + g[j].Weight * Mod(candRes[g[j].Cell], p)) % p;
                    if (dot != 0)
                        return false;
                }
                return true;
            }

            private void SetGuard(int hq, (int Cell, int Weight)[] guard, ReadOnlySpan<bool> locks)
            {
                for (int ko = 0; ko < 2 * k; ko++)
                    SetCoupling(ko, m + hq, guard, locks);
            }

            private int SetCoupling(int ko, int row, (int Cell, int Weight)[] guard, ReadOnlySpan<bool> locks)
            {
                var (t, fAx, _) = chosen[ko / 2];
                int aAx = (fAx + 1 + ko % 2) % 3, bAx = (fAx + 2 - ko % 2) % 3;
                int hBase = (row * 2 * k + ko) * 256;
                coupling.AsSpan(hBase, 256).Clear();
                foreach (var (cell, weight) in guard)
                {
                    int cf = (cell >> (8 - 4 * fAx)) & 15;
                    int cv = Mod(baseX[t * Width + 16 * fAx + cf], p);
                    if (cv == 0)
                        continue;
                    int ca = (cell >> (8 - 4 * aAx)) & 15, cb = (cell >> (8 - 4 * bAx)) & 15;
                    if (locks[16 * aAx + ca] || locks[16 * bAx + cb])
                        continue;
                    int idx = hBase + (ca << 4) + cb;
                    coupling[idx] = (coupling[idx] + weight * cv) % p;
                }
                return hBase;
            }

            // Once deltaA is fixed, each witness equation is linear in deltaB.
            // Usually only one or two coordinates per slot contribute.
            private void FillEquation(Span<int> row, int q, int rhs)
            {
                row.Clear();
                row[colsB] = rhs;
                for (int sl = 0; sl < k; sl++)
                {
                    int ko = 2 * sl + curOri[sl];
                    int offset = (q * 2 * k + ko) * 256;
                    for (int ca = 0; ca < 16; ca++)
                    {
                        int da = deltaA[16 * sl + ca];
                        if (da == 0)
                            continue;
                        int start = offset + 16 * ca;
                        for (int cb = 0; cb < 16; cb++)
                            row[16 * sl + cb] += coupling[start + cb] * da;
                    }
                }
                for (int i = 0; i < colsB; i++)
                    row[i] %= p;
            }

            // Prefer zero entries outside the required cover as pivots, ranking each candidate
            // second-leg coordinate (sl, cb) by its exact zero-cell tensor spill under (baseA + deltaA) x X_f.
            private void OrderColumns(int trial)
            {
                Span<int> effACoords = stackalloc int[16];
                Span<int> fCoords = stackalloc int[16];
                for (int sl = 0; sl < k; sl++)
                {
                    int ori = curOri[sl];
                    int ko = 2 * sl + ori;
                    int prod = chosen[sl].Prod, fAx = chosen[sl].FixedAxis;
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                    int offA = Width * prod + 16 * aAx, offB = Width * prod + 16 * bAx, offF = Width * prod + 16 * fAx;

                    int nEffA = 0, nF = 0;
                    for (int ca = 0; ca < 16; ca++)
                        if (Mod(baseX[offA + ca] + deltaA[16 * sl + ca], p) != 0)
                            effACoords[nEffA++] = ca << shA;
                    for (int cf = 0; cf < 16; cf++)
                        if (Mod(baseX[offF + cf], p) != 0)
                            fCoords[nF++] = cf << shF;

                    for (int cb = 0; cb < 16; cb++)
                    {
                        int col = 16 * sl + cb;
                        colOrder[col] = col;
                        bool isZeroB = Mod(baseX[offB + cb], p) == 0;
                        bool hitsRes = ((resHitCbOri[ko] >> cb) & 1) != 0;
                        int tier = !isReqCbCol[col] && isZeroB
                            ? (hitsRes ? 0 : 1)
                            : isReqCbCol[col]
                                ? 2
                                : 3;

                        int cbMask = cb << shB;
                        int colSpill = 16;
                        for (int ia = 0; ia < nEffA; ia++)
                        {
                            int aMask = effACoords[ia] | cbMask;
                            for (int jf = 0; jf < nF; jf++)
                                colSpill += res[aMask | fCoords[jf]] == 0 ? 4 : -1;
                        }
                        int combinedSpill = Math.Clamp(slotSpillCostOri[ko] + Math.Max(0, colSpill), 0, 32767);
                        colKeys[col] = (tier << 24) + (combinedSpill << 8) + (((cb + trial) & 15) << 4) + (sl & 15);
                    }
                }
                Array.Sort(colKeys, colOrder);
            }

            private bool ReduceWitnesses(int mSolve, int trial, ref bool adaptiveTried, out bool adaptivePivot,
                bool requireConsistentWitnesses = false)
            {
                adaptivePivot = false;
                for (int q = 0; q < m; q++)
                    FillEquation(matG.AsSpan(q * strideG, strideG), q, 1);
                OrderColumns(trial);

                int targetPivots = requireConsistentWitnesses ? m : mSolve;
                rkG = 0;
                Array.Clear(isPivCol, 0, colsB);
                for (int ci = 0; ci < colsB && rkG < targetPivots; ci++)
                {
                    int col = colOrder[ci];
                    int piv = rkG;
                    while (piv < m && matG[piv * strideG + col] == 0)
                        piv++;
                    if (piv == m)
                        continue;
                    if (piv != rkG)
                        for (int j = 0; j <= colsB; j++)
                            (matG[rkG * strideG + j], matG[piv * strideG + j]) = (matG[piv * strideG + j], matG[rkG * strideG + j]);
                    int sc = inv[matG[rkG * strideG + col]];
                    for (int j = 0; j <= colsB; j++)
                        matG[rkG * strideG + j] = matG[rkG * strideG + j] * sc % p;
                    for (int r = 0; r < m; r++)
                    {
                        if (r == rkG)
                            continue;
                        int f = matG[r * strideG + col];
                        if (f == 0)
                            continue;
                        int mult = p - f;
                        for (int j = 0; j <= colsB; j++)
                            matG[r * strideG + j] = (matG[r * strideG + j] + mult * matG[rkG * strideG + j]) % p;
                    }
                    pivColG[rkG] = col;
                    isPivCol[col] = true;
                    rkG++;
                }
                if (rkG == 0)
                    return false;
                if (requireConsistentWitnesses)
                {
                    for (int r = rkG; r < m; r++)
                        if (matG[r * strideG + colsB] != 0)
                            return false;
                }

                // Use spare pivots for deduplicated homogeneous guards, starting with adaptive separating cuts.
                if (mHom > 0)
                {
                    int reqCbCount = 0;
                    for (int c = 0; c < colsB; c++)
                        if (isReqCbCol[c])
                            reqCbCount++;
                    int added = mHom - initialGuards;
                    int homBudget = requireConsistentWitnesses
                        ? Math.Max(0, Math.Min(mHom, colsB - reqCbCount - rkG))
                        : Math.Max(0, Math.Min(mHom, colsB - reqCbCount - rkG - 2));
                    for (int hi = 0; hi < mHom && homBudget > 0; hi++)
                    {
                        int hq = hi < added ? initialGuards + hi : (hi - added + 3 * trial) % initialGuards;
                        if (hi < added)
                            adaptiveTried = true;
                        FillEquation(homRowWork, m + hq, 0);
                        for (int r = 0; r < rkG; r++)
                        {
                            int pc = pivColG[r];
                            int f = homRowWork[pc];
                            if (f == 0)
                                continue;
                            int mult = p - f;
                            int rOff = r * strideG;
                            for (int j = 0; j <= colsB; j++)
                                homRowWork[j] = (homRowWork[j] + mult * matG[rOff + j]) % p;
                        }
                        int hPivCol = -1;
                        for (int ci = 0; ci < colsB; ci++)
                        {
                            int col = colOrder[ci];
                            if (!isPivCol[col] && !isReqCbCol[col] && homRowWork[col] != 0)
                            {
                                hPivCol = col;
                                break;
                            }
                        }
                        if (hPivCol < 0)
                            continue;
                        if (hi < added)
                            adaptivePivot = true;
                        int hSc = inv[homRowWork[hPivCol]];
                        int dstOff = rkG * strideG;
                        for (int j = 0; j <= colsB; j++)
                            matG[dstOff + j] = homRowWork[j] * hSc % p;
                        for (int r = 0; r < rkG; r++)
                        {
                            int rOff = r * strideG;
                            int f = matG[rOff + hPivCol];
                            if (f == 0)
                                continue;
                            int mult = p - f;
                            for (int j = 0; j <= colsB; j++)
                                matG[rOff + j] = (matG[rOff + j] + mult * matG[dstOff + j]) % p;
                        }
                        pivColG[rkG] = hPivCol;
                        isPivCol[hPivCol] = true;
                        rkG++;
                        homBudget--;
                    }
                }
                return true;
            }
        }
    }
}
