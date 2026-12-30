internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Exhaustive standalone single-coordinate descent + bounded sparsity-preferring non-reversing plateau walk
        // strictly preserving FullFeasible and all four local <2, 2, 2> laws across both frames on an immutable snapshot.
        internal static bool PolishCleanRecordCpu(
            int[] snapshotX, int p, int[]? evalBasis, int seed,
            out int[] improvedX, out int improvedErrors,
            int maxDescentSteps = 48, int maxPlateauSteps = 36)
        {
            improvedX = snapshotX;
            if (p < 2 || snapshotX.Length == 0 || snapshotX.Length % Width != 0)
            {
                improvedErrors = 4097;
                return false;
            }
            bool hasDual = evalBasis is { Length: 48 } && !IsIdentityFrame48(evalBasis);
            int[] inv = new int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(snapshotX, p, b, inv))
                {
                    improvedErrors = CountFieldErrors(snapshotX, p);
                    return false;
                }
            if (hasDual && !IsDualFrameClean4Law(snapshotX, p, evalBasis))
            {
                improvedErrors = CountFieldErrors(snapshotX, p);
                return false;
            }

            int[] y = snapshotX.ToArray();
            int[] res = FieldResidual(y, p);
            int startErr = res.Count(v => v != 0);
            int curErr = startErr;
            int bestErr = startErr;
            int[] bestSnap = snapshotX;
            var rng = new Random(seed);

            bool CandidatePreservesClean(int[] cand, int changedPos)
            {
                var jBlocks = CoordToBlocks216[changedPos % Width];
                for (int bi = 0; bi < jBlocks.Length; bi++)
                    if (!IsBlockClean4Law(cand, p, jBlocks[bi], inv))
                        return false;
                if (!FullFeasible(cand, p))
                    return false;
                return !hasDual || IsDualFrameClean4Law(cand, p, evalBasis);
            }

            int RunStrictSingleCoordDescent(int maxSteps)
            {
                Span<int> deltas = stackalloc int[p];
                var moves = new List<(int De, int ZeroPref, int BalDelta, int Pos, int Val)>(256);
                int accepted = 0;
                for (int step = 0; step < maxSteps && curErr > 0; step++)
                {
                    moves.Clear();
                    for (int j = 0; j < y.Length; j++)
                    {
                        int curV = y[j];
                        int curBal = Math.Min(curV, p - curV);
                        ScoreCoordinateValues(y, p, res, j, inv, deltas);
                        for (int v = 0; v < p; v++)
                        {
                            if (v == curV)
                                continue;
                            int de = deltas[v];
                            if (de < 0)
                                moves.Add((de, v == 0 ? 0 : 1, Math.Min(v, p - v) - curBal, j, v));
                        }
                    }
                    if (moves.Count == 0)
                        break;
                    moves.Sort();

                    bool stepOk = false;
                    for (int mi = 0; mi < moves.Count; mi++)
                    {
                        var (de, _, _, pos, val) = moves[mi];
                        int prev = y[pos];
                        y[pos] = val;
                        if (CandidatePreservesClean(y, pos))
                        {
                            ApplySingleCoordResidualDelta(y, p, res, pos, prev, val);
                            curErr += de;
                            accepted++;
                            stepOk = true;
                            if (curErr < bestErr)
                            {
                                bestErr = curErr;
                                bestSnap = y.ToArray();
                            }
                            break;
                        }
                        y[pos] = prev;
                    }
                    if (!stepOk)
                        break;
                }
                return accepted;
            }

            RunStrictSingleCoordDescent(maxDescentSteps);
            if (curErr > 0)
                CanonicalizeProductGaugeHeight(y, p);

            // Bounded non-reversing equal-or-better (de <= 0) sparsity- and low-height-preferring walk to escape scalar local plateaus.
            if (maxPlateauSteps > 0 && curErr > 0)
            {
                Span<int> deltas = stackalloc int[p];
                var plateauMoves = new List<(int De, int ZeroPref, int BalDelta, int Tie, int Pos, int Val)>(512);
                int lastPos = -1;
                for (int pStep = 0; pStep < maxPlateauSteps && curErr > 0; pStep++)
                {
                    plateauMoves.Clear();
                    for (int j = 0; j < y.Length; j++)
                    {
                        if (j == lastPos)
                            continue;
                        int curV = y[j];
                        int curBal = Math.Min(curV, p - curV);
                        ScoreCoordinateValues(y, p, res, j, inv, deltas);
                        for (int v = 0; v < p; v++)
                        {
                            if (v == curV)
                                continue;
                            int de = deltas[v];
                            if (de <= 0)
                                plateauMoves.Add((de, v == 0 ? 0 : 1, Math.Min(v, p - v) - curBal, rng.Next(), j, v));
                        }
                    }
                    if (plateauMoves.Count == 0)
                        break;
                    plateauMoves.Sort();

                    bool moved = false;
                    int cap = Math.Min(plateauMoves.Count, hasDual ? 96 : 256);
                    for (int mi = 0; mi < cap; mi++)
                    {
                        var (de, _, _, _, pos, val) = plateauMoves[mi];
                        int prev = y[pos];
                        y[pos] = val;
                        if (CandidatePreservesClean(y, pos))
                        {
                            ApplySingleCoordResidualDelta(y, p, res, pos, prev, val);
                            curErr += de;
                            lastPos = pos;
                            moved = true;
                            if (curErr < bestErr)
                            {
                                bestErr = curErr;
                                bestSnap = y.ToArray();
                                RunStrictSingleCoordDescent(16);
                            }
                            break;
                        }
                        y[pos] = prev;
                    }
                    if (!moved)
                        break;
                }
            }

            // Stage 2: Exact Delta P == 0 proportional-leg GL_2(F_p) two-product shears + residual-targeted same-product
            // two-leg quadratic clean moves to escape 1-coordinate clean local minima (e.g. R46=39, R45=60, R42=76, R43=105).
            if (curErr > 0)
            {
                Span<int> firstDeltas = stackalloc int[p];
                Span<int> secondDeltas = stackalloc int[p];
                int nProd = y.Length / Width;
                var propPairs = new List<(int T1, int T2, int Ax, int Lambda)>(32);
                for (int a = 0; a < 3; a++)
                {
                    for (int t1 = 0; t1 < nProd; t1++)
                    {
                        int off1 = Width * t1 + 16 * a;
                        int firstNz = -1;
                        for (int c = 0; c < 16; c++)
                            if (y[off1 + c] != 0)
                            {
                                firstNz = c;
                                break;
                            }
                        if (firstNz < 0)
                            continue;
                        for (int t2 = t1 + 1; t2 < nProd; t2++)
                        {
                            int off2 = Width * t2 + 16 * a;
                            int v2 = y[off2 + firstNz];
                            if (v2 == 0)
                                continue;
                            int lam = y[off1 + firstNz] * inv[v2] % p;
                            bool prop = true;
                            for (int c = 0; c < 16; c++)
                                if (y[off2 + c] * lam % p != y[off1 + c])
                                {
                                    prop = false;
                                    break;
                                }
                            if (prop)
                                propPairs.Add((t1, t2, a, lam));
                        }
                    }
                }

                if (propPairs.Count > 0)
                {
                    int startIdx = rng.Next(propPairs.Count);
                    int shearTried = 0;
                    Span<int> saveB = stackalloc int[16];
                    Span<int> saveC = stackalloc int[16];
                    Span<(int NnzDelta, int BalDelta, int S)> shearOpts = stackalloc (int, int, int)[16];
                    for (int pi = 0; pi < propPairs.Count && shearTried < 10 && curErr > 0; pi++)
                    {
                        var (t1, t2, a, lam) = propPairs[(startIdx + pi) % propPairs.Count];
                        int offA1 = Width * t1 + 16 * a, offA2 = Width * t2 + 16 * a;
                        bool anyNzA = false, stillProp = true;
                        for (int c = 0; c < 16; c++)
                        {
                            if (y[offA1 + c] != 0)
                                anyNzA = true;
                            if (y[offA2 + c] * lam % p != y[offA1 + c])
                            {
                                stillProp = false;
                                break;
                            }
                        }
                        if (!anyNzA || !stillProp)
                            continue;
                        int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                        int offB1 = Width * t1 + 16 * bAx, offB2 = Width * t2 + 16 * bAx;
                        int offC1 = Width * t1 + 16 * cAx, offC2 = Width * t2 + 16 * cAx;
                        y.AsSpan(offB1, 16).CopyTo(saveB);
                        y.AsSpan(offC2, 16).CopyTo(saveC);

                        bool acceptedShear = false;
                        int shearOptCount = 0;
                        for (int sTry = 1; sTry < p && shearOptCount < shearOpts.Length; sTry++)
                        {
                            int s = 1 + (sTry - 1 + pi) % (p - 1);
                            int sLam = s * lam % p;
                            int nnzDelta = 0, balDelta = 0;
                            for (int c = 0; c < 16; c++)
                            {
                                int ob1 = saveB[c], oc2 = saveC[c];
                                int nb1 = (ob1 + s * y[offB2 + c]) % p;
                                int nc2 = Mod(oc2 - sLam * y[offC1 + c], p);
                                if (nb1 == 0 && ob1 != 0)
                                    nnzDelta--;
                                else if (nb1 != 0 && ob1 == 0)
                                    nnzDelta++;
                                if (nc2 == 0 && oc2 != 0)
                                    nnzDelta--;
                                else if (nc2 != 0 && oc2 == 0)
                                    nnzDelta++;
                                balDelta += Math.Min(nb1, p - nb1) - Math.Min(ob1, p - ob1);
                                balDelta += Math.Min(nc2, p - nc2) - Math.Min(oc2, p - oc2);
                            }
                            if (nnzDelta <= 2)
                                shearOpts[shearOptCount++] = (nnzDelta, balDelta, s);
                        }
                        shearOpts[..shearOptCount].Sort();
                        for (int si = 0; si < shearOptCount; si++)
                        {
                            int s = shearOpts[si].S;
                            int sLam = s * lam % p;
                            for (int c = 0; c < 16; c++)
                            {
                                y[offB1 + c] = (saveB[c] + s * y[offB2 + c]) % p;
                                y[offC2 + c] = Mod(saveC[c] - sLam * y[offC1 + c], p);
                            }
                            shearTried++;
                            bool cleanOk = FullFeasible(y, p);
                            for (int b = 0; cleanOk && b < 216; b++)
                                if (!IsBlockClean4Law(y, p, b, inv))
                                    cleanOk = false;
                            if (cleanOk && hasDual && !IsDualFrameClean4Law(y, p, evalBasis))
                                cleanOk = false;
                            if (cleanOk)
                            {
                                // Exact GL_2 shear leaves tensor P and residual res identically unchanged!
                                acceptedShear = true;
                                RunStrictSingleCoordDescent(20);
                                break;
                            }
                            saveB.CopyTo(y.AsSpan(offB1, 16));
                            saveC.CopyTo(y.AsSpan(offC2, 16));
                        }
                        if (acceptedShear && curErr < bestErr)
                        {
                            bestErr = curErr;
                            bestSnap = y.ToArray();
                        }
                    }
                }

                // Residual-targeted same-product two-leg quadratic clean moves:
                var errIds = new List<int>(curErr);
                for (int u = 0; u < 4096; u++)
                    if (res[u] != 0)
                        errIds.Add(u);
                int eCheck = Math.Min(errIds.Count, hasDual ? 10 : 20);
                int eOffset = errIds.Count > 0 ? rng.Next(errIds.Count) : 0;
                for (int ei = 0; ei < eCheck && curErr > 0; ei++)
                {
                    int cell = errIds[(eOffset + ei) % errIds.Count];
                    if (res[cell] == 0)
                        continue;
                    int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                    bool quadImproved = false;
                    for (int t = 0; t < nProd && !quadImproved; t++)
                    {
                        for (int fAx = 0; fAx < 3 && !quadImproved; fAx++)
                        {
                            int cf = fAx == 0 ? i0 : fAx == 1 ? i1 : i2;
                            if (y[Width * t + 16 * fAx + cf] == 0)
                                continue;
                            int aAx = (fAx + 1) % 3, bAx = (fAx + 2) % 3;
                            int ca = aAx == 0 ? i0 : aAx == 1 ? i1 : i2;
                            int cb = bAx == 0 ? i0 : bAx == 1 ? i1 : i2;
                            int posA = Width * t + 16 * aAx + ca;
                            int posB = Width * t + 16 * bAx + cb;
                            int origA = y[posA], origB = y[posB];
                            ScoreCoordinateValues(y, p, res, posA, inv, firstDeltas);

                            for (int vA = 1; vA < p && !quadImproved; vA++)
                            {
                                if (vA == origA)
                                    continue;
                                int deA = firstDeltas[vA];
                                if (deA > 4)
                                    continue;
                                y[posA] = vA;
                                ApplySingleCoordResidualDelta(y, p, res, posA, origA, vA);

                                int bestVb = -1, bestDeTotal = 0;
                                ScoreCoordinateValues(y, p, res, posB, inv, secondDeltas);
                                for (int vB = 1; vB < p; vB++)
                                {
                                    if (vB == origB)
                                        continue;
                                    int deTot = deA + secondDeltas[vB];
                                    if (deTot < bestDeTotal)
                                    {
                                        bestDeTotal = deTot;
                                        bestVb = vB;
                                    }
                                }
                                if (bestVb >= 0)
                                {
                                    y[posB] = bestVb;
                                    bool ok2 = CandidatePreservesClean(y, posA);
                                    if (ok2)
                                    {
                                        var bBlocks = CoordToBlocks216[posB % Width];
                                        for (int bi = 0; bi < bBlocks.Length; bi++)
                                            if (!IsBlockClean4Law(y, p, bBlocks[bi], inv))
                                            {
                                                ok2 = false;
                                                break;
                                            }
                                    }
                                    if (ok2)
                                    {
                                        ApplySingleCoordResidualDelta(y, p, res, posB, origB, bestVb);
                                        curErr += bestDeTotal;
                                        quadImproved = true;
                                        if (curErr < bestErr)
                                        {
                                            bestErr = curErr;
                                            bestSnap = y.ToArray();
                                        }
                                        RunStrictSingleCoordDescent(16);
                                        break;
                                    }
                                    y[posB] = origB;
                                }
                                ApplySingleCoordResidualDelta(y, p, res, posA, vA, origA);
                                y[posA] = origA;
                            }
                        }
                    }
                }
            }

            int[] swapStart = !ReferenceEquals(bestSnap, snapshotX) ? bestSnap : snapshotX;
            if (TryCompensatedCleanSwapPolish(swapStart, p, evalBasis, maxSteps: 14, rng, out int[] swapBest))
            {
                int swErr = CountFieldErrors(swapBest, p);
                if (swErr < bestErr)
                {
                    bestErr = swErr;
                    bestSnap = swapBest;
                }
            }

            // Stage 3: Coupled two-product residual-cell cancellation for inv == 0 clean minima where every standalone
            // 1-coordinate drop is exhausted: test small-spill (de1 <= 3) cell-clearing edits on product t1 paired with
            // a spill-cancelling edit on product t2 != t1 yielding net de1 + de2 < 0 under all four local laws.
            if (bestErr > 0)
            {
                if (curErr != bestErr || !y.AsSpan().SequenceEqual(bestSnap))
                {
                    bestSnap.CopyTo(y, 0);
                    for (int idx = 0; idx < y.Length; idx++)
                        y[idx] = Mod(y[idx], p);
                    res = FieldResidual(y, p);
                    curErr = bestErr;
                }
                else
                {
                    for (int idx = 0; idx < y.Length; idx++)
                        y[idx] = Mod(y[idx], p);
                }

                int nProd = y.Length / Width;
                int seenWords = (y.Length + 63) >> 6;
                Span<ulong> seenPos2 = stackalloc ulong[seenWords];
                Span<int> secondDeltas = stackalloc int[p];
                var activeErrCells = new List<int>(curErr);
                var bridges = new List<(int De1, int Pos1, int Val1)>(32);
                var candPos2 = new List<int>(64);

                for (int round = 0; round < 4 && curErr > 0; round++)
                {
                    activeErrCells.Clear();
                    for (int u = 0; u < 4096; u++)
                        if (res[u] != 0)
                            activeErrCells.Add(u);
                    if (activeErrCells.Count == 0)
                        break;

                    bool roundImproved = false;
                    int cellBudget = Math.Min(activeErrCells.Count, hasDual ? 24 : 40);
                    int cellOffset = rng.Next(activeErrCells.Count);
                    for (int ei = 0; ei < cellBudget && !roundImproved && curErr > 0; ei++)
                    {
                        int cell = activeErrCells[(cellOffset + ei) % activeErrCells.Count];
                        int errVal = Mod(res[cell], p);
                        if (errVal == 0)
                            continue;
                        int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                        bridges.Clear();
                        for (int t1 = 0; t1 < nProd; t1++)
                        {
                            int base1 = Width * t1;
                            for (int a1 = 0; a1 < 3; a1++)
                            {
                                int b1 = (a1 + 1) % 3, c1 = (a1 + 2) % 3;
                                int ca1 = a1 == 0 ? i0 : a1 == 1 ? i1 : i2;
                                int cb1 = b1 == 0 ? i0 : b1 == 1 ? i1 : i2;
                                int cc1 = c1 == 0 ? i0 : c1 == 1 ? i1 : i2;
                                int bv = y[base1 + 16 * b1 + cb1];
                                if (bv == 0)
                                    continue;
                                int cv = y[base1 + 16 * c1 + cc1];
                                if (cv == 0)
                                    continue;
                                int pos1 = base1 + 16 * a1 + ca1;
                                int orig1 = y[pos1];
                                int v1 = (orig1 + errVal * inv[bv * cv % p]) % p;
                                int de1 = SingleCoordErrorDelta(y, p, res, pos1, v1);
                                if (de1 <= 3)
                                    bridges.Add((de1, pos1, v1));
                            }
                        }
                        if (bridges.Count == 0)
                            continue;
                        bridges.Sort();

                        int bridgeCap = Math.Min(bridges.Count, 8);
                        for (int bi = 0; bi < bridgeCap && !roundImproved; bi++)
                        {
                            var (de1, pos1, v1) = bridges[bi];
                            int orig1 = y[pos1];
                            int t1 = pos1 / Width;
                            int a1 = pos1 % Width / 16, ca1 = pos1 % 16;
                            int offB1 = Width * t1 + 16 * ((a1 + 1) % 3);
                            int offC1 = Width * t1 + 16 * ((a1 + 2) % 3);

                            y[pos1] = v1;
                            ApplySingleCoordResidualDelta(y, p, res, pos1, orig1, v1);

                            seenPos2.Clear();
                            candPos2.Clear();
                            for (int jb = 0; jb < 16; jb++)
                            {
                                if (y[offB1 + jb] == 0)
                                    continue;
                                for (int kc = 0; kc < 16; kc++)
                                {
                                    if (y[offC1 + kc] == 0)
                                        continue;
                                    int uPrime = Index47(a1, ca1, (jb << 4) | kc);
                                    if (res[uPrime] == 0)
                                        continue;
                                    int j0 = uPrime >> 8, j1 = (uPrime >> 4) & 15, j2 = uPrime & 15;
                                    for (int t2 = 0; t2 < nProd; t2++)
                                    {
                                        if (t2 == t1)
                                            continue;
                                        int base2 = Width * t2;
                                        int u0 = y[base2 + j0], u1 = y[base2 + 16 + j1], u2 = y[base2 + 32 + j2];
                                        if (u1 != 0 && u2 != 0)
                                        {
                                            int p2 = base2 + j0;
                                            ulong bit = 1UL << (p2 & 63);
                                            if ((seenPos2[p2 >> 6] & bit) == 0)
                                            {
                                                seenPos2[p2 >> 6] |= bit;
                                                candPos2.Add(p2);
                                            }
                                        }
                                        if (u0 != 0 && u2 != 0)
                                        {
                                            int p2 = base2 + 16 + j1;
                                            ulong bit = 1UL << (p2 & 63);
                                            if ((seenPos2[p2 >> 6] & bit) == 0)
                                            {
                                                seenPos2[p2 >> 6] |= bit;
                                                candPos2.Add(p2);
                                            }
                                        }
                                        if (u0 != 0 && u1 != 0)
                                        {
                                            int p2 = base2 + 32 + j2;
                                            ulong bit = 1UL << (p2 & 63);
                                            if ((seenPos2[p2 >> 6] & bit) == 0)
                                            {
                                                seenPos2[p2 >> 6] |= bit;
                                                candPos2.Add(p2);
                                            }
                                        }
                                    }
                                }
                            }

                            int bestPos2 = -1, bestVal2 = -1, bestDeTot = 0;
                            for (int ci = 0; ci < candPos2.Count; ci++)
                            {
                                int pos2 = candPos2[ci];
                                int orig2 = y[pos2];
                                ScoreCoordinateValues(y, p, res, pos2, inv, secondDeltas);
                                for (int v2 = 0; v2 < p; v2++)
                                {
                                    if (v2 == orig2)
                                        continue;
                                    int deTot = de1 + secondDeltas[v2];
                                    if (deTot >= bestDeTot)
                                        continue;
                                    y[pos2] = v2;
                                    bool okPair = true;
                                    var b1List = CoordToBlocks216[pos1 % Width];
                                    for (int k = 0; k < b1List.Length; k++)
                                        if (!IsBlockClean4Law(y, p, b1List[k], inv))
                                        {
                                            okPair = false;
                                            break;
                                        }
                                    if (okPair)
                                    {
                                        var b2List = CoordToBlocks216[pos2 % Width];
                                        for (int k = 0; k < b2List.Length; k++)
                                            if (!IsBlockClean4Law(y, p, b2List[k], inv))
                                            {
                                                okPair = false;
                                                break;
                                            }
                                    }
                                    if (okPair && FullFeasible(y, p) && (!hasDual || IsDualFrameClean4Law(y, p, evalBasis)))
                                    {
                                        bestDeTot = deTot;
                                        bestPos2 = pos2;
                                        bestVal2 = v2;
                                    }
                                    y[pos2] = orig2;
                                }
                            }

                            if (bestPos2 >= 0)
                            {
                                int prev2 = y[bestPos2];
                                y[bestPos2] = bestVal2;
                                ApplySingleCoordResidualDelta(y, p, res, bestPos2, prev2, bestVal2);
                                curErr += bestDeTot;
                                roundImproved = true;
                                if (curErr < bestErr)
                                {
                                    bestErr = curErr;
                                    bestSnap = y.ToArray();
                                }
                                RunStrictSingleCoordDescent(16);
                            }
                            else
                            {
                                ApplySingleCoordResidualDelta(y, p, res, pos1, v1, orig1);
                                y[pos1] = orig1;
                            }
                        }
                    }
                    if (!roundImproved)
                        break;
                }
            }

            if (!ReferenceEquals(bestSnap, snapshotX))
            {
                int exactBestErr = CountFieldErrors(bestSnap, p);
                if (exactBestErr != bestErr)
                    throw new InvalidDataException($"PolishCleanRecordCpu residual drift ({exactBestErr} != {bestErr})");
            }
            improvedX = bestSnap;
            improvedErrors = bestErr;
            return bestErr < startErr && !ReferenceEquals(bestSnap, snapshotX);
        }
    }
}
