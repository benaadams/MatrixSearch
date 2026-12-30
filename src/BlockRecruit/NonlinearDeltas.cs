internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private sealed partial class NonlinearSystem
        {
            internal bool TryGenerate(int trial, int mSolve, ReadOnlySpan<bool> lockedCol48, Random rng,
                int[] cand, int[] cRes, out ulong activeNlMask, out bool adaptivePivot, ref bool adaptiveTried)
            {
                activeNlMask = 0;
                DrawFirstLeg(trial, rng);
                if (!ReduceWitnesses(mSolve, trial, ref adaptiveTried, out adaptivePivot))
                    return false;
                DrawSecondLeg(trial, lockedCol48, rng);
                MaterializeCandidate(cand, cRes, out activeNlMask);
                return true;
            }

            private void MaterializeCandidate(int[] cand, int[] cRes, out ulong activeNlMask)
            {
                activeNlMask = 0;
                baseX.CopyTo(cand, 0);
                res.CopyTo(cRes, 0);
                for (int sl = 0; sl < k; sl++)
                {
                    bool hasDa = false, hasDb = false;
                    for (int c = 0; c < 16; c++)
                    {
                        if (deltaA[16 * sl + c] != 0)
                            hasDa = true;
                        if (deltaB[16 * sl + c] != 0)
                            hasDb = true;
                    }
                    // Include product t in nonlinearMask iff BOTH non-fixed legs genuinely change relative to baseX.
                    if (!hasDa || !hasDb)
                        continue;
                    var (t, fAx, _) = chosen[sl];
                    int ori = curOri[sl];
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int offA = Width * t + 16 * aAx, offB = Width * t + 16 * bAx;
                    for (int c = 0; c < 16; c++)
                    {
                        int da = deltaA[16 * sl + c], db = deltaB[16 * sl + c];
                        if (da != 0)
                            ApplyDelta(cand, cRes, offA + c, da);
                        if (db != 0)
                            ApplyDelta(cand, cRes, offB + c, db);
                    }
                    if (!baseX.AsSpan(offA, 16).SequenceEqual(cand.AsSpan(offA, 16)) &&
                        !baseX.AsSpan(offB, 16).SequenceEqual(cand.AsSpan(offB, 16)))
                    {
                        activeNlMask |= 1UL << t;
                    }
                }
            }

            // Recomputes required second-leg cover flags and exact invisible-cell cancelling targets for the current
            // orientation curOri and fixed first-leg deltaA.
            private void RefreshRequiredSecondLegTargets()
            {
                Array.Clear(isReqCbCol, 0, colsB);
                Array.Clear(exactTargetDb, 0, colsB);
                for (int sl = 0; sl < k; sl++)
                {
                    var uList = assignedInvCells[sl];
                    if (uList.Count == 0)
                        continue;
                    var (t, fAx, _) = chosen[sl];
                    int ori = curOri[sl];
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                    int offA = Width * t + 16 * aAx, offF = Width * t + 16 * fAx;

                    for (int ui = 0; ui < uList.Count; ui++)
                    {
                        int cell = uList[ui];
                        int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15, cf = (cell >> shF) & 15;
                        int col = 16 * sl + cb;
                        isReqCbCol[col] = true;
                        if (exactTargetDb[col] == 0)
                        {
                            int effA = Mod(baseX[offA + ca] + deltaA[16 * sl + ca], p);
                            int fv = Mod(baseX[offF + cf], p);
                            if (effA != 0 && fv != 0)
                                exactTargetDb[col] = Mod(res[cell], p) * inv[effA * fv % p] % p;
                        }
                    }
                    for (int cb = 0; cb < 16; cb++)
                        if (isReqCbCol[16 * sl + cb] && exactTargetDb[16 * sl + cb] == 0)
                            exactTargetDb[16 * sl + cb] = 1;
                }
            }

            // Exact alternating bilinear cokernel solver over F_p:
            // pulls back deduplicated violated full-cokernel HomogeneousQuotient rows into active guards, then
            // alternates solving for deltaA with deltaB fixed (via precomputed transpose coupling ori ^ 1) and
            // solving for deltaB with deltaA fixed across ALL m inhomogeneous witnesses + active homogeneous guards
            // simultaneously, retaining the best eligible intermediate candidate across half-steps.
            internal bool TryAlternatingCokernelRefine(
                int trial, ReadOnlySpan<bool> lockedCol48, HomogeneousQuotient quotient,
                (int Cell, int Weight)[][] witnesses, Random rng,
                int[] stepCand, int[] stepRes, ref bool adaptiveTried,
                Func<int[], int[], ulong, bool, (bool Accepted, bool StopEarly)> evaluateHalfStep)
            {
                if (m <= 0 || k <= 0)
                    return false;

                Span<int> initOri = stackalloc int[k];
                Span<int> initDa = stackalloc int[colsB];
                Span<int> initDb = stackalloc int[colsB];
                curOri.AsSpan().CopyTo(initOri);
                deltaA.AsSpan().CopyTo(initDa);
                deltaB.AsSpan().CopyTo(initDb);

                Span<int> bestOri = stackalloc int[k];
                Span<int> bestDa = stackalloc int[colsB];
                Span<int> bestDb = stackalloc int[colsB];

                List<(int Cell, int Weight)[]> cuts = [];
                bool anyAccepted = false;

                for (int half = 0; half < 4; half++)
                {
                    cuts.Clear();
                    var curCheck = quotient.Check(stepRes, cuts);
                    if (curCheck.LinearCompatible && half > 0)
                        break;
                    if (AddedGuards < MaxAdaptiveGuards)
                    {
                        foreach (var cut in cuts)
                            AddGuard(cut, lockedCol48);
                    }

                    // Flip orientation on every slot and swap deltaA <-> deltaB so the previously solved
                    // second leg becomes the fixed linear operator for solving the opposite leg!
                    for (int sl = 0; sl < k; sl++)
                    {
                        curOri[sl] ^= 1;
                        int baseSl = 16 * sl;
                        for (int c = 0; c < 16; c++)
                            (deltaA[baseSl + c], deltaB[baseSl + c]) = (deltaB[baseSl + c], deltaA[baseSl + c]);
                    }
                    RefreshRequiredSecondLegTargets();

                    if (!ReduceWitnesses(m, trial + 17 * (half + 1), ref adaptiveTried, out bool halfAdaptive,
                        requireConsistentWitnesses: true))
                    {
                        break;
                    }
                    DrawSecondLeg(trial + 17 * (half + 1), lockedCol48, rng);
                    MaterializeCandidate(stepCand, stepRes, out ulong stepMask);
                    if (stepMask == 0 || CountAnnihilatedWitnesses(witnesses, stepRes, p) < m)
                        break;

                    var (accepted, stopEarly) = evaluateHalfStep(stepCand, stepRes, stepMask, halfAdaptive);
                    if (accepted)
                    {
                        anyAccepted = true;
                        curOri.AsSpan().CopyTo(bestOri);
                        deltaA.AsSpan().CopyTo(bestDa);
                        deltaB.AsSpan().CopyTo(bestDb);
                    }
                    if (stopEarly)
                        break;
                }

                if (anyAccepted)
                {
                    bestOri.CopyTo(curOri);
                    bestDa.CopyTo(deltaA);
                    bestDb.CopyTo(deltaB);
                }
                else
                {
                    initOri.CopyTo(curOri);
                    initDa.CopyTo(deltaA);
                    initDb.CopyTo(deltaB);
                }
                RefreshRequiredSecondLegTargets();
                return anyAccepted;
            }

            // Update one coordinate at a time so the second edit sees the first
            // leg's new value and includes the mixed term exactly once.
            private void ApplyDelta(int[] cand, int[] cRes, int index, int delta)
            {
                int old = cand[index];
                int value = (Mod(old, p) + delta) % p;
                ApplySingleCoordResidualDelta(cand, p, cRes, index, old, value);
                cand[index] = value;
            }

            private void DrawFirstLeg(int trial, Random rng)
            {
                Span<int> cbAnchorCa = stackalloc int[16];
                Span<int> cbAnchorRatio = stackalloc int[16];
                Array.Clear(deltaA, 0, deltaA.Length);
                Array.Clear(isReqCbCol, 0, colsB);
                Array.Clear(exactTargetDb, 0, colsB);

                for (int sl = 0; sl < k; sl++)
                {
                    var (t, fAx, _) = chosen[sl];
                    int ori = (trial >= 4 && ((trial + sl) & 1) == 1) ? (1 - preferredOri[sl]) : preferredOri[sl];
                    curOri[sl] = ori;
                    int ko = 2 * sl + ori;
                    int aAx = ori == 0 ? (fAx + 1) % 3 : (fAx + 2) % 3;
                    int bAx = ori == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int shF = 8 - 4 * fAx, shA = 8 - 4 * aAx, shB = 8 - 4 * bAx;
                    int offA = Width * t + 16 * aAx, offF = Width * t + 16 * fAx;
                    ushort rCa = reqCaMaskOri[ko];

                    if (rCa != 0)
                    {
                        var uList = assignedInvCells[sl];
                        // Open every required first-leg coordinate in rCa, propagating exact ratios across shared cb fibres
                        // when two assigned invisible cells share cb so a single deltaB[cb] can cancel both simultaneously.
                        cbAnchorCa.Fill(-1);
                        cbAnchorRatio.Clear();
                        for (int ui = 0; ui < uList.Count; ui++)
                        {
                            int cell = uList[ui];
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15, cf = (cell >> shF) & 15;
                            int fv = Mod(baseX[offF + cf], p);
                            if (fv == 0)
                                continue;
                            int rhsOverF = Mod(res[cell], p) * inv[fv] % p;
                            if (rhsOverF == 0)
                                continue;
                            if (cbAnchorCa[cb] < 0)
                            {
                                cbAnchorCa[cb] = ca;
                                cbAnchorRatio[cb] = rhsOverF;
                            }
                            else if (deltaA[16 * sl + ca] == 0 && cbAnchorCa[cb] != ca && deltaA[16 * sl + cbAnchorCa[cb]] != 0)
                            {
                                int baseDa = deltaA[16 * sl + cbAnchorCa[cb]];
                                int linkedDa = baseDa * rhsOverF % p * inv[cbAnchorRatio[cb]] % p;
                                if (linkedDa != 0 && Mod(baseX[offA + ca] + linkedDa, p) != 0)
                                    deltaA[16 * sl + ca] = linkedDa;
                            }
                        }

                        for (int ca = 0; ca < 16; ca++)
                        {
                            if (((rCa >> ca) & 1) == 0 || deltaA[16 * sl + ca] != 0)
                                continue;
                            int curVal = Mod(baseX[offA + ca], p);
                            int bestDa = 0, bestSp = int.MaxValue, bestBal = int.MaxValue;
                            for (int dTry = 1; dTry < p; dTry++)
                            {
                                int da = 1 + (dTry - 1 + trial + sl) % (p - 1);
                                int nextVal = (curVal + da) % p;
                                if (nextVal == 0)
                                    continue;
                                int sp = ScoreFirstLegLinearSpill(t, aAx, bAx, fAx, ca, da) + (trial > 0 ? rng.Next(3) : 0);
                                int bal = Math.Min(nextVal, p - nextVal);
                                if (sp < bestSp || (sp == bestSp && bal < bestBal))
                                {
                                    bestSp = sp;
                                    bestBal = bal;
                                    bestDa = da;
                                }
                            }
                            deltaA[16 * sl + ca] = bestDa != 0 ? bestDa : DrawNonCancellingDelta(curVal, p, rng);

                            // Propagate newly chosen anchor coordinate to any linked ca sharing a cb fibre.
                            for (int ui = 0; ui < uList.Count; ui++)
                            {
                                int cell = uList[ui];
                                int uCa = (cell >> shA) & 15, uCb = (cell >> shB) & 15, uCf = (cell >> shF) & 15;
                                if (cbAnchorCa[uCb] != ca || uCa == ca || deltaA[16 * sl + uCa] != 0)
                                    continue;
                                int fv = Mod(baseX[offF + uCf], p);
                                if (fv == 0)
                                    continue;
                                int rhsOverF = Mod(res[cell], p) * inv[fv] % p;
                                int linkedDa = deltaA[16 * sl + ca] * rhsOverF % p * inv[cbAnchorRatio[uCb]] % p;
                                if (linkedDa != 0 && Mod(baseX[offA + uCa] + linkedDa, p) != 0)
                                    deltaA[16 * sl + uCa] = linkedDa;
                            }
                        }

                        // Record required second-leg columns and exact invisible-cell cancelling target values for deltaB.
                        for (int ui = 0; ui < uList.Count; ui++)
                        {
                            int cell = uList[ui];
                            int ca = (cell >> shA) & 15, cb = (cell >> shB) & 15, cf = (cell >> shF) & 15;
                            int col = 16 * sl + cb;
                            isReqCbCol[col] = true;
                            if (exactTargetDb[col] == 0)
                            {
                                int effA = Mod(baseX[offA + ca] + deltaA[16 * sl + ca], p);
                                int fv = Mod(baseX[offF + cf], p);
                                if (effA != 0 && fv != 0)
                                    exactTargetDb[col] = Mod(res[cell], p) * inv[effA * fv % p] % p;
                            }
                        }
                        for (int cb = 0; cb < 16; cb++)
                            if (isReqCbCol[16 * sl + cb] && exactTargetDb[16 * sl + cb] == 0)
                                exactTargetDb[16 * sl + cb] = 1;
                    }
                    else
                    {
                        var caOpts = trial < 10 ? preferredCaPerSlotOri[ko] : activeCaPerSlotOri[ko];
                        if (caOpts.Length == 0)
                            continue;
                        int rowMask4 = 0, colMask4 = 0;
                        for (int c = 0; c < 16; c++)
                            if (Mod(baseX[offA + c], p) != 0)
                            {
                                rowMask4 |= 1 << (c >> 2);
                                colMask4 |= 1 << (c & 3);
                            }
                        int bestC1 = caOpts[0], bestDa = 1, bestSp = int.MaxValue, bestHits = -1, bestBal = int.MaxValue;
                        int sampleCnt = Math.Min(caOpts.Length, 6);
                        for (int si = 0; si < sampleCnt; si++)
                        {
                            int candC = caOpts[(si + trial + sl) % caOpts.Length];
                            int curVal = Mod(baseX[offA + candC], p);
                            int da = DrawPreferSmallDelta(curVal, p, rng);
                            int nextVal = (curVal + da) % p;
                            bool inRow = ((rowMask4 >> (candC >> 2)) & 1) != 0;
                            bool inCol = ((colMask4 >> (candC & 3)) & 1) != 0;
                            int boxPen = inRow && inCol ? 0 : (inRow || inCol ? 2 : 4);
                            int sp = (curVal == 0 ? 0 : 4) + boxPen + ScoreFirstLegLinearSpill(t, aAx, bAx, fAx, candC, da);
                            int hits = witnessCaHitsOri[16 * ko + candC];
                            int bal = Math.Min(nextVal, p - nextVal);
                            if (sp < bestSp || (sp == bestSp && (hits > bestHits || (hits == bestHits && bal < bestBal))))
                            {
                                bestSp = sp;
                                bestHits = hits;
                                bestBal = bal;
                                bestC1 = candC;
                                bestDa = da;
                            }
                        }
                        deltaA[16 * sl + bestC1] = bestDa;
                    }
                }
            }

            // Exact zero-cell linear spill scorer for setting deltaA[ca] = daVal on slot (t, aAx, bAx, fAx).
            private int ScoreFirstLegLinearSpill(int prod, int aAx, int bAx, int fAx, int ca, int daVal)
            {
                int offB = Width * prod + 16 * bAx, offF = Width * prod + 16 * fAx;
                int spill = 0;
                for (int jb = 0; jb < 16; jb++)
                {
                    int bv = Mod(baseX[offB + jb], p);
                    if (bv == 0)
                        continue;
                    int dab = daVal * bv % p;
                    for (int kf = 0; kf < 16; kf++)
                    {
                        int fv = Mod(baseX[offF + kf], p);
                        if (fv == 0)
                            continue;
                        int idx = aAx switch
                        {
                            0 => bAx == 1 ? (ca << 8) | (jb << 4) | kf : (ca << 8) | (kf << 4) | jb,
                            1 => bAx == 2 ? (kf << 8) | (ca << 4) | jb : (jb << 8) | (ca << 4) | kf,
                            _ => bAx == 0 ? (jb << 8) | (kf << 4) | ca : (kf << 8) | (jb << 4) | ca,
                        };
                        int rv = Mod(res[idx], p);
                        if (rv == 0)
                            spill += 2;
                        else if ((rv - dab * fv) % p == 0)
                            spill -= 3;
                    }
                }
                return spill;
            }

            private void DrawSecondLeg(int trial, ReadOnlySpan<bool> lockedCol48, Random rng)
            {
                Array.Clear(deltaB, 0, colsB);
                for (int r = 0; r < rkG; r++)
                    deltaB[pivColG[r]] = matG[r * strideG + colsB];

                // Set free cover columns to exact cancelling values, adjusting the
                // pivots along the nullspace to keep all retained equations valid.
                for (int col = 0; col < colsB; col++)
                {
                    if (!isReqCbCol[col] || isPivCol[col])
                        continue;
                    int sl = col / 16, cb = col % 16;
                    int fAx = chosen[sl].FixedAxis;
                    int bAx = curOri[sl] == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    int curB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + cb], p);
                    int v = exactTargetDb[col];
                    if (v == 0 || (curB + v) % p == 0)
                        v = DrawNonCancellingDelta(curB, p, rng);
                    deltaB[col] = v;
                    for (int r = 0; r < rkG; r++)
                    {
                        int coeff = matG[r * strideG + col];
                        if (coeff != 0)
                            deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - v * coeff, p);
                    }
                }
                RepairVanishingPivots(lockedCol48);
                ActivateRequiredSlots(trial, lockedCol48);
            }

            // Change a free column if a required pivot would vanish. Keep all
            // other required coordinates active.
            private void RepairVanishingPivots(ReadOnlySpan<bool> lockedCol48)
            {
                for (int rPiv = 0; rPiv < rkG; rPiv++)
                {
                    int pCol = pivColG[rPiv];
                    if (!isReqCbCol[pCol])
                        continue;
                    int pSl = pCol / 16, pCb = pCol % 16;
                    int pFAx = chosen[pSl].FixedAxis;
                    int pBAx = curOri[pSl] == 0 ? (pFAx + 2) % 3 : (pFAx + 1) % 3;
                    int baseValP = Mod(baseX[Width * chosen[pSl].Prod + 16 * pBAx + pCb], p);
                    if ((baseValP + deltaB[pCol]) % p != 0)
                        continue;

                    bool fixedPivot = false;
                    for (int passAux = 0; passAux < 2 && !fixedPivot; passAux++)
                    {
                        for (int auxCol = 0; auxCol < colsB && !fixedPivot; auxCol++)
                        {
                            if (isPivCol[auxCol])
                                continue;
                            if (passAux == 0 && isReqCbCol[auxCol])
                                continue;
                            if (passAux == 1 && !isReqCbCol[auxCol])
                                continue;
                            if (matG[rPiv * strideG + auxCol] == 0)
                                continue;
                            int aSl = auxCol / 16, aCb = auxCol % 16;
                            int aFAx = chosen[aSl].FixedAxis;
                            int aBAx = curOri[aSl] == 0 ? (aFAx + 2) % 3 : (aFAx + 1) % 3;
                            if (lockedCol48[16 * aBAx + aCb])
                                continue;
                            int baseAux = Mod(baseX[Width * chosen[aSl].Prod + 16 * aBAx + aCb], p);

                            for (int dVal = 1; dVal < p; dVal++)
                            {
                                int newAux = (deltaB[auxCol] + dVal) % p;
                                if (isReqCbCol[auxCol] && (newAux == 0 || (baseAux + newAux) % p == 0))
                                    continue;
                                bool safe = true;
                                for (int r = 0; r < rkG; r++)
                                {
                                    int cR = matG[r * strideG + auxCol];
                                    if (cR == 0)
                                        continue;
                                    int oCol = pivColG[r];
                                    if (!isReqCbCol[oCol])
                                        continue;
                                    int oSl = oCol / 16, oCb = oCol % 16;
                                    int oFAx = chosen[oSl].FixedAxis;
                                    int oBAx = curOri[oSl] == 0 ? (oFAx + 2) % 3 : (oFAx + 1) % 3;
                                    int oBase = Mod(baseX[Width * chosen[oSl].Prod + 16 * oBAx + oCb], p);
                                    int oNew = Mod(deltaB[oCol] - dVal * cR, p);
                                    if (oNew == 0 || (oBase + oNew) % p == 0)
                                    {
                                        safe = false;
                                        break;
                                    }
                                }
                                if (safe)
                                {
                                    deltaB[auxCol] = newAux;
                                    for (int r = 0; r < rkG; r++)
                                    {
                                        int cR = matG[r * strideG + auxCol];
                                        if (cR != 0)
                                            deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - dVal * cR, p);
                                    }
                                    fixedPivot = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // Even a required slot with no assigned cells must move two legs.
            private void ActivateRequiredSlots(int trial, ReadOnlySpan<bool> lockedCol48)
            {
                for (int sl = 0; sl < reqCoverSlots; sl++)
                {
                    bool hasSlotB = false;
                    for (int c = 0; c < 16; c++)
                        if (deltaB[16 * sl + c] != 0)
                        {
                            hasSlotB = true;
                            break;
                        }
                    if (hasSlotB)
                        continue;
                    int fAx = chosen[sl].FixedAxis;
                    int bAx = curOri[sl] == 0 ? (fAx + 2) % 3 : (fAx + 1) % 3;
                    for (int cb = 0; cb < 16; cb++)
                    {
                        int freeCol = 16 * sl + ((cb + trial) & 15);
                        if (isPivCol[freeCol] || lockedCol48[16 * bAx + (freeCol & 15)])
                            continue;
                        int baseB = Mod(baseX[Width * chosen[sl].Prod + 16 * bAx + (freeCol & 15)], p);
                        for (int v = 1; v < p; v++)
                        {
                            if ((baseB + v) % p == 0)
                                continue;
                            bool safe = true;
                            for (int r = 0; r < rkG; r++)
                            {
                                int cR = matG[r * strideG + freeCol];
                                if (cR == 0 || !isReqCbCol[pivColG[r]])
                                    continue;
                                int oCol = pivColG[r];
                                int oSl = oCol / 16, oCb = oCol % 16;
                                int oFAx = chosen[oSl].FixedAxis;
                                int oBAx = curOri[oSl] == 0 ? (oFAx + 2) % 3 : (oFAx + 1) % 3;
                                int oBase = Mod(baseX[Width * chosen[oSl].Prod + 16 * oBAx + oCb], p);
                                int oNew = Mod(deltaB[oCol] - v * cR, p);
                                if (oNew == 0 || (oBase + oNew) % p == 0)
                                {
                                    safe = false;
                                    break;
                                }
                            }
                            if (safe)
                            {
                                deltaB[freeCol] = v;
                                for (int r = 0; r < rkG; r++)
                                    if (matG[r * strideG + freeCol] != 0)
                                        deltaB[pivColG[r]] = Mod(deltaB[pivColG[r]] - v * matG[r * strideG + freeCol], p);
                                break;
                            }
                        }
                        break;
                    }
                }
            }

            private static int DrawNonCancellingDelta(int curValModP, int prime, Random random)
            {
                if (curValModP == 0 || prime <= 2)
                    return 1 + random.Next(prime - 1);
                int cancel = prime - curValModP;
                int raw = 1 + random.Next(prime - 2);
                return raw >= cancel ? raw + 1 : raw;
            }

            private static int DrawPreferSmallDelta(int curValModP, int prime, Random random)
            {
                if (prime <= 3 || (random.Next(4) == 0))
                    return DrawNonCancellingDelta(curValModP, prime, random);
                int cand = random.Next(2) == 0 ? 1 : prime - 1;
                if ((curValModP + cand) % prime != 0)
                    return cand;
                int alt = prime - cand;
                return (curValModP + alt) % prime != 0 ? alt : DrawNonCancellingDelta(curValModP, prime, random);
            }
        }
    }
}
