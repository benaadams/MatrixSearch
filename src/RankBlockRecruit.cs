using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Build one nonlinearly recruited seed for a deficient <2, 2, 2> block (either < 7 active products
        // or failing the 4D local leg-span / 16D local paired-rank check), simultaneously opening missing legs
        // and missing 4D subspace directions while returning the recruited product mask + spillover window.
        internal static bool TryCreateBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed, bool strassenMode,
            out int[] workX, out int blockId, out bool unappliedFrame, out ulong recruitedBlockMask, out int[] windowIds) =>
            TryCreateBlockRecruitProposal(sourceX, p, basisInv48, seed, strassenMode,
                out workX, out blockId, out unappliedFrame, out recruitedBlockMask, out windowIds, out _);

        internal static bool TryCreateBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed, bool strassenMode,
            out int[] workX, out int blockId, out bool unappliedFrame, out ulong recruitedBlockMask,
            out int[] windowIds, out bool grouped)
        {
            grouped = false;
            var rng = new Random(seed);
            int[] res0 = FieldResidual(sourceX, p);
            var sub = Evaluate216(sourceX, p, basisInv48, res0);
            bool spanOnlyMode = sub.DeficientBlocks == 0 || sub.MinActive >= 7;
            if (spanOnlyMode && sub.SpanDeficientBlocks == 0 && sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
            {
                bool idBasis = basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48);
                // When the candidate passes all four local <2, 2, 2> laws in the working frame, use ShearPanel8
                // on alternate recruitment turns to expose defective blocks in a failing elementary basis frame
                // and repair them while holding the original working frame's four laws protected via shearedBasis.
                if (idBasis && (seed & 1) == 1)
                {
                    Span<int> inv = stackalloc int[p];
                    for (int v = 1; v < p; v++)
                        inv[v] = Reciprocal(v, p);
                    int[] shearedX = new int[sourceX.Length];
                    int startSh = ((seed >> 1) & int.MaxValue) % ShearPanel8.Length;
                    bool foundSingleShearDefect = false;
                    for (int si = 0; si < ShearPanel8.Length; si++)
                    {
                        var sh = ShearPanel8[(startSh + si) % ShearPanel8.Length];
                        ApplyElementaryShear(sourceX, shearedX, p, sh.Axis, sh.I, sh.J, sh.Sign);
                        int badShearBlock = -1;
                        for (int b = 0; b < 216; b++)
                        {
                            if (!IsBlockClean4Law(shearedX, p, b, inv))
                            {
                                badShearBlock = b;
                                break;
                            }
                        }
                        if (badShearBlock < 0)
                            continue;
                        foundSingleShearDefect = true;

                        int[] shearedBasis = ComposeShearBasisInv48(null, p, sh.Axis, sh.I, sh.J, sh.Sign);
                        if (TryOpenPairedAndRankSumDeficits(shearedX, p, shearedBasis, [], includeRankSums: true,
                            maxOpenSteps: 14, maxPolishSteps: 24, rng, out int[] fixedSheared, out ulong shearEdited))
                        {
                            int[] restored = new int[sourceX.Length];
                            ApplyElementaryShear(fixedSheared, restored, p, sh.Axis, sh.I, sh.J, -sh.Sign);
                            bool workingStillClean = FullFeasible(restored, p);
                            for (int b = 0; workingStillClean && b < 216; b++)
                                if (!IsBlockClean4Law(restored, p, b, inv))
                                    workingStillClean = false;
                            if (workingStillClean)
                            {
                                if (TryCompensatedCleanSwapPolish(restored, p, null, maxSteps: 16, rng, out int[] shearPolished))
                                    restored = shearPolished;
                                int nSh = restored.Length / Width;
                                int wSh = Math.Min(24, nSh);
                                int[] shRes = FieldResidual(restored, p);
                                int[] shQuot = SelectQuotientWindow(restored, shRes, p, wSh, rng, out _);
                                var shWin = new HashSet<int>(wSh);
                                for (ulong bm = shearEdited; bm != 0 && shWin.Count < Math.Min(12, wSh); bm &= bm - 1)
                                    shWin.Add(BitOperations.TrailingZeroCount(bm));
                                foreach (int t in shQuot)
                                {
                                    if (shWin.Count >= wSh)
                                        break;
                                    shWin.Add(t);
                                }
                                for (int t = 0; t < nSh && shWin.Count < wSh; t++)
                                    shWin.Add(t);
                                workX = restored;
                                blockId = badShearBlock;
                                unappliedFrame = false;
                                recruitedBlockMask = 0;
                                windowIds = [.. shWin];
                                return windowIds.Length > 0;
                            }
                        }
                        break;
                    }

                    // When all eight single-axis shears pass (0/8 saturation on ShearPanel8), probe the 12-cut
                    // coupled two-shear SL_4(F_p)^3 panel SecondaryPlaneCutPanel12 to expose oblique two-mode
                    // <2, 2, 2> block deficits and repair them under the composed inverse frame.
                    if (!foundSingleShearDefect)
                    {
                        int[] scratchX = new int[sourceX.Length];
                        int startPc = ((seed >> 4) & int.MaxValue) % SecondaryPlaneCutPanel12.Length;
                        for (int ci = 0; ci < SecondaryPlaneCutPanel12.Length; ci++)
                        {
                            ref readonly var cut = ref SecondaryPlaneCutPanel12[(startPc + ci) % SecondaryPlaneCutPanel12.Length];
                            ApplyCompoundPlaneCutShear(sourceX, shearedX, scratchX, p, in cut);
                            int badCutBlock = -1;
                            for (int b = 0; b < 216; b++)
                            {
                                if (!IsBlockClean4Law(shearedX, p, b, inv))
                                {
                                    badCutBlock = b;
                                    break;
                                }
                            }
                            if (badCutBlock < 0)
                                continue;

                            int[] cutBasis = ComposeCompoundPlaneCutBasisInv48(null, p, in cut);
                            if (TryOpenPairedAndRankSumDeficits(shearedX, p, cutBasis, [], includeRankSums: true,
                                maxOpenSteps: 14, maxPolishSteps: 24, rng, out int[] fixedCut, out ulong cutEdited))
                            {
                                int[] restored = new int[sourceX.Length];
                                InvertCompoundPlaneCutShear(fixedCut, restored, scratchX, p, in cut);
                                bool workingStillClean = FullFeasible(restored, p);
                                for (int b = 0; workingStillClean && b < 216; b++)
                                    if (!IsBlockClean4Law(restored, p, b, inv))
                                        workingStillClean = false;
                                if (workingStillClean)
                                {
                                    if (TryCompensatedCleanSwapPolish(restored, p, null, maxSteps: 16, rng, out int[] cutPolished))
                                        restored = cutPolished;
                                    int nPc = restored.Length / Width;
                                    int wPc = Math.Min(24, nPc);
                                    int[] pcRes = FieldResidual(restored, p);
                                    int[] pcQuot = SelectQuotientWindow(restored, pcRes, p, wPc, rng, out _);
                                    var pcWin = new HashSet<int>(wPc);
                                    for (ulong bm = cutEdited; bm != 0 && pcWin.Count < Math.Min(12, wPc); bm &= bm - 1)
                                        pcWin.Add(BitOperations.TrailingZeroCount(bm));
                                    foreach (int t in pcQuot)
                                    {
                                        if (pcWin.Count >= wPc)
                                            break;
                                        pcWin.Add(t);
                                    }
                                    for (int t = 0; t < nPc && pcWin.Count < wPc; t++)
                                        pcWin.Add(t);
                                    workX = restored;
                                    blockId = badCutBlock;
                                    unappliedFrame = false;
                                    recruitedBlockMask = 0;
                                    windowIds = [.. pcWin];
                                    return windowIds.Length > 0;
                                }
                            }
                            break;
                        }
                    }
                }

                bool cleanOrig = !idBasis && (seed & 3) == 0;
                int[] cleanBase = cleanOrig ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
                int[]? cleanBasis = cleanOrig ? InvertFrame48(basisInv48, p) : basisInv48;
                if (TryCompensatedCleanSwapPolish(cleanBase, p, cleanBasis, maxSteps: 24, rng, out int[] cleanPolished))
                    cleanBase = cleanPolished;
                int[] cRes = FieldResidual(cleanBase, p);
                int wClean = Math.Min(24, cleanBase.Length / Width);
                workX = cleanBase;
                blockId = 0;
                unappliedFrame = cleanOrig;
                recruitedBlockMask = 0;
                windowIds = SelectQuotientWindow(cleanBase, cRes, p, wClean, rng, out _);
                return windowIds.Length > 0;
            }

            bool wantOrig = spanOnlyMode ? sub.WorstSpanFromOriginalFrame : sub.WorstFromOriginalFrame;
            unappliedFrame = wantOrig && basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48);
            int[] baseX = unappliedFrame ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
            int[] baseRes = unappliedFrame ? FieldResidual(baseX, p) : res0;
            if (unappliedFrame)
                sub = Evaluate216SingleFrame(baseX, baseRes, fromOriginalFrame: false, p: p);

            if (spanOnlyMode && sub.SpanDeficientBlocks == 0)
            {
                // All 216 blocks already pass >=7 activity and 4D local spans: directly open zero coordinates
                // increasing deficient 16D paired ranks and >=8 local 2x2 matrix-rank sums in a private buffer,
                // then polish before returning an unlocked-target window.
                int[]? evalBasis = unappliedFrame ? InvertFrame48(basisInv48, p) : basisInv48;
                bool enforceSums = strassenMode || sub.PairedDeficientBlocks == 0;
                if (!TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, [], enforceSums, 20, 36, rng,
                        out int[] yPair, out ulong pairEdited) &&
                    !TryApplyWitnessCoupledEscape(baseX, p, evalBasis, [], rng, out yPair, out int escProd))
                {
                    workX = sourceX;
                    blockId = 0;
                    unappliedFrame = false;
                    recruitedBlockMask = 0;
                    windowIds = [];
                    return false;
                }
                else if (pairEdited == 0 && !yPair.AsSpan().SequenceEqual(baseX))
                {
                    for (int t = 0; t < baseX.Length / Width; t++)
                        if (!yPair.AsSpan(Width * t, Width).SequenceEqual(baseX.AsSpan(Width * t, Width)))
                            pairEdited |= 1UL << t;
                }
                blockId = sub.WorstSpanBlock >= 0 ? sub.WorstSpanBlock : 0;
                int nPair = yPair.Length / Width;
                int[] pairRes = FieldResidual(yPair, p);
                int pairWinW = Math.Min(24, nPair);
                int[] pairQuot = SelectQuotientWindow(yPair, pairRes, p, pairWinW, rng, out _);
                var pairWinSet = new HashSet<int>(pairWinW);
                for (ulong b = pairEdited; b != 0 && pairWinSet.Count < Math.Min(12, pairWinW); b &= b - 1)
                    pairWinSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in pairQuot)
                {
                    if (pairWinSet.Count >= pairWinW)
                        break;
                    pairWinSet.Add(t);
                }
                for (int t = 0; t < nPair && pairWinSet.Count < pairWinW; t++)
                    pairWinSet.Add(t);
                workX = yPair;
                recruitedBlockMask = 0; // Keep repaired block editable for linear error cancellation while accept guards deficits.
                windowIds = [.. pairWinSet];
                return true;
            }

            if (spanOnlyMode)
            {
                if (sub.WorstSpanBlock < 0)
                {
                    workX = sourceX;
                    blockId = 0;
                    unappliedFrame = false;
                    recruitedBlockMask = 0;
                    windowIds = [];
                    return false;
                }
                blockId = sub.WorstSpanBlock;
                int nSpan = baseX.Length / Width;
                int[] ySpan = baseX.ToArray();
                ulong spanActive = sub.WorstSpanActiveMask;
                ulong redundantActive = spanActive & ~sub.WorstSpanCoLoopsMask;
                var coordsSpan = BlockCoords216[blockId];
                ulong spanTeam = spanActive;

                if (strassenMode && rng.Next(2) == 0)
                {
                    // Replace up to 7 active products (preferring redundant non-co-loops first) with a full-span gauged Strassen block.
                    var scheme = BuildGaugedStrassen2x2(blockId, p, rng);
                    var teamList = new List<int>(8);
                    for (ulong b = redundantActive; b != 0 && teamList.Count < 7; b &= b - 1)
                        teamList.Add(BitOperations.TrailingZeroCount(b));
                    for (ulong b = spanActive & ~redundantActive; b != 0 && teamList.Count < 7; b &= b - 1)
                        teamList.Add(BitOperations.TrailingZeroCount(b));
                    for (int sj = 0; sj < Math.Min(7, teamList.Count); sj++)
                    {
                        int t = teamList[sj];
                        for (int a = 0; a < 3; a++)
                            foreach (int c in coordsSpan[a])
                                ySpan[Width * t + 16 * a + c] = scheme[sj][16 * a + c];
                    }
                }
                else
                {
                    // Directly inject missing 4D basis coordinates onto redundant active products or newly opened outside donors,
                    // while leaving non-intersecting already-exact blocks undisturbed.
                    ulong exactTouchMask = 0;
                    for (int eb = 0; eb < 216; eb++)
                    {
                        if (eb == blockId)
                            continue;
                        var ebc = BlockCoords216[eb];
                        bool isExact = true;
                        for (int i0 = 0; i0 < 4 && isExact; i0++)
                            for (int i1 = 0; i1 < 4 && isExact; i1++)
                                for (int i2 = 0; i2 < 4; i2++)
                                    if (baseRes[(ebc[0][i0] << 8) | (ebc[1][i1] << 4) | ebc[2][i2]] != 0)
                                    {
                                        isExact = false;
                                        break;
                                    }
                        if (!isExact)
                            continue;
                        for (int t = 0; t < nSpan; t++)
                        {
                            bool actE = true;
                            for (int a = 0; a < 3; a++)
                            {
                                int off = Width * t + 16 * a;
                                if (ySpan[off + ebc[a][0]] == 0 && ySpan[off + ebc[a][1]] == 0 &&
                                    ySpan[off + ebc[a][2]] == 0 && ySpan[off + ebc[a][3]] == 0)
                                {
                                    actE = false;
                                    break;
                                }
                            }
                            if (actE)
                                exactTouchMask |= 1UL << t;
                        }
                    }

                    Span<int> missCoords = stackalloc int[4];
                    ulong used = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        int mCnt = MissingLocalBasisCoords(ySpan, p, blockId, a, spanTeam, missCoords);
                        for (int mi = 0; mi < mCnt; mi++)
                        {
                            int targetCoord = missCoords[mi];
                            // Prefer redundant active products not touching exact blocks, then outside donors not touching exact blocks.
                            ulong pref1 = redundantActive & ~used & ~exactTouchMask;
                            ulong pref2 = (~spanTeam & ((1UL << nSpan) - 1)) & ~used & ~exactTouchMask;
                            ulong pref3 = (redundantActive | (~spanTeam & ((1UL << nSpan) - 1))) & ~used;
                            ulong pool = pref1 != 0 ? pref1 : pref2 != 0 ? pref2 : pref3;
                            if (pool == 0)
                                break;
                            int pick = rng.Next(BitOperations.PopCount(pool));
                            int chosen = -1;
                            for (ulong bits = pool; bits != 0; bits &= bits - 1)
                                if (pick-- == 0)
                                {
                                    chosen = BitOperations.TrailingZeroCount(bits);
                                    break;
                                }
                            if (chosen < 0)
                                break;

                            ySpan[Width * chosen + 16 * a + targetCoord] = rng.Next(1, p);
                            for (int oa = 0; oa < 3; oa++)
                            {
                                if (oa == a)
                                    continue;
                                var ca = coordsSpan[oa];
                                int off = Width * chosen + 16 * oa;
                                if (ySpan[off + ca[0]] == 0 && ySpan[off + ca[1]] == 0 &&
                                    ySpan[off + ca[2]] == 0 && ySpan[off + ca[3]] == 0)
                                {
                                    int idx1 = rng.Next(4);
                                    ySpan[off + ca[idx1]] = rng.Next(1, p);
                                    if (rng.Next(2) == 0)
                                        ySpan[off + ca[idx1 ^ 3]] = rng.Next(1, p);
                                }
                            }
                            used |= 1UL << chosen;
                            spanTeam |= 1UL << chosen;
                        }
                    }
                    // If paired rank was deficient while 4D spans were already 4, perturb one redundant active product's 2x2 slice diagonally.
                    if (used == 0)
                    {
                        ulong pool = redundantActive != 0 ? redundantActive : spanActive;
                        if (pool != 0)
                        {
                            int pick = rng.Next(BitOperations.PopCount(pool));
                            int chosen = 0;
                            for (ulong bits = pool; bits != 0; bits &= bits - 1)
                                if (pick-- == 0)
                                {
                                    chosen = BitOperations.TrailingZeroCount(bits);
                                    break;
                                }
                            for (int a = 0; a < 3; a++)
                            {
                                var ca = coordsSpan[a];
                                int cIdx = rng.Next(4);
                                ySpan[Width * chosen + 16 * a + ca[cIdx]] = (ySpan[Width * chosen + 16 * a + ca[cIdx]] + rng.Next(1, p)) % p;
                            }
                        }
                    }
                }

                RestoreRankSumsOutsideBlock(ySpan, p, blockId, spanTeam, rng);
                int[] spanRes = FieldResidual(ySpan, p);
                int spanWinW = Math.Min(24, nSpan);
                int[] spanQuot = SelectQuotientWindow(ySpan, spanRes, p, spanWinW, rng, out _);
                var spanWinSet = new HashSet<int>(spanWinW);
                for (ulong b = spanTeam; b != 0 && spanWinSet.Count < Math.Min(12, spanWinW); b &= b - 1)
                    spanWinSet.Add(BitOperations.TrailingZeroCount(b));
                foreach (int t in spanQuot)
                {
                    if (spanWinSet.Count >= spanWinW)
                        break;
                    spanWinSet.Add(t);
                }
                for (int t = 0; t < nSpan && spanWinSet.Count < spanWinW; t++)
                    spanWinSet.Add(t);
                workX = ySpan;
                recruitedBlockMask = spanTeam;
                windowIds = [.. spanWinSet];
                return true;
            }

            blockId = sub.WorstBlock;
            if ((seed & 1) != 0)
            {
                InlineBuf64<int> noExactTouch = default;
                if (TryRecruitGroupedWindow(baseX, p, baseRes, sub, seed, [blockId], [], noExactTouch, rng, strassenMode,
                    out workX, out recruitedBlockMask, out windowIds))
                {
                    grouped = true;
                    return true;
                }
            }
            var coords = BlockCoords216[blockId];
            int n = baseX.Length / Width;
            ulong active = sub.WorstActiveMask;
            int activeCount = BitOperations.PopCount(active);
            int deficit = Math.Max(1, 7 - activeCount);

            int[] y = baseX.ToArray();
            ulong newBlockActive = active;

            if (strassenMode)
            {
                var scheme = BuildGaugedStrassen2x2(blockId, p, rng);
                int[] schemeOrder = [0, 1, 2, 3, 4, 5, 6];
                rng.Shuffle(schemeOrder);

                var activeList = new List<int>(activeCount);
                for (ulong b = active; b != 0; b &= b - 1)
                    activeList.Add(BitOperations.TrailingZeroCount(b));
                ulong usedDonors = active;
                int activeAssigned = 0;

                foreach (int sj in schemeOrder)
                {
                    var wanted = scheme[sj];
                    // Match an existing active product first if one already shares a proportional restricted leg,
                    // minimizing disruption to neighboring exact blocks before falling back to unmatched active/outside donors.
                    if (activeAssigned < activeList.Count && activeAssigned < 7 - deficit)
                    {
                        int bestActIdx = activeAssigned;
                        int bestDiff = int.MaxValue;
                        for (int ai = activeAssigned; ai < activeList.Count; ai++)
                        {
                            int candT = activeList[ai];
                            int diff = 0;
                            for (int a = 0; a < 3; a++)
                                foreach (int c in coords[a])
                                    if (y[Width * candT + 16 * a + c] != wanted[16 * a + c])
                                        diff++;
                            if (diff < bestDiff)
                            {
                                bestDiff = diff;
                                bestActIdx = ai;
                            }
                        }
                        (activeList[activeAssigned], activeList[bestActIdx]) = (activeList[bestActIdx], activeList[activeAssigned]);
                        int t = activeList[activeAssigned++];
                        for (int a = 0; a < 3; a++)
                            foreach (int c in coords[a])
                                y[Width * t + 16 * a + c] = wanted[16 * a + c];
                        continue;
                    }

                    // Try to match an outside 2-leg or 1-leg donor up to scalar on its active leg, preferring sparsest off-block legs.
                    int chosenDonor = -1, matchAxis = -1, scaleLambda = 1, scaleMu = 1, bestDonorOffNnz = int.MaxValue;
                    ulong donorPool = (sub.WorstTwoLegDonors | sub.WorstOneLegDonors) & ~usedDonors;
                    for (ulong bits = donorPool; bits != 0; bits &= bits - 1)
                    {
                        int t = BitOperations.TrailingZeroCount(bits);
                        int offNnz = 0;
                        for (int j = 0; j < Width; j++)
                            if (y[Width * t + j] != 0)
                                offNnz++;
                        if (offNnz >= bestDonorOffNnz)
                            continue;
                        for (int a = 0; a < 3; a++)
                        {
                            var ca = coords[a];
                            bool hasA = false;
                            for (int h = 0; h < 4; h++)
                                if (y[Width * t + 16 * a + ca[h]] != 0)
                                {
                                    hasA = true;
                                    break;
                                }
                            if (!hasA)
                                continue;
                            for (int scale = 1; scale < p; scale++)
                            {
                                bool prop = true;
                                for (int h = 0; h < 4; h++)
                                    if (y[Width * t + 16 * a + ca[h]] * scale % p != wanted[16 * a + ca[h]])
                                    {
                                        prop = false;
                                        break;
                                    }
                                if (!prop)
                                    continue;
                                chosenDonor = t;
                                matchAxis = a;
                                scaleLambda = 1;
                                scaleMu = scale;
                                bestDonorOffNnz = offNnz;
                                break;
                            }
                        }
                    }

                    if (chosenDonor < 0)
                    {
                        ulong fallbackPool = (donorPool != 0 ? donorPool : (~usedDonors & ((1UL << n) - 1)));
                        if (fallbackPool == 0)
                            break;
                        int pickCount = BitOperations.PopCount(fallbackPool);
                        int pickIdx = rng.Next(pickCount);
                        for (ulong bits = fallbackPool; bits != 0; bits &= bits - 1)
                        {
                            if (pickIdx-- == 0)
                            {
                                chosenDonor = BitOperations.TrailingZeroCount(bits);
                                break;
                            }
                        }
                        for (int a = 0; a < 3; a++)
                            foreach (int c in coords[a])
                                y[Width * chosenDonor + 16 * a + c] = wanted[16 * a + c];
                    }
                    else
                    {
                        int b = (matchAxis + 1) % 3, c = (matchAxis + 2) % 3;
                        foreach (int cb in coords[b])
                            y[Width * chosenDonor + 16 * b + cb] = scaleLambda * wanted[16 * b + cb] % p;
                        foreach (int cc in coords[c])
                            y[Width * chosenDonor + 16 * c + cc] = scaleMu * wanted[16 * c + cc] % p;
                    }
                    usedDonors |= 1UL << chosenDonor;
                    newBlockActive |= 1UL << chosenDonor;
                }
            }
            else
            {
                // Quadratic two-leg simultaneous donor opening on deficit + 1 outside products.
                int recruitGoal = Math.Min(deficit + 1, n - activeCount);
                ulong pool = sub.WorstTwoLegDonors | sub.WorstOneLegDonors;
                if (BitOperations.PopCount(pool) < recruitGoal)
                    pool |= sub.WorstZeroLegDonors;
                var candidates = new List<int>(BitOperations.PopCount(pool));
                for (ulong b = pool; b != 0; b &= b - 1)
                    candidates.Add(BitOperations.TrailingZeroCount(b));
                int[] candArr = [.. candidates];
                rng.Shuffle(candArr);
                int recruited = 0;
                foreach (int t in candArr)
                {
                    if (recruited >= recruitGoal)
                        break;
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = coords[a];
                        int off = Width * t + 16 * a;
                        if (y[off + ca[0]] == 0 && y[off + ca[1]] == 0 && y[off + ca[2]] == 0 && y[off + ca[3]] == 0)
                        {
                            // Open two diagonally independent coordinates inside the 2x2 submatrix to boost matrix rank.
                            int idx1 = rng.Next(4);
                            int idx2 = idx1 ^ 3;
                            y[off + ca[idx1]] = rng.Next(1, p);
                            if (rng.Next(2) == 0)
                                y[off + ca[idx2]] = rng.Next(1, p);
                        }
                    }
                    newBlockActive |= 1UL << t;
                    recruited++;
                }
            }

            var softProtect = new List<int>(18) { blockId };
            {
                var (pm0, pm1, pm2) = BlockMaskTriples216[blockId];
                ushort um0 = SubmatrixMasks36[pm0], um1 = SubmatrixMasks36[pm1], um2 = SubmatrixMasks36[pm2];
                for (int b = 0; b < 216; b++)
                {
                    if (b == blockId)
                        continue;
                    var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                    if ((SubmatrixMasks36[bm0] & um0) == 0 &&
                        (SubmatrixMasks36[bm1] & um1) == 0 &&
                        (SubmatrixMasks36[bm2] & um2) == 0 &&
                        BlocksAreExact(baseX, p, [b], baseRes))
                    {
                        softProtect.Add(b);
                    }
                }
            }
            RestoreRankSumsOutsideBlock(y, p, blockId, newBlockActive, rng, [.. softProtect]);
            int[] spillRes = FieldResidual(y, p);
            int winWidth = Math.Min(24, n);
            int[] quotWin = SelectQuotientWindow(y, spillRes, p, winWidth, rng, out _);
            var winSet = new HashSet<int>(winWidth);
            for (ulong b = newBlockActive; b != 0 && winSet.Count < winWidth; b &= b - 1)
                winSet.Add(BitOperations.TrailingZeroCount(b));
            foreach (int t in quotWin)
            {
                if (winSet.Count >= winWidth)
                    break;
                winSet.Add(t);
            }
            for (int t = 0; t < n && winSet.Count < winWidth; t++)
                winSet.Add(t);

            int[] selectedWin = [.. winSet];
            // Private multi-step off-block spillover cancellation buffer for frozen-core subproblem traps
            // (e.g. 42 frozen products + 1 deficient <2, 2, 2> block at <= 32 errors): locks the newly completed
            // target block and coordinate-disjoint exact blocks while running 3 rotated-axis linear/sparse-L0
            // cancellation sweeps before CUDA Joint and archive evaluation.
            if (CountNonzero(baseRes) <= 32 && sub.DeficientBlocks <= 16 && ActiveProductsOnBlock(y, blockId) >= 7)
                y = PolishRecruitedBlockOffBlockBuffer(y, baseRes, p, blockId, newBlockActive, selectedWin, rng);

            workX = y;
            recruitedBlockMask = newBlockActive;
            windowIds = selectedWin;
            return true;
        }

        private static int CountBlockResidualErrors(ReadOnlySpan<int> residual, int blockId)
        {
            if ((uint)blockId >= 216 || residual.Length < 4096)
                return 0;
            var bc = BlockCoords216[blockId];
            int count = 0;
            for (int i0 = 0; i0 < 4; i0++)
            {
                int u0 = bc[0][i0] << 8;
                for (int i1 = 0; i1 < 4; i1++)
                {
                    int u01 = u0 | (bc[1][i1] << 4);
                    for (int i2 = 0; i2 < 4; i2++)
                        if (residual[u01 | bc[2][i2]] != 0)
                            count++;
                }
            }
            return count;
        }

        private static int[] PolishRecruitedBlockOffBlockBuffer(
            int[] recruitedX, ReadOnlySpan<int> parentRes, int p, int targetBlock,
            ulong teamMask, int[] windowIds, Random rng)
        {
            if (windowIds.Length == 0 || p is < 2 or > 15)
                return recruitedX;

            int[] startRes = FieldResidual(recruitedX, p);
            int initTargetBlockErr = CountBlockResidualErrors(startRes, targetBlock);
            var protectedList = new List<int>(20);
            if (initTargetBlockErr == 0)
                protectedList.Add(targetBlock);

            var (tm0, tm1, tm2) = BlockMaskTriples216[targetBlock];
            ushort mask0 = SubmatrixMasks36[tm0], mask1 = SubmatrixMasks36[tm1], mask2 = SubmatrixMasks36[tm2];
            for (int b = 0; b < 216; b++)
            {
                if (b == targetBlock)
                    continue;
                var (bm0, bm1, bm2) = BlockMaskTriples216[b];
                if ((SubmatrixMasks36[bm0] & mask0) != 0 ||
                    (SubmatrixMasks36[bm1] & mask1) != 0 ||
                    (SubmatrixMasks36[bm2] & mask2) != 0)
                {
                    continue;
                }
                if ((parentRes.IsEmpty || BlocksAreExact(recruitedX, p, [b], parentRes)) &&
                    BlocksAreExact(recruitedX, p, [b], startRes))
                {
                    protectedList.Add(b);
                }
            }
            int[] protectedBlocks = [.. protectedList];

            // Lock the 12 in-block coordinates of targetBlock on team products (and any outside product already
            // overlapping two legs of targetBlock on its third leg), while enforcing exactness on targetBlock
            // and all coordinate-disjoint exact blocks across both linear closure and scalar descent.
            int[]?[] teamLock = BuildLockedBlockMask48(targetBlock);
            var tCoords = BlockCoords216[targetBlock];
            var locks = new int[]?[windowIds.Length][];
            int[] starts = new int[windowIds.Length];
            for (int i = 0; i < windowIds.Length; i++)
            {
                int prod = windowIds[i];
                starts[i] = prod * Width;
                if (((teamMask >> prod) & 1UL) != 0)
                {
                    locks[i] = teamLock;
                    continue;
                }
                int activeLegs = 0, zeroLeg = -1;
                for (int a = 0; a < 3; a++)
                {
                    var ca = tCoords[a];
                    int off = prod * Width + 16 * a;
                    if (recruitedX[off + ca[0]] != 0 || recruitedX[off + ca[1]] != 0 ||
                        recruitedX[off + ca[2]] != 0 || recruitedX[off + ca[3]] != 0)
                    {
                        activeLegs++;
                    }
                    else
                    {
                        zeroLeg = a;
                    }
                }
                if (activeLegs >= 3)
                {
                    locks[i] = teamLock;
                }
                else if (activeLegs == 2 && zeroLeg >= 0)
                {
                    var singleLegLock = new int[]?[Width];
                    foreach (int c in tCoords[zeroLeg])
                        singleLegLock[16 * zeroLeg + c] = [];
                    locks[i] = singleLegLock;
                }
            }

            bool requireSpan = BlockHasFullLocalSpan(recruitedX, p, targetBlock);
            bool AcceptWithResidual(int[] cand, ReadOnlySpan<int> candRes)
            {
                if (!BlocksAreExact(cand, p, protectedBlocks, candRes))
                    return false;
                if (initTargetBlockErr > 0 && CountBlockResidualErrors(candRes, targetBlock) > initTargetBlockErr)
                    return false;
                if (ActiveProductsOnBlock(cand, targetBlock) < 7)
                    return false;
                if (requireSpan && !BlockHasFullLocalSpan(cand, p, targetBlock))
                    return false;
                return FullFeasible(cand, p);
            }

            bool AcceptEscapeStep(int[] cand) => AcceptWithResidual(cand, FieldResidual(cand, p));

            int[] cur = recruitedX.ToArray();
            int[] axes = SelectBlockAwareJointAxes(cur, p, windowIds, locks, rng);
            for (int pass = 0; pass < 4; pass++)
            {
                if (TrySolveExactWindowLinearClosure(cur, p, starts, axes, locks, AcceptEscapeStep,
                    out int[] nextX, out int nextErr))
                {
                    cur = nextX;
                    if (nextErr == 0)
                        return cur;
                }
                for (int i = 0; i < axes.Length; i++)
                    axes[i] = (axes[i] + 1) % 3;
            }

            Span<bool> teamInBlock48 = stackalloc bool[Width];
            teamInBlock48.Clear();
            for (int c = 0; c < Width; c++)
                if (teamLock[c] is { Length: 0 })
                    teamInBlock48[c] = true;

            int[] res = FieldResidual(cur, p);
            int curErr = res.Length - res.AsSpan().Count(0);
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> deltas = stackalloc int[p];
            var moves = new List<(int De, int ZeroPref, int Pos, int Val)>(256);

            for (int step = 0; step < 192 && curErr > 0; step++)
            {
                moves.Clear();
                for (int pos = 0; pos < cur.Length; pos++)
                {
                    int prod = pos / Width, c48 = pos % Width;
                    if (((teamMask >> prod) & 1UL) != 0 && teamInBlock48[c48])
                        continue;
                    int curV = Mod(cur[pos], p);
                    ScoreCoordinateValues(cur, p, res, pos, inv, deltas);
                    for (int nv = 0; nv < p; nv++)
                    {
                        if (nv == curV)
                            continue;
                        if (deltas[nv] < 0)
                            moves.Add((deltas[nv], nv == 0 ? 0 : 1, pos, nv));
                    }
                }
                if (moves.Count == 0)
                    break;
                moves.Sort();

                bool accepted = false;
                int tryCap = Math.Min(moves.Count, 32);
                for (int mi = 0; mi < tryCap; mi++)
                {
                    var (de, _, pos, nv) = moves[mi];
                    int prev = cur[pos];
                    ApplySingleCoordResidualDelta(cur, p, res, pos, prev, nv);
                    cur[pos] = nv;
                    if (HasProducts(cur) && AcceptWithResidual(cur, res))
                    {
                        curErr += de;
                        accepted = true;
                        break;
                    }
                    ApplySingleCoordResidualDelta(cur, p, res, pos, nv, prev);
                    cur[pos] = prev;
                }
                if (!accepted)
                    break;
            }
            return cur;
        }
    }
}
