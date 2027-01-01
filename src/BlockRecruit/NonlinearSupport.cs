using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private readonly record struct NonlinearSlot(int Prod, int FixedAxis, UInt128 LegalMask);
        private sealed record NonlinearSupport(List<NonlinearSlot> Slots, int RequiredCount,
            int[] LegCounts, List<int>[] Assignments, bool ProjectedTested = false,
            bool InitialProjectedCompatible = false, bool FinalProjectedCompatible = false,
            int ProjectedReselections = 0, bool StalledAtMaxWidth = false, int ReducedNormalWeight = 4097);

        // Reserve a distinct product for each required pair of editable legs. Additional
        // products cover witness rows with linearly independent fixed legs, then quotient
        // projection upgrades incompatible supports using separator contractions.
        private static NonlinearSupport? SelectNonlinearSupport(int[] baseX, int p, int[]? evalBasis,
            ReadOnlySpan<bool> lockedCol48, MultiWitnessProfile mw, NonlinearCoverProfile initCover,
            int[] invCells, bool initClean, bool allowPartialCover, Random rng, out int selectedSupportCovered) =>
            SelectNonlinearSupport(baseX, p, evalBasis, lockedCol48, mw, initCover, invCells,
                initClean, allowPartialCover, rng, null, out selectedSupportCovered);

        private static NonlinearSupport? SelectNonlinearSupport(int[] baseX, int p, int[]? evalBasis,
            ReadOnlySpan<bool> lockedCol48, MultiWitnessProfile mw, NonlinearCoverProfile initCover,
            int[] invCells, bool initClean, bool allowPartialCover, Random rng, int[]? precomputedResidual,
            out int selectedSupportCovered)
        {
            int n = baseX.Length / Width, m = mw.Witnesses.Length, invCount = invCells.Length;
            int[] res = precomputedResidual ?? FieldResidual(baseX, p);
            int errCount = res.Length - res.AsSpan().Count(0);
            int targetK = TargetNonlinearProductWidth(n, initCover.SelectedCover.Length, rng, initClean, allowPartialCover, m);
            var chosen = new List<NonlinearSlot>(Math.Max(targetK, 14));
            ulong usedProds = 0;
            UInt128 coveredInvisible = UInt128.Zero;
            using var projState = new IncrementalProjectionState(baseX, p, res);

            UInt128 ComputeLegalCoverMask(int prod, int fixedAx, ReadOnlySpan<bool> cols)
            {
                if (initCover.SlotSupportMasks == null)
                    return UInt128.Zero;
                int a1 = (fixedAx + 1) % 3, a2 = (fixedAx + 2) % 3;
                UInt128 rawMask = initCover.SlotSupportMasks[3 * prod + fixedAx];
                UInt128 legalMask = UInt128.Zero;
                int sh1 = 8 - 4 * a1, sh2 = 8 - 4 * a2;
                for (UInt128 z = rawMask; z != UInt128.Zero; z &= z - 1)
                {
                    int b = (int)UInt128.TrailingZeroCount(z);
                    if ((uint)b >= (uint)invCount)
                        continue;
                    int cell = invCells[b];
                    if (!cols[16 * a1 + ((cell >> sh1) & 15)] && !cols[16 * a2 + ((cell >> sh2) & 15)])
                        legalMask |= UInt128.One << b;
                }
                return legalMask;
            }

            foreach (var (prod, fixedAx) in initCover.SelectedCover)
            {
                if (chosen.Count >= targetK)
                    break;
                if (((usedProds >> prod) & 1UL) != 0)
                    continue;
                int a1 = (fixedAx + 1) % 3, a2 = (fixedAx + 2) % 3;
                bool hasFreeA1 = false, hasFreeA2 = false;
                for (int c = 0; c < 16; c++)
                {
                    if (!lockedCol48[16 * a1 + c])
                        hasFreeA1 = true;
                    if (!lockedCol48[16 * a2 + c])
                        hasFreeA2 = true;
                }
                if (!hasFreeA1 || !hasFreeA2)
                    continue;

                UInt128 legalMask = ComputeLegalCoverMask(prod, fixedAx, lockedCol48);
                chosen.Add(new(prod, fixedAx, legalMask));
                usedProds |= 1UL << prod;
                coveredInvisible |= legalMask;
                projState.AddSlot(prod, fixedAx);
            }
            int reqCoverSlots = chosen.Count;
            selectedSupportCovered = (int)UInt128.PopCount(coveredInvisible);
            bool fullCoverSelected = initCover.ColdErrors == 0 &&
                (initCover.AllInvisibleMask == UInt128.Zero || coveredInvisible == initCover.AllInvisibleMask);
            if (!allowPartialCover && !fullCoverSelected)
                return null;

            // Score remaining (product, fixedAxis) pairs against the multi-witness basis W^T to fill extra nonlinear slots.
            int[] slotWitnessHits = new int[3 * n];
            for (int q = 0; q < m; q++)
            {
                var wq = mw.Witnesses[q];
                for (int t = 0; t < n; t++)
                {
                    if (((usedProds >> t) & 1UL) != 0)
                        continue;
                    int baseT = Width * t;
                    bool hit0 = false, hit1 = false, hit2 = false;
                    for (int wi = 0; wi < wq.Length; wi++)
                    {
                        int cell = wq[wi].Cell;
                        if (!hit0 && Mod(baseX[baseT + (cell >> 8)], p) != 0)
                            hit0 = true;
                        if (!hit1 && Mod(baseX[baseT + 16 + ((cell >> 4) & 15)], p) != 0)
                            hit1 = true;
                        if (!hit2 && Mod(baseX[baseT + 32 + (cell & 15)], p) != 0)
                            hit2 = true;
                        if (hit0 && hit1 && hit2)
                            break;
                    }
                    if (hit0)
                        slotWitnessHits[3 * t]++;
                    if (hit1)
                        slotWitnessHits[3 * t + 1]++;
                    if (hit2)
                        slotWitnessHits[3 * t + 2]++;
                }
            }

            int[] legNnzAll = new int[3 * n];
            uint[] prodLegMasks = new uint[3 * n];
            for (int t = 0; t < n; t++)
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a, cnt = 0;
                    uint lMask = 0;
                    for (int c = 0; c < 16; c++)
                        if (Mod(baseX[off + c], p) != 0)
                        {
                            cnt++;
                            lMask |= 1u << c;
                        }
                    legNnzAll[3 * t + a] = cnt;
                    prodLegMasks[3 * t + a] = lMask;
                }

            // Precompute 16-bit leg-coordinate footprints of the 64x64 cross-flattening nullspace supports
            // LeftRowMask[a] x RightColMask[a] on deficient modes so nonlinear product selection gets a bounded
            // bonus for slots capable of injecting rank into bottleneck cross-flattenings.
            Span<int> cfRanks = stackalloc int[3];
            Span<ulong> cfLeft = stackalloc ulong[3];
            Span<ulong> cfRight = stackalloc ulong[3];
            ComputeCrossFlatteningNullspaceMasks(baseX, p, res, cfRanks, cfLeft, cfRight);
            int minCf = Math.Min(cfRanks[0], Math.Min(cfRanks[1], cfRanks[2]));
            Span<uint> unlockedLegMasks = stackalloc uint[3];
            for (int a = 0; a < 3; a++)
            {
                uint um = 0;
                for (int c = 0; c < 16; c++)
                    if (!lockedCol48[16 * a + c])
                        um |= 1u << c;
                unlockedLegMasks[a] = um;
            }
            int[] slotCrossNullBonus = new int[3 * n];
            if (minCf < 64)
            {
                Span<uint> nullLegMasks = stackalloc uint[9];
                for (int a = 0; a < 3; a++)
                {
                    if (cfRanks[a] > minCf + 1 || cfRanks[a] >= 64)
                        continue;
                    var invMap = CrossInvMap4096[a];
                    uint m0 = 0, m1 = 0, m2 = 0;
                    for (ulong lb = cfLeft[a]; lb != 0; lb &= lb - 1)
                    {
                        int r64 = BitOperations.TrailingZeroCount(lb);
                        for (ulong rb = cfRight[a]; rb != 0; rb &= rb - 1)
                        {
                            int c64 = BitOperations.TrailingZeroCount(rb);
                            int cell = invMap[(r64 << 6) | c64];
                            m0 |= 1u << (cell >> 8);
                            m1 |= 1u << ((cell >> 4) & 15);
                            m2 |= 1u << (cell & 15);
                        }
                    }
                    nullLegMasks[3 * a + 0] = m0;
                    nullLegMasks[3 * a + 1] = m1;
                    nullLegMasks[3 * a + 2] = m2;
                }

                for (int t = 0; t < n; t++)
                {
                    for (int fAx = 0; fAx < 3; fAx++)
                    {
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        int bonus = 0;
                        for (int a = 0; a < 3; a++)
                        {
                            if (cfRanks[a] > minCf + 1 || cfRanks[a] >= 64)
                                continue;
                            if ((prodLegMasks[3 * t + fAx] & nullLegMasks[3 * a + fAx]) != 0 &&
                                (unlockedLegMasks[a1] & nullLegMasks[3 * a + a1]) != 0 &&
                                (unlockedLegMasks[a2] & nullLegMasks[3 * a + a2]) != 0)
                            {
                                bonus += cfRanks[a] == minCf ? 6 : 3;
                            }
                        }
                        slotCrossNullBonus[3 * t + fAx] = Math.Min(12, bonus);
                    }
                }
            }

            static bool HasUnlockedNonFixedLegs(int fAx, ReadOnlySpan<bool> cols)
            {
                int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                bool ok1 = false, ok2 = false;
                for (int c = 0; c < 16; c++)
                {
                    if (!cols[16 * a1 + c])
                        ok1 = true;
                    if (!cols[16 * a2 + c])
                        ok2 = true;
                }
                return ok1 && ok2;
            }

            Span<bool> axisEditable = stackalloc bool[3];
            for (int fAx = 0; fAx < 3; fAx++)
                axisEditable[fAx] = HasUnlockedNonFixedLegs(fAx, lockedCol48);

            var (ancMask, ancNeed) = DetectPartialAncestorConstraint(baseX, p, evalBasis);
            while (chosen.Count < targetK)
            {
                int bestT = -1, bestFixed = -1, bestSc = int.MinValue;
                for (int pass = 0; pass < 2 && bestT < 0; pass++)
                {
                    for (int t = 0; t < n; t++)
                    {
                        if (((usedProds >> t) & 1UL) != 0)
                            continue;
                        int ancBonus = ancNeed > 0 && ((ancMask >> t) & 1UL) != 0 ? 12 : 0;
                        for (int fAx = 0; fAx < 3; fAx++)
                        {
                            if (!axisEditable[fAx])
                                continue;
                            int hits = slotWitnessHits[3 * t + fAx];
                            if (hits <= 0)
                                continue;
                            if (pass == 0 && !projState.HasIndependentFixedLeg(t, fAx))
                                continue;
                            int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                            int axisDepth = BitOperations.PopCount(projState.PivotMasks[fAx]);
                            int spillPen = legNnzAll[3 * t + fAx] * (1 + Math.Min(legNnzAll[3 * t + a1], legNnzAll[3 * t + a2]));
                            int sc = 16 * hits + 12 * axisDepth + ancBonus + slotCrossNullBonus[3 * t + fAx] - spillPen + rng.Next(8);
                            if (sc > bestSc)
                            {
                                bestSc = sc;
                                bestT = t;
                                bestFixed = fAx;
                            }
                        }
                    }
                }
                if (bestT < 0)
                    break;
                chosen.Add(new(bestT, bestFixed, UInt128.Zero));
                usedProds |= 1UL << bestT;
                projState.AddSlot(bestT, bestFixed);
            }
            if (chosen.Count == 0)
                return null;

            // Test relaxed bilinear quotient feasibility and upgrade incompatible supports
            // using original-coordinate separator contractions (Theorem 1(3)).
            // Skip full-cokernel projection on high-error (>36) non-clean partial-cover escapes where widthCap=8
            // cannot span a high-rank residual cokernel, avoiding futile 4096-column rebuild churn.
            bool fullProj = !allowPartialCover || initClean || errCount <= 36;
            int widthCap = allowPartialCover && !initClean && errCount > 48 ? 8 : 16;
            var eval = projState.Evaluate(reachOnly: !fullProj);
            bool initCompat = eval.Compatible;
            int reselections = 0;
            bool stalledAtMaxWidth = false;
            int finalReducedNormW = eval.Compatible ? 0 : eval.ReducedNormalWeight;
            if (!eval.Compatible && eval.Separator.Length > 0)
            {
                int maxCompatibleWidth = Math.Clamp(n - 10, chosen.Count, widthCap);
                if (!allowPartialCover && maxCompatibleWidth == chosen.Count && chosen.Count == reqCoverSlots && chosen.Count < Math.Min(n - 8, 16))
                    maxCompatibleWidth = Math.Min(Math.Min(n - 8, 16), chosen.Count + 2);
                int minReplaceSlot = allowPartialCover ? 0 : reqCoverSlots;
                int maxSteps = fullProj ? Math.Max(14, maxCompatibleWidth - chosen.Count + 6) : 6;
                int bestSwapUnreach = eval.UnreachableCells;
                int bestSwapNormW = eval.ReducedNormalWeight;
                int nonImprovingSwaps = 0;
                List<NonlinearSlot>? bestSwapSlots = null;
                ulong bestSwapUsedProds = usedProds;
                var activeProj = projState;
                IncrementalProjectionState? rebuiltProj = null;
                try
                {
                    for (int step = 0; step < maxSteps && !eval.Compatible && eval.Separator.Length > 0; step++)
                    {
                        int bestT = -1, bestFixed = -1, bestSc = int.MinValue;
                        for (int t = 0; t < n; t++)
                        {
                            if (((usedProds >> t) & 1UL) != 0)
                                continue;
                            int ancBonus = ancNeed > 0 && ((ancMask >> t) & 1UL) != 0 ? 12 : 0;
                            for (int fAx = 0; fAx < 3; fAx++)
                            {
                                if (!axisEditable[fAx] || !activeProj.HasIndependentFixedLeg(t, fAx))
                                    continue;
                                int contr = CountUnlockedSeparatorContractions(baseX, p, t, fAx, eval.Separator, lockedCol48);
                                if (contr <= 0)
                                    continue;
                                int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                                int axisDepth = BitOperations.PopCount(activeProj.PivotMasks[fAx]);
                                int spillPen = legNnzAll[3 * t + fAx] * (1 + Math.Min(legNnzAll[3 * t + a1], legNnzAll[3 * t + a2]));
                                int sc = 128 * axisDepth + 24 * Math.Min(contr, 16) + 10 * slotWitnessHits[3 * t + fAx] +
                                    ancBonus + slotCrossNullBonus[3 * t + fAx] - spillPen + rng.Next(8);
                                if (sc > bestSc)
                                {
                                    bestSc = sc;
                                    bestT = t;
                                    bestFixed = fAx;
                                }
                            }
                        }
                        if (bestT < 0)
                            break;

                        if (chosen.Count < maxCompatibleWidth)
                        {
                            chosen.Add(new(bestT, bestFixed, UInt128.Zero));
                            usedProds |= 1UL << bestT;
                            activeProj.AddSlot(bestT, bestFixed);
                            reselections++;
                            eval = activeProj.Evaluate(reachOnly: !fullProj);
                            bestSwapUnreach = eval.UnreachableCells;
                            bestSwapNormW = eval.ReducedNormalWeight;
                            finalReducedNormW = eval.Compatible ? 0 : eval.ReducedNormalWeight;
                        }
                        else if (chosen.Count > minReplaceSlot)
                        {
                            if (bestSwapSlots == null)
                            {
                                bestSwapSlots = [.. chosen];
                                bestSwapUsedProds = usedProds;
                            }

                            int weakIdx = minReplaceSlot, weakSc = int.MaxValue;
                            for (int sl = minReplaceSlot; sl < chosen.Count; sl++)
                            {
                                var (wt, wf, wMask) = chosen[sl];
                                int wa1 = (wf + 1) % 3, wa2 = (wf + 2) % 3;
                                int wPen = legNnzAll[3 * wt + wf] * (1 + Math.Min(legNnzAll[3 * wt + wa1], legNnzAll[3 * wt + wa2]));
                                int wSc = 16 * slotWitnessHits[3 * wt + wf] + 8 * (int)UInt128.PopCount(wMask) - wPen;
                                if (wSc < weakSc)
                                {
                                    weakSc = wSc;
                                    weakIdx = sl;
                                }
                            }
                            usedProds &= ~(1UL << chosen[weakIdx].Prod);
                            UInt128 repMask = weakIdx < reqCoverSlots
                                ? ComputeLegalCoverMask(bestT, bestFixed, lockedCol48)
                                : UInt128.Zero;
                            chosen[weakIdx] = new(bestT, bestFixed, repMask);
                            usedProds |= 1UL << bestT;
                            rebuiltProj?.Dispose();
                            rebuiltProj = new IncrementalProjectionState(baseX, p, res);
                            for (int sl = 0; sl < chosen.Count; sl++)
                                rebuiltProj.AddSlot(chosen[sl].Prod, chosen[sl].FixedAxis);
                            activeProj = rebuiltProj;
                            reselections++;
                            eval = activeProj.Evaluate(reachOnly: !fullProj);
                            finalReducedNormW = eval.Compatible ? 0 : eval.ReducedNormalWeight;

                            if (eval.Compatible ||
                                eval.UnreachableCells < bestSwapUnreach ||
                                (eval.UnreachableCells == bestSwapUnreach && eval.ReducedNormalWeight < bestSwapNormW))
                            {
                                bestSwapUnreach = eval.UnreachableCells;
                                bestSwapNormW = eval.ReducedNormalWeight;
                                bestSwapSlots = [.. chosen];
                                bestSwapUsedProds = usedProds;
                                nonImprovingSwaps = 0;
                            }
                            else if (++nonImprovingSwaps >= 5)
                            {
                                stalledAtMaxWidth = true;
                                break;
                            }
                        }
                        else
                        {
                            break;
                        }
                    }

                    if (!eval.Compatible && bestSwapSlots != null && nonImprovingSwaps > 0)
                    {
                        chosen.Clear();
                        chosen.AddRange(bestSwapSlots);
                        usedProds = bestSwapUsedProds;
                        finalReducedNormW = bestSwapNormW;
                    }
                }
                finally
                {
                    rebuiltProj?.Dispose();
                }

                if (minReplaceSlot < reqCoverSlots)
                {
                    coveredInvisible = UInt128.Zero;
                    for (int sl = 0; sl < reqCoverSlots && sl < chosen.Count; sl++)
                        coveredInvisible |= chosen[sl].LegalMask;
                    selectedSupportCovered = (int)UInt128.PopCount(coveredInvisible);
                }
            }

            var assigned = AssignInvisibleCells(chosen, reqCoverSlots, coveredInvisible, invCells, legNnzAll,
                allowPartialCover, rng);
            return new(chosen, reqCoverSlots, legNnzAll, assigned, ProjectedTested: true,
                InitialProjectedCompatible: initCompat, FinalProjectedCompatible: eval.Compatible,
                ProjectedReselections: reselections, StalledAtMaxWidth: stalledAtMaxWidth,
                ReducedNormalWeight: finalReducedNormW);
        }

        // Assign each invisible cell to one product. Reuse coordinates already open
        // on the required legs to limit errors outside the assigned cells.
        private static List<int>[] AssignInvisibleCells(List<NonlinearSlot> chosen, int reqCoverSlots,
            UInt128 coveredInvisible, int[] invCells, int[] legNnzAll, bool allowPartialCover, Random rng)
        {
            int k = chosen.Count, invCount = invCells.Length;
            var assignedInvCells = new List<int>[k];
            for (int sl = 0; sl < k; sl++)
                assignedInvCells[sl] = new List<int>(8);
            if (reqCoverSlots > 0 && coveredInvisible != UInt128.Zero)
            {
                ushort[] opened1 = new ushort[reqCoverSlots];
                ushort[] opened2 = new ushort[reqCoverSlots];
                var pendingBits = new List<(int Deg, int Bit)>(invCount);
                for (int b = 0; b < invCount; b++)
                {
                    UInt128 bit = UInt128.One << b;
                    if ((coveredInvisible & bit) == UInt128.Zero)
                        continue;
                    int deg = 0, sole = -1;
                    for (int sl = 0; sl < reqCoverSlots; sl++)
                        if ((chosen[sl].LegalMask & bit) != UInt128.Zero)
                        {
                            deg++;
                            sole = sl;
                        }
                    if (deg == 1 && sole >= 0)
                    {
                        int cell = invCells[b], fAx = chosen[sole].FixedAxis;
                        int sh1 = 8 - 4 * ((fAx + 1) % 3), sh2 = 8 - 4 * ((fAx + 2) % 3);
                        opened1[sole] |= (ushort)(1 << ((cell >> sh1) & 15));
                        opened2[sole] |= (ushort)(1 << ((cell >> sh2) & 15));
                        assignedInvCells[sole].Add(cell);
                    }
                    else if (deg > 1)
                    {
                        pendingBits.Add((deg, b));
                    }
                }
                pendingBits.Sort();
                foreach (var (_, b) in pendingBits)
                {
                    UInt128 bit = UInt128.One << b;
                    int cell = invCells[b];
                    int bestSl = -1, bestCost = int.MaxValue;
                    for (int sl = 0; sl < reqCoverSlots; sl++)
                    {
                        if ((chosen[sl].LegalMask & bit) == UInt128.Zero)
                            continue;
                        int t = chosen[sl].Prod, fAx = chosen[sl].FixedAxis;
                        int a1 = (fAx + 1) % 3, a2 = (fAx + 2) % 3;
                        int c1 = (cell >> (8 - 4 * a1)) & 15, c2 = (cell >> (8 - 4 * a2)) & 15;
                        int newC1 = ((opened1[sl] >> c1) & 1) == 0 ? 1 : 0;
                        int newC2 = ((opened2[sl] >> c2) & 1) == 0 ? 1 : 0;
                        int cost = legNnzAll[3 * t + fAx] * (newC1 * (1 + legNnzAll[3 * t + a2]) + newC2 * (1 + legNnzAll[3 * t + a1])) +
                            2 * assignedInvCells[sl].Count;
                        if (cost < bestCost)
                        {
                            bestCost = cost;
                            bestSl = sl;
                        }
                    }
                    if (bestSl >= 0)
                    {
                        int fAx = chosen[bestSl].FixedAxis;
                        int sh1 = 8 - 4 * ((fAx + 1) % 3), sh2 = 8 - 4 * ((fAx + 2) % 3);
                        opened1[bestSl] |= (ushort)(1 << ((cell >> sh1) & 15));
                        opened2[bestSl] |= (ushort)(1 << ((cell >> sh2) & 15));
                        assignedInvCells[bestSl].Add(cell);
                    }
                }
            }

            // Exploratory high-deficit trials sometimes limit each slot to two cells
            // so subsequent linear passes have less collateral to remove.
            bool boundedLivePartial = allowPartialCover && invCount >= 10 && rng.Next(2) == 1;
            if (boundedLivePartial)
            {
                for (int sl = 0; sl < reqCoverSlots; sl++)
                {
                    if (assignedInvCells[sl].Count > 2)
                        assignedInvCells[sl].RemoveRange(2, assignedInvCells[sl].Count - 2);
                }
            }
            return assignedInvCells;
        }

        internal static (bool Compatible, bool StalledAtMaxWidth, int ReturnedReducedNormalWeight, int VerifiedActualReducedNormalWeight)
            ProbeNonlinearSupportRevertForTest(int[] baseX, int p, Random rng)
        {
            int[] res = FieldResidual(baseX, p);
            var mw = GetMultiWitnessObstructionBasis(baseX, p, maxWitnesses: 20, res);
            var sub = Evaluate216(baseX, p, null, res);
            bool initClean = sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0;
            var initCover = ComputeNonlinearSupportCover(baseX, p, res);
            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            var support = SelectNonlinearSupport(baseX, p, null, lockedCol48, mw, initCover,
                initCover.InvisibleCells ?? [], initClean, allowPartialCover: false, rng, res, out _)
                ?? throw new InvalidOperationException("Expected non-null nonlinear support.");
            using var verifyProj = new IncrementalProjectionState(baseX, p, res);
            for (int i = 0; i < support.Slots.Count; i++)
                verifyProj.AddSlot(support.Slots[i].Prod, support.Slots[i].FixedAxis);
            var actualEval = verifyProj.Evaluate(reachOnly: false);
            int actualWeight = actualEval.Compatible ? 0 : actualEval.ReducedNormalWeight;
            return (support.FinalProjectedCompatible, support.StalledAtMaxWidth, support.ReducedNormalWeight, actualWeight);
        }
    }
}
