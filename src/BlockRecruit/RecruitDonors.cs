using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static ulong RecruitDonors(int[] y, int p, ReadOnlySpan<int> targets, ReadOnlySpan<int> exactTouch,
            ulong frozen, Random rng, ulong editable = ulong.MaxValue,
            int[]?[]? protectedMask48 = null, ulong protectedProds = 0, int isolatedExactBlock = -1)
        {
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> missCoords = stackalloc int[4];
            Span<(int Cost, int Product)> donors = stackalloc (int, int)[64];
            int[][]? isoCoords = (uint)isolatedExactBlock < 216 ? BlockCoords216[isolatedExactBlock] : null;
            ulong teamMask = 0;
            int[] singleTarget = new int[1];
            foreach (int tb in targets)
            {
                singleTarget[0] = tb;
                var coords = BlockCoords216[tb];
                bool overlapsProtected = false;
                if (protectedMask48 != null && protectedProds != 0)
                {
                    for (int a = 0; a < 3 && !overlapsProtected; a++)
                        for (int h = 0; h < 4; h++)
                            if (protectedMask48[16 * a + coords[a][h]] != null)
                            {
                                overlapsProtected = true;
                                break;
                            }
                }
                int FindIsoEscapeAxis(int prod)
                {
                    if (isoCoords == null || ((protectedProds >> prod) & 1UL) != 0)
                        return -1;
                    int bestAxis = -2, bestFree = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        if (HitsBlockLeg(y, prod, a, isoCoords[a]))
                            continue;
                        int free = 0;
                        for (int h = 0; h < 4; h++)
                            if (Array.IndexOf(isoCoords[a], coords[a][h]) < 0)
                                free++;
                        if (free > bestFree)
                        {
                            bestFree = free;
                            bestAxis = a;
                        }
                    }
                    return bestAxis; // -2 if opening prod on tb must activate all three legs of isolatedExactBlock.
                }
                bool CoordAllowed(int prod, int axis, int c, int escAxis)
                {
                    if (overlapsProtected && ((protectedProds >> prod) & 1UL) != 0 && protectedMask48![16 * axis + c] != null)
                        return false;
                    if (escAxis == axis && isoCoords != null && Array.IndexOf(isoCoords[axis], c) >= 0)
                        return false;
                    return true;
                }

                ulong curAct = 0;
                int count = 0;
                for (int t = 0; t < y.Length / Width; t++)
                {
                    bool isProt = overlapsProtected && ((protectedProds >> t) & 1UL) != 0;
                    int legs = 0;
                    bool blockedMissingLeg = false;
                    for (int a = 0; a < 3; a++)
                    {
                        if (HitsBlockLeg(y, t, a, coords[a]))
                        {
                            legs++;
                        }
                        else if (isProt)
                        {
                            bool anyFree = false;
                            for (int h = 0; h < 4; h++)
                                if (protectedMask48![16 * a + coords[a][h]] == null)
                                {
                                    anyFree = true;
                                    break;
                                }
                            if (!anyFree)
                                blockedMissingLeg = true;
                        }
                    }
                    if (legs == 3)
                    {
                        curAct |= 1UL << t;
                        continue;
                    }
                    if (blockedMissingLeg || ((editable >> t) & 1UL) == 0 || FindIsoEscapeAxis(t) == -2)
                        continue;
                    int coreBonus = ((frozen >> t) & 1UL) != 0 ? 18 : 0;
                    int sharedTeamBonus = !isProt && ((teamMask >> t) & 1UL) != 0 ? 14 : 0;
                    int protPenalty = isProt ? 24 : 0;
                    int score = 12 * legs + coreBonus + sharedTeamBonus - protPenalty - 6 * exactTouch[t] + rng.Next(9);
                    donors[count++] = (-score, t);
                }

                // Descending score, then original product order for tied donors.
                var order = donors[..count];
                order.Sort();
                int deficit = Math.Max(0, 7 - BitOperations.PopCount(curAct));
                for (int di = 0; di < Math.Min(count, deficit); di++)
                {
                    int t = order[di].Product;
                    int escAxis = FindIsoEscapeAxis(t);
                    for (int a = 0; a < 3; a++)
                    {
                        if (HitsBlockLeg(y, t, a, coords[a]))
                            continue;
                        int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                        int off = Width * t + 16 * a;
                        int cOpen = -1;
                        for (int mi = 0; mi < mCnt; mi++)
                        {
                            if (CoordAllowed(t, a, missCoords[mi], escAxis))
                            {
                                cOpen = missCoords[mi];
                                break;
                            }
                        }
                        if (cOpen < 0)
                        {
                            int start = rng.Next(4);
                            for (int h = 0; h < 4; h++)
                            {
                                int candC = coords[a][(start + h) & 3];
                                if (CoordAllowed(t, a, candC, escAxis))
                                {
                                    cOpen = candC;
                                    break;
                                }
                            }
                        }
                        if (cOpen < 0)
                            continue;
                        y[off + cOpen] = rng.Next(1, p);
                        int cDiag = coords[a][(Array.IndexOf(coords[a], cOpen) ^ 3) & 3];
                        if (CoordAllowed(t, a, cDiag, escAxis) && rng.Next(2) == 0)
                            y[off + cDiag] = rng.Next(1, p);
                    }
                    curAct |= 1UL << t;
                    teamMask |= 1UL << t;
                }

                // Fill remaining span deficits without reusing a recruited or fallback product,
                // and without overwriting an indispensable leg co-loop or protected coordinate.
                for (int a = 0; a < 3; a++)
                {
                    int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                    if (mCnt == 0)
                        continue;
                    ulong usedFallback = 0;
                    for (int mi = 0; mi < mCnt; mi++)
                    {
                        int cMiss = missCoords[mi];
                        int chosen = -1, chosenEsc = -1;
                        foreach (var donor in order)
                        {
                            int candP = donor.Product;
                            if (((teamMask >> candP) & 1UL) != 0)
                                continue;
                            int esc = FindIsoEscapeAxis(candP);
                            if (esc == -2 || !CoordAllowed(candP, a, cMiss, esc))
                                continue;
                            chosen = candP;
                            chosenEsc = esc;
                            break;
                        }
                        if (chosen < 0)
                        {
                            ulong coLoopsA = TargetCoLoops(y, p, singleTarget, a, inv);
                            ulong availAct = curAct & editable & ~usedFallback;
                            ulong nonCoLoopAct = availAct & ~coLoopsA;
                            for (int pass = 0; pass < 2 && chosen < 0; pass++)
                            {
                                ulong searchPool = pass == 0 && nonCoLoopAct != 0 ? nonCoLoopAct : availAct;
                                int bestAct = -1, bestEsc = -1, bestEt = int.MaxValue;
                                for (ulong bits = searchPool; bits != 0; bits &= bits - 1)
                                {
                                    int candT = BitOperations.TrailingZeroCount(bits);
                                    int esc = FindIsoEscapeAxis(candT);
                                    if (esc == -2 || !CoordAllowed(candT, a, cMiss, esc))
                                        continue;
                                    if (exactTouch[candT] < bestEt)
                                    {
                                        bestEt = exactTouch[candT];
                                        bestAct = candT;
                                        bestEsc = esc;
                                    }
                                }
                                if (bestAct >= 0)
                                {
                                    chosen = bestAct;
                                    chosenEsc = bestEsc;
                                }
                            }
                        }
                        if (chosen < 0)
                            break;
                        y[Width * chosen + 16 * a + cMiss] = rng.Next(1, p);
                        for (int oa = 0; oa < 3; oa++)
                        {
                            if (oa == a)
                                continue;
                            int off = Width * chosen + 16 * oa;
                            if (!HitsBlockLeg(y, chosen, oa, coords[oa]))
                            {
                                int start = rng.Next(4);
                                for (int h = 0; h < 4; h++)
                                {
                                    int candC = coords[oa][(start + h) & 3];
                                    if (CoordAllowed(chosen, oa, candC, chosenEsc))
                                    {
                                        y[off + candC] = rng.Next(1, p);
                                        break;
                                    }
                                }
                            }
                        }
                        curAct |= 1UL << chosen;
                        teamMask |= 1UL << chosen;
                        usedFallback |= 1UL << chosen;
                    }
                }
                teamMask |= curAct;
            }
            return teamMask & editable;
        }

        // Editing an overlapping block can remove a pivot from an earlier target.
        // Exclude every indispensable product on the edited leg across all targets.
        private static ulong RestoreTargetSpans(int[] y, int p, int[] targets, ulong teamMask)
        {
            int n = y.Length / Width;
            Span<int> inverse = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inverse[v] = Reciprocal(v, p);
            Span<int> missCoords = stackalloc int[4];
            Span<int> products = stackalloc int[64];
            for (int pass = 0; pass < 3; pass++)
            {
                bool allTargetsFull = true;
                foreach (int tb in targets)
                {
                    if (BlockHasFullLocalSpan(y, p, tb))
                        continue;
                    allTargetsFull = false;
                    var coords = BlockCoords216[tb];
                    CollectActiveProducts(y, tb, products, out ulong curAct);
                    for (int a = 0; a < 3; a++)
                    {
                        int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                        if (mCnt == 0)
                            continue;
                        ulong coLoopsUnion = TargetCoLoops(y, p, targets, a, inverse);
                        for (int mi = 0; mi < mCnt; mi++)
                        {
                            int cMiss = missCoords[mi];
                            ulong safeAct = curAct & ~coLoopsUnion;
                            ulong safeOut = (~curAct & ((1UL << n) - 1)) & ~coLoopsUnion;
                            ulong pool = safeAct != 0 ? safeAct : safeOut != 0 ? safeOut : (~coLoopsUnion & ((1UL << n) - 1));
                            if (pool == 0)
                                break;
                            int chosen = BitOperations.TrailingZeroCount(pool);
                            y[Width * chosen + 16 * a + cMiss] = (y[Width * chosen + 16 * a + cMiss] + 1) % p;
                            if (y[Width * chosen + 16 * a + cMiss] == 0)
                                y[Width * chosen + 16 * a + cMiss] = 1;
                            for (int oa = 0; oa < 3; oa++)
                            {
                                if (oa == a)
                                    continue;
                                int off = Width * chosen + 16 * oa;
                                if (!HitsBlockLeg(y, chosen, oa, coords[oa]))
                                    y[off + coords[oa][0]] = 1;
                            }
                            curAct |= 1UL << chosen;
                            teamMask |= 1UL << chosen;
                            coLoopsUnion |= 1UL << chosen;
                        }
                    }
                }
                if (allTargetsFull)
                    break;
            }
            return teamMask;
        }

        private static ulong TargetCoLoops(int[] y, int p, int[] targets, int a, ReadOnlySpan<int> inverse)
        {
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> products = stackalloc int[64];
            ulong union = 0;
            foreach (int target in targets)
            {
                var coords = BlockCoords216[target][a];
                int count = CollectActiveProducts(y, target, products, out _);
                if (count == 0)
                    continue;
                for (int i = 0; i < count; i++)
                {
                    int off = Width * products[i] + 16 * a;
                    for (int j = 0; j < 4; j++)
                        legMat[j * count + i] = Mod(y[off + coords[j]], p);
                }
                Rank4WithCoLoops(legMat[..(4 * count)], count, p, inverse, products[..count], out ulong coLoops);
                union |= coLoops;
            }
            return union;
        }
    }
}
