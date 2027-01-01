using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static ulong RecruitDonors(int[] y, int p, ReadOnlySpan<int> targets, ReadOnlySpan<int> exactTouch,
            ulong frozen, Random rng, ulong editable = ulong.MaxValue)
        {
            Span<int> missCoords = stackalloc int[4];
            Span<(int Cost, int Product)> donors = stackalloc (int, int)[64];
            ulong teamMask = 0;
            foreach (int tb in targets)
            {
                var coords = BlockCoords216[tb];
                ulong curAct = 0;
                int count = 0;
                for (int t = 0; t < y.Length / Width; t++)
                {
                    int legs = 0;
                    for (int a = 0; a < 3; a++)
                        if (HitsBlockLeg(y, t, a, coords[a]))
                            legs++;
                    if (legs == 3)
                    {
                        curAct |= 1UL << t;
                        continue;
                    }
                    if (((editable >> t) & 1UL) == 0)
                        continue;
                    int coreBonus = ((frozen >> t) & 1UL) != 0 ? 18 : 0;
                    int sharedTeamBonus = ((teamMask >> t) & 1UL) != 0 ? 14 : 0;
                    int score = 12 * legs + coreBonus + sharedTeamBonus - 6 * exactTouch[t] + rng.Next(9);
                    donors[count++] = (-score, t);
                }

                // Descending score, then original product order for tied donors.
                var order = donors[..count];
                order.Sort();
                int deficit = Math.Max(0, 7 - BitOperations.PopCount(curAct));
                for (int di = 0; di < Math.Min(count, deficit); di++)
                {
                    int t = order[di].Product;
                    for (int a = 0; a < 3; a++)
                    {
                        if (HitsBlockLeg(y, t, a, coords[a]))
                            continue;
                        int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                        int off = Width * t + 16 * a;
                        int cOpen = mCnt > 0 ? missCoords[0] : coords[a][rng.Next(4)];
                        y[off + cOpen] = rng.Next(1, p);
                        int cDiag = coords[a][(Array.IndexOf(coords[a], cOpen) ^ 3) & 3];
                        if (rng.Next(2) == 0)
                            y[off + cDiag] = rng.Next(1, p);
                    }
                    curAct |= 1UL << t;
                    teamMask |= 1UL << t;
                }

                // Fill remaining span deficits without reusing a recruited donor.
                for (int a = 0; a < 3; a++)
                {
                    int mCnt = MissingLocalBasisCoords(y, p, tb, a, curAct, missCoords);
                    for (int mi = 0; mi < mCnt; mi++)
                    {
                        int cMiss = missCoords[mi];
                        int chosen = -1;
                        foreach (var donor in order)
                        {
                            if (((teamMask >> donor.Product) & 1UL) != 0)
                                continue;
                            chosen = donor.Product;
                            break;
                        }
                        if (chosen < 0)
                        {
                            // Prefer active products used in the fewest exact blocks.
                            int bestAct = -1, bestEt = int.MaxValue;
                            for (ulong bits = curAct & editable; bits != 0; bits &= bits - 1)
                            {
                                int candT = BitOperations.TrailingZeroCount(bits);
                                if (exactTouch[candT] < bestEt)
                                {
                                    bestEt = exactTouch[candT];
                                    bestAct = candT;
                                }
                            }
                            chosen = bestAct;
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
                                y[off + coords[oa][rng.Next(4)]] = rng.Next(1, p);
                        }
                        curAct |= 1UL << chosen;
                        teamMask |= 1UL << chosen;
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
