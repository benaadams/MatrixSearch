using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // The residual must be confined to one block, with all active products
        // entirely local and every other product touching at most one block leg.
        // FullFeasible checks independence of the paired columns in each mode.
        // For d donors, the projected unfolding on a leg then has exactly the
        // rank r of their off-block vectors. Killing r independent replacement
        // vectors by projection leaves a 2x2 multiplication requiring 7 terms.
        // Thus an exchange with all other products fixed needs a+d >= 7+r
        // on every leg. Passing this test does not guarantee a repair.
        internal static ulong FindDonorGroup(int[] x, int p, ReadOnlySpan<int> residual,
            in SubproblemSummary sub, int seed)
        {
            ulong pool = sub.WorstOneLegDonors | sub.WorstZeroLegDonors;
            if (x.Length > 64 * Width || x.Length % Width != 0 ||
                sub.MinActive is < 4 or > 6 || sub.WorstTwoLegDonors != 0 || pool == 0 ||
                !PrimeFieldSimd.IsSmallPrime(p) || x.AsSpan().ContainsAnyExceptInRange(0, p - 1))
                return 0;
            int errors = CountBlockResidualErrors(residual, sub.WorstBlock);
            if (errors == 0 || errors != CountNonzero(residual))
                return 0;

            // Keep the original stride for the 16-byte elimination kernels.
            var coords = BlockCoords216[sub.WorstBlock];
            Span<byte> outside = stackalloc byte[x.Length];
            for (int t = 0; t < x.Length / Width; t++)
            {
                var product = outside.Slice(t * Width, Width);
                for (int i = 0; i < Width; i++)
                    product[i] = (byte)x[t * Width + i];
                for (int a = 0; a < 3; a++)
                    foreach (int c in coords[a])
                        product[16 * a + c] = 0;
                if (((sub.WorstActiveMask >> t) & 1UL) != 0 && product.ContainsAnyExcept((byte)0))
                    return 0;
            }
            if (!FullFeasible(x, p))
                return 0;

            // Even draws use ordinary recruitment. Rotate anchors independently
            // of the choice of group shape and the tie breaks during expansion.
            uint draw = (uint)seed >> 1;
            int first = PickGroupMember(pool, ref draw);
            ulong remaining = pool ^ (1UL << first);
            var search = new DonorGroupSearch(outside, PrimeFieldSimd.GetSmallTable(p));
            // On the certified Split parent twelve slots can improve intermediate
            // states, but an exact repair needs at least nine outside products.
            // The current job edits existing slots and cannot spend an extra
            // slot even when the campaign also searches a higher rank.
            bool expand = sub.MinActive == 4 && x.Length == 46 * Width;
            if (expand && (draw & 3) == 1)
            {
                // Look for seven outsiders all touching the same local leg
                // (or none). A fourth pivot on any leg still leaves room for
                // one more donor under the five-pivot budget.
                ulong matching = remaining;
                for (int a = 0; a < 3; a++)
                {
                    bool hit = HitsBlockLeg(x, first, a, coords[a]);
                    for (ulong bits = matching; bits != 0; bits &= bits - 1)
                    {
                        int t = BitOperations.TrailingZeroCount(bits);
                        if (HitsBlockLeg(x, t, a, coords[a]) != hit)
                            matching ^= 1UL << t;
                    }
                }
                ulong group = search.Extend(first, matching, 7, 4, 0, 0, 0);
                if (group != 0)
                    return search.Grow(group, pool, draw >> 2);
            }
            for (int cap = 1; cap <= 3; cap++)
            {
                int d = 7 - sub.MinActive + cap;
                ulong group = search.Extend(first, remaining, d, cap, 0, 0, 0);
                if (group == 0)
                    continue;
                if (!expand)
                    return group;
                if (d == 6 && (draw & 3) == 3)
                {
                    ulong wide = search.CombineWideTeams(group, first, pool & ~group, draw >> 2);
                    if (wide != 0)
                        return wide;
                }
                if (d == 6 && (draw & 2) != 0)
                {
                    ulong nine = search.CombineTeams(group, first, pool & ~group, draw >> 2);
                    if (nine != 0)
                        return nine;
                }
                return search.Grow(group, pool, draw >> 2);
            }
            return 0;
        }

        private static int PickGroupMember(ulong mask, ref uint draw)
        {
            uint count = (uint)BitOperations.PopCount(mask);
            uint skip = draw % count;
            draw /= count;
            while (skip-- > 0)
                mask &= mask - 1;
            return BitOperations.TrailingZeroCount(mask);
        }

        private ref struct DonorGroupSearch(ReadOnlySpan<byte> outside, PrimeFieldSimd.SmallModTable table)
        {
            private const int MaxRank = 12 - 7;
            private readonly ReadOnlySpan<byte> projections = outside;
            private InlineBuf16<int> pivots;
            private InlineBuf256<byte> basis;
            private int visitsLeft = 32_768;
            private int rankX, rankY, rankZ;

            // Combine two disjoint six-donor teams into 10, 11, or 12 donors (14 to 16
            // total slots) while keeping all three projected off-block ranks at most 6.
            public readonly ulong CombineWideTeams(ulong first, int anchor, ulong remaining, uint draw)
            {
                if (BitOperations.PopCount(remaining) < 6)
                    return 0;
                var trial = this;
                int next = PickGroupMember(remaining, ref draw);
                ulong second = trial.Extend(next, remaining ^ (1UL << next), 6, 3, 0, 0, 0);
                if (second == 0)
                    return 0;
                uint mode = draw % 3;
                draw /= 3;
                return mode switch
                {
                    // 5 + 5 = 10 donors (14 total slots)
                    0 => (first ^ (1UL << PickGroupMember(first ^ (1UL << anchor), ref draw))) |
                         (second ^ (1UL << PickGroupMember(second ^ (1UL << next), ref draw))),
                    // 6 + 4 = 10 donors (14 total slots)
                    1 => CombineSixAndFour(first, second, next, draw),
                    // 6 + 6 = 12 donors (16 total slots)
                    _ => first | second,
                };

                static ulong CombineSixAndFour(ulong teamA, ulong teamB, int anchorB, uint seedDraw)
                {
                    ulong drop1 = 1UL << PickGroupMember(teamB ^ (1UL << anchorB), ref seedDraw);
                    ulong drop2 = 1UL << PickGroupMember(teamB ^ (1UL << anchorB) ^ drop1, ref seedDraw);
                    return teamA | (teamB ^ drop1 ^ drop2);
                }
            }

            // Combine five members of the first team with four of a disjoint
            // second team. Preserve the first bases for the eight-donor fallback
            // and spend only the visits left by the first search.
            public readonly ulong CombineTeams(ulong first, int anchor, ulong remaining, uint draw)
            {
                if (BitOperations.PopCount(remaining) < 6)
                    return 0;
                var trial = this;
                int next = PickGroupMember(remaining, ref draw);
                ulong second = trial.Extend(next, remaining ^ (1UL << next), 6, 3, 0, 0, 0);
                if (second == 0)
                    return 0;
                first ^= 1UL << PickGroupMember(first ^ (1UL << anchor), ref draw);
                second ^= 1UL << PickGroupMember(second ^ (1UL << next), ref draw);
                ulong choices = second ^ (1UL << next);
                while (choices != 0)
                {
                    ulong omit = 1UL << PickGroupMember(choices, ref draw);
                    ulong group = first | (second ^ omit);
                    if (PassesNine(group))
                        return group;
                    choices ^= omit;
                }
                return 0;
            }

            // A donor lowers projected rank on deletion iff its unit row is
            // in the row space, hence appears in the unique reduced echelon
            // basis. A drop on two legs would allow two retractions taking
            // the certified parent's replacement back to eight donors.
            private readonly bool PassesNine(ulong group)
            {
                InlineBuf256<byte> scratch = default;
                InlineBuf16<int> columns = default;
                Span<byte> matrix = scratch;
                int drops = 0;
                for (int a = 0; a < 3; a++)
                {
                    int column = 0;
                    for (ulong bits = group; bits != 0; bits &= bits - 1)
                    {
                        int t = BitOperations.TrailingZeroCount(bits);
                        var leg = projections.Slice(Width * t + 16 * a, 16);
                        for (int i = 0; i < 16; i++)
                            matrix[i * 16 + column] = leg[i];
                        column++;
                    }
                    int rank = PrimeFieldSimd.RrefBytesBy16(matrix, 16, table, columns);
                    if (rank > 13 - 7)
                        return false;
                    for (int i = 0; i < rank; i++)
                    {
                        if (matrix.Slice(i * 16, 9).Count((byte)0) != 8)
                            continue;
                        int bit = 1 << columns[i];
                        if ((drops & bit) != 0)
                            return false;
                        drops |= bit;
                    }
                }
                return true;
            }

            // Each push only appends a normalized row. Passing the three ranks
            // by value restores all bases on return without copying any rows.
            public ulong Extend(int t, ulong pool, int needed, int cap, int rx, int ry, int rz)
            {
                if (--visitsLeft < 0 ||
                    (rx = Push(t, 0, rx, cap)) > cap ||
                    (ry = Push(t, 1, ry, cap)) > cap ||
                    (rz = Push(t, 2, rz, cap)) > cap)
                    return 0;
                if (needed == 1)
                {
                    (rankX, rankY, rankZ) = (rx, ry, rz);
                    return 1UL << t;
                }
                while (visitsLeft > 0 && BitOperations.PopCount(pool) >= needed - 1)
                {
                    int next = BitOperations.TrailingZeroCount(pool);
                    pool &= pool - 1;
                    ulong rest = Extend(next, pool, needed - 1, cap, rx, ry, rz);
                    if (rest != 0)
                        return rest | (1UL << t);
                }
                return 0;
            }

            // Extend leaves the winning bases intact. Score the next donor
            // against all selected vectors, retaining the smallest sum of
            // projected ranks. Each added column raises each rank by at most
            // one, so the total window always passes the rank-five screen.
            public ulong Grow(ulong group, ulong pool, uint draw)
            {
                while (BitOperations.PopCount(group) < 8)
                {
                    ulong best = 0;
                    int cost = int.MaxValue;
                    for (ulong bits = pool & ~group; bits != 0; bits &= bits - 1)
                    {
                        int t = BitOperations.TrailingZeroCount(bits);
                        int sum = Push(t, 0, rankX, MaxRank) + Push(t, 1, rankY, MaxRank) + Push(t, 2, rankZ, MaxRank);
                        if (sum < cost)
                        {
                            cost = sum;
                            best = 0;
                        }
                        if (sum == cost)
                            best |= 1UL << t;
                    }
                    if (best == 0)
                        return 0;
                    int next = PickGroupMember(best, ref draw);
                    group |= 1UL << next;
                    rankX = Push(next, 0, rankX, MaxRank);
                    rankY = Push(next, 1, rankY, MaxRank);
                    rankZ = Push(next, 2, rankZ, MaxRank);
                }
                return group;
            }

            private int Push(int t, int axis, int rank, int cap)
            {
                InlineBuf16<byte> scratch = default;
                Span<byte> row = scratch;
                projections.Slice(t * Width + axis * 16, 16).CopyTo(row);
                Span<byte> rows = basis;
                int start = MaxRank * axis;
                for (int i = start; i < start + rank; i++)
                {
                    int factor = row[pivots[i]];
                    if (factor != 0)
                        PrimeFieldSimd.RowAddMulModSmall(row, rows.Slice(i * 16, 16), table.P - factor, table);
                }
                int pivot = row.IndexOfAnyExcept((byte)0);
                if (pivot < 0)
                    return rank;
                if (rank < cap)
                {
                    pivots[start + rank] = pivot;
                    PrimeFieldSimd.RowCopyScaleModSmall(rows.Slice((start + rank) * 16, 16), row,
                        table.Inv[row[pivot]], table);
                }
                return rank + 1;
            }
        }

        // The isolated active products have no coefficients off the block.
        // Complete the seven slots from the chosen group (preferring sparser off-block
        // donors whose deletion preserves 16D leg spans), clear off-block entries on the
        // three recruited team donors when `clearRecruitedOffBlock` is set so pasting
        // Strassen does not create six cubic cross-term spill tensors per donor, and
        // restore >= 64 matrix-rank sums strictly on the remaining absorber donors in `window`.
        private static ulong SeedGroupedBlock(int[] x, int p, in SubproblemSummary sub, ulong donors,
            Random rng, bool clearRecruitedOffBlock = true)
        {
            var coords = BlockCoords216[sub.WorstBlock];
            ulong team = sub.WorstActiveMask;
            int need = 7 - BitOperations.PopCount(team);
            ulong recruited = 0;
            if (need > 0)
            {
                Span<(int Cost, int Product)> ranked = stackalloc (int, int)[BitOperations.PopCount(donors)];
                int dCount = 0;
                for (ulong bits = donors; bits != 0; bits &= bits - 1)
                {
                    int t = BitOperations.TrailingZeroCount(bits);
                    int offNnz = 0;
                    for (int a = 0; a < 3; a++)
                    {
                        int off = Width * t + 16 * a;
                        for (int c = 0; c < 16; c++)
                        {
                            if (x[off + c] != 0 && Array.IndexOf(coords[a], c) < 0)
                                offNnz++;
                        }
                    }
                    ranked[dCount++] = (2 * offNnz + rng.Next(5), t);
                }
                ranked[..dCount].Sort();
                for (int i = 0; i < Math.Min(need, dCount); i++)
                {
                    ulong bit = 1UL << ranked[i].Product;
                    team |= bit;
                    recruited |= bit;
                }
            }
            if (clearRecruitedOffBlock && recruited != 0)
            {
                for (ulong bits = recruited; bits != 0; bits &= bits - 1)
                {
                    int start = Width * BitOperations.TrailingZeroCount(bits);
                    Array.Clear(x, start, Width);
                }
            }
            int[][] scheme = BuildGaugedStrassen2x2(sub.WorstBlock, p, rng);
            rng.Shuffle(scheme);
            Span<int> teamSlots = stackalloc int[7];
            int slotCount = 0;
            for (ulong bits = team; bits != 0; bits &= bits - 1)
                teamSlots[slotCount++] = BitOperations.TrailingZeroCount(bits);

            Span<bool> usedScheme = stackalloc bool[7];
            usedScheme.Clear();
            for (int si = 0; si < slotCount; si++)
            {
                int t = teamSlots[si];
                int start = Width * t;
                int bestJ = -1, bestAgree = -1;
                for (int j = 0; j < 7; j++)
                {
                    if (usedScheme[j])
                        continue;
                    int agree = 0;
                    int[] term = scheme[j];
                    for (int a = 0; a < 3; a++)
                        foreach (int c in coords[a])
                            if (x[start + 16 * a + c] == term[16 * a + c])
                                agree++;
                    if (agree > bestAgree)
                    {
                        bestAgree = agree;
                        bestJ = j;
                    }
                }
                usedScheme[bestJ] = true;
                int[] chosen = scheme[bestJ];
                for (int a = 0; a < 3; a++)
                    foreach (int c in coords[a])
                        x[start + 16 * a + c] = chosen[16 * a + c];
            }
            return team;
        }

        // Restore 16D leg spans and >= 64 matrix-rank sums strictly using absorber products
        // in `absorberMask`, protecting `targetBlock` and designated `protectedBlocks` by
        // validating exactness after each proposed edit while leaving non-window products fixed.
        private static void RestoreWindowFeasibilityOffBlock(int[] y, int p, int targetBlock,
            ulong absorberMask, ReadOnlySpan<int> protectedBlocks, ReadOnlySpan<int> targets, Random rng)
        {
            if (absorberMask == 0)
                return;
            Span<bool> targetCol48 = stackalloc bool[Width];
            targetCol48.Clear();
            var tCoords = BlockCoords216[targetBlock];
            for (int a = 0; a < 3; a++)
                foreach (int c in tCoords[a])
                    targetCol48[16 * a + c] = true;

            int[] res = FieldResidual(y, p);
            var exactList = new List<int>(1 + protectedBlocks.Length);
            if (BlocksAreExact(y, p, [targetBlock], res))
                exactList.Add(targetBlock);
            foreach (int pb in protectedBlocks)
            {
                if ((uint)pb < 216 && pb != targetBlock && !exactList.Contains(pb) && BlocksAreExact(y, p, [pb], res))
                    exactList.Add(pb);
            }
            int[] exactToKeep = [.. exactList];
            var fullSpanTargets = new List<int>(targets.Length);
            foreach (int tb in targets)
                if ((uint)tb < 216 && BlockHasFullLocalSpan(y, p, tb))
                    fullSpanTargets.Add(tb);
            int[] spanTargets = [.. fullSpanTargets];

            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> deltas = stackalloc int[p];
            Span<int> absorbers = stackalloc int[BitOperations.PopCount(absorberMask)];
            int absCount = 0;
            for (ulong bits = absorberMask; bits != 0; bits &= bits - 1)
                absorbers[absCount++] = BitOperations.TrailingZeroCount(bits);

            int n = y.Length / Width;

            bool PreservesProtectedAndSpans()
            {
                if (exactToKeep.Length > 0 && !BlocksAreExact(y, p, exactToKeep, res))
                    return false;
                for (int i = 0; i < spanTargets.Length; i++)
                    if (!BlockHasFullLocalSpan(y, p, spanTargets[i]))
                        return false;
                return true;
            }

            // 1. Restore any missing 16D leg basis direction on absorbers.
            Span<int> basis16 = stackalloc int[16 * 16];
            Span<int> piv16 = stackalloc int[16];
            Span<int> vec16 = stackalloc int[16];
            for (int a = 0; a < 3; a++)
            {
                int dim = 0;
                uint pivMask = 0;
                for (int t = 0; t < n && dim < 16; t++)
                {
                    y.AsSpan(Width * t + 16 * a, 16).CopyTo(vec16);
                    for (int r = 0; r < dim; r++)
                    {
                        int f = vec16[piv16[r]];
                        if (f == 0)
                            continue;
                        for (int j = 0; j < 16; j++)
                            vec16[j] = Mod(vec16[j] - f * basis16[16 * r + j], p);
                    }
                    for (int j = 0; j < 16; j++)
                    {
                        if (vec16[j] == 0)
                            continue;
                        int sc = inv[vec16[j]];
                        for (int k = 0; k < 16; k++)
                            basis16[16 * dim + k] = vec16[k] * sc % p;
                        piv16[dim++] = j;
                        pivMask |= 1u << j;
                        break;
                    }
                }
                if (dim == 16)
                    continue;
                for (int c = 0; c < 16 && dim < 16; c++)
                {
                    if (((pivMask >> c) & 1u) != 0 || targetCol48[16 * a + c])
                        continue;
                    int bestPos = -1, bestVal = 1, bestDe = int.MaxValue;
                    for (int ai = 0; ai < absCount; ai++)
                    {
                        int pos = Width * absorbers[ai] + 16 * a + c;
                        if (y[pos] != 0)
                            continue;
                        ScoreCoordinateValues(y, p, res, pos, inv, deltas);
                        for (int v = 1; v < p; v++)
                        {
                            if (deltas[v] >= bestDe)
                                continue;
                            ApplySingleCoordResidualDelta(y, p, res, pos, 0, v);
                            y[pos] = v;
                            bool ok = PreservesProtectedAndSpans() && FullPairedRanks(y, p);
                            ApplySingleCoordResidualDelta(y, p, res, pos, v, 0);
                            y[pos] = 0;
                            if (ok)
                            {
                                bestDe = deltas[v];
                                bestPos = pos;
                                bestVal = v;
                            }
                        }
                    }
                    if (bestPos >= 0)
                    {
                        ApplySingleCoordResidualDelta(y, p, res, bestPos, 0, bestVal);
                        y[bestPos] = bestVal;
                        dim++;
                    }
                }
            }

            // 2. Lift 4x4 matrix-rank sums on absorbers to >= 64 using minimum-spill entries.
            for (int a = 0; a < 3; a++)
            {
                int sum = AxisMatrixRankSum(y, a, p);
                if (sum >= 64)
                    continue;
                rng.Shuffle(absorbers[..absCount]);
                for (int pass = 0; pass < 3 && sum < 64; pass++)
                {
                    bool raised = false;
                    for (int ai = 0; ai < absCount && sum < 64; ai++)
                    {
                        int t = absorbers[ai];
                        int legOff = Width * t + 16 * a;
                        int rkBefore = MatrixRank4x4(y.AsSpan(legOff, 16), p);
                        if (rkBefore >= 4)
                            continue;
                        int bestCoord = -1, bestVal = 1, bestDe = int.MaxValue;
                        for (int c = 0; c < 16; c++)
                        {
                            if (targetCol48[16 * a + c] || y[legOff + c] != 0)
                                continue;
                            y[legOff + c] = 1;
                            int rkAfter = MatrixRank4x4(y.AsSpan(legOff, 16), p);
                            y[legOff + c] = 0;
                            if (rkAfter <= rkBefore)
                                continue;
                            int pos = legOff + c;
                            ScoreCoordinateValues(y, p, res, pos, inv, deltas);
                            for (int v = 1; v < p; v++)
                            {
                                if (deltas[v] >= bestDe)
                                    continue;
                                ApplySingleCoordResidualDelta(y, p, res, pos, 0, v);
                                y[pos] = v;
                                bool ok = PreservesProtectedAndSpans() && FullPairedRanks(y, p);
                                ApplySingleCoordResidualDelta(y, p, res, pos, v, 0);
                                y[pos] = 0;
                                if (ok)
                                {
                                    bestDe = deltas[v];
                                    bestCoord = c;
                                    bestVal = v;
                                }
                            }
                        }
                        if (bestCoord >= 0)
                        {
                            int pos = legOff + bestCoord;
                            ApplySingleCoordResidualDelta(y, p, res, pos, 0, bestVal);
                            y[pos] = bestVal;
                            sum++;
                            raised = true;
                        }
                    }
                    if (!raised)
                        break;
                }
            }
        }

        private static bool TryRecruitGroupedWindow(int[] x, int p, ReadOnlySpan<int> residual,
            in SubproblemSummary sub, int seed, ReadOnlySpan<int> targets, ReadOnlySpan<int> protectedBlocks,
            ReadOnlySpan<int> exactTouch, Random rng, bool strassenMode,
            out int[] proposal, out ulong team, out int[] slots)
        {
            proposal = x;
            team = 0;
            slots = [];
            ulong donors = FindDonorGroup(x, p, residual, sub, seed);
            if (donors == 0)
                return false;

            // Open only the needed donors. Keep every other member of this
            // group in the Joint window for cancellation of off-block errors.
            ulong window = sub.WorstActiveMask | donors;
            int[] windowSlots = new int[BitOperations.PopCount(window)];
            int wi = 0;
            for (ulong bits = window; bits != 0; bits &= bits - 1)
                windowSlots[wi++] = BitOperations.TrailingZeroCount(bits);

            var designatedList = new List<int>(protectedBlocks.Length);
            foreach (int b in protectedBlocks)
            {
                if ((uint)b < 216 && b != sub.WorstBlock && !designatedList.Contains(b) &&
                    (residual.IsEmpty ? BlocksAreExact(x, p, [b]) : BlocksAreExact(x, p, [b], residual)))
                {
                    designatedList.Add(b);
                }
            }
            int[] designatedExact = [.. designatedList];

            int[]?[]? worstBlockLock48 = null;
            int[] candidate = new int[x.Length];
            for (int attempt = 0; attempt < 3; attempt++)
            {
                x.CopyTo(candidate, 0);
                bool seedExact = strassenMode && (targets.Length == 1 || attempt < 2);
                bool clearOffBlock = seedExact && attempt == 0;
                ulong opened = seedExact ? SeedGroupedBlock(candidate, p, sub, donors, rng, clearOffBlock) : 0;
                ulong strassenTeam = opened;
                if (!seedExact)
                {
                    opened |= RecruitDonors(candidate, p, targets, exactTouch, 0, rng, window);
                }
                else if (targets.Length > 1)
                {
                    worstBlockLock48 ??= BuildLockedBlockMask48(sub.WorstBlock);
                    ulong secondaryTeam = RecruitDonors(candidate, p, targets[1..], exactTouch, 0, rng, window,
                        worstBlockLock48, strassenTeam, isolatedExactBlock: sub.WorstBlock);
                    opened = strassenTeam | secondaryTeam;
                }
                if (seedExact && !BlocksAreExact(candidate, p, [sub.WorstBlock]))
                    continue;
                if (designatedExact.Length > 0 && !BlocksAreExact(candidate, p, designatedExact))
                    continue;
                ulong absorberPool = seedExact ? (window & ~strassenTeam) : (window & ~opened);
                RestoreWindowFeasibilityOffBlock(candidate, p, sub.WorstBlock, absorberPool, designatedExact, targets, rng);
                if (designatedExact.Length > 0 && !BlocksAreExact(candidate, p, designatedExact))
                    continue;
                bool spansPass = true;
                foreach (int block in targets)
                {
                    if (ActiveProductsOnBlock(candidate, block) < 7 || !BlockHasFullLocalSpan(candidate, p, block))
                    {
                        spansPass = false;
                        break;
                    }
                }
                if (!spansPass || !FullFeasible(candidate, p))
                    continue;
                if (seedExact)
                {
                    candidate = PolishGroupedWindowSpillover(
                        candidate, p, sub.WorstBlock, opened, window, windowSlots, targets, designatedExact, rng);
                }
                proposal = candidate;
                team = opened;
                slots = windowSlots;
                return true;
            }
            return false;
        }

        // Cancel off-block Strassen spillover strictly within `windowSlots` before CUDA Pass 0
        // while keeping `targetBlock` and designated `protectedBlocks` exact and leaving all
        // products outside `windowMask` byte-for-byte untouched.
        private static int[] PolishGroupedWindowSpillover(
            int[] recruitedX, int p, int targetBlock, ulong teamMask, ulong windowMask,
            int[] windowSlots, ReadOnlySpan<int> targets, ReadOnlySpan<int> designatedProtected, Random rng)
        {
            if (windowSlots.Length == 0 || p is < 2 or > 15)
                return recruitedX;

            int[] startRes = FieldResidual(recruitedX, p);
            var protectedList = new List<int>(1 + designatedProtected.Length) { targetBlock };
            foreach (int b in designatedProtected)
            {
                if ((uint)b < 216 && b != targetBlock && !protectedList.Contains(b) &&
                    BlocksAreExact(recruitedX, p, [b], startRes))
                {
                    protectedList.Add(b);
                }
            }
            int[] protectedBlocks = [.. protectedList];
            int[] targetsArr = targets.ToArray();
            int[]?[] teamLock = BuildLockedBlockMask48(targetBlock);

            var locks = new int[]?[windowSlots.Length][];
            int[] starts = new int[windowSlots.Length];
            for (int i = 0; i < windowSlots.Length; i++)
            {
                int prod = windowSlots[i];
                starts[i] = prod * Width;
                if (((teamMask >> prod) & 1UL) != 0)
                    locks[i] = teamLock;
            }

            bool AcceptWithResidual(int[] cand, ReadOnlySpan<int> candRes)
            {
                if (!BlocksAreExact(cand, p, protectedBlocks, candRes))
                    return false;
                foreach (int block in targetsArr)
                {
                    if (ActiveProductsOnBlock(cand, block) < 7 || !BlockHasFullLocalSpan(cand, p, block))
                        return false;
                }
                return FullFeasible(cand, p);
            }

            bool AcceptClosure(int[] cand) => AcceptWithResidual(cand, FieldResidual(cand, p));

            int[] cur = recruitedX.ToArray();
            int[] axes = SelectBlockAwareJointAxes(cur, p, windowSlots, locks, rng);
            for (int pass = 0; pass < 3; pass++)
            {
                if (TrySolveExactWindowLinearClosure(cur, p, starts, axes, locks, AcceptClosure,
                    out int[] nextX, out int nextErr))
                {
                    cur = nextX;
                    if (nextErr == 0)
                        return cur;
                }
                for (int i = 0; i < axes.Length; i++)
                    axes[i] = (axes[i] + 1) % 3;
            }

            int[] res = FieldResidual(cur, p);
            int curErr = res.Length - res.AsSpan().Count(0);
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> deltas = stackalloc int[p];
            var moves = new List<(int De, int ZeroPref, int Pos, int Val)>(192);

            for (int step = 0; step < 64 && curErr > 0; step++)
            {
                moves.Clear();
                for (int si = 0; si < windowSlots.Length; si++)
                {
                    int prod = windowSlots[si];
                    if (((windowMask >> prod) & 1UL) == 0)
                        continue;
                    var slotLock = locks[si];
                    int basePos = prod * Width;
                    for (int c48 = 0; c48 < Width; c48++)
                    {
                        if (slotLock?[c48] is { Length: 0 })
                            continue;
                        int pos = basePos + c48;
                        int curV = Mod(cur[pos], p);
                        ScoreCoordinateValues(cur, p, res, pos, inv, deltas);
                        for (int nv = 0; nv < p; nv++)
                        {
                            if (nv != curV && deltas[nv] < 0)
                                moves.Add((deltas[nv], nv == 0 ? 0 : 1, pos, nv));
                        }
                    }
                }
                if (moves.Count == 0)
                    break;
                moves.Sort();

                bool accepted = false;
                int tryCap = Math.Min(moves.Count, 24);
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
