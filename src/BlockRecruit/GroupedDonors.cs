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
        // Complete the seven slots from the chosen group and replace only their
        // local coordinates. The remaining donors can cancel off-block spill.
        private static ulong SeedGroupedBlock(int[] x, int p, in SubproblemSummary sub, ulong donors, Random rng)
        {
            ulong team = sub.WorstActiveMask;
            while (BitOperations.PopCount(team) < 7)
            {
                ulong pick = donors;
                int skip = rng.Next(BitOperations.PopCount(pick));
                while (skip-- > 0)
                    pick &= pick - 1;
                ulong bit = 1UL << BitOperations.TrailingZeroCount(pick);
                team |= bit;
                donors ^= bit;
            }
            int[][] scheme = BuildGaugedStrassen2x2(sub.WorstBlock, p, rng);
            rng.Shuffle(scheme);
            var coords = BlockCoords216[sub.WorstBlock];
            int j = 0;
            for (ulong bits = team; bits != 0; bits &= bits - 1)
            {
                int start = Width * BitOperations.TrailingZeroCount(bits);
                int[] term = scheme[j++];
                for (int a = 0; a < 3; a++)
                    foreach (int c in coords[a])
                        x[start + 16 * a + c] = term[16 * a + c];
            }
            return team;
        }

        private static bool TryRecruitGroupedWindow(int[] x, int p, ReadOnlySpan<int> residual,
            in SubproblemSummary sub, int seed, ReadOnlySpan<int> targets, ReadOnlySpan<int> exactTouch,
            Random rng, bool strassenMode, out int[] proposal, out ulong team, out int[] slots)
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
            int[] candidate = new int[x.Length];
            for (int attempt = 0; attempt < 3; attempt++)
            {
                x.CopyTo(candidate, 0);
                bool seedExact = strassenMode && (targets.Length == 1 || attempt < 2);
                ulong opened = seedExact ? SeedGroupedBlock(candidate, p, sub, donors, rng) : 0;
                if (!seedExact || targets.Length > 1)
                    opened |= RecruitDonors(candidate, p, targets, exactTouch, 0, rng, window);
                if (seedExact && !BlocksAreExact(candidate, p, [sub.WorstBlock]))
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
                proposal = candidate;
                team = opened;
                slots = new int[BitOperations.PopCount(window)];
                int i = 0;
                for (ulong bits = window; bits != 0; bits &= bits - 1)
                    slots[i++] = BitOperations.TrailingZeroCount(bits);
                return true;
            }
            return false;
        }
    }
}
