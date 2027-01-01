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

            // The low seed bit reserves even draws for ordinary recruitment. Pick one
            // outsider with the remaining bits, then grow the smallest passing
            // group containing it. Bound the work even on very dependent inputs.
            ulong anchor = pool;
            int pick = (int)(((uint)seed >> 1) % (uint)BitOperations.PopCount(pool));
            while (pick-- > 0)
                anchor &= anchor - 1;
            int first = BitOperations.TrailingZeroCount(anchor);
            var search = new DonorGroupSearch(outside, PrimeFieldSimd.GetSmallTable(p));
            for (int cap = 1; cap <= 3; cap++)
            {
                int d = 7 - sub.MinActive + cap;
                ulong group = search.Extend(first, pool ^ (1UL << first), d, cap, 0, 0, 0);
                if (group != 0)
                    return group;
            }
            return 0;
        }

        private ref struct DonorGroupSearch(ReadOnlySpan<byte> outside, PrimeFieldSimd.SmallModTable table)
        {
            private readonly ReadOnlySpan<byte> projections = outside;
            private InlineBuf16<int> pivots;
            private InlineBuf256<byte> basis;
            private int visitsLeft = 32_768;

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
                    return 1UL << t;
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

            private int Push(int t, int axis, int rank, int cap)
            {
                InlineBuf16<byte> scratch = default;
                Span<byte> row = scratch;
                projections.Slice(t * Width + axis * 16, 16).CopyTo(row);
                Span<byte> rows = basis;
                int start = 3 * axis;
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
