using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private static int[] SelectOrdinaryWindow(PlannedJointJob job, int desiredWidth, int cell, Random rng)
        {
            if (job.UseQuotient)
            {
                var profile = LiveState.GetQuotientProfile(null, null, job.P, job.Parent);
                return LiveState.SelectQuotientWindowCore(profile, job.P, desiredWidth, rng, out _, diversify: false);
            }

            // Select the first half by decreasing contact with the target cell.
            // Ties and the rest of the window keep the original shuffled order.
            int width = Math.Min(desiredWidth, job.ParentRank);
            Span<int> order = stackalloc int[job.ParentRank];
            Span<byte> touches = stackalloc byte[job.ParentRank];
            for (int t = 0; t < order.Length; t++)
            {
                order[t] = t;
                int count = 0;
                for (int a = 0; a < 3; a++)
                    if (job.Parent.Factors[Width * t + 16 * a + ((cell >> (8 - 4 * a)) & 15)] != 0)
                        count++;
                touches[t] = (byte)count;
            }
            rng.Shuffle(order);

            int[] ids = new int[width];
            int pos = 0;
            for (int count = 3; count >= 0 && pos < width / 2; count--)
                foreach (int t in order)
                    if (touches[t] == count)
                    {
                        ids[pos++] = t;
                        touches[t] = byte.MaxValue;
                        if (pos == width / 2)
                            break;
                    }
            foreach (int t in order)
                if (touches[t] != byte.MaxValue)
                {
                    ids[pos++] = t;
                    if (pos == width)
                        break;
                }
            return ids;
        }

        private static int[] SelectPrimeWindow(PlannedJointJob job, int k, LiveState.PrimeLane primeLane,
            Random rng, ref JointProgress state)
        {
            int p = job.P, parentRank = job.ParentRank, desiredWidth = 12 + 4 * job.WidthIdx;
            var parent = job.Parent;
            int[] ids;
            ulong mask;
            var prof = LiveState.GetQuotientProfile(null, null, p, parent, primeLane.BasisInv);
            int parentBound = Math.Max(prof.ThreeModeBound, prof.AncestorMinDrops);
            bool parentFourLawClean = prof.Sub216.DeficientBlocks == 0 && prof.Sub216.SpanDeficientBlocks == 0 &&
                prof.Sub216.PairedDeficientBlocks == 0 && prof.Sub216.LocalRankSumDeficientBlocks == 0;
            bool atCrossFloor = prof.MinCrossRank > 0 && parent.Errors <= prof.CrossErrorFloor + 1;
            state.ParentFourLawClean = parentFourLawClean;
            // Exact repair can replace at most 24 products.
            bool forceExploratory = (!parentFourLawClean && job.Exploratory) ||
                (parentFourLawClean && ((job.CutTurn + k) & 3) == 3) ||
                (job.BlockRecruit && parent.Errors > (parentFourLawClean ? LiveState.CleanErrorCeiling(parentRank) : 36)) ||
                parentBound > Math.Min(parentRank, 24);
            if (forceExploratory)
            {
                state.ExploratoryMode = true;
                int exploratoryWidth = atCrossFloor ? Math.Max(desiredWidth, Math.Min(parentRank, 16)) : desiredWidth;
                ids = LiveState.SelectQuotientWindowCore(prof, p, exploratoryWidth, rng, out int coverBound, diversify: false);
                if (job.WidthIdx >= 2 && coverBound > ids.Length && coverBound <= Math.Min(24, parentRank))
                    ids = LiveState.SelectQuotientWindowCore(prof, p, Math.Min(24, coverBound), rng, out _, diversify: false);
                mask = ToMask(ids);
                for (int retry = 0; retry < 3 && primeLane.SeenRecentWindow(mask); retry++)
                {
                    ids = LiveState.SelectQuotientWindowCore(prof, p, ids.Length, rng, out _, diversify: true);
                    mask = ToMask(ids);
                }
                primeLane.RememberWindow(mask);
                return ids;
            }

            state.ExactMode = true;
            int wIdx = primeLane.SelectExactWidthIndex(job.WidthIdx, job.CutTurn, parentBound);
            if (atCrossFloor)
                wIdx = Math.Max(wIdx, 1);
            int wSize = Math.Min(parentRank, Math.Max(12 + 4 * wIdx, parentBound));
            ids = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out int exactBound, diversify: false);
            int reqWidth = Math.Max(parentBound, exactBound);
            if (reqWidth > ids.Length && reqWidth <= Math.Min(24, parentRank))
            {
                wIdx = Math.Max(wIdx, Math.Clamp((reqWidth - 9) / 4, 0, 3));
                wSize = Math.Min(parentRank, Math.Max(12 + 4 * wIdx, reqWidth));
                ids = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: false);
            }
            mask = ToMask(ids);
            var screen = ScreenWidth(job, primeLane, rng, prof, parentBound, wIdx, wSize, ref ids, ref mask, ref state);
            state.InitialScreen = screen;
            if (!screen.Viable && wIdx < 3)
            {
                wSize = Math.Min(parentRank, 24);
                ids = LiveState.SelectQuotientWindowCore(prof, p, wSize, rng, out _, diversify: false);
                mask = ToMask(ids);
                screen = ScreenWidth(job, primeLane, rng, prof, parentBound, 3, wSize, ref ids, ref mask, ref state);
                state.RetryScreen = screen;
            }
            state.ExactViable = screen.Viable;
            state.ExactFallback = !screen.Viable;
            primeLane.RememberWindow(mask);
            return ids;
        }

        // Record the first screen for the width even if an alternative passes.
        // At maximum width retain a fallback for exploratory descent.
        private static WindowScreen ScreenWidth(PlannedJointJob job, LiveState.PrimeLane lane, Random rng,
            LiveState.QuotientProfile profile, int bound, int widthIndex, int width, ref int[] ids, ref ulong mask,
            ref JointProgress state)
        {
            bool belowBound = bound >= 1 && width < bound;
            bool excluded = belowBound || Screen(job.Parent, job.P, mask, out _);
            bool viable = !excluded && !lane.SeenRecentWindow(mask);
            if (!viable)
            {
                bool atMax = widthIndex == 3;
                bool throttle = belowBound || (atMax && lane.HasKnownAllExcludedMaxWidth && (job.CutTurn & 7) != 0);
                int redraws = throttle ? 0 : (atMax ? 2 : 1);
                ulong fallback = lane.SeenRecentWindow(mask) ? 0 : mask;
                for (int r = 0; r < redraws; r++)
                {
                    int[] other = LiveState.SelectQuotientWindowCore(profile, job.P, width, rng, out _, diversify: true);
                    ulong candidate = ToMask(other);
                    if (lane.SeenRecentWindow(candidate))
                        continue;
                    if (fallback == 0)
                        fallback = candidate;
                    if (Screen(job.Parent, job.P, candidate, out _))
                        continue;
                    ids = other;
                    mask = candidate;
                    viable = true;
                    break;
                }
                if (!viable && TryExchangeViable(job.Parent, job.P, job.ParentRank, fallback != 0 ? fallback : mask,
                    profile, lane, rng, 2 * redraws, out ulong swapped))
                {
                    mask = swapped;
                    ids = FromMask(mask);
                    viable = true;
                    state.ExactExchanged = true;
                }
                if (!viable && atMax)
                {
                    if (fallback == 0)
                        fallback = ToMask(LiveState.SelectQuotientWindowCore(profile, job.P, width, rng, out _, diversify: true));
                    mask = fallback;
                    ids = FromMask(mask);
                }
            }
            return new(widthIndex, excluded, viable);
        }

        private static ulong ToMask(ReadOnlySpan<int> ids)
        {
            ulong bits = 0;
            for (int i = 0; i < ids.Length; i++)
                bits |= 1UL << ids[i];
            return bits;
        }

        private static int[] FromMask(ulong mask)
        {
            int[] ids = new int[BitOperations.PopCount(mask)];
            int pos = 0;
            for (ulong b = mask; b != 0; b &= b - 1)
                ids[pos++] = BitOperations.TrailingZeroCount(b);
            return ids;
        }

        private static bool TryExchangeViable(Entry parent, int p, int n, ulong baseMask, LiveState.QuotientProfile prof,
            LiveState.PrimeLane lane, Random rng, int maxSwaps, out ulong viableMask)
        {
            viableMask = 0;
            ulong full = n == 64 ? ulong.MaxValue : (1UL << n) - 1;
            ulong outside = full & ~baseMask;
            if (baseMask == 0 || outside == 0 || maxSwaps <= 0)
                return false;
            Span<int> inBits = stackalloc int[BitOperations.PopCount(baseMask)];
            Span<int> outBits = stackalloc int[BitOperations.PopCount(outside)];
            int inCount = 0, outCount = 0;
            for (ulong b = baseMask; b != 0; b &= b - 1)
                inBits[inCount++] = BitOperations.TrailingZeroCount(b);
            for (ulong b = outside; b != 0; b &= b - 1)
                outBits[outCount++] = BitOperations.TrailingZeroCount(b);
            for (int i = 1; i < outCount; i++)
            {
                int ot = outBits[i], ok = 8 * prof.ResidualRowTouch[ot] + prof.Touch[ot], j = i - 1;
                while (j >= 0 && 8 * prof.ResidualRowTouch[outBits[j]] + prof.Touch[outBits[j]] < ok)
                {
                    outBits[j + 1] = outBits[j];
                    j--;
                }
                outBits[j + 1] = ot;
            }
            int addPool = Math.Min(outCount, Math.Max(6, outCount / 2));
            for (int s = 0; s < maxSwaps; s++)
            {
                int drop = inBits[rng.Next(inCount)];
                int add = outBits[rng.Next(addPool)];
                ulong cand = (baseMask & ~(1UL << drop)) | (1UL << add);
                if (lane.SeenRecentWindow(cand))
                    continue;
                if (!Screen(parent, p, cand, out _))
                {
                    viableMask = cand;
                    return true;
                }
            }
            return false;
        }
    }
}
