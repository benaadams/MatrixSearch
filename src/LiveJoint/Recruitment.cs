internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private static bool TryRecruitWindow(PlannedJointJob job, LiveState.PrimeLane lane, Random rng,
            ref JointProgress state, out JointWindow window)
        {
            int p = job.P;
            int[] source = Array.ConvertAll(job.Parent.Factors, static v => (int)v);
            if (job.MultiBlockRecruit &&
                LiveState.TryCreateMultiBlockRecruitProposal(source, p, lane.BasisInv, rng.Next(),
                    out int[] proposed, out int[] targets, out int[] protectedBlocks, out bool unapplied,
                    out ulong mask, out int[] slots, out bool grouped))
            {
                if (!grouped && !LiveState.FullFeasible(proposed, p))
                {
                    (proposed, _, _) = LiveState.AbsorbAndRefill(proposed, p);
                    if (protectedBlocks.Length > 0 && !LiveState.BlocksAreExact(proposed, p, protectedBlocks))
                        protectedBlocks = protectedBlocks.Where(b => LiveState.BlocksAreExact(proposed, p, [b])).ToArray();
                }
                if (targets.Length >= 2 && TargetsPass(proposed, p, targets, requireSpan: true))
                {
                    state.MultiBlockRecruitMode = true;
                    state.GroupedRecruitWidth = grouped ? slots.Length : 0;
                    state.MultiBlockTargets = targets;
                    state.MultiBlockProtected = protectedBlocks;
                    window = BuildRecruitWindow(job, lane, rng, proposed, slots, mask, targets, protectedBlocks,
                        unapplied, requireSpan: true, ref state);
                    return true;
                }
            }

            // A failed multi-block proposal falls back to the single-block draw
            // from the same RNG stream and the original parent.
            bool strassenMode = (job.CutTurn & 3) != 3;
            if (LiveState.TryCreateBlockRecruitProposal(source, p, lane.BasisInv, rng.Next(), strassenMode,
                out int[] single, out int target, out bool singleUnapplied, out ulong singleMask, out int[] singleSlots,
                out bool singleGrouped))
            {
                if (!singleGrouped && !LiveState.FullFeasible(single, p))
                    (single, _, _) = LiveState.AbsorbAndRefill(single, p);
                if (LiveState.ActiveProductsOnBlock(single, target) >= 7)
                {
                    state.GroupedRecruitWidth = singleGrouped ? singleSlots.Length : 0;
                    window = BuildRecruitWindow(job, lane, rng, single, singleSlots, singleMask, [target], [],
                        singleUnapplied, LiveState.BlockHasFullLocalSpan(single, p, target), ref state);
                    return true;
                }
            }
            window = default;
            return false;
        }

        private static bool TargetsPass(int[] x, int p, int[] targets, bool requireSpan)
        {
            foreach (int block in targets)
            {
                if (LiveState.ActiveProductsOnBlock(x, block) < 7)
                    return false;
                if (requireSpan && !LiveState.BlockHasFullLocalSpan(x, p, block))
                    return false;
            }
            return true;
        }

        private static JointWindow BuildRecruitWindow(PlannedJointJob job, LiveState.PrimeLane lane, Random rng,
            int[] x, int[] slots, ulong mask, int[] targets, int[] protectedBlocks, bool unapplied, bool requireSpan,
            ref JointProgress state)
        {
            state.BlockRecruitMode = true;
            state.BlockRecruitUnapplied = unapplied;
            int p = job.P;
            int[] starts = Array.ConvertAll(slots, static t => t * Width);
            var exactTargetList = new List<int>(targets.Length);
            for (int i = 0; i < targets.Length; i++)
                if (LiveState.BlocksAreExact(x, p, [targets[i]]))
                    exactTargetList.Add(targets[i]);
            int[] exactTargets = [.. exactTargetList];
            var locks = RecruitmentLocks(slots, mask, exactTargets, protectedBlocks);
            var axes = LiveState.SelectBlockAwareJointAxes(x, p, slots, locks, rng);
            var basis = unapplied ? LiveState.InvertFrame48(lane.BasisInv, p) : lane.BasisInv;
            bool guardRanks = mask == 0;
            var initial = guardRanks ? LiveState.Evaluate216(x, p, basis) : default;
            int capPaired = initial.PairedDeficientBlocks, capRankSum = initial.LocalRankSumDeficientBlocks;
            state.ParentFourLawClean = guardRanks && initial.DeficientBlocks == 0 && initial.SpanDeficientBlocks == 0 &&
                capPaired == 0 && capRankSum == 0;

            bool Accept(int[] cand)
            {
                if (!TargetsPass(cand, p, targets, requireSpan))
                    return false;
                if (exactTargets.Length > 0 && !LiveState.BlocksAreExact(cand, p, exactTargets))
                    return false;
                if (protectedBlocks.Length > 0 && !LiveState.BlocksAreExact(cand, p, protectedBlocks))
                    return false;
                if (!LiveState.FullFeasible(cand, p))
                    return false;
                if (!guardRanks)
                    return true;
                LiveState.Evaluate216FastGate(cand, p, basis, out int deficient, out int span);
                if (deficient > 0 || span > 0)
                    return false;
                var next = LiveState.Evaluate216(cand, p, basis);
                return next.PairedDeficientBlocks <= capPaired && next.LocalRankSumDeficientBlocks <= capRankSum;
            }

            return new(job, x, starts, axes, locks, Accept, rng, perturbed: true);
        }

        // Protected exact coordinates stay locked on the entire window. Team
        // products additionally lock the coordinates of each exact recruitment
        // target, while non-exact targets stay editable under Accept's span/activity guard.
        private static int[]?[][]? RecruitmentLocks(int[] slots, ulong mask,
            ReadOnlySpan<int> exactTargets, int[] protectedBlocks)
        {
            int exactCount = (mask != 0) ? exactTargets.Length : 0;
            if (exactCount == 0 && protectedBlocks.Length == 0)
                return null;

            int[]?[]? team = null;
            if (exactCount > 0 || (mask != 0 && protectedBlocks.Length > 0))
            {
                if (exactCount == 1 && protectedBlocks.Length == 0)
                    team = LiveState.BuildLockedBlockMask48(exactTargets[0]);
                else
                {
                    Span<int> combined = stackalloc int[exactCount + protectedBlocks.Length];
                    exactTargets[..exactCount].CopyTo(combined);
                    protectedBlocks.CopyTo(combined[exactCount..]);
                    team = LiveState.BuildLockedMultiBlockMask48(combined);
                }
            }

            var locks = new int[]?[slots.Length][];
            var common = protectedBlocks.Length > 0 ? LiveState.BuildLockedMultiBlockMask48(protectedBlocks) : null;
            for (int i = 0; i < slots.Length; i++)
            {
                var map = team != null && ((mask >> slots[i]) & 1UL) != 0 ? team : common;
                if (map != null)
                    locks[i] = map;
            }
            return locks;
        }

        internal static (int[] X, int[] Starts, int[] Axes, int[]?[][]? Blocks, Func<int[], bool>? Accept, int GroupedWidth, bool MultiBlock)
            ProbeRecruitWindowForTest(LiveState.PrimeLane lane, int seed, long cutTurn, bool multiBlock)
        {
            var (_, _, parent) = lane.SelectFeasibleParentEntry(cutTurn);
            var job = new PlannedJointJob(
                SourceKind: 1, Target: -1, P: lane.P, ParentRank: lane.Rank, WidthIdx: 0,
                Perturb: false, UseQuotient: true, Exploratory: false, BlockRecruit: true, MultiBlockRecruit: multiBlock,
                CutTurn: cutTurn, Parent: parent, PrimeLane: lane, Seed: seed);
            JointProgress state = default;
            if (!TryRecruitWindow(job, lane, new Random(seed ^ 0x5bd1e995), ref state, out var win))
                throw new InvalidOperationException("Expected recruitment window");
            return (win.X, win.Starts, win.Axes, win.Blocks, win.Accept, state.GroupedRecruitWidth, state.MultiBlockRecruitMode);
        }
    }
}
