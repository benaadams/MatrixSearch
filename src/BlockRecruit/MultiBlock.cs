using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Build a private repair candidate and its editable window. Trials either
        // preserve an already clean parent, open rank deficits, or recruit products
        // across two or three intersecting blocks.
        internal static bool TryCreateMultiBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed,
            out int[] workX, out int[] targetBlocks, out int[] protectedExactBlocks,
            out bool unappliedFrame, out ulong recruitedMask, out int[] windowIds) =>
            TryCreateMultiBlockRecruitProposal(sourceX, p, basisInv48, seed,
                out workX, out targetBlocks, out protectedExactBlocks, out unappliedFrame, out recruitedMask,
                out windowIds, out _);

        internal static bool TryCreateMultiBlockRecruitProposal(
            int[] sourceX, int p, int[]? basisInv48, int seed,
            out int[] workX, out int[] targetBlocks, out int[] protectedExactBlocks,
            out bool unappliedFrame, out ulong recruitedMask, out int[] windowIds, out bool grouped)
        {
            grouped = false;
            var rng = new Random(seed);
            int[] res0 = FieldResidual(sourceX, p);
            var sub = Evaluate216(sourceX, p, basisInv48, res0);
            int n0 = sourceX.Length / Width;
            targetBlocks = [];
            protectedExactBlocks = [];
            unappliedFrame = false;
            recruitedMask = 0;
            windowIds = [];
            workX = sourceX;

            if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
            {
                bool hasNonIdBasis = basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48);
                unappliedFrame = hasNonIdBasis && (seed & 3) == 0;
                if (!hasNonIdBasis && (seed & 3) == 1 &&
                    TryHealFailingPanelShearOnClean(sourceX, p, seed, rng, out int[] healedClean, out int[] healedIds))
                {
                    targetBlocks = [0, 215];
                    workX = healedClean;
                    windowIds = healedIds;
                    return windowIds.Length > 0;
                }
                int[] x = unappliedFrame ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
                var basis = unappliedFrame ? InvertFrame48(basisInv48, p) : basisInv48;
                targetBlocks = [0, 215];
                workX = PolishRecruitParent(x, p, basis, unappliedFrame ? FieldResidual(x, p) : res0, seed, rng, out windowIds);
                return windowIds.Length > 0;
            }

            if (n0 <= 45 && (seed & 1) == 1 &&
                (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48)) &&
                TrySimultaneousFourLawGrowAndSwap(sourceX, p, basisInv48, maxGrowSteps: 28, maxSwapSteps: 24, rng,
                    out int[] jointFourX, out ulong jointEditMask))
            {
                int first = PrimaryTarget(sub);
                workX = jointFourX;
                targetBlocks = [first, (first + 1) % 216];
                windowIds = RecruitWindowIds(jointFourX, p, jointEditMask, 12, rng);
                return true;
            }

            bool wantOrig = (sub.DeficientBlocks > 0 ? sub.WorstFromOriginalFrame : sub.WorstSpanFromOriginalFrame) &&
                basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48);
            int[] baseX = wantOrig ? UnapplyBasisFrame(sourceX, basisInv48!, p) : sourceX.ToArray();
            int[] baseRes = wantOrig ? FieldResidual(baseX, p) : res0;
            if (wantOrig)
                sub = Evaluate216SingleFrame(baseX, baseRes, fromOriginalFrame: false, p: p);

            Span<int> exactTouch = stackalloc int[n0];
            exactTouch.Clear();
            bool spansPass = sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0;
            if (!SelectRecruitTargets(baseX, p, baseRes, PrimaryTarget(sub), spansPass, rng, exactTouch,
                out int[] targets, out int[] kept))
                return false;

            if ((seed & 1) != 0 && !spansPass &&
                TryRecruitGroupedWindow(baseX, p, baseRes, sub, seed, targets, kept, exactTouch, rng, strassenMode: true,
                    out workX, out recruitedMask, out windowIds))
            {
                targetBlocks = targets;
                protectedExactBlocks = RetainExactBlocks(workX, p, kept);
                unappliedFrame = wantOrig;
                grouped = true;
                return true;
            }

            // Score donors in the same order for either branch. Their random
            // tie-breaks precede the paired-rank edits even on full-span parents.
            var (frozenCore, frozenNeed) = DetectPartialAncestorConstraint(baseX, p, null);
            int[] y = baseX.ToArray();
            ulong coreMask = frozenNeed > 0 ? frozenCore : 0;
            ulong team = RecruitDonors(y, p, targets, exactTouch, coreMask, rng);
            if (spansPass)
            {
                bool enforceSums = (seed & 3) != 0 || sub.PairedDeficientBlocks == 0;
                var evalBasis = wantOrig ? InvertFrame48(basisInv48, p) : basisInv48;
                if (!TryRepairPairedTargets(baseX, p, evalBasis, seed, enforceSums, rng,
                    ref kept, out y, out ulong edited))
                    return false;
                // Keep only the disjoint exact blocks locked on the GPU.
                windowIds = RecruitWindowIds(y, p, edited, 14, rng);
            }
            else
            {
                RestoreRankSumsOutsideBlocks(y, p, targets, kept, team, rng);
                team = RestoreTargetSpans(y, p, targets, team);
                if (!FullFeasible(y, p))
                    RestoreRankSumsOutsideBlocks(y, p, targets, kept, team, rng);
                foreach (int block in targets)
                    if (ActiveProductsOnBlock(y, block) < 7 || !BlockHasFullLocalSpan(y, p, block))
                        return false;
                kept = RetainExactBlocks(y, p, kept);
                recruitedMask = team;
                windowIds = RecruitWindowIds(y, p, team, 16, rng, coreMask);
            }

            workX = y;
            targetBlocks = targets;
            protectedExactBlocks = kept;
            unappliedFrame = wantOrig;
            return true;
        }

        // Attack basis-hidden structural defects on an identity-frame 0/0/0/0 parent by applying
        // its first failing signed shear from ShearPanel8, repairing the exposed block deficits,
        // and inverting the shear back to working coordinates while preserving working-frame 0/0/0/0.
        private static bool TryHealFailingPanelShearOnClean(int[] sourceX, int p, int seed, Random rng,
            out int[] healedX, out int[] windowIds)
        {
            healedX = sourceX;
            windowIds = [];
            int preFailures = EvaluateShearPanel8(sourceX, p, out int failIdx);
            if (preFailures <= 0 || failIdx < 0)
                return false;

            var (axis, i, j, sign) = ShearPanel8[failIdx];
            int[] sheared = new int[sourceX.Length];
            ApplyElementaryShear(sourceX, sheared, p, axis, i, j, sign);
            int[] shearBasisInv = ComposeShearBasisInv48(null, p, axis, i, j, sign);

            bool opened = TryOpenPairedAndRankSumDeficits(sheared, p, shearBasisInv, [], true,
                maxOpenSteps: 16, maxPolishSteps: 28, rng, out int[] fixedSheared, out ulong edited);
            if (!opened)
                return false;

            int[] restored = new int[sourceX.Length];
            ApplyElementaryShear(fixedSheared, restored, p, axis, i, j, -sign);
            if (!FullFeasible(restored, p))
                return false;
            int[] inv = new int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            for (int b = 0; b < 216; b++)
                if (!IsBlockClean4Law(restored, p, b, inv))
                    return false;

            if (TryCompensatedCleanSwapPolish(restored, p, null, maxSteps: 16, rng, out int[] swapped))
                restored = swapped;

            healedX = restored;
            windowIds = RecruitWindowIds(restored, p, edited, 16, rng);
            return windowIds.Length > 0;
        }

        private static int PrimaryTarget(SubproblemSummary sub) =>
            Math.Max(0, sub.DeficientBlocks > 0 ? sub.WorstBlock : sub.WorstSpanBlock);

        private static int[] PolishRecruitParent(int[] x, int p, int[]? basis, int[] initialResidual, int seed, Random rng,
            out int[] ids)
        {
            int initialErrors = initialResidual.Length - initialResidual.AsSpan().Count(0);
            bool moved = TryCompensatedCleanSwapPolish(x, p, basis, maxSteps: 28, rng, out int[] polished);
            int[] y = moved ? polished : x;
            int[] residual = moved ? FieldResidual(y, p) : initialResidual;
            int errors = residual.Length - residual.AsSpan().Count(0);

            // Preserve a strict improvement immediately. On plateaus alternate
            // nonlinear perturbation with linear descent on the current state.
            ids = [];
            if (errors >= initialErrors && (seed & 1) == 1 &&
                TryMultiProductNonlinearRepair(y, p, basis, [], rng, out int[] repaired, out _, out ids, out _, out _))
            {
                y = repaired;
                if (ids.Length == 0)
                    residual = FieldResidual(y, p);
            }
            if (ids.Length == 0)
                ids = SelectQuotientWindow(y, residual, p, Math.Min(24, y.Length / Width), rng, out _);
            return y;
        }

        private static bool TryRepairPairedTargets(int[] baseX, int p, int[]? evalBasis, int seed, bool enforceSums,
            Random rng, ref int[] kept, out int[] result, out ulong editedProds)
        {
            bool openedAny = TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, kept, enforceSums,
                maxOpenSteps: 20, maxPolishSteps: 36, rng, out int[] yPaired, out editedProds);
            if (!openedAny && kept.Length > 0)
            {
                // Retry without locks, retaining only blocks that remain exact.
                openedAny = TryOpenPairedAndRankSumDeficits(baseX, p, evalBasis, [], enforceSums,
                    maxOpenSteps: 20, maxPolishSteps: 36, rng, out yPaired, out editedProds);
                if (openedAny)
                    kept = RetainExactBlocks(yPaired, p, kept);
            }
            if ((seed & 1) == 1 || !openedAny)
            {
                if (TryMultiProductNonlinearRepair(openedAny ? yPaired : baseX, p, evalBasis, kept, rng,
                    out int[] yMultiNl, out ulong nlProds, out _, out _, out _))
                {
                    yPaired = yMultiNl;
                    editedProds |= nlProds;
                    openedAny = true;
                }
                else if (TryApplyWitnessCoupledEscape(openedAny ? yPaired : baseX, p, evalBasis, kept, rng,
                    out int[] yEsc, out int escProd))
                {
                    yPaired = yEsc;
                    editedProds |= 1UL << escProd;
                    openedAny = true;
                }
            }
            if (openedAny)
            {
                var postSub = Evaluate216(yPaired, p, evalBasis);
                if (postSub.DeficientBlocks == 0 && postSub.SpanDeficientBlocks == 0 &&
                    postSub.PairedDeficientBlocks == 0 && postSub.LocalRankSumDeficientBlocks == 0 &&
                    TryCompensatedCleanSwapPolish(yPaired, p, evalBasis, maxSteps: 20, rng, out int[] ySwapped))
                {
                    yPaired = ySwapped;
                }
            }
            result = yPaired;
            if (!openedAny || yPaired.AsSpan().SequenceEqual(baseX))
                return false;
            kept = RetainExactBlocks(yPaired, p, kept);
            return true;
        }

        private static int[] RetainExactBlocks(int[] x, int p, int[] kept) =>
            kept.Length == 0 || BlocksAreExact(x, p, kept)
                ? kept
                : Array.FindAll(kept, block => BlocksAreExact(x, p, [block]));

        // Include edited products first, optionally sample outside products
        // from the frozen core, then fill from the quotient in selection order.
        private static int[] RecruitWindowIds(int[] x, int p, ulong edited, int limit, Random rng, ulong frozen = 0)
        {
            int n = x.Length / Width;
            int width = Math.Min(24, n);
            int[] quotient = SelectQuotientWindow(x, FieldResidual(x, p), p, width, rng, out _);
            int[] ids = new int[width];
            ulong selected = 0;
            int count = 0;

            for (ulong b = edited; b != 0 && count < Math.Min(limit, width); b &= b - 1)
                Add(BitOperations.TrailingZeroCount(b));
            for (ulong b = frozen & ~edited; b != 0 && count < Math.Min(18, width); b &= b - 1)
                if (rng.Next(3) == 0)
                    Add(BitOperations.TrailingZeroCount(b));
            foreach (int t in quotient)
            {
                if (count >= width)
                    break;
                Add(t);
            }
            for (int t = 0; t < n && count < width; t++)
                Add(t);
            return ids;

            void Add(int product)
            {
                ulong bit = 1UL << product;
                if ((selected & bit) != 0)
                    return;
                selected |= bit;
                ids[count++] = product;
            }
        }
    }
}
