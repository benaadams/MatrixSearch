internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private struct JointPostResult
        {
            internal int Errors;
            internal int WitnessesCleared;
            internal bool ObstructionTested, Unobstructed;
            internal bool ClosureTried, Consistent;
            internal int[]? Improved;
            internal int ImprovedErrors;
        }

        private static void CheckAfterPass(in JointWindow st, in JointProgress state, ref JointPostResult result)
        {
            int[] residual = st.Residual?.For(st.X, st.P) ?? FieldResidual(st.X, st.P);
            int errors = residual.Length - residual.AsSpan().Count(0);
            result.Errors = errors;
            if (state.MultiNonlinearApplied && state.MultiBaseWitnesses is { Length: > 0 } witnesses)
                result.WitnessesCleared = LiveState.CountAnnihilatedWitnesses(witnesses, residual, st.P);

            if (errors == 0)
                return;
            bool zeroInvisible = HasZeroInvisibleResidual(st.X, st.P, residual);
            if (zeroInvisible && state.MultiNonlinearApplied && errors <= Math.Max(64, st.Parent.Errors))
            {
                result.ObstructionTested = true;
                result.Unobstructed = !LiveState.GetJacobianObstructionWitness(st.X, st.P, residual).Obstructed;
            }

            bool windowCovers = zeroInvisible && LiveState.WindowCoversAllResidualCells(st.X, st.P, residual, st.Starts, st.Axes, st.Blocks);
            bool tryExactClosure = windowCovers && ((state.ExactMode && state.ExactDispatchedFirstPassViable && errors <= 64) ||
                ((state.ExactMode || state.MultiNonlinearApplied) && errors <= 48));
            if (tryExactClosure)
            {
                result.ClosureTried = true;
                if (LiveState.TrySolveExactWindowLinearClosure(st.X, st.P, st.Starts, st.Axes, st.Blocks, st.Accept,
                    out int[] candidate, out int impErrors, out bool consistent))
                {
                    result.Consistent = consistent;
                    result.ImprovedErrors = impErrors;
                    result.Improved = candidate;
                }
                else
                {
                    result.Consistent = consistent;
                }
            }
        }

        private static bool HasZeroInvisibleResidual(int[] x, int prime, int[] res)
        {
            int nProd = x.Length / Width;
            for (int u = 0; u < 4096; u++)
            {
                if (Mod(res[u], prime) == 0)
                    continue;
                int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
                bool has2 = false;
                for (int t = 0; t < nProd; t++)
                {
                    int bt = Width * t;
                    int cnt = (Mod(x[bt + i0], prime) != 0 ? 1 : 0) +
                        (Mod(x[bt + 16 + i1], prime) != 0 ? 1 : 0) +
                        (Mod(x[bt + 32 + i2], prime) != 0 ? 1 : 0);
                    if (cnt >= 2)
                    {
                        has2 = true;
                        break;
                    }
                }
                if (!has2)
                    return false;
            }
            return true;
        }

        // Verify every post-GPU state before committing any closure. Report witness
        // clearance against the original GPU result even if linear closure improves it.
        private (int[]? Hit, double Ms, int P) FinishJointBatch(PreparedJointBatch batch, double totalMs,
            LiveState? hitSink = null)
        {
            var results = new JointPostResult[batch.LiveMap.Length];
            long finishCheck = Phases.Mark();
            void Check(int i)
            {
                int k = batch.LiveMap[i];
                CheckAfterPass(batch.ActiveStates[k], batch.Progress[k], ref results[i]);
            }
            try
            {
                if (results.Length == 1)
                    Check(0);
                else
                    Parallel.For(0, results.Length, Check);
            }
            catch
            {
                RescueExactLuClosures(results, batch, hitSink);
                throw;
            }

            Phases.Named("joint.finishCheck", finishCheck);
            // Persist every exact LU closure in the batch before committing non-zero
            // drops so sibling exceptions or early returns cannot lose any exact hit.
            int[]? bestLuHit = null;
            int bestLuP = 7;
            for (int i = 0; i < results.Length; i++)
            {
                if (results[i] is not { ClosureTried: true, Improved: { } imp, ImprovedErrors: 0 })
                    continue;
                int k = batch.LiveMap[i];
                ref readonly var st = ref batch.ActiveStates[k];
                ref readonly var state = ref batch.Progress[k];
                int[] compact = CompactJointHit(st, state, imp);
                PublishExactBatchHit(batch, hitSink, compact, st.P);
                if (bestLuHit == null || compact.Length < bestLuHit.Length)
                {
                    bestLuHit = compact;
                    bestLuP = st.P;
                }
            }
            if (bestLuHit != null)
            {
                for (int i = 0; i < results.Length; i++)
                {
                    ref readonly var result = ref results[i];
                    if (!result.ClosureTried)
                        continue;
                    JointExactLuTried++;
                    if (result.Consistent)
                        JointExactLuConsistent++;
                    if (result.Improved != null && result.ImprovedErrors == 0)
                        JointExactLuClosures++;
                }
                return (bestLuHit, totalMs, bestLuP);
            }

            for (int i = 0; i < results.Length; i++)
            {
                int k = batch.LiveMap[i];
                ref var st = ref batch.ActiveStates[k];
                ref var state = ref batch.Progress[k];
                ref readonly var result = ref results[i];
                int finalErrors = result.Errors;
                if (result.ClosureTried)
                {
                    JointExactLuTried++;
                    if (result.Consistent)
                        JointExactLuConsistent++;
                    if (result.Improved != null)
                    {
                        JointExactLuDrops++;
                        finalErrors = result.ImprovedErrors;
                        RetainPassResult(ref st, ref state, result.Improved, finalErrors, fromClosure: true);
                    }
                }

                if (result.Errors < state.BeforeCudaErrors)
                    JointPrepRecoveries++;
                if (state.MultiNonlinearApplied && state.MultiBaseWitnesses is { Length: > 0 })
                {
                    JointMultiWitnessesAfterGpu += result.WitnessesCleared;
                    if (result.ObstructionTested)
                        JointMultiPostGpuObstructionTested++;
                    if (result.Unobstructed)
                        JointMultiPostGpuUnobstructed++;
                }
                CommitWindowOutcome(st, state, batch.Jobs[k].Target, finalErrors);
            }
            return (null, totalMs, batch.Jobs[batch.LiveMap[0]].P);
        }

        private static void RescueExactLuClosures(JointPostResult[] results, PreparedJointBatch batch, LiveState? hitSink)
        {
            if (hitSink == null)
                return;
            int len = Math.Min(results.Length, batch.LiveMap.Length);
            for (int i = 0; i < len; i++)
            {
                if (results[i] is not { ClosureTried: true, Improved: { } imp, ImprovedErrors: 0 })
                    continue;
                int k = batch.LiveMap[i];
                ref readonly var st = ref batch.ActiveStates[k];
                PublishExactBatchHit(batch, hitSink, CompactJointHit(st, batch.Progress[k], imp), st.P);
            }
        }
    }
}
