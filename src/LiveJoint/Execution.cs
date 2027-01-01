internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        internal long JointTrialsRun { get; private set; }

        private (int[]? Hit, double Ms, int P) CommitAndExecuteJointBatch(PreparedJointBatch batch, int trials,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanesForDecay = null, Action? beforeLaunch = null,
            LiveState? overlap = null, ReadOnlySpan<LiveState.PrimeLane> jointLanes = default)
        {
            long commitStart = Phases.Mark();
            CommitJobSelections(batch, feasibleLanesForDecay);
            Phases.Named("joint.commitSelections", commitStart);
            var liveMap = batch.LiveMap;
            if (liveMap.Length == 0)
            {
                Phases.Add(Phases.Commit, commitStart);
                beforeLaunch?.Invoke();
                return (null, 0, batch.Jobs.Length == 0 ? 7 : batch.Jobs[0].P);
            }

            // The first three passes rotate all live windows. Only recruitment
            // gets a fourth pass. Mutate the archive in the original job order.
            OfferPreparedCandidates(batch);
            Phases.Add(Phases.Commit, commitStart);
            Phases.Named("joint.prepared", commitStart);
            double totalMs = 0;
            for (int pass = 0; pass < 4; pass++)
            {
                int[] slots = pass switch
                {
                    0 => liveMap,
                    1 => Array.FindAll(liveMap, k => !batch.Progress[k].FlatDead ||
                        !batch.Progress[k].ExactMode ||
                        batch.Progress[k].BlockRecruitMode ||
                        batch.Progress[k].RetainedGain ||
                        batch.ActiveStates[k].Best < batch.ActiveStates[k].Parent.Errors),
                    2 => Array.FindAll(liveMap, k => !batch.Progress[k].FlatDead ||
                        batch.Progress[k].BlockRecruitMode ||
                        batch.Progress[k].RetainedGain ||
                        batch.ActiveStates[k].Best < batch.ActiveStates[k].Parent.Errors),
                    _ => Array.FindAll(liveMap, k => batch.Progress[k].BlockRecruitMode),
                };
                if (slots.Length == 0)
                    break;
                long rebuildStart = Phases.Mark();
                JointPrepared[] preps = pass == 0 ? batch.Pass0Preps : PrepareRotatedPass(batch, slots, pass, trials);
                Phases.Add(Phases.Rebuild, rebuildStart);
                Phases.Named("joint.preparePass", rebuildStart);
                (int[] X, int Errors, float Ms)[] solved;
                if (pass == 0 && overlap != null && overlap.CanOverlapJointReplay(jointLanes))
                {
                    // CUDA returns before replay starts. Keep both CUDA calls on the scheduler
                    // thread, and join the replay before mutating any window or rotating axes.
                    var pending = LaunchJointBatchAsync(preps, 9, beforeLaunch);
                    CompleteOverlappedPass(pending, batch, overlap, overlap.LaunchOverlappedPrime);
                    solved = pending.Results;
                }
                else
                    solved = JointBatchStep(preps, pass == 0 ? beforeLaunch : null);
                JointSolves += slots.Length;
                // Systems with no editable terms return directly from the host.
                foreach (var prep in preps)
                {
                    if (!prep.PackedTerms.IsEmpty)
                        JointTrialsRun += prep.Trials;
                    if (prep.Residual?.ShortlistTail is { Tried: > 0 } tail)
                    {
                        JointShortlistTailSystems++;
                        JointShortlistTailTried += tail.Tried;
                        if (tail.Accepted)
                            JointShortlistTailAccepted++;
                    }
                }
                long passStart = Phases.Mark();
                for (int i = 0; i < slots.Length; i++)
                {
                    int k = slots[i];
                    ref var st = ref batch.ActiveStates[k];
                    ref var state = ref batch.Progress[k];
                    var result = solved[i];
                    JointMs += result.Ms;
                    totalMs += result.Ms;
                    if (LowerGpu is { } budget)
                        budget.JointMs[st.ParentRank - 40] += result.Ms;
                    if (state.FlatDead)
                    {
                        JointDeadFlatSolves++;
                        JointDeadFlatMs += result.Ms;
                    }
                    if (result.Errors == 0)
                    {
                        // Must stay zero: a closed window contradicts the solver's dead verdict.
                        if (state.FlatDead)
                            JointDeadFlatClosed++;
                        Phases.Add(Phases.Commit, passStart);
                        return (CompactJointHit(st, state, result.X), totalMs, st.P);
                    }

                    RetainPassResult(ref st, ref state, result.X, result.Errors);
                    if (st.Residual?.ChangedTie is { } tie)
                    {
                        JointUnchangedRecruitStarts++;
                        JointChangedTieTried += tie.Tried;
                        if (tie.Candidate is { } alternative)
                        {
                            JointChangedTieOffered++;
                            OfferJointCandidate(ref st, ref state, alternative, result.Errors, fromGpuPass: true, changedTie: true);
                        }
                    }
                    for (int axis = 0; axis < st.Axes.Length; axis++)
                        st.Axes[axis] = (st.Axes[axis] + 1) % 3;
                }
                Phases.Add(Phases.Commit, passStart);
                Phases.Named("joint.passCommit", passStart);
            }
            long finishStart = Phases.Mark();
            var finished = FinishJointBatch(batch, totalMs);
            Phases.Add(Phases.Commit, finishStart);
            Phases.Named("joint.finish", finishStart);
            return finished;
        }

        private static void CompleteOverlappedPass(JointAsyncPending pending, PreparedJointBatch batch,
            LiveState owner, Action duringReplay)
        {
            try
            {
                CompleteJointReplay(pending.Work, duringReplay, owner);
            }
            catch
            {
                // The replay has joined. Preserve exact endpoints from successful slots even
                // if the other launch or a sibling failed. Only pass zero uses the full live map.
                for (int i = 0; i < batch.LiveMap.Length; i++)
                {
                    if (pending.Results[i] is not { X: { } x, Errors: 0 })
                        continue;
                    int k = batch.LiveMap[i];
                    ref readonly var st = ref batch.ActiveStates[k];
                    owner.QueueWorkerHit(CompactJointHit(st, batch.Progress[k], x), st.P);
                }
                throw;
            }
        }

        internal void CompleteStagedReplayForTest(int slot, JointAsyncPending pending, LiveState owner, Action duringReplay) =>
            CompleteOverlappedPass(pending, stagedJoint[slot][0].Work.GetAwaiter().GetResult(), owner, duringReplay);

        internal static void CompleteJointReplay(Task replay, Action duringReplay, LiveState? owner = null)
        {
            if (!replay.IsCompleted)
            {
                try
                {
                    duringReplay();
                }
                catch (Exception launchError)
                {
                    // A failed secondary launch must not orphan a replay or mask its fault.
                    try
                    {
                        replay.GetAwaiter().GetResult();
                    }
                    catch (Exception replayError)
                    {
                        throw new AggregateException(launchError, replayError);
                    }
                    throw;
                }
            }
            else if (owner != null)
                owner.JointOverlapReplayFinished++;
            long waitStart = Phases.Mark();
            replay.GetAwaiter().GetResult();
            Phases.Add(9, Phases.Process, waitStart);
        }

        private void OfferPreparedCandidates(PreparedJointBatch batch)
        {
            foreach (int k in batch.LiveMap)
            {
                ref var st = ref batch.ActiveStates[k];
                ref var state = ref batch.Progress[k];
                if (!state.PrecomputedBeforeCudaErrors)
                {
                    bool changed = state.BlockRecruitMode || state.WitnessEscaped || state.ExactSeededFirstPassViable ||
                        !SameParentFactors(st.X, st.Parent.Factors);
                    state.BeforeCudaErrors = changed ? CountJointErrors(st.X, st.P, st.Residual) : st.Parent.Errors;
                }
                if (st.PrimeLane != null && state.BeforeCudaErrors > LiveState.BlockErrorCeiling(st.ParentRank))
                    JointAboveCeilingBeforeCuda++;
            }

            // Prepared states may improve their parent even if every linear
            // pass returns the same factors.
            foreach (int k in batch.LiveMap)
            {
                ref var st = ref batch.ActiveStates[k];
                ref var state = ref batch.Progress[k];
                if (st.PrimeLane == null || !(state.BlockRecruitMode || state.WitnessEscaped))
                    continue;
                if (state.BlockRecruitMode && state.BlockRecruitUnapplied)
                {
                    int[] parent = Array.ConvertAll(st.Parent.Factors, static b => (int)b);
                    if (st.X.AsSpan().SequenceEqual(LiveState.UnapplyBasisFrame(parent, st.PrimeLane.BasisInv, st.P)))
                        continue;
                }
                else if (SameParentFactors(st.X, st.Parent.Factors))
                    continue;
                if (st.Accept == null || st.Accept(st.X))
                    OfferJointCandidate(ref st, ref state, st.X, state.BeforeCudaErrors, fromGpuPass: false);
                else
                    state.Shortlist?.Offer(false, "guard");
            }
        }

        private static int CountJointErrors(int[] x, int p, JointResidual? cache = null)
        {
            int[] residual = cache?.Compute(x, p) ?? FieldResidual(x, p);
            return residual.Length - residual.AsSpan().Count(0);
        }

        private JointPrepared[] PrepareRotatedPass(PreparedJointBatch batch, int[] slots, int pass, int trials)
        {
            var preps = new JointPrepared[slots.Length];
            int viableHits = 0;
            void Prepare(int i)
            {
                int k = slots[i];
                ref readonly var st = ref batch.ActiveStates[k];
                ref readonly var state = ref batch.Progress[k];
                if (state.ExactMode && state.ExactViable &&
                    LiveState.CanCloseAll216InOnePass(st.X, st.P, st.Starts, st.Axes, st.Blocks, out _))
                {
                    Interlocked.Increment(ref viableHits);
                }
                preps[i] = PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, st.Rng.Next(), trials, blocks: st.Blocks,
                    accept: st.Accept, scoreCeiling: ComputeScoreCeiling(st, state, pass), residual: st.Residual);
            }
            if (slots.Length == 1)
                Prepare(0);
            else
                Parallel.For(0, slots.Length, Prepare);
            JointExactRotatedPassViable += viableHits;
            return preps;
        }

        private static int ComputeScoreCeiling(in JointWindow st, in JointProgress state, int pass)
        {
            bool isLastForSlot = state.BlockRecruitMode ? pass == 3 : pass == 2;
            if (!isLastForSlot)
                return int.MaxValue;
            int blockCeil = LiveState.BlockErrorCeiling(st.ParentRank);
            int cleanCap = Math.Max(blockCeil, Math.Min(LiveState.CleanErrorCeiling(st.ParentRank), Math.Max(blockCeil, st.Parent.Errors - 1)));
            if (state.BlockRecruitMode)
                return st.PrimeLane != null && (state.ParentFourLawClean || st.Parent.Errors > blockCeil) ? cleanCap : blockCeil;
            if (st.PrimeLane == null)
                return Math.Max(0, st.Best - 1);
            if (state.ParentFourLawClean)
                return cleanCap;
            int feasCap = st.PrimeLane.FeasibleBest.Length == 0 ? blockCeil : Math.Max(st.PrimeLane.FeasibleErrors, LiveState.CrossErrorCeiling(st.ParentRank));
            return Math.Max(st.Best - 1, feasCap);
        }

        private void RetainPassResult(ref JointWindow st, ref JointProgress state, int[] x, int errors, bool fromClosure = false)
        {
            bool changed = fromClosure || !x.AsSpan().SequenceEqual(st.X);
            st.X = x;
            if (!state.BlockRecruitMode && errors < st.Best)
            {
                st.Best = errors;
                st.Winner = x;
            }
            if (changed && st.PrimeLane != null)
                OfferJointCandidate(ref st, ref state, x, errors, fromGpuPass: true);
            else if (!changed)
                state.Shortlist?.Offer(true, "unchanged");
        }

        private static int[] CompactJointHit(in JointWindow st, in JointProgress state, int[] x)
        {
            int[] hit = state.BlockRecruitMode && state.BlockRecruitUnapplied && st.PrimeLane != null
                ? LiveState.ApplyBasisFrame(x, st.PrimeLane.BasisInv, st.P)
                : x;
            return hit.Chunk(Width).Where(t => HasProducts(t)).SelectMany(t => t).ToArray();
        }
    }
}
