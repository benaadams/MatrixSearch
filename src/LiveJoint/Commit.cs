internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private static void DecayRecentJointWindow(IReadOnlyList<LiveState.PrimeLane> lanes)
        {
            for (int i = 0; i < lanes.Count; i++)
            {
                lanes[i].RecentJointVisits >>= 1;
                lanes[i].RecentJointGains >>= 1;
            }
        }

        private void CommitJobSelections(PreparedJointBatch batch, IReadOnlyList<LiveState.PrimeLane>? feasibleLanesForDecay)
        {
            JointTried += batch.RequestedCount;
            var jobs = batch.Jobs;
            for (int k = 0; k < jobs.Length; k++)
            {
                var job = jobs[k];
                ref readonly var state = ref batch.Progress[k];
                if (job.SourceKind == 0 && job.Target >= 0)
                {
                    Joint47++;
                    var tLane = Targets[job.Target];
                    Targets[job.Target] = tLane with { Visits = tLane.Visits + 1 };
                }
                else if (job.SourceKind == 1 && job.PrimeLane != null)
                {
                    // Only the dispatch thread updates checkpointed counters. A
                    // replacement champion resets the previous width history.
                    if (ReferenceEquals(job.WidthAnchor, job.PrimeLane.FeasibleBest))
                    {
                        state.InitialScreen?.Commit(job.PrimeLane);
                        state.RetryScreen?.Commit(job.PrimeLane);
                    }
                    JointPrimeSelected++;
                    job.PrimeLane.JointVisits++;
                    job.PrimeLane.RecentJointVisits++;
                    job.PrimeLane.StagnantJointStreak++;
                    if (job.BlockRecruit)
                        job.PrimeLane.RecruitParentCursor++;
                    if ((JointPrimeSelected & 255) == 0 && feasibleLanesForDecay != null)
                        DecayRecentJointWindow(feasibleLanesForDecay);
                }
                else
                {
                    JointPoolSelected++;
                    JointPoolTurn++;
                }
                if (state.Escaped)
                    JointEscapes++;
                if (state.Screened)
                    JointScreened++;
                if (state.ExactMode)
                    JointExactWindows++;
                if (state.ExactViable)
                    JointExactViable++;
                if (state.ExactFirstPassViable)
                    JointExactFirstPassViable++;
                if (state.ExactRawFirstPassViable)
                    JointExactRawFirstPassViable++;
                if (state.ExactSeededFirstPassViable)
                    JointExactSeededFirstPassViable++;
                if (state.ExactDispatchedFirstPassViable)
                    JointExactDispatchedFirstPassViable++;
                if (state.ExactExchanged)
                    JointExactExchanged++;
                if (state.ExactFallback)
                    JointExactFallback++;
                if (state.OnePassBlocked)
                    JointOnePassBlocked++;
                if (state.WitnessEscaped)
                    JointWitnessEscapes++;
                if (state.MultiNonlinearTried)
                    JointMultiNonlinearTried++;
                if (state.MultiNonlinearApplied)
                {
                    JointMultiNonlinearApplied++;
                    if (state.MultiNonlinearStrictCovered)
                        JointMultiNonlinearStrictCovered++;
                    else
                        JointMultiNonlinearPartialExploratory++;
                    JointMultiActualInvisibleCovered += state.MultiCoverage.ActualContribCovered;
                    JointMultiExactInvisibleCleared += state.MultiCoverage.ExactCoeffCleared;
                    var coverage = state.MultiCoverage;
                    if (coverage.CoupledTried)
                        JointMultiCoupledTried++;
                    JointMultiCoupledEvaluated += coverage.CoupledEvaluated;
                    JointMultiCoupledProjected += coverage.CoupledProjected;
                    JointMultiCoupledPairs += coverage.CoupledPairs;
                    JointMultiCoupledCompletePairs += coverage.CoupledCompletePairs;
                    JointMultiCoupledRowsCleared += coverage.CoupledRowsCleared;
                    if (coverage.CoupledPairKept)
                    {
                        JointMultiCoupledPairKept++;
                        if (!state.MultiNonlinearStillObstructed)
                            JointMultiCoupledPairUnobstructed++;
                    }
                    if (coverage.CoupledKept)
                    {
                        JointMultiCoupledKept++;
                        if (!state.MultiNonlinearStillObstructed)
                            JointMultiCoupledUnobstructed++;
                    }
                    if (coverage.ShortlistSwitched)
                        JointMultiShortlistSwitched++;
                    JointMultiHomogeneousQuiet += coverage.HomogeneousQuiet;
                    JointMultiFullTested++;
                    if (coverage.FullCheck.Quiet)
                    {
                        JointMultiFullQuiet++;
                        JointGains++;
                        if (job.PrimeLane != null)
                        {
                            job.PrimeLane.RecentJointGains++;
                            job.PrimeLane.StagnantJointStreak = 0;
                        }
                    }
                    if (coverage.FullCheck.NewSpill > 0)
                        JointMultiNewSpill++;
                    if (coverage.FullCheck.RatioMismatch > 0)
                        JointMultiRatioMismatch++;
                    if (coverage.AdaptiveTried)
                        JointMultiAdaptiveTried++;
                    if (coverage.AdaptiveKept)
                        JointMultiAdaptiveKept++;
                    if (coverage.ProjectedTested)
                        JointMultiProjTested++;
                    if (coverage.ProjectedInitialCompatible)
                        JointMultiProjInitialPass++;
                    if (coverage.ProjectedCompatible)
                        JointMultiProjFinalPass++;
                    JointMultiProjReselections += coverage.ProjectedReselections;
                    if (coverage.AlternatingCokernelTried)
                        JointMultiAltCokernelTried++;
                    if (coverage.AlternatingCokernelQuiet)
                        JointMultiAltCokernelQuiet++;
                    JointMultiWitnessesBeforeHelper += state.MultiWitnessesBeforeHelper;
                    JointMultiWitnessesCleared += state.MultiWitnessesCleared;
                    if (state.MultiNonlinearStillObstructed)
                        JointMultiNonlinearStillObstructed++;
                }
                if (job.ParentRank is >= 40 and <= 47)
                    RankJointJobs[job.ParentRank - 40]++;
                if (state.ExploratoryMode)
                    JointExploratoryWindows++;
                if (state.BlockRecruitMode)
                {
                    JointBlockRecruitTried++;
                    if (state.GroupedRecruitWidth > 0)
                        JointGroupedRecruitTried++;
                    if (state.GroupedRecruitWidth == 12)
                        JointEightDonorTried++;
                    if (state.GroupedRecruitWidth == 13)
                        JointNineDonorTried++;
                    if (state.MultiBlockRecruitMode)
                    {
                        JointMultiBlockRecruitTried++;
                        if (job.PrimeLane != null)
                            job.PrimeLane.MultiBlockRecruitVisits++;
                    }
                    if (job.PrimeLane != null)
                        job.PrimeLane.BlockRecruitVisits++;
                }
            }
        }

        private void OfferJointCandidate(ref JointWindow st, ref JointProgress state, int[] rawCand,
            int rawErrors, bool fromGpuPass, bool changedTie = false)
        {
            if (st.PrimeLane == null)
                return;
            if (state.BlockRecruitMode && !state.RecruitAccepted)
            {
                state.RecruitAccepted = true;
                JointBlockRecruitAccepted++;
            }
            int[] laneCand = state.BlockRecruitMode && state.BlockRecruitUnapplied
                ? LiveState.ApplyBasisFrame(rawCand, st.PrimeLane.BasisInv, st.P)
                : rawCand;
            int[]? laneRes = null;
            int laneErr;
            if (ReferenceEquals(laneCand, rawCand))
            {
                laneErr = rawErrors;
                laneRes = st.Residual?.For(rawCand, st.P);
            }
            else
            {
                laneRes = FieldResidual(laneCand, st.P);
                laneErr = laneRes.Length - laneRes.AsSpan().Count(0);
            }
            if (laneErr < st.Parent.Errors)
                state.ParentErrorDrop = true;
            int prevFeasErr = st.PrimeLane.FeasibleErrors;
            int feasCeil = Math.Max(LiveState.BlockErrorCeiling(st.ParentRank),
                Math.Max(LiveState.CrossErrorCeiling(st.ParentRank), Math.Max(LiveState.RepairErrorCeiling(st.ParentRank), 48)));
            int maxCeil = Math.Max(LiveState.CleanErrorCeiling(st.ParentRank), feasCeil);
            bool hasFeasBest = st.PrimeLane.FeasibleBest.Length == st.ParentRank * Width;
            if (hasFeasBest && laneErr > prevFeasErr && laneErr > maxCeil)
            {
                state.Shortlist?.Offer(fromGpuPass, "ceiling");
                return;
            }
            if (hasFeasBest && laneErr > prevFeasErr && laneErr > feasCeil)
            {
                // Above feasCeil only Protected Clean Archive (0/0/0/0) can accept; fast-gate before full Evaluate216.
                LiveState.Evaluate216FastGate(laneCand, st.P, st.PrimeLane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0)
                {
                    state.Shortlist?.Offer(fromGpuPass, "clean-gate");
                    return;
                }
            }
            laneRes ??= FieldResidual(laneCand, st.P);
            long evalStart = Phases.Mark();
            var candSub = LiveState.Evaluate216(laneCand, st.P, st.PrimeLane.BasisInv, laneRes);
            Phases.Named("joint.evaluate216", evalStart);
            long acceptStart = Phases.Mark();
            LiveState.AcceptJointFeasible(st.PrimeLane, laneCand, laneErr, out bool anyRecord, residual: laneRes,
                precheckedFeasible: true, precomputedSub216: candSub);
            Phases.Named("joint.acceptFeasible", acceptStart);
            state.Shortlist?.Offer(fromGpuPass, anyRecord ? "retained" : "no-record");
            if (!anyRecord)
                return;

            if (changedTie)
                JointChangedTieRetained++;
            st.StructWinner = laneCand;
            st.StructErrors = laneErr;
            state.RetainedGain = true;
            if (laneErr < prevFeasErr)
                state.ErrorGain = true;
            if (candSub.DeficientBlocks == 0 && candSub.SpanDeficientBlocks == 0 &&
                candSub.PairedDeficientBlocks == 0 && candSub.LocalRankSumDeficientBlocks == 0)
            {
                state.All216Cleared = true;
            }
            if (!state.BlockRecruitMode)
                return;
            if (fromGpuPass)
                JointBlockRecruitPassGains++;
            if (!state.MultiBlockRecruitMode || state.MultiBlockTargets is not { Length: >= 2 } targets)
                return;
            foreach (int block in targets)
                if (!LiveState.BlockHasFullLocalSpan(rawCand, st.P, block))
                    return;
            if (!LiveState.BlocksAreExact(rawCand, st.P, state.MultiBlockProtected ?? []))
                return;
            state.ConfirmedMulti = true;
            if (candSub.PairedDeficientBlocks == 0)
                state.PairedClearedMulti = true;
        }

        internal void ProbeOfferPrimeJointCandidate(LiveState.PrimeLane lane, int[] candidate, int candidateErrors)
        {
            var (_, _, parentEntry) = lane.SelectFeasibleParentEntry(0);
            var job = new PlannedJointJob(
                SourceKind: 1, Target: -1, P: lane.P, ParentRank: lane.Rank, WidthIdx: 0,
                Perturb: false, UseQuotient: true, Exploratory: false, BlockRecruit: false, MultiBlockRecruit: false,
                CutTurn: 0, Parent: parentEntry, PrimeLane: lane, Seed: 1);
            var win = new JointWindow(job, candidate, [0], [0], null, null, new Random(1), false);
            JointProgress progress = default;
            OfferJointCandidate(ref win, ref progress, candidate, candidateErrors, fromGpuPass: true);
        }

        private void CommitWindowOutcome(in JointWindow st, in JointProgress state, int target, int finalErr)
        {
            if (st.PrimeLane != null)
            {
                int blockCeil = LiveState.BlockErrorCeiling(st.ParentRank);
                if (finalErr > blockCeil)
                    JointAboveCeilingAfterCuda++;
                else if (state.BeforeCudaErrors > blockCeil)
                    JointReturnedBelowCeiling++;

                if (!state.RetainedGain && st.Parent.Errors > blockCeil && st.PrimeLane.CleanExploreBudget > 0)
                    st.PrimeLane.CleanExploreBudget--;
            }

            bool beatOriginalParent = state.ParentErrorDrop || (st.Winner != null && st.Best < st.Parent.Errors);
            if (beatOriginalParent)
            {
                JointParentErrorDrops++;
                if (st.ParentRank is >= 40 and <= 47)
                    RankJointParentDrops[st.ParentRank - 40]++;
            }
            if (state.RetainedGain)
            {
                JointRetainedArchiveGains++;
                if (state.FlatDead)
                    JointDeadFlatRetained++;
                if (state.MultiNonlinearApplied)
                {
                    JointMultiNonlinearRetained++;
                    if (state.MultiCoverage.CoupledKept)
                        JointMultiCoupledRetained++;
                    if (state.MultiCoverage.CoupledPairKept)
                        JointMultiCoupledPairRetained++;
                    if (state.MultiCoverage.ShortlistSwitched)
                        JointMultiShortlistRetained++;
                }
                if (st.ParentRank is >= 40 and <= 47)
                    RankJointRetainedGains[st.ParentRank - 40]++;
            }

            if (st.PrimeLane != null && state.RetainedGain)
            {
                st.PrimeLane.RecentJointGains++;
                st.PrimeLane.StagnantJointStreak = 0;
                if (state.All216Cleared)
                    JointAll216ClearedGains++;
                if (state.BlockRecruitMode)
                {
                    JointBlockRecruitGains++;
                    if (state.GroupedRecruitWidth > 0)
                        JointGroupedRecruitGains++;
                    if (state.GroupedRecruitWidth == 12)
                        JointEightDonorGains++;
                    if (state.GroupedRecruitWidth == 13)
                        JointNineDonorGains++;
                    st.PrimeLane.BlockRecruitGains++;
                    if (state.ErrorGain)
                        JointBlockRecruitErrorGains++;
                    if (state.ParentErrorDrop)
                        JointBlockRecruitParentErrorDrops++;
                    if (state.MultiBlockRecruitMode)
                    {
                        JointMultiBlockRecruitGains++;
                        st.PrimeLane.MultiBlockRecruitGains++;
                        if (state.ConfirmedMulti)
                            JointMultiBlockConfirmedGains++;
                        if (state.PairedClearedMulti)
                            JointMultiBlockPairedClearedGains++;
                    }
                }
            }
            if (target >= 0)
            {
                var lane = Targets[target];
                Targets[target] = lane with
                {
                    Solves = lane.Solves + 3,
                    Leader = st.Winner != null && st.Best < lane.Leader.Errors
                        ? Inspect(Pack(st.Winner), st.Best, [], st.P)
                        : lane.Leader
                };
            }
            if (state.FlatDead && (st.Winner != null || st.StructWinner != null))
                JointDeadFlatGains++;
            if (st.Winner != null)
            {
                JointGains++;
                if (st.P == 7 && st.ParentRank >= 46)
                {
                    int island = Array.IndexOf(Pool(st.P, st.ParentRank).Starts, st.Parent);
                    if (island >= 0)
                        ReturnStart(island, st.Winner, st.Best);
                    Seed(st.Winner, st.P);
                }
            }
            else if (st.StructWinner != null)
            {
                JointGains++;
                JointStructGains++;
                if (st.P == 7 && st.ParentRank >= 46 && st.StructErrors <= 36)
                    Seed(st.StructWinner, st.P);
            }
        }
    }
}
