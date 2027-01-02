using System.Text.Json;

internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        public long JointTried { get; set; }
        public long JointEscapes { get; set; }
        public long JointScreened { get; set; }
        public long JointExactWindows { get; set; }
        public long JointExactViable { get; set; }
        public long JointExactFirstPassViable { get; set; }
        public long JointExactRawFirstPassViable { get; set; }
        public long JointExactSeededFirstPassViable { get; set; }
        public long JointExactDispatchedFirstPassViable { get; set; }
        public long JointExactRotatedPassViable { get; set; }
        public long JointExactLuTried { get; set; }
        public long JointExactLuConsistent { get; set; }
        public long JointExactLuClosures { get; set; }
        public long JointExactLuDrops { get; set; }
        public long JointExactExchanged { get; set; }
        public long JointExactFallback { get; set; }
        public long JointExploratoryWindows { get; set; }
        public long JointBlockRecruitTried { get; set; }
        public long JointGroupedRecruitTried { get; set; }
        public long JointGroupedRecruitGains { get; set; }
        public long JointEightDonorTried { get; set; }
        public long JointEightDonorGains { get; set; }
        public long JointNineDonorTried { get; set; }
        public long JointNineDonorGains { get; set; }
        public long JointBlockRecruitAccepted { get; set; }
        public long JointBlockRecruitGains { get; set; }
        public long JointBlockRecruitPassGains { get; set; }
        public long JointBlockRecruitErrorGains { get; set; }
        public long JointBlockRecruitParentErrorDrops { get; set; }
        public long JointMultiBlockRecruitTried { get; set; }
        public long JointMultiBlockRecruitGains { get; set; }
        public long JointMultiBlockConfirmedGains { get; set; }
        public long JointMultiBlockPairedClearedGains { get; set; }
        public long JointAll216ClearedGains { get; set; }
        public long JointWitnessEscapes { get; set; }
        public long JointMultiNonlinearTried { get; set; }
        public long JointShortlistTailSystems { get; set; }
        public long JointShortlistTailTried { get; set; }
        public long JointShortlistTailAccepted { get; set; }
        public long JointUnchangedPass0Starts { get; set; }
        public long JointUnchangedRecruitStarts { get; set; }
        public long JointChangedTieTried { get; set; }
        public long JointChangedTieOffered { get; set; }
        public long JointChangedTieRetained { get; set; }
        public long JointMultiNonlinearApplied { get; set; }
        public long JointMultiNonlinearStrictCovered { get; set; }
        public long JointMultiNonlinearPartialExploratory { get; set; }
        public long JointMultiNonlinearStillObstructed { get; set; }
        public long JointMultiCoupledTried { get; set; }
        public long JointMultiCoupledEvaluated { get; set; }
        public long JointMultiCoupledProjected { get; set; }
        public long JointMultiCoupledPairs { get; set; }
        public long JointMultiCoupledCompletePairs { get; set; }
        public long JointMultiCoupledRowsCleared { get; set; }
        public long JointMultiCoupledKept { get; set; }
        public long JointMultiCoupledUnobstructed { get; set; }
        public long JointMultiCoupledRetained { get; set; }
        public long JointMultiCoupledPairKept { get; set; }
        public long JointMultiCoupledPairUnobstructed { get; set; }
        public long JointMultiCoupledPairRetained { get; set; }
        public long JointMultiActualInvisibleCovered { get; set; }
        public long JointMultiExactInvisibleCleared { get; set; }
        public long JointMultiHomogeneousQuiet { get; set; }
        public long JointMultiFullTested { get; set; }
        public long JointMultiFullQuiet { get; set; }
        public long JointMultiShortlistSwitched { get; set; }
        public long JointMultiShortlistRetained { get; set; }
        public long JointMultiNonlinearRetained { get; set; }
        public long JointMultiNewSpill { get; set; }
        public long JointMultiRatioMismatch { get; set; }
        public long JointMultiAdaptiveTried { get; set; }
        public long JointMultiAdaptiveKept { get; set; }
        public long JointMultiProjTested { get; set; }
        public long JointMultiProjInitialPass { get; set; }
        public long JointMultiProjFinalPass { get; set; }
        public long JointMultiProjReselections { get; set; }
        public long JointMultiAltCokernelTried { get; set; }
        public long JointMultiAltCokernelQuiet { get; set; }
        public long JointMultiWitnessesBeforeHelper { get; set; }
        public long JointMultiWitnessesCleared { get; set; }
        public long JointMultiWitnessesAfterGpu { get; set; }
        public long JointMultiPostGpuObstructionTested { get; set; }
        public long JointMultiPostGpuUnobstructed { get; set; }
        public long JointAboveCeilingBeforeCuda { get; set; }
        public long JointAboveCeilingAfterCuda { get; set; }
        public long JointReturnedBelowCeiling { get; set; }
        public long JointPrepRecoveries { get; set; }
        public long JointParentErrorDrops { get; set; }
        public long JointRetainedArchiveGains { get; set; }
        public long[] RankJointJobs { get; set; } = new long[8];
        public long[] RankJointParentDrops { get; set; } = new long[8];
        public long[] RankJointRetainedGains { get; set; } = new long[8];
        public long JointOnePassBlocked { get; set; }
        public long JointSolves { get; set; }
        public long JointGains { get; set; }
        public long JointStructGains { get; set; }
        public double JointMs { get; set; }
        // A winner can improve the parent without setting an archive record.
        public long JointDeadFlatSolves { get; set; }
        public double JointDeadFlatMs { get; set; }
        public long JointDeadFlatGains { get; set; }
        public long JointDeadFlatRetained { get; set; }
        public long JointDeadFlatClosed { get; set; }

        public sealed record PartialTarget(int Id, int P, Entry Leader, long Visits = 0, long Solves = 0);
        public PartialTarget[] Targets { get; set; } = [];
        public long Joint47 { get; set; }
        public long JointPoolTurn { get; set; }
        public long JointPrimeSelected { get; set; }
        public long JointPoolSelected { get; set; }

        internal void ImportPartial()
        {
            if (Targets.Length != 0)
                return;
            using var file = File.OpenRead("fixtures/partial.json");
            using var doc = JsonDocument.Parse(file);
            var targets = new List<PartialTarget>();
            foreach (var row in doc.RootElement.EnumerateArray())
            {
                int id = row.GetProperty("index").GetInt32();
                var raw = row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray();
                if (raw.Length != 47 * Width)
                    throw new InvalidDataException("Partial target length");
                foreach (int p in new[] { 7, 11, 13 })
                {
                    byte[] f = Array.ConvertAll(raw, v => (byte)Mod(v, p));
                    targets.Add(new(id, p, Inspect(f, 3, [], p)));
                }
            }
            Targets = [.. targets];
        }

        internal void ReturnPartial(int index, int[] x, int errors)
        {
            var t = Targets[index];
            if (errors < t.Leader.Errors)
                Targets[index] = t with { Leader = Inspect(Pack(x), errors, [], t.P) };
        }

        internal (int[]? Hit, double Ms, int P) JointRepair(int rank, int seed, int trials = 2048,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null) =>
            JointRepairBatch(rank, seed, 1, trials, feasibleLanes);

        private sealed record StagedJointItem(
            int Seed,
            int RequestedCount,
            int PrimeDelta,
            int PoolDelta,
            int Target47Delta,
            LiveState.PrimeLane[] PickedLanes,
            Task<PreparedJointBatch> Work);

        private readonly List<StagedJointItem>[] stagedJoint = [new(6), new(6)];
        internal bool LowerRankRotation { get; set; }

        internal int StagedJointCount(int slot) => (uint)slot < 2 ? stagedJoint[slot].Count : 0;

        internal bool JointPreparing(int slot)
        {
            if ((uint)slot >= 2)
                return false;
            var list = stagedJoint[slot];
            if (list.Count == 0)
                return false;
            for (int i = 0; i < list.Count; i++)
                if (list[i].Work.IsCompleted)
                    return false;
            return true;
        }

        internal void DrainStagedJoint(LiveState? hitSink = null)
        {
            List<Exception>? batchErrors = null;
            for (int s = 0; s < 2; s++)
            {
                var list = stagedJoint[s];
                while (list.Count > 0)
                {
                    var item = list[0];
                    list.RemoveAt(0);
                    try
                    {
                        var batch = item.Work.GetAwaiter().GetResult();
                        PersistExactPreparedCandidates(batch, hitSink);
                    }
                    catch (Exception ex)
                    {
                        batchErrors ??= [];
                        batchErrors.Add(ex);
                    }
                }
            }
            if (batchErrors is { Count: 1 })
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(batchErrors[0]).Throw();
            if (batchErrors is { Count: > 1 })
                throw new AggregateException(batchErrors);
        }

        internal void PeekExactStagedJoint(LiveState? hitSink)
        {
            if (hitSink == null)
                return;
            for (int s = 0; s < 2; s++)
            {
                var list = stagedJoint[s];
                for (int i = 0; i < list.Count; i++)
                {
                    var work = list[i].Work;
                    if (work.IsCompletedSuccessfully)
                        PersistExactPreparedCandidates(work.GetAwaiter().GetResult(), hitSink);
                }
            }
        }

        internal void StageJointBatch(int slot, int rank, int seed, int batchSize, int trials,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes, int maxDepth = 1)
        {
            if ((uint)slot >= 2)
                return;
            var list = stagedJoint[slot];
            if (list.Count >= Math.Max(1, maxDepth))
                return;
            long triedAdv = 0, primeAdv = 0, poolAdv = 0, target47Adv = 0;
            HashSet<LiveState.PrimeLane>? reserved = null;
            for (int i = 0; i < list.Count; i++)
            {
                var pending = list[i];
                if (pending.Seed == seed)
                    return;
                triedAdv += pending.RequestedCount;
                primeAdv += pending.PrimeDelta;
                poolAdv += pending.PoolDelta;
                target47Adv += pending.Target47Delta;
                if (pending.PickedLanes.Length > 0)
                {
                    reserved ??= [];
                    foreach (var pl in pending.PickedLanes)
                        reserved.Add(pl);
                }
            }
            var (requestedCount, jobs) = PlanJointJobsReadOnly(rank, seed, batchSize, feasibleLanes, slotBias: slot,
                triedAdvance: triedAdv, primeAdvance: primeAdv, poolAdvance: poolAdv, target47Advance: target47Adv,
                reservedLanes: reserved);
            int primeDelta = 0, poolDelta = 0, target47Delta = 0;
            var pickedList = new List<LiveState.PrimeLane>(jobs.Length);
            for (int k = 0; k < jobs.Length; k++)
            {
                var job = jobs[k];
                if (job.SourceKind == 0 && job.Target >= 0)
                    target47Delta++;
                else if (job.SourceKind == 1 && job.PrimeLane != null)
                {
                    primeDelta++;
                    pickedList.Add(job.PrimeLane);
                }
                else
                    poolDelta++;
            }
            var work = Task.Run(() => BuildPreparedJointBatch(rank, requestedCount, jobs, trials));
            list.Add(new(seed, requestedCount, primeDelta, poolDelta, target47Delta, [.. pickedList], work));
        }

        internal void StageSyntheticJointTaskForTest(int slot, int rank, int seed, Task holdTask)
        {
            var list = stagedJoint[slot];
            var work = holdTask.ContinueWith(_ => new PreparedJointBatch(rank, 0, [], [], [], [], []), TaskScheduler.Default);
            list.Add(new(seed, 0, 0, 0, 0, [], work));
        }

        internal void StagePreparedLaneJointBatchForTest(
            int slot,
            int rank,
            int seed,
            LiveState.PrimeLane lane,
            int[] preparedCandidate,
            int screenWidthIdx,
            bool screenExcluded,
            bool screenViable,
            Task holdTask,
            int stagedTrials = 0)
        {
            var (_, _, parent) = lane.SelectFeasibleParentEntry(lane.JointVisits);
            var job = new PlannedJointJob(
                SourceKind: 1,
                Target: -1,
                P: lane.P,
                ParentRank: lane.Rank,
                WidthIdx: screenWidthIdx,
                Perturb: false,
                UseQuotient: true,
                Exploratory: false,
                BlockRecruit: false,
                MultiBlockRecruit: false,
                CutTurn: lane.JointVisits,
                Parent: parent,
                PrimeLane: lane,
                Seed: seed);
            var work = holdTask.ContinueWith(_ =>
            {
                bool changed = !SameParentFactors(preparedCandidate, parent.Factors);
                var progress = new JointProgress
                {
                    Alive = true,
                    Screened = true,
                    ExactMode = true,
                    InitialScreen = new(screenWidthIdx, screenExcluded, screenViable),
                    ExactViable = screenViable,
                    ExactFallback = !screenViable,
                    WitnessEscaped = changed,
                    BeforeCudaErrors = changed ? CountJointErrors(preparedCandidate, lane.P) : parent.Errors,
                    PrecomputedBeforeCudaErrors = true,
                };
                var accept = BuildWindowGuard(preparedCandidate, lane.P, lane);
                var window = new JointWindow(job, preparedCandidate, [], [], null, accept, new Random(seed ^ 0x5bd1e995), perturbed: changed);
                var pass0 = PrepareJoint(preparedCandidate, lane.P, [], [], null, seed, trials: Math.Max(1, stagedTrials), accept: accept);
                return new PreparedJointBatch(rank, 1, [job], [progress], [window], [0], [pass0], Trials: stagedTrials);
            }, TaskScheduler.Default);
            stagedJoint[slot].Add(new(seed, 1, 1, 0, 0, [lane], work));
        }

        internal (long CutTurn, int Seed, bool MultiNonlinearApplied, ulong StrictNonlinearMask,
            int[] Starts, int[] Axes, int[] X, (int Cell, int Weight)[][]? MultiBaseWitnesses, Func<int[], bool>? Accept)
            InspectStagedJointWindowForTest(int slot, int batchIndex, int jobIndex)
        {
            var item = stagedJoint[slot][batchIndex];
            var batch = item.Work.GetAwaiter().GetResult();
            var job = batch.Jobs[jobIndex];
            var state = batch.Progress[jobIndex];
            var win = batch.ActiveStates[jobIndex];
            return (job.CutTurn, job.Seed, state.MultiNonlinearApplied, state.StrictNonlinearMask,
                win.Starts, win.Axes, win.X, state.MultiBaseWitnesses, win.Accept);
        }

        internal (int[]? Hit, double Ms, int P) ConsumeOrRunJointBatch(int slot, int rank, int seed, int batchSize = 4,
            int trials = 2048, IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null, Action? beforeLaunch = null,
            LiveState? overlap = null, LiveState? hitSink = null)
        {
            while ((uint)slot < 2 && stagedJoint[slot].Count > 0)
            {
                var list = stagedJoint[slot];
                int pickIdx = 0;
                for (int i = 0; i < list.Count; i++)
                {
                    if (list[i].Work.IsCompleted)
                    {
                        pickIdx = i;
                        break;
                    }
                }
                var item = list[pickIdx];
                list.RemoveAt(pickIdx);
                long waitStart = Phases.Mark();
                var prepBatch = item.Work.GetAwaiter().GetResult();
                Phases.Add(Phases.Stage, waitStart);
                if (prepBatch.Rank == rank && (prepBatch.Trials == 0 || prepBatch.Trials == trials))
                    return CommitAndExecuteJointBatch(prepBatch, trials, feasibleLanes, beforeLaunch,
                        slot == 1 && rank == 46 ? overlap : null, item.PickedLanes, hitSink ?? overlap);
                PersistExactPreparedCandidates(prepBatch, hitSink ?? overlap);
            }
            return JointRepairBatch(rank, seed, batchSize, trials, feasibleLanes, beforeLaunch, hitSink ?? overlap);
        }

        internal (int[]? Hit, double Ms, int P) JointRepairBatch(int rank, int seed, int batchSize = 4, int trials = 2048,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanes = null, Action? beforeLaunch = null,
            LiveState? hitSink = null)
        {
            long syncStart = Phases.Mark();
            var (requestedCount, jobs) = PlanJointJobsReadOnly(rank, seed, batchSize, feasibleLanes, slotBias: 0);
            var prepBatch = BuildPreparedJointBatch(rank, requestedCount, jobs, trials);
            Phases.Add(Phases.Rebuild, syncStart);
            return CommitAndExecuteJointBatch(prepBatch, trials, feasibleLanes, beforeLaunch, hitSink: hitSink);
        }
    }
}
