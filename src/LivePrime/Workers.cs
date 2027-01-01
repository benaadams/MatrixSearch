using System.Collections.Concurrent;
using System.Runtime.ExceptionServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        public long CleanCpuPolishQueued { get; set; }
        public long CleanCpuPolishRuns { get; set; }
        public long CleanCpuPolishAttempts { get; set; }
        public long CleanCpuPolishGains { get; set; }
        public long PrimeStalePrefetchRebuilt { get; set; }
        public long PrimeStaleContinuations { get; set; }

        private readonly record struct CleanPolishOutcome(
            PrimeLane Lane,
            int[] BasisSnap,
            int[] BestErrorX,
            int BestErrors,
            int[]? BestRes,
            SubproblemSummary? BestSub216,
            PrecomputedCleanInfo? BestCleanInfo,
            int[]? BestStructX,
            int BestStructErrors,
            int[]? BestStructRes,
            SubproblemSummary? BestStructSub216,
            PrecomputedCleanInfo? BestStructCleanInfo,
            int Attempts);

        internal readonly Queue<(PrimeLane Lane, int[] SnapshotX, int[] BasisSnap, int Seed)> cleanPolishPending = new();
        private readonly ConcurrentQueue<CleanPolishOutcome> cleanPolishDone = new();
        private readonly Queue<Task> cleanPolishFaulted = new();
        private readonly object cleanPolishGate = new();
        internal Task? cleanPolishWorker;
        internal Action<int, string>? beforeCleanPolishItemForTest;
        private int cleanPolishSeedCounter = 413;

        private static ulong HashFactors64(ReadOnlySpan<int> f)
        {
            ulong h = 14695981039346656037UL;
            for (int i = 0; i < f.Length; i++)
                h = unchecked((h ^ (uint)f[i]) * 1099511628211UL);
            return h == 0 ? 1UL : h;
        }

        internal void EnqueueCleanCpuPolish(PrimeLane lane, int[] snapshot, int errors, bool allowRevisit = false)
        {
            if (suppressNewBackgroundCpu || directory.Length == 0 || snapshot.Length != lane.Rank * Width || errors <= 0)
                return;
            if (Skip47 && lane.Rank >= 47)
                return;
            ulong h = HashFactors64(snapshot);
            lock (cleanPolishGate)
            {
                if (cleanPolishPending.Count >= 64)
                    return;
                if (lane.LastCleanPolishedHash == h && (!allowRevisit || lane.CleanPolishWaves >= 4))
                    return;
                // Only a new archive record starts a new sequence. Visiting a distinct parent
                // during an idle replay advances the same lane's four scheduled turns.
                if (!allowRevisit)
                    lane.CleanPolishWaves = 1;
                else
                    lane.CleanPolishWaves++;
                lane.LastCleanPolishedHash = h;
                cleanPolishSeedCounter = unchecked(cleanPolishSeedCounter + 157);
                cleanPolishPending.Enqueue((lane, snapshot.ToArray(), lane.BasisInv.ToArray(), cleanPolishSeedCounter));
                CleanCpuPolishQueued++;
                cleanPolishWorker ??= Task.Run(RunCleanCpuPolishLoop);
            }
        }

        // Schedule multi-seed polish passes on neglected four-law clean records when the background polisher is idle,
        // and periodically re-ignite CleanExploreBudget on above-ceiling clean basins so they re-enter GPU/SAT repair.
        internal void TryScheduleNeglectedCleanPolish()
        {
            if (directory.Length == 0)
                return;
            lock (cleanPolishGate)
            {
                if (cleanPolishPending.Count > 0 || cleanPolishWorker != null)
                    return;
            }
            var candidate = PrimeLanes
                .Where(l => (!Skip47 || l.Rank <= 46) && l.Rank >= 40 &&
                    l.CleanBest.Length == l.Rank * Width && l.CleanBestErrors > 0 && l.CleanPolishWaves < 4)
                .OrderBy(l => l.CleanPolishWaves)
                .ThenBy(l => l.CleanBestErrors)
                .FirstOrDefault();
            if (candidate != null)
            {
                if (candidate.CleanBestErrors <= CleanErrorCeiling(candidate.Rank) && candidate.CleanExploreBudget <= 0)
                    candidate.CleanExploreBudget = 4;
                int w = candidate.Rank * Width;
                bool pickStruct = (candidate.CleanPolishWaves & 3) == 2 &&
                    candidate.CleanStructBest.Length == w &&
                    !candidate.CleanStructBest.AsSpan().SequenceEqual(candidate.CleanBest);
                bool pickAlt = (candidate.CleanPolishWaves & 3) == 3 &&
                    candidate.CleanAlt.Length == w &&
                    !candidate.CleanAlt.AsSpan().SequenceEqual(candidate.CleanBest);
                int[] snap = pickStruct ? candidate.CleanStructBest : pickAlt ? candidate.CleanAlt : candidate.CleanBest;
                int err = pickStruct ? candidate.CleanStructErrors : pickAlt ? candidate.CleanAltErrors : candidate.CleanBestErrors;
                EnqueueCleanCpuPolish(candidate, snap, err, allowRevisit: true);
            }
        }

        private void RunCleanCpuPolishLoop()
        {
            bool retired = false;
            try
            {
                while (true)
                {
                    (PrimeLane Lane, int[] SnapshotX, int[] BasisSnap, int Seed) item;
                    lock (cleanPolishGate)
                    {
                        // Retire under the producer lock so a concurrent enqueue always has a consumer.
                        if (!cleanPolishPending.TryDequeue(out item))
                        {
                            cleanPolishWorker = null;
                            retired = true;
                            return;
                        }
                    }

                    beforeCleanPolishItemForTest?.Invoke(item.Lane.P, item.Lane.Origin);
                    var (bestX, bestErr, structX, structErr, attempts) = RunMultiAttemptCleanPolish(
                        item.SnapshotX, item.Lane.P, item.BasisSnap, item.Seed);
                    int p = item.Lane.P, w = item.Lane.Rank * Width;
                    int[]? bestRes = null, structRes = null;
                    SubproblemSummary? bestSub = null, structSub = null;
                    PrecomputedCleanInfo? bestInfo = null, structInfo = null;
                    if (bestErr > 0 && bestX.Length == w)
                    {
                        bestRes = FieldResidual(bestX, p);
                        var sub = Evaluate216(bestX, p, item.BasisSnap, bestRes);
                        bestSub = sub;
                        if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                            sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
                        {
                            var cov = ComputeNonlinearSupportCover(bestX, p, bestRes);
                            int holes = CountTargetHoles(bestRes);
                            int maxRk = ComputeResidualMaxModeRank(bestRes, p, out _);
                            int normW = GetJacobianObstructionWitness(bestX, p, bestRes).NormalWeight;
                            int shear = EvaluateShearPanel8(bestX, p, out int firstFail);
                            int firstPlane = -1;
                            int plane = shear == 0 ? EvaluateSecondaryPlaneCutPanel12(bestX, p, out firstPlane) : 12;
                            bestInfo = new(cov.InvisibleErrors, cov.TwoLegCoverSize + cov.ColdErrors,
                                holes, maxRk, shear, firstFail, normW, plane, firstPlane);
                        }
                    }
                    if (structX is { Length: > 0 } sx && sx.Length == w && structErr > 0)
                    {
                        structRes = FieldResidual(sx, p);
                        var sub = Evaluate216(sx, p, item.BasisSnap, structRes);
                        structSub = sub;
                        if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                            sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
                        {
                            var cov = ComputeNonlinearSupportCover(sx, p, structRes);
                            int holes = CountTargetHoles(structRes);
                            int maxRk = ComputeResidualMaxModeRank(structRes, p, out _);
                            int shear = EvaluateShearPanel8(sx, p, out int firstFail);
                            int firstPlane = -1;
                            int plane = shear == 0 ? EvaluateSecondaryPlaneCutPanel12(sx, p, out firstPlane) : 12;
                            structInfo = new(cov.InvisibleErrors, cov.TwoLegCoverSize + cov.ColdErrors,
                                holes, maxRk, shear, firstFail, PlaneCutFailures: plane, FirstFailingPlaneCut: firstPlane);
                        }
                    }
                    cleanPolishDone.Enqueue(new(item.Lane, item.BasisSnap, bestX, bestErr, bestRes, bestSub, bestInfo,
                        structX, structErr, structRes, structSub, structInfo, attempts));
                }
            }
            finally
            {
                if (!retired)
                {
                    lock (cleanPolishGate)
                    {
                        if (cleanPolishWorker != null)
                            cleanPolishFaulted.Enqueue(cleanPolishWorker);
                        cleanPolishWorker = cleanPolishPending.Count > 0
                            ? Task.Run(RunCleanCpuPolishLoop)
                            : null;
                    }
                }
            }
        }

        // Run four randomized CPU polish tries per queued record, escalating productive records to eight tries
        // (mixing working-frame and passing unit-shear frames) and retaining disagreed structural winners separately.
        private static (int[] BestX, int BestErr, int[]? StructX, int StructErr, int Attempts) RunMultiAttemptCleanPolish(
            int[] snapshotX, int p, int[] basisSnap, int baseSeed)
        {
            int[] startRes = FieldResidual(snapshotX, p);
            int startErr = startRes.Length - startRes.AsSpan().Count(0);
            int bestErr = startErr;
            int[] bestX = [];
            int bestXTargetHoles = CountTargetHoles(startRes);
            int bestXExactBlocks = Evaluate216(snapshotX, p, basisSnap, startRes).ExactBlocks;
            int bestXShearFail = EvaluateShearPanel8(snapshotX, p, out _);
            int bestXPlaneFail = bestXShearFail == 0 ? EvaluateSecondaryPlaneCutPanel12(snapshotX, p, out _) : 12;

            int[]? structX = null;
            int structErr = 4097, structHoles = bestXTargetHoles, structExact = bestXExactBlocks;
            int structShear = bestXShearFail, structPlane = bestXPlaneFail;

            bool idBasis = basisSnap.Length != 48 || IsIdentityFrame48(basisSnap);
            int maxAttempts = 4;
            int attemptsRun = 0;
            int cleanCeil = CleanErrorCeiling(snapshotX.Length / Width);

            for (int attempt = 0; attempt < maxAttempts; attempt++)
            {
                int seed = unchecked(baseSeed + attempt * 7919);
                int[] probeSource = attempt >= 4 && bestX.Length == snapshotX.Length ? bestX : snapshotX;
                bool useShear = idBasis && (attempt & 1) == 1 && attempt > 0;
                int[]? candX = null;
                int candErr = -1;

                if (useShear && TrySelectPassingUnitShear(probeSource, p, basisSnap, seed,
                    out int[] shearedIn, out int[] shearedBasis, out var shear))
                {
                    attemptsRun++;
                    if (PolishCleanRecordCpu(shearedIn, p, shearedBasis, seed, out int[] polSheared, out _,
                        maxDescentSteps: 48, maxPlateauSteps: 36))
                    {
                        int[] restored = new int[probeSource.Length];
                        ApplyElementaryShear(polSheared, restored, p, shear.Axis, shear.I, shear.J, -shear.Scale);
                        if (FullFeasible(restored, p))
                        {
                            int[] rRes = FieldResidual(restored, p);
                            var rSub = Evaluate216(restored, p, basisSnap, rRes);
                            if (rSub.DeficientBlocks == 0 && rSub.SpanDeficientBlocks == 0 &&
                                rSub.PairedDeficientBlocks == 0 && rSub.LocalRankSumDeficientBlocks == 0)
                            {
                                candX = restored;
                                candErr = rRes.Length - rRes.AsSpan().Count(0);
                            }
                        }
                    }
                }
                else
                {
                    attemptsRun++;
                    if (PolishCleanRecordCpu(probeSource, p, basisSnap, seed, out int[] polDirect, out int errDirect,
                        maxDescentSteps: 48, maxPlateauSteps: 36))
                    {
                        candX = polDirect;
                        candErr = errDirect;
                    }
                }

                if (candX == null || candErr < 0)
                    continue;
                if (candErr == 0)
                    return (candX, 0, null, -1, attemptsRun);

                int[] cRes = FieldResidual(candX, p);
                int cHoles = CountTargetHoles(cRes);
                int cExact = Evaluate216(candX, p, basisSnap, cRes).ExactBlocks;
                int cShear = EvaluateShearPanel8(candX, p, out _);
                int cPlane = cShear == 0 ? EvaluateSecondaryPlaneCutPanel12(candX, p, out _) : 12;

                bool beatsBestAtTiedError = bestX.Length == snapshotX.Length &&
                    candErr == bestErr &&
                    (cShear < bestXShearFail ||
                     (cShear == bestXShearFail && (cPlane < bestXPlaneFail ||
                         (cPlane == bestXPlaneFail && (cHoles < bestXTargetHoles ||
                             (cHoles == bestXTargetHoles && cExact > bestXExactBlocks))))));

                if (candErr < bestErr || beatsBestAtTiedError)
                {
                    // If the outgoing bestX had superior target-hole, exact-block, shear-panel, or plane-cut metrics, keep it in structX.
                    if (bestX.Length == snapshotX.Length &&
                        (bestXTargetHoles < cHoles || bestXExactBlocks > cExact ||
                         bestXShearFail < cShear || (bestXShearFail == 0 && cShear == 0 && bestXPlaneFail < cPlane)) &&
                        IsBetterStruct(bestXTargetHoles, bestXExactBlocks, bestXShearFail, bestXPlaneFail, bestErr,
                            structHoles, structExact, structShear, structPlane, structErr))
                    {
                        structX = bestX;
                        structErr = bestErr;
                        structHoles = bestXTargetHoles;
                        structExact = bestXExactBlocks;
                        structShear = bestXShearFail;
                        structPlane = bestXPlaneFail;
                    }

                    bestErr = candErr;
                    bestX = candX;
                    bestXTargetHoles = cHoles;
                    bestXExactBlocks = cExact;
                    bestXShearFail = cShear;
                    bestXPlaneFail = cPlane;
                    if (maxAttempts < 8)
                        maxAttempts = 8;
                }
                else if (candErr <= cleanCeil &&
                    (cHoles < bestXTargetHoles || cExact > bestXExactBlocks ||
                     cShear < bestXShearFail || (cShear == 0 && bestXShearFail == 0 && cPlane < bestXPlaneFail)) &&
                    IsBetterStruct(cHoles, cExact, cShear, cPlane, candErr,
                        structHoles, structExact, structShear, structPlane, structErr))
                {
                    structX = candX;
                    structErr = candErr;
                    structHoles = cHoles;
                    structExact = cExact;
                    structShear = cShear;
                    structPlane = cPlane;
                }
            }

            if (structX != null &&
                !(structHoles < bestXTargetHoles || structExact > bestXExactBlocks ||
                  structShear < bestXShearFail || (structShear == 0 && bestXShearFail == 0 && structPlane < bestXPlaneFail)))
            {
                structX = null;
                structErr = -1;
            }
            return (bestX, bestX.Length == snapshotX.Length ? bestErr : -1, structX, structX != null ? structErr : -1, attemptsRun);

            static bool IsBetterStruct(int hA, int exA, int shA, int pcA, int errA, int hB, int exB, int shB, int pcB, int errB) =>
                hA < hB || (hA == hB && (exA > exB || (exA == exB && (shA < shB || (shA == shB && (pcA < pcB || (pcA == pcB && errA < errB)))))));
        }

        private static void SurfaceFaultedWorkerTasks(Queue<Task> faultedQueue, object gate)
        {
            List<Task>? drained = null;
            lock (gate)
            {
                // Tasks enter faultedQueue only from their loop's finally block on an unhandled exception,
                // so awaiting them immediately closes the tiny window before the CLR marks Task.IsCompleted.
                while (faultedQueue.Count > 0)
                {
                    drained ??= new List<Task>(faultedQueue.Count);
                    drained.Add(faultedQueue.Dequeue());
                }
            }
            if (drained == null)
                return;
            if (drained.Count == 1)
            {
                drained[0].GetAwaiter().GetResult();
                return;
            }
            List<Exception>? exceptions = null;
            for (int i = 0; i < drained.Count; i++)
            {
                try
                {
                    drained[i].GetAwaiter().GetResult();
                }
                catch (Exception ex)
                {
                    exceptions ??= new List<Exception>(drained.Count);
                    exceptions.Add(ex);
                }
            }
            if (exceptions is { Count: 1 })
                ExceptionDispatchInfo.Capture(exceptions[0]).Throw();
            if (exceptions is { Count: > 1 })
                throw new AggregateException(exceptions);
        }

        internal void CollectCleanCpuPolish(bool finish)
        {
            if (finish)
            {
                while (true)
                {
                    Task? worker;
                    lock (cleanPolishGate)
                        worker = cleanPolishWorker;
                    if (worker == null)
                        break;
                    try
                    {
                        worker.GetAwaiter().GetResult();
                    }
                    catch
                    {
                        lock (cleanPolishGate)
                        {
                            if (!cleanPolishFaulted.Contains(worker))
                                cleanPolishFaulted.Enqueue(worker);
                        }
                    }
                    lock (cleanPolishGate)
                    {
                        if (ReferenceEquals(cleanPolishWorker, worker) && cleanPolishPending.Count == 0)
                            cleanPolishWorker = null;
                    }
                }
            }
            while (cleanPolishDone.TryDequeue(out var done))
            {
                CleanCpuPolishRuns++;
                CleanCpuPolishAttempts += done.Attempts;
                if (done.BestErrors == 0)
                {
                    QueueWorkerHit(done.BestErrorX, done.Lane.P);
                    CleanCpuPolishGains++;
                    continue;
                }

                bool anyGain = false;
                bool sameBasis = (IsIdentityFrame48(done.BasisSnap) && IsIdentityFrame48(done.Lane.BasisInv)) ||
                    done.BasisSnap.AsSpan().SequenceEqual(done.Lane.BasisInv);
                if (done.BestErrors > 0 && done.BestErrorX.Length == done.Lane.Rank * Width)
                {
                    done.Lane.LastCleanPolishedHash = HashFactors64(done.BestErrorX);
                    SubproblemSummary? bSub = sameBasis ? done.BestSub216 : null;
                    AcceptJointFeasible(done.Lane, done.BestErrorX, done.BestErrors, out bool rec,
                        residual: done.BestRes, precheckedFeasible: true, precomputedSub216: bSub,
                        precomputedClean: bSub.HasValue ? done.BestCleanInfo : null);
                    anyGain |= rec;
                }
                if (done.BestStructX is { Length: > 0 } sX && sX.Length == done.Lane.Rank * Width && done.BestStructErrors > 0)
                {
                    SubproblemSummary? sSub = sameBasis ? done.BestStructSub216 : null;
                    AcceptJointFeasible(done.Lane, sX, done.BestStructErrors, out bool sRec,
                        residual: done.BestStructRes, precheckedFeasible: true, precomputedSub216: sSub,
                        precomputedClean: sSub.HasValue ? done.BestStructCleanInfo : null);
                    anyGain |= sRec;
                }
                if (anyGain)
                    CleanCpuPolishGains++;
            }
            SurfaceFaultedWorkerTasks(cleanPolishFaulted, cleanPolishGate);
        }

        internal void EnqueueCleanPolishOutcomeForTest(
            PrimeLane lane, int[] basisSnap,
            int[] bestErrorX, int bestErrors, int[]? bestRes, SubproblemSummary? bestSub, PrecomputedCleanInfo? bestCleanInfo,
            int[]? bestStructX, int bestStructErrors, int[]? bestStructRes, SubproblemSummary? bestStructSub, PrecomputedCleanInfo? bestStructCleanInfo,
            int attempts = 1) =>
            cleanPolishDone.Enqueue(new(lane, basisSnap, bestErrorX, bestErrors, bestRes, bestSub, bestCleanInfo,
                bestStructX, bestStructErrors, bestStructRes, bestStructSub, bestStructCleanInfo, attempts));

        internal Task<(PrimeLane Lane, int[] LoopY, int LoopErr, bool LoopImp)>? tightLoopWork;

        private void CollectTightLoopStep(bool finish)
        {
            if (tightLoopWork is not { } task || (!finish && !task.IsCompleted))
                return;
            tightLoopWork = null;
            var (tightLane, loopY, loopErr, loopImp) = task.GetAwaiter().GetResult();
            if (!loopImp)
                return;
            if (loopErr == 0)
                QueueWorkerHit(loopY, tightLane.P);
            else
                AcceptJointFeasible(tightLane, loopY, loopErr, out _, precheckedFeasible: true);
        }
    }
}
