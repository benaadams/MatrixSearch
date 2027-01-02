internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        public double PrimePrepWaitMs { get; set; }
        public double PrimePackMs { get; set; }
        public double PrimePostProcessMs { get; set; }
        public double PrimeCommitMs { get; set; }

        internal (int[]? Hit, double Ms, double Reward) PrimeStep(int rank, int seed, int trials = 512) =>
            PrimeBatchStep(rank, seed, 1, trials);

        internal (int[]? Hit, double Ms, double Reward) PrimeBatchStep(int rank, int seed, int batchCount = 8, int trials = 512, Action? beforeLaunch = null)
        {
            var plan = PlanPrimeJobsReadOnly(rank, seed, batchCount, trials);
            var prepared = BuildPreparedPrimeBatch(plan);
            // A synchronous caller wants the outcome of this batch before returning.
            var pending = LaunchPrimeBatch(prepared, beforeLaunch);
            pending.Work.GetAwaiter().GetResult();
            return FinishPrimeBatch(pending);
        }

        // A prime batch whose CUDA call has returned. The scheduler dispatches other engines
        // while the thread pool post-processes the results, and commits them when the prime
        // engine is next dispatched for the slot or when the search finishes.
        private sealed class PrimePending(PreparedPrimeBatch batch, PrimeTopBuffers buffers, float batchMs)
        {
            internal readonly PreparedPrimeBatch Batch = batch;
            internal readonly PrimeTopBuffers Buffers = buffers;
            internal readonly float BatchMs = batchMs;
            internal readonly long[] LaunchExternalGenerations = CaptureLaunchExternalGenerations(batch.Plan.Slots);
            internal (int[] Y, int[]? Res, int Errors, int Absorbed, bool Feas, bool SlotBasisCleanRejected, int[]? CfRanks, int? RepBound, int RepBoundCheckedMax, SubproblemSummary? Sub216, PrecomputedCleanInfo? CleanInfo)[] Results = [];
            internal double ProcessMs;
            internal Task Work = Task.CompletedTask;

            private static long[] CaptureLaunchExternalGenerations(PrimeSlotPlan[] slots)
            {
                var gens = new long[slots.Length];
                for (int i = 0; i < slots.Length; i++)
                    gens[i] = slots[i].ExpectedExternalGeneration;
                return gens;
            }
        }

        private readonly Queue<PrimePending>[] pendingPrime = [new(), new()];
        private readonly Queue<PrimeTopBuffers> primeBuffers = new();

        // One set per batch that can be alive: the one being packed and the one pending per slot.
        private PrimeTopBuffers RentPrimeBuffers() => primeBuffers.Count > 0 ? primeBuffers.Dequeue() : new PrimeTopBuffers();

        private unsafe PrimePending LaunchPrimeBatch(PreparedPrimeBatch batch, Action? beforeLaunch)
        {
            long packStart = System.Diagnostics.Stopwatch.GetTimestamp();
            var plan = batch.Plan;
            var slots = plan.Slots;
            var inputs = batch.Inputs;
            var preps = batch.Preps;
            int count = slots.Length, rank = plan.Rank, seed = plan.Seed;
            long dispatchDelta = plan.NextPrimeDispatches - plan.ExpectedPrimeDispatches;
            PrimeDispatches += dispatchDelta;

            for (int s = 0; s < count; s++)
            {
                var sl = slots[s];
                var lane = sl.Lane;
                if (sl.IsContinuation && !ReferenceEquals(inputs[s], lane.Current))
                    PrimeStaleContinuations++;
                lane.Visits++;
                if (sl.Burst)
                {
                    if (lane.PendingBurst > 0)
                        lane.PendingBurst--;
                }
                else
                {
                    if (sl.FreshReseed)
                    {
                        lane.Reseeds++;
                        lane.LastReseed = sl.Visit;
                    }
                    if (sl.PerturbAnchor)
                    {
                        lane.Restarts++;
                    }
                }
            }

            int keep = preps[0].Keep;
            int totalSides = count * 16;
            int topScoresLen = totalSides * keep;
            int topDeltaLen = 0;
            for (int s = 0; s < count; s++)
                topDeltaLen += 16 * keep * preps[s].Rank;

            var buf = RentPrimeBuffers();
            PrimeTopBuffers.Ensure(ref buf.Primes, count);
            PrimeTopBuffers.Ensure(ref buf.Rows, count);
            PrimeTopBuffers.Ensure(ref buf.Cols, count);
            PrimeTopBuffers.Ensure(ref buf.Sides, count);
            PrimeTopBuffers.Ensure(ref buf.Trials, count);
            PrimeTopBuffers.Ensure(ref buf.Passes, count);
            PrimeTopBuffers.Ensure(ref buf.Keep, count);
            PrimeTopBuffers.Ensure(ref buf.Seeds, count);
            PrimeTopBuffers.Ensure(ref buf.AllOff, batch.TotalOff);
            PrimeTopBuffers.Ensure(ref buf.AllTerms, Math.Max(1, batch.TotalTerms));
            PrimeTopBuffers.Ensure(ref buf.AllRhs, count * 4096);
            PrimeTopBuffers.Ensure(ref buf.TopCounts, totalSides);
            PrimeTopBuffers.Ensure(ref buf.TopScores, topScoresLen);
            PrimeTopBuffers.Ensure(ref buf.TopDelta, topDeltaLen);
            PrimeTopBuffers.Ensure(ref buf.DeltaStarts, count);
            PrimeTopBuffers.Ensure(ref buf.Residuals, count);

            int[] deltaStarts = buf.DeltaStarts;
            int offCur = 0, termCur = 0, deltaCur = 0;
            for (int s = 0; s < count; s++)
            {
                var pr = preps[s];
                buf.Primes[s] = pr.P;
                buf.Rows[s] = 256;
                buf.Cols[s] = pr.Rank;
                buf.Sides[s] = 16;
                buf.Trials[s] = pr.Trials;
                buf.Passes[s] = 2;
                buf.Keep[s] = pr.Keep;
                buf.Seeds[s] = pr.Seed;
                pr.Offsets.CopyTo(buf.AllOff, offCur);
                pr.Terms.CopyTo(buf.AllTerms, termCur);
                pr.Rhs.CopyTo(buf.AllRhs, s * 4096);
                deltaStarts[s] = deltaCur;
                offCur += pr.Rank + 1;
                termCur += pr.Terms.Length;
                deltaCur += 16 * pr.Keep * pr.Rank;
            }

            // Cue background preparation of the next field batch while CUDA executes this one.
            PrimePackMs += System.Diagnostics.Stopwatch.GetElapsedTime(packStart).TotalMilliseconds;
            Phases.Add(PrimeEngine, Phases.Pack, packStart);
            long planStart = Phases.Mark();
            beforeLaunch?.Invoke();
            Phases.Add(PrimeEngine, Phases.Plan, planStart);

            long gpuStart = Phases.Mark();
            float batchMs;
            fixed (int* pPrimes = buf.Primes, pRows = buf.Rows, pCols = buf.Cols, pSides = buf.Sides,
                   pTrials = buf.Trials, pPasses = buf.Passes, pKeep = buf.Keep)
            fixed (uint* pSeeds = buf.Seeds)
            fixed (int* pOff = buf.AllOff, pTerms = buf.AllTerms, pScores = buf.TopScores, pCounts = buf.TopCounts)
            fixed (byte* pRhs = buf.AllRhs, pDelta = buf.TopDelta)
            {
                int rc = MatrixMath.FieldKernels.FieldModesTop(count, pPrimes, pRows, pCols, pSides, pTrials, pPasses,
                    pKeep, pSeeds, pOff, pTerms, pRhs, pDelta, pScores, pCounts, out batchMs);
                if (rc != 0)
                    throw new InvalidOperationException($"CUDA prime batch mode failed ({rc})");
            }
            Phases.Add(PrimeEngine, Phases.Gpu, gpuStart);
            primeTrialsRun += (long)totalSides * plan.Trials;

            var pending = new PrimePending(batch, buf, batchMs)
            {
                Results = new (int[] Y, int[]? Res, int Errors, int Absorbed, bool Feas, bool SlotBasisCleanRejected, int[]? CfRanks, int? RepBound, int RepBoundCheckedMax, SubproblemSummary? Sub216, PrecomputedCleanInfo? CleanInfo)[count]
            };
            pending.Work = Task.Run(() => ProcessPrimeSlots(pending));
            return pending;
        }

        private static void ProcessPrimeSlots(PrimePending pending)
        {
            long postStart = System.Diagnostics.Stopwatch.GetTimestamp();
            var batch = pending.Batch;
            var slots = batch.Plan.Slots;
            var inputs = batch.Inputs;
            var preps = batch.Preps;
            var buf = pending.Buffers;
            int count = slots.Length;
            byte[] topDelta = buf.TopDelta;
            int[] topScores = buf.TopScores;
            int[] topCounts = buf.TopCounts;
            int[] deltaStarts = buf.DeltaStarts;
            var outputs = pending.Results;
            void ProcessSlot(int s)
            {
                var sl = slots[s];
                var lane = sl.Lane;
                int[] slotBasis = sl.BasisInv;
                int p = lane.P, kp = preps[s].Keep, r = preps[s].Rank;
                var (y, err, abs, preFeas) = PostProcessModeSystemTop(
                    preps[s],
                    topDelta.AsSpan(deltaStarts[s], 16 * kp * r),
                    topScores.AsSpan(s * 16 * kp, 16 * kp),
                    topCounts.AsSpan(s * 16, 16),
                    absorb: true);
                if (err > 0 && sl.FinishBurst && err <= 192)
                {
                    (y, err) = SparseOrbit(y, p, err, maxSteps: 16);
                    preFeas = false;
                }
                if (err == 0)
                {
                    outputs[s] = (y, null, 0, abs, false, false, null, 0, 64, null, null);
                    return;
                }
                bool changedPerturbedAnchor = sl.PerturbAnchor && (sl.CleanGuard || sl.FloorGuard || sl.AtCrossFloor) &&
                    !y.AsSpan().SequenceEqual(sl.AnchorFactors);
                if (abs == 0 && !changedPerturbedAnchor && (ReferenceEquals(y, inputs[s]) || y.AsSpan().SequenceEqual(inputs[s])))
                {
                    outputs[s] = (y, null, err, abs, false, false, null, null, 0, null, null);
                    return;
                }
                int maxCeil = Math.Max(BlockErrorCeiling(r), Math.Max(CrossErrorCeiling(r), Math.Max(RepairErrorCeiling(r), 48)));
                int cleanCeil = CleanErrorCeiling(r);
                bool mayUpdateFeas = lane.FeasibleBest.Length != r * Width || err <= lane.FeasibleErrors || err <= maxCeil;
                if (!mayUpdateFeas)
                {
                    if (err <= cleanCeil && (preFeas || FullFeasible(y, p)))
                    {
                        Evaluate216FastGate(y, p, slotBasis, out int dFast, out int sFast);
                        if (dFast == 0 && sFast == 0)
                        {
                            int[] cRes = buf.ComputeResidual(s, y, p);
                            var cSub = Evaluate216(y, p, slotBasis, cRes);
                            if (cSub.PairedDeficientBlocks == 0 && cSub.LocalRankSumDeficientBlocks == 0)
                            {
                                PrecomputedCleanInfo? cInfo = MayEnterProtectedCleanArchive(lane, y, err, cRes, in cSub)
                                    ? BuildPrecomputedCleanInfo(lane, y, p, err, cRes, in cSub)
                                    : null;
                                outputs[s] = (y, cRes, err, abs, true, false, null, null, 0, cSub, cInfo);
                                return;
                            }
                            // FullFeasible candidate rejected only by 216-block checks in slotBasis; keep Feas = true
                            // so FinishPrimeBatch re-evaluates it in the active frame if BasisInv changed in flight.
                            outputs[s] = (y, cRes, err, abs, true, true, null, null, 0, null, null);
                            return;
                        }
                        outputs[s] = (y, null, err, abs, true, true, null, null, 0, null, null);
                        return;
                    }
                    outputs[s] = (y, null, err, abs, false, false, null, null, 0, null, null);
                    return;
                }
                if (!preFeas && !FullFeasible(y, p))
                {
                    outputs[s] = (y, null, err, abs, false, false, null, null, 0, null, null);
                    return;
                }
                int[] res = buf.ComputeResidual(s, y, p);
                var sub216 = Evaluate216(y, p, slotBasis, res);
                bool isFourLawClean = sub216.DeficientBlocks == 0 && sub216.SpanDeficientBlocks == 0 &&
                    sub216.PairedDeficientBlocks == 0 && sub216.LocalRankSumDeficientBlocks == 0;
                PrecomputedCleanInfo? cleanInfo = isFourLawClean && MayEnterProtectedCleanArchive(lane, y, err, res, in sub216)
                    ? BuildPrecomputedCleanInfo(lane, y, p, err, res, in sub216)
                    : null;
                if (!MayImproveAnyChampionOrPareto(lane, in sub216, err))
                {
                    // Skip background CrossFlatteningRanks, ReplacementBounds, and BuildPrecomputedCleanInfo
                    // when currently gated out, while retaining (y, res, sub216) with feas = true so commit
                    // reconsiders archive and champion eligibility if an intervening promotion moved the lane.
                    outputs[s] = (y, res, err, abs, true, false, null, null, 0, sub216, cleanInfo);
                    return;
                }
                int[] cfRanks = CrossFlatteningRanks(y, p, res);
                int cfMin = cfRanks.Min();
                int targetHoles = cleanInfo?.TargetHoles ?? CountTargetHoles(res);
                int maxUseful = lane.ComputeMaxUsefulRepairBound(err, cfMin, in sub216, targetHoles);
                int fastLb = Math.Max(1, Math.Max((64 - cfMin + 3) / 4,
                    Math.Max(sub216.DeficientBlocks > 0 ? 7 - sub216.MinActive : 0, sub216.MaxCoLoopNeed)));
                int screenCap = err <= lane.RepairErrors || err <= lane.FeasibleErrors + 2 ? 256 : 64;
                int? rep;
                int repCheckedMax;
                if (maxUseful <= 0)
                {
                    rep = null;
                    repCheckedMax = 0;
                }
                else if (maxUseful < 48 && fastLb > maxUseful)
                {
                    rep = fastLb;
                    repCheckedMax = fastLb - 1;
                }
                else
                {
                    rep = MinReplacementBoundBounded(y, p, res, cfMin, maxUseful, slotBasis, sub216,
                        flatInlineBudgetMs: 0.75, screenMaxSets: screenCap);
                    repCheckedMax = maxUseful;
                }
                outputs[s] = (y, res, err, abs, true, false, cfRanks, rep, repCheckedMax, sub216, cleanInfo);
            }
            if (count == 1)
                ProcessSlot(0);
            else
                Parallel.For(0, count, ProcessSlot);
            pending.ProcessMs = System.Diagnostics.Stopwatch.GetElapsedTime(postStart).TotalMilliseconds;
        }

        private (int[]? Hit, double Ms, double Reward) FinishPrimeBatch(PrimePending pending, bool retainAllInQueue = false, int ceiling = 0)
        {
            pending.Work.GetAwaiter().GetResult();
            PrimePostProcessMs += pending.ProcessMs;
            Phases.Add(PrimeEngine, Phases.Process, pending.ProcessMs);
            long commitStart = System.Diagnostics.Stopwatch.GetTimestamp();
            var plan = pending.Batch.Plan;
            var slots = plan.Slots;
            var outputs = pending.Results;
            var launchExtGens = pending.LaunchExternalGenerations;
            int count = slots.Length, rank = plan.Rank, seed = plan.Seed;
            double perMs = pending.BatchMs / count, totalReward = 0;
            for (int s = 0; s < count; s++)
            {
                var lane = slots[s].Lane;
                int p = lane.P, r = lane.Rank;
                var (y, res, errors, absorbed, feas, slotBasisCleanRejected, cfRanks, repBound, repCheckedMax, sub216, cleanInfo) = outputs[s];
                bool sameBasis = (IsIdentityFrame48(slots[s].BasisInv) && IsIdentityFrame48(lane.BasisInv)) ||
                    slots[s].BasisInv.AsSpan().SequenceEqual(lane.BasisInv);
                bool noExternalReplacementSinceLaunch = (uint)s < (uint)launchExtGens.Length &&
                    lane.ExternalCurrentGeneration == launchExtGens[s];
                lane.Absorptions += absorbed;
                if (noExternalReplacementSinceLaunch)
                    lane.CommitOrderedPrimeCurrent(y);
                lane.KernelMs += perMs;
                if (Skip47)
                {
                    LowerGpu.PrimeMs[r - 40] += perMs;
                    LowerGpu.PrimeSlots++;
                }
                if (errors == 0)
                {
                    if (noExternalReplacementSinceLaunch)
                        lane.CommitOrderedPrimeCurrent(lane.Best);
                    // Enqueue every zero-error endpoint in the batch before attempting any Lift so an I/O
                    // failure on one slot never discards sibling exact hits or batch rewards.
                    QueueWorkerHit(y, p);
                    totalReward += 4;
                    continue;
                }

                int maxCeil = Math.Max(BlockErrorCeiling(r), Math.Max(CrossErrorCeiling(r), Math.Max(RepairErrorCeiling(r), 48)));
                bool skipSlotBasisCleanReject = sameBasis && slotBasisCleanRejected &&
                    lane.FeasibleBest.Length == r * Width && errors > lane.FeasibleErrors && errors > maxCeil;
                bool feasRecord = false;
                double stepReward = feas && !skipSlotBasisCleanReject
                    ? UpdateFeasibleChampions(
                        lane, y, errors, out feasRecord, res, true, cfRanks,
                        sameBasis ? repBound : null,
                        sameBasis ? sub216 : null,
                        precomputedClean: sameBasis ? cleanInfo : null,
                        precomputedRepBoundCheckedMax: sameBasis ? repCheckedMax : 0)
                    : 0;
                if (feasRecord && p == 7 && r >= 46 && errors <= 64)
                {
                    Defect.Protect(lane.Origin, y, errors);
                    Defect.Seed(y, p);
                }

                bool healCollapsed = lane.Best.Length > 0 && !FullStructure(lane.Best, p);
                if (healCollapsed || errors < lane.Errors)
                {
                    if (!healCollapsed && errors < lane.Errors)
                        stepReward = Math.Max(stepReward, Math.Log((lane.Errors + 1.0) / (errors + 1)));
                    lane.Best = y;
                    lane.Errors = errors;
                    EnsureBaselineSupport(lane);
                    lane.Gains++;
                    lane.LastGain = lane.Visits;
                    if (p == 7 && r >= 46 && errors <= 64)
                    {
                        Defect.Protect(lane.Origin, y, errors);
                        Defect.Seed(y, p);
                    }
                }
                totalReward += stepReward;
            }

            // Periodically sweep unsymmetrized 64x64 direct-sum BA = I_64 affine kernels
            // on tight-leg (sum rk = 64) CrossBest / FeasibleBest candidates off the GPU dispatch thread.
            double commitMs = System.Diagnostics.Stopwatch.GetElapsedTime(commitStart).TotalMilliseconds;
            PrimeCommitMs += commitMs;
            Phases.Add(PrimeEngine, Phases.Commit, commitMs);
            primeBuffers.Enqueue(pending.Buffers);
            pendingPrimeReward += totalReward;
            if ((PrimeDispatches & 63) < 16)
                TryScheduleNeglectedCleanPolish();
            CollectTightLoopStep(finish: false);
            // A deferred proof can remain queued for the rest of the lower-rank search.
            if (count >= 16 && (PrimeDispatches & 127) < 16 && tightLoopWork == null &&
                !HasEligibleWorkerHit(ceiling > 0 ? ceiling : liveLiftCeiling))
            {
                var tightLane = PrimeLanes
                    .Where(l => l.Rank <= rank && (Skip47 || (rank - l.Rank) % 2 == 0) && l.P is 7 or 11 &&
                        (l.CrossBest.Length == l.Rank * Width || l.FeasibleBest.Length == l.Rank * Width))
                    .OrderByDescending(l => l.CrossBestMinRank)
                    .ThenBy(l => l.CrossBestErrors)
                    .FirstOrDefault(l =>
                    {
                        int[] cand = l.CrossBest.Length == l.Rank * Width ? l.CrossBest : l.FeasibleBest;
                        return AxisMatrixRankSum(cand, 0, l.P) == 64 ||
                            AxisMatrixRankSum(cand, 1, l.P) == 64 ||
                            AxisMatrixRankSum(cand, 2, l.P) == 64;
                    });
                if (tightLane != null)
                {
                    int[] tightSrc = tightLane.CrossBest.Length == tightLane.Rank * Width ? tightLane.CrossBest : tightLane.FeasibleBest;
                    int tightSeed = unchecked(seed ^ 0x27d4eb2f);
                    if (directory.Length > 0)
                    {
                        int[] srcSnap = tightSrc.ToArray();
                        int[] basisSnap = tightLane.BasisInv.ToArray();
                        int tightP = tightLane.P;
                        tightLoopWork = Task.Run(() =>
                        {
                            var (ly, le, li) = AsymmetricDirectSumLoopStep(srcSnap, tightP, basisSnap, tightSeed);
                            return (tightLane, ly, le, li);
                        });
                    }
                    else
                    {
                        var (loopY, loopErr, loopImp) = AsymmetricDirectSumLoopStep(
                            tightSrc, tightLane.P, tightLane.BasisInv, tightSeed);
                        if (loopImp)
                        {
                            if (loopErr == 0)
                                QueueWorkerHit(loopY, tightLane.P);
                            else
                                AcceptJointFeasible(tightLane, loopY, loopErr, out _, precheckedFeasible: true);
                        }
                    }
                }
            }
            if (retainAllInQueue)
            {
                LiftPendingRawWorkerHits(ceiling);
                return (null, pending.BatchMs, totalReward);
            }
            return (TakeWorkerProof(ceiling), pending.BatchMs, totalReward);
        }

        internal (int[]? DirectHit, double DirectMs, double DirectReward) EnqueueOrFinishSyntheticPrimeForTest(
            int slot, PrimeLane lane, int[] candidate, int candidateErrors, bool enqueuePending)
        {
            var plan = PlanPrimeJobsReadOnly(lane.Rank, seed: 1, batchCount: 1, trials: 64, slot: slot);
            var prepared = BuildPreparedPrimeBatch(plan);
            var buf = RentPrimeBuffers();
            var pending = new PrimePending(prepared, buf, batchMs: 1.0f)
            {
                Results = [(candidate, null, candidateErrors, 0, false, false, null, null, 0, null, null)],
                Work = Task.CompletedTask,
            };
            if (enqueuePending)
            {
                pendingPrime[slot].Enqueue(pending);
                return (null, 1.0, 0);
            }
            var (directHit, directMs, _) = FinishPrimeBatch(pending);
            return (directHit, directMs, ClaimPendingPrimeReward());
        }

        internal (int[]? DirectHit, double DirectMs, double DirectReward) EnqueueOrFinishSyntheticMultiPrimeForTest(
            int slot, (PrimeLane Lane, int[] Candidate, int Errors)[] items, bool enqueuePending)
        {
            int rank = items[0].Lane.Rank;
            var slots = new PrimeSlotPlan[items.Length];
            var inputs = new int[items.Length][];
            var preps = new ModePrepared[items.Length];
            int totalOff = 0, totalTerms = 0;
            for (int i = 0; i < items.Length; i++)
            {
                var lane = items[i].Lane;
                int[] startX = lane.Current.Length == lane.Rank * Width ? lane.Current : items[i].Candidate;
                var prep = PrepareModeSystem(startX, lane.P, 0, 17 + i, 64, inputKnownFeasible: false);
                slots[i] = new PrimeSlotPlan(
                    lane, startX, startX, lane.BaselineSupport, lane.BasisInv,
                    Axis: 0, StepSeed: 17 + i, Visit: lane.Visits,
                    Burst: false, FinishBurst: false, FreshReseed: false, NextReseeds: lane.Reseeds,
                    UseAnchor: false, PerturbAnchor: false, AnchorKnownFeasible: false,
                    CleanGuard: false, FloorGuard: false, FloorGuardMinRank: 0,
                    AtCrossFloor: false, CrossFloorTargetMinRank: 0, IsContinuation: true,
                    ExpectedGeneration: lane.CurrentGeneration,
                    ExpectedExternalGeneration: lane.ExternalCurrentGeneration);
                inputs[i] = startX;
                preps[i] = prep;
                totalOff += prep.Rank + 1;
                totalTerms += prep.Terms.Length;
            }
            var plan = new PrimeBatchPlan(rank, 17, 64, PrimeDispatches, PrimeDispatches + items.Length, slots);
            var prepared = new PreparedPrimeBatch(plan, inputs, preps, totalOff, totalTerms);
            var buf = RentPrimeBuffers();
            var pending = new PrimePending(prepared, buf, batchMs: 1.0f)
            {
                Results = items.Select(it =>
                    (it.Candidate, (int[]?)null, it.Errors, 0, false, false, (int[]?)null, (int?)null, 0, (SubproblemSummary?)null, (PrecomputedCleanInfo?)null)).ToArray(),
                Work = Task.CompletedTask,
            };
            if (enqueuePending)
            {
                pendingPrime[slot].Enqueue(pending);
                return (null, 1.0, 0);
            }
            var (directHit, directMs, _) = FinishPrimeBatch(pending);
            return (directHit, directMs, ClaimPendingPrimeReward());
        }

        internal bool ProbeBackgroundPrimeSlotThenCommitForTest(
            PrimeLane lane, int[] startX, int[] candidateY, Action beforeCommit)
        {
            int rank = lane.Rank, p = lane.P, axis = 0;
            var prep = PrepareModeSystem(startX, p, axis, seed: 17, trials: 64, inputKnownFeasible: true);
            int keep = prep.Keep;
            var sl = new PrimeSlotPlan(
                lane, startX, startX, lane.BaselineSupport, lane.BasisInv,
                Axis: axis, StepSeed: 17, Visit: lane.Visits,
                Burst: false, FinishBurst: false, FreshReseed: false, NextReseeds: lane.Reseeds,
                UseAnchor: true, PerturbAnchor: false, AnchorKnownFeasible: true,
                CleanGuard: false, FloorGuard: false, FloorGuardMinRank: 0,
                AtCrossFloor: false, CrossFloorTargetMinRank: 0, IsContinuation: false,
                ExpectedGeneration: lane.CurrentGeneration,
                ExpectedExternalGeneration: lane.ExternalCurrentGeneration);
            var plan = new PrimeBatchPlan(rank, 17, 64, PrimeDispatches, PrimeDispatches + 1, [sl]);
            var prepared = new PreparedPrimeBatch(plan, [startX], [prep], prep.Rank + 1, prep.Terms.Length);
            var buf = RentPrimeBuffers();
            PrimeTopBuffers.Ensure(ref buf.TopCounts, 16);
            PrimeTopBuffers.Ensure(ref buf.TopScores, 16 * keep);
            PrimeTopBuffers.Ensure(ref buf.TopDelta, 16 * keep * rank);
            PrimeTopBuffers.Ensure(ref buf.DeltaStarts, 1);
            buf.DeltaStarts[0] = 0;
            Array.Fill(buf.TopScores, int.MaxValue, 0, 16 * keep);

            int[] candScores = new int[16];
            byte[] candRhs = new byte[4096];
            FieldResidualBytesForAxis(candidateY, p, axis, candRhs, candScores);
            for (int f = 0; f < 16; f++)
            {
                buf.TopCounts[f] = 1;
                buf.TopScores[f * keep] = candScores[f];
                int dOff = f * keep * rank;
                for (int t = 0; t < rank; t++)
                {
                    int pos = Width * t + 16 * axis + f;
                    buf.TopDelta[dOff + t] = (byte)Mod(candidateY[pos] - startX[pos], p);
                }
            }

            var pending = new PrimePending(prepared, buf, batchMs: 1.0f)
            {
                Results = new (int[] Y, int[]? Res, int Errors, int Absorbed, bool Feas, bool SlotBasisCleanRejected, int[]? CfRanks, int? RepBound, int RepBoundCheckedMax, SubproblemSummary? Sub216, PrecomputedCleanInfo? CleanInfo)[1],
            };
            ProcessPrimeSlots(pending);
            bool skippedBackgroundPrecompute = pending.Results[0].CleanInfo == null;
            beforeCommit();
            _ = FinishPrimeBatch(pending);
            return skippedBackgroundPrecompute;
        }

        internal (PrimeLane Lane, int[] OutputY, int OutputErrors, int Guard)[]
            SimulateZeroDeltaStagedPrimeOutputsForTest(int slot)
        {
            var results = new List<(PrimeLane, int[], int, int)>(stagedPrime[slot].Count);
            foreach (var entry in stagedPrime[slot])
            {
                var batch = entry.Work.GetAwaiter().GetResult();
                var prep = batch.Preps[0];
                var lane = batch.Plan.Slots[0].Lane;
                int[] scores = Enumerable.Repeat(int.MaxValue, 16 * prep.Keep).ToArray();
                for (int i = 0; i < 16; i++)
                    scores[i * prep.Keep] = prep.OrigFibreScore[i];
                var (outX, outErr, _, _) = PostProcessModeSystemTop(
                    prep,
                    new byte[16 * prep.Keep * prep.Rank],
                    scores,
                    Enumerable.Repeat(1, 16).ToArray(),
                    absorb: true);
                results.Add((lane, outX, outErr, prep.MinCrossRankGuard));
            }
            return [.. results];
        }
    }
}
