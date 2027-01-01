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
            internal (int[] Y, int[]? Res, int Errors, int Absorbed, bool Feas, int[]? CfRanks, int? RepBound, int RepBoundCheckedMax, SubproblemSummary? Sub216, PrecomputedCleanInfo? CleanInfo)[] Results = [];
            internal double ProcessMs;
            internal Task Work = Task.CompletedTask;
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

            var pending = new PrimePending(batch, buf, batchMs)
            {
                Results = new (int[] Y, int[]? Res, int Errors, int Absorbed, bool Feas, int[]? CfRanks, int? RepBound, int RepBoundCheckedMax, SubproblemSummary? Sub216, PrecomputedCleanInfo? CleanInfo)[count]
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
                    outputs[s] = (y, null, 0, abs, false, null, 0, 64, null, null);
                    return;
                }
                bool changedPerturbedAnchor = sl.PerturbAnchor && (sl.CleanGuard || sl.FloorGuard || sl.AtCrossFloor) &&
                    !y.AsSpan().SequenceEqual(sl.AnchorFactors);
                if (abs == 0 && !changedPerturbedAnchor && (ReferenceEquals(y, inputs[s]) || y.AsSpan().SequenceEqual(inputs[s])))
                {
                    outputs[s] = (y, null, err, abs, false, null, null, 0, null, null);
                    return;
                }
                int maxCeil = Math.Max(BlockErrorCeiling(r), Math.Max(CrossErrorCeiling(r), Math.Max(RepairErrorCeiling(r), 48)));
                int cleanCeil = CleanErrorCeiling(r);
                bool mayUpdateFeas = lane.FeasibleBest.Length != r * Width || err <= lane.FeasibleErrors || err <= maxCeil;
                if (!mayUpdateFeas)
                {
                    if (err <= cleanCeil)
                    {
                        Evaluate216FastGate(y, p, slotBasis, out int dFast, out int sFast);
                        if (dFast == 0 && sFast == 0 && (preFeas || FullFeasible(y, p)))
                        {
                            int[] cRes = buf.ComputeResidual(s, y, p);
                            var cSub = Evaluate216(y, p, slotBasis, cRes);
                            if (cSub.PairedDeficientBlocks == 0 && cSub.LocalRankSumDeficientBlocks == 0 &&
                                MayEnterProtectedCleanArchive(lane, y, err, cRes, in cSub))
                            {
                                var cInfo = BuildPrecomputedCleanInfo(lane, y, p, err, cRes, in cSub);
                                outputs[s] = (y, cRes, err, abs, true, null, null, 0, cSub, cInfo);
                                return;
                            }
                        }
                    }
                    outputs[s] = (y, null, err, abs, false, null, null, 0, null, null);
                    return;
                }
                if (!preFeas && !FullFeasible(y, p))
                {
                    outputs[s] = (y, null, err, abs, false, null, null, 0, null, null);
                    return;
                }
                int[] res = buf.ComputeResidual(s, y, p);
                var sub216 = Evaluate216(y, p, slotBasis, res);
                bool isFourLawClean = sub216.DeficientBlocks == 0 && sub216.SpanDeficientBlocks == 0 &&
                    sub216.PairedDeficientBlocks == 0 && sub216.LocalRankSumDeficientBlocks == 0 &&
                    MayEnterProtectedCleanArchive(lane, y, err, res, in sub216);
                PrecomputedCleanInfo? cleanInfo = isFourLawClean
                    ? BuildPrecomputedCleanInfo(lane, y, p, err, res, in sub216)
                    : null;
                if (!MayImproveAnyChampionOrPareto(lane, in sub216, err))
                {
                    // Protected Clean Archive updates need only sub216 and res; skip 64x64 cross-flattening
                    // and 256x2R replacement-bound eliminations on non-champion clean plateau steps.
                    outputs[s] = isFourLawClean
                        ? (y, res, err, abs, true, null, null, 0, sub216, cleanInfo)
                        : (y, null, err, abs, false, null, null, 0, null, null);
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
                outputs[s] = (y, res, err, abs, true, cfRanks, rep, repCheckedMax, sub216, cleanInfo);
            }
            if (count == 1)
                ProcessSlot(0);
            else
                Parallel.For(0, count, ProcessSlot);
            pending.ProcessMs = System.Diagnostics.Stopwatch.GetElapsedTime(postStart).TotalMilliseconds;
        }

        private (int[]? Hit, double Ms, double Reward) FinishPrimeBatch(PrimePending pending)
        {
            pending.Work.GetAwaiter().GetResult();
            PrimePostProcessMs += pending.ProcessMs;
            Phases.Add(PrimeEngine, Phases.Process, pending.ProcessMs);
            long commitStart = System.Diagnostics.Stopwatch.GetTimestamp();
            var plan = pending.Batch.Plan;
            var slots = plan.Slots;
            var outputs = pending.Results;
            int count = slots.Length, rank = plan.Rank, seed = plan.Seed;
            double perMs = pending.BatchMs / count, totalReward = 0;
            int[]? hit = null;
            for (int s = 0; s < count; s++)
            {
                var lane = slots[s].Lane;
                int p = lane.P, r = lane.Rank;
                var (y, res, errors, absorbed, feas, cfRanks, repBound, repCheckedMax, sub216, cleanInfo) = outputs[s];
                bool sameBasis = slots[s].BasisInv.AsSpan().SequenceEqual(lane.BasisInv);
                lane.Absorptions += absorbed;
                lane.Current = y;
                lane.KernelMs += perMs;
                if (Skip47)
                {
                    LowerGpu.PrimeMs[r - 40] += perMs;
                    LowerGpu.PrimeSlots++;
                }
                if (errors == 0)
                {
                    lane.Current = lane.Best;
                    hit ??= Lift(CompactHit(y), p, 48);
                    totalReward += 4;
                    continue;
                }

                bool feasRecord = false;
                double stepReward = feas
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
            if ((PrimeDispatches & 63) < 16)
                TryScheduleNeglectedCleanPolish();
            CollectTightLoopStep(finish: false);
            hit ??= TakeWorkerProof();
            if (hit == null && count >= 16 && (PrimeDispatches & 127) < 16 && tightLoopWork == null)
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
                                hit ??= Lift(CompactHit(loopY), tightLane.P, 48);
                            else
                                AcceptJointFeasible(tightLane, loopY, loopErr, out _, precheckedFeasible: true);
                        }
                    }
                }
            }
            primeBuffers.Enqueue(pending.Buffers);
            return (hit, pending.BatchMs, totalReward);
        }
    }
}
