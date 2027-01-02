internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        internal long JointTrialsRun { get; private set; }

        private (int[]? Hit, double Ms, int P) CommitAndExecuteJointBatch(PreparedJointBatch batch, int trials,
            IReadOnlyList<LiveState.PrimeLane>? feasibleLanesForDecay = null, Action? beforeLaunch = null,
            LiveState? overlap = null, ReadOnlySpan<LiveState.PrimeLane> jointLanes = default,
            LiveState? hitSink = null)
        {
            var effectiveSink = hitSink ?? overlap;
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

            // Pre-persist any exact zero-error prepared candidate before running archive
            // offers so a sibling exception in OfferPreparedCandidates cannot lose it.
            PersistExactPreparedCandidates(batch, effectiveSink);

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
                bool hasKernelWork = false;
                for (int pi = 0; pi < preps.Length; pi++)
                {
                    if (!preps[pi].PackedTerms.IsEmpty)
                    {
                        hasKernelWork = true;
                        break;
                    }
                }
                var solved = new (int[] X, int Errors, float Ms)[slots.Length];
                try
                {
                    if (pass == 0 && hasKernelWork && overlap != null && overlap.CanOverlapJointReplay(jointLanes))
                    {
                        // CUDA returns before replay starts. Keep both CUDA calls on the scheduler
                        // thread, and join the replay before mutating any window or rotating axes.
                        var pending = LaunchJointBatchAsync(preps, 9, beforeLaunch, solved);
                        CompleteOverlappedPass(pending, batch, overlap, overlap.LaunchOverlappedPrime);
                        solved = pending.Results;
                    }
                    else
                    {
                        JointBatchStep(preps, solved, pass == 0 ? beforeLaunch : null);
                    }
                }
                catch
                {
                    RescueExactJointSlots(solved, slots, batch, effectiveSink);
                    throw;
                }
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
                // Pre-scan and persist every zero-error endpoint in the batch before running
                // OfferJointCandidate or Lift so neither sibling exceptions nor early returns
                // can drop an exact discovery or a lower-rank sibling hit.
                int[]? bestHit = null;
                int bestHitP = 7;
                for (int i = 0; i < slots.Length; i++)
                {
                    if (solved[i] is not { X: { } exactX, Errors: 0 })
                        continue;
                    int k = slots[i];
                    ref readonly var st = ref batch.ActiveStates[k];
                    ref readonly var state = ref batch.Progress[k];
                    if (state.FlatDead)
                        JointDeadFlatClosed++;
                    int[] compact = CompactJointHit(st, state, exactX);
                    PublishExactBatchHit(batch, effectiveSink, compact, st.P);
                    if (bestHit == null || compact.Length < bestHit.Length)
                    {
                        bestHit = compact;
                        bestHitP = st.P;
                    }
                }
                if (bestHit != null)
                {
                    for (int i = 0; i < slots.Length; i++)
                    {
                        int k = slots[i];
                        ref readonly var st = ref batch.ActiveStates[k];
                        ref readonly var state = ref batch.Progress[k];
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
                    }
                    Phases.Add(Phases.Commit, passStart);
                    return (bestHit, totalMs, bestHitP);
                }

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

                    RetainPassResult(ref st, ref state, result.X, result.Errors);
                    if (st.Residual?.ChangedTie is { } tie)
                    {
                        JointUnchangedPass0Starts++;
                        if (state.BlockRecruitMode)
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
            var finished = FinishJointBatch(batch, totalMs, effectiveSink);
            Phases.Add(Phases.Commit, finishStart);
            Phases.Named("joint.finish", finishStart);
            return finished;
        }

        private static void PublishExactBatchHit(PreparedJointBatch batch, LiveState? hitSink, int[] compact, int p)
        {
            if (hitSink == null)
                return;
            lock (batch.PublishedEndpoints)
            {
                foreach (var prev in batch.PublishedEndpoints)
                    if (ReferenceEquals(prev.Sink, hitSink) && prev.P == p && prev.Factors.AsSpan().SequenceEqual(compact))
                        return;
                hitSink.QueueUniqueWorkerHit(compact, p);
                batch.PublishedEndpoints.Add((hitSink, p, compact));
            }
        }

        private static void PersistExactPreparedCandidates(PreparedJointBatch batch, LiveState? hitSink)
        {
            if (hitSink == null)
                return;
            var liveMap = batch.LiveMap;
            for (int i = 0; i < liveMap.Length; i++)
            {
                int k = liveMap[i];
                if ((uint)k >= (uint)batch.ActiveStates.Length || (uint)k >= (uint)batch.Progress.Length)
                    continue;
                ref var st = ref batch.ActiveStates[k];
                ref readonly var state = ref batch.Progress[k];
                if (!state.Alive || st.X is not { Length: > 0 })
                    continue;
                if (state.PrecomputedBeforeCudaErrors && state.BeforeCudaErrors != 0)
                    continue;
                if (CountJointErrors(st.X, st.P, st.Residual) == 0)
                    PublishExactBatchHit(batch, hitSink, CompactJointHit(st, state, st.X), st.P);
            }
        }

        private static void RescueExactJointSlots((int[] X, int Errors, float Ms)[] results, ReadOnlySpan<int> slots,
            PreparedJointBatch batch, LiveState? owner)
        {
            if (owner == null)
                return;
            int len = Math.Min(results.Length, slots.Length);
            for (int i = 0; i < len; i++)
            {
                if (results[i] is not { X: { } x, Errors: 0 })
                    continue;
                int k = slots[i];
                ref readonly var st = ref batch.ActiveStates[k];
                PublishExactBatchHit(batch, owner, CompactJointHit(st, batch.Progress[k], x), st.P);
            }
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
                RescueExactJointSlots(pending.Results, batch.LiveMap, batch, owner);
                throw;
            }
        }

        internal void CompleteStagedReplayForTest(int slot, JointAsyncPending pending, LiveState owner, Action duringReplay) =>
            CompleteOverlappedPass(pending, stagedJoint[slot][0].Work.GetAwaiter().GetResult(), owner, duringReplay);

        internal (int[]? Hit, int P) ProbeSyntheticJointBatchHitsForTest(
            (int[] Candidate, int P, int ParentRank, bool ViaExactLuClosure, bool ThrowOnCommit)[] items,
            LiveState hitSink)
        {
            var jobs = new PlannedJointJob[items.Length];
            var progress = new JointProgress[items.Length];
            var states = new JointWindow[items.Length];
            var liveMap = new int[items.Length];
            var preps = new JointPrepared[items.Length];
            for (int i = 0; i < items.Length; i++)
            {
                var it = items[i];
                int[] res = FieldResidual(it.Candidate, it.P);
                int err = res.Length - res.AsSpan().Count(0);
                var lane = it.ThrowOnCommit ? new LiveState.PrimeLane { Rank = it.ParentRank, P = it.P, Origin = "fault" } : null;
                var entry = Inspect(Pack(it.Candidate), err, [], it.P);
                var job = new PlannedJointJob(
                    SourceKind: lane != null ? 1 : 2, Target: -1, P: it.P, ParentRank: it.ParentRank, WidthIdx: 0,
                    Perturb: false, UseQuotient: false, Exploratory: false, BlockRecruit: false, MultiBlockRecruit: false,
                    CutTurn: 0, Parent: entry, PrimeLane: lane, Seed: 1 + i);
                liveMap[i] = i;
                if (it.ViaExactLuClosure)
                {
                    int[] damaged = it.Candidate.ToArray();
                    int nzIdx = Array.FindIndex(damaged, static v => v != 0);
                    damaged[nzIdx] = damaged[nzIdx] % (it.P - 1) + 1;
                    int damErr = FieldResidual(damaged, it.P).Count(static v => v != 0);
                    job = job with { Parent = Inspect(Pack(damaged), damErr, [], it.P) };
                    jobs[i] = job;
                    progress[i] = new JointProgress
                    {
                        Alive = true,
                        ExactMode = true,
                        ExactViable = true,
                        ExactDispatchedFirstPassViable = true,
                        BeforeCudaErrors = damErr,
                        PrecomputedBeforeCudaErrors = true,
                    };
                    int prod = nzIdx / Width, axis = (nzIdx % Width) / 16;
                    states[i] = new JointWindow(job, damaged, [prod * Width], [axis], null, null, new Random(1 + i), perturbed: false)
                    {
                        Residual = new(it.P),
                    };
                    preps[i] = PrepareJoint(damaged, it.P, [], [], null, 1 + i, trials: 1, residual: states[i].Residual);
                }
                else
                {
                    jobs[i] = job;
                    int[] startX = it.Candidate.ToArray();
                    if (it.ThrowOnCommit)
                        startX[0] = (startX[0] + 1) % it.P;
                    progress[i] = new JointProgress
                    {
                        Alive = true,
                        BeforeCudaErrors = Math.Max(1, err),
                        PrecomputedBeforeCudaErrors = true,
                    };
                    // When ThrowOnCommit is set, place an invalid modulus on lane so OfferJointCandidate faults if reached.
                    if (lane != null)
                        lane = new LiveState.PrimeLane { Rank = it.ParentRank, P = 0, Origin = "fault" };
                    if (lane != null)
                        jobs[i] = job with { PrimeLane = lane };
                    states[i] = new JointWindow(jobs[i], startX, [], [], null, null, new Random(1 + i), perturbed: false)
                    {
                        Residual = new(it.P),
                    };
                    preps[i] = PrepareJoint(it.Candidate, it.P, [], [], null, 1 + i, trials: 1, residual: states[i].Residual);
                }
            }
            var batch = new PreparedJointBatch(46, items.Length, jobs, progress, states, liveMap, preps, Trials: 1);
            var (hit, _, hitP) = Array.TrueForAll(items, static it => it.ViaExactLuClosure)
                ? FinishJointBatch(batch, 0, hitSink)
                : CommitAndExecuteJointBatch(batch, trials: 1, hitSink: hitSink);
            return (hit, hitP);
        }

        internal static void RescueExactJointSlotsForTest(
            (int[] X, int Errors, float Ms)[] solved,
            (int P, int ParentRank)[] meta,
            LiveState owner)
        {
            var jobs = new PlannedJointJob[meta.Length];
            var progress = new JointProgress[meta.Length];
            var states = new JointWindow[meta.Length];
            var slots = new int[meta.Length];
            for (int i = 0; i < meta.Length; i++)
            {
                int[] dummy = new int[meta[i].ParentRank * Width];
                for (int t = 0; t < meta[i].ParentRank; t++)
                    dummy[t * Width] = dummy[t * Width + 16] = dummy[t * Width + 32] = 1;
                var entry = Inspect(Pack(dummy), null, [], meta[i].P);
                jobs[i] = new PlannedJointJob(2, -1, meta[i].P, meta[i].ParentRank, 0, false, false, false, false, false, 0, entry, null, 1 + i);
                progress[i] = new JointProgress { Alive = true };
                states[i] = new JointWindow(jobs[i], dummy, [], [], null, null, new Random(1 + i), false);
                slots[i] = i;
            }
            var batch = new PreparedJointBatch(46, meta.Length, jobs, progress, states, slots, []);
            RescueExactJointSlots(solved, slots, batch, owner);
        }

        internal void ProbeFaultedFinishLuRescueForTest(int[] exactControl, int p, LiveState hitSink)
        {
            int rank = exactControl.Length / Width;
            (int[] Damaged, int Prod, int Axis, int Off, int Err) PickClosablePerturbation(int skipProdA, int skipProdB = -1)
            {
                for (int t = 0; t < rank; t++)
                {
                    if (t == skipProdA || t == skipProdB)
                        continue;
                    for (int off = 0; off < Width; off++)
                    {
                        int idx = t * Width + off;
                        if (exactControl[idx] == 0)
                            continue;
                        int[] cand = exactControl.ToArray();
                        cand[idx] = cand[idx] % (p - 1) + 1;
                        int[] res = FieldResidual(cand, p);
                        int err = res.Length - res.AsSpan().Count(0);
                        int start = t * Width, axis = off / 16;
                        if (err is > 0 and <= 20 &&
                            HasZeroInvisibleResidual(cand, p, res) &&
                            LiveState.WindowCoversAllResidualCells(cand, p, res, [start], [axis], null))
                        {
                            return (cand, t, axis, off, err);
                        }
                    }
                }
                throw new InvalidOperationException("Expected single-leg closable perturbations on exact control");
            }

            var p0 = PickClosablePerturbation(-1);
            // Build window 1 with two perturbed products (p1 on one leg, p2 on two legs) and include
            // all products in `starts` so WindowCoversAllResidualCells passes while p2's two-leg
            // perturbation leaves actualErr > 0 (or triggers sparse coordinate descent) and invokes Accept!
            var p1 = PickClosablePerturbation(p0.Prod);
            var p2 = PickClosablePerturbation(p0.Prod, p1.Prod);
            int[] damaged1 = p1.Damaged.ToArray();
            int p2IdxA = p2.Prod * Width + p2.Off;
            int p2OtherAxis = (p2.Axis + 1) % 3;
            int p2OtherOff = 16 * p2OtherAxis + Array.FindIndex(exactControl[(p2.Prod * Width + 16 * p2OtherAxis)..(p2.Prod * Width + 16 * p2OtherAxis + 16)], static v => v != 0);
            int p2IdxB = p2.Prod * Width + p2OtherOff;
            damaged1[p2IdxA] = damaged1[p2IdxA] % (p - 1) + 1;
            damaged1[p2IdxB] = damaged1[p2IdxB] % (p - 1) + 1;
            int err1 = FieldResidual(damaged1, p).Count(static v => v != 0);
            int win1Count = Math.Min(rank, 24);
            int[] win1Starts = new int[win1Count];
            int[] win1Axes = new int[win1Count];
            win1Starts[0] = p1.Prod * Width;
            win1Axes[0] = p1.Axis;
            win1Starts[1] = p2.Prod * Width;
            win1Axes[1] = p2.Axis;
            for (int t = 0, slot = 2; t < rank && slot < win1Count; t++)
            {
                if (t == p1.Prod || t == p2.Prod)
                    continue;
                win1Starts[slot] = t * Width;
                win1Axes[slot] = t % 3;
                slot++;
            }

            var job0 = new PlannedJointJob(2, -1, p, rank, 0, false, false, false, false, false, 0,
                Inspect(Pack(p0.Damaged), p0.Err, [], p), null, 1);
            var job1 = new PlannedJointJob(2, -1, p, rank, 0, false, false, false, false, false, 0,
                Inspect(Pack(damaged1), err1, [], p), null, 2);

            var prog = new[]
            {
                new JointProgress { Alive = true, ExactMode = true, ExactViable = true, ExactDispatchedFirstPassViable = true, BeforeCudaErrors = p0.Err, PrecomputedBeforeCudaErrors = true },
                new JointProgress { Alive = true, ExactMode = true, ExactViable = true, ExactDispatchedFirstPassViable = true, BeforeCudaErrors = err1, PrecomputedBeforeCudaErrors = true },
            };
            var states = new[]
            {
                new JointWindow(job0, p0.Damaged, [p0.Prod * Width], [p0.Axis], null, null, new Random(1), false) { Residual = new(p) },
                new JointWindow(job1, damaged1, win1Starts, win1Axes, null,
                    _ =>
                    {
                        // Give window 0's 16-column exact LU closure time to finish before throwing on window 1.
                        Thread.Sleep(50);
                        throw new InvalidOperationException("Injected sibling guard failure in FinishJointBatch");
                    },
                    new Random(2), false) { Residual = new(p) },
            };
            var batch = new PreparedJointBatch(46, 2, [job0, job1], prog, states, [0, 1], [], Trials: 1);
            _ = FinishJointBatch(batch, 0, hitSink);
        }

        internal void ProbeFaultedAsyncLaunchHostHitRescueForTest(int[] exactControl, int p, LiveState overlapAndSink)
        {
            int rank = exactControl.Length / Width;
            int[] nonExact = exactControl.ToArray();
            int nz = Array.FindIndex(nonExact, static v => v != 0);
            nonExact[nz] = nonExact[nz] % (p - 1) + 1;
            int err1 = FieldResidual(nonExact, p).Count(static v => v != 0);

            var job0 = new PlannedJointJob(2, -1, p, rank, 0, false, false, false, false, false, 0,
                Inspect(Pack(exactControl), 0, [], p), null, 1);
            var job1 = new PlannedJointJob(2, -1, p, rank, 0, false, false, false, false, false, 0,
                Inspect(Pack(nonExact), err1, [], p), null, 2);

            // Slot 0: host-only zero-error system (PackedTerms.IsEmpty); Slot 1: non-empty kernel work.
            var st0 = new JointWindow(job0, exactControl.ToArray(), [], [], null, null, new Random(1), false) { Residual = new(p) };
            var st1 = new JointWindow(job1, nonExact, [(nz / Width) * Width], [(nz % Width) / 16], null, null, new Random(2), false) { Residual = new(p) };
            var prep0 = PrepareJoint(st0.X, p, [], [], null, 1, trials: 4, residual: st0.Residual);
            var prep1 = PrepareJoint(st1.X, p, st1.Starts, st1.Axes, null, 2, trials: 4, residual: st1.Residual);
            var prog = new[]
            {
                new JointProgress { Alive = true, BeforeCudaErrors = 0, PrecomputedBeforeCudaErrors = true },
                new JointProgress { Alive = true, BeforeCudaErrors = err1, PrecomputedBeforeCudaErrors = true },
            };
            var batch = new PreparedJointBatch(46, 2, [job0, job1], prog, [st0, st1], [0, 1], [prep0, prep1], Trials: 4);
            _ = CommitAndExecuteJointBatch(
                batch,
                trials: 4,
                beforeLaunch: static () => throw new InvalidOperationException("Injected async launch failure"),
                overlap: overlapAndSink,
                hitSink: overlapAndSink);
        }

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
            if (changed)
                st.X = x;
            if (!state.BlockRecruitMode && errors < st.Best)
            {
                st.Best = errors;
                st.Winner = st.X;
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
