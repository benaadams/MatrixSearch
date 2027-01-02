internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private readonly record struct WindowScreen(int Width, bool Excluded, bool Viable)
        {
            internal void Commit(LiveState.PrimeLane lane) => lane.RecordWindowScreen(Width, Excluded, Viable);
        }

        // Preparation is parallel. Every worker owns one state until ordered commit
        // updates the lane counters and publishes retained candidates.
        private struct JointProgress
        {
            internal bool Alive;
            internal bool Escaped;
            internal bool Screened;
            internal bool ExactMode;
            internal WindowScreen? InitialScreen, RetryScreen;
            internal bool ExactViable;
            internal bool ExactFirstPassViable;
            internal bool ExactRawFirstPassViable;
            internal bool ExactSeededFirstPassViable;
            internal bool ExactDispatchedFirstPassViable;
            internal bool ExactExchanged;
            internal bool ExactFallback;
            internal bool ExploratoryMode;
            internal bool BlockRecruitMode;
            internal bool MultiBlockRecruitMode;
            internal int GroupedRecruitWidth;
            internal bool BlockRecruitUnapplied;
            internal bool ParentFourLawClean;
            internal bool OnePassBlocked;
            internal bool WitnessEscaped;
            internal bool MultiNonlinearTried;
            internal bool MultiNonlinearApplied;
            internal ulong StrictNonlinearMask;
            internal bool MultiNonlinearStrictCovered;
            internal bool MultiNonlinearStillObstructed;
            internal LiveState.ShortlistTrace? Shortlist;
            internal LiveState.NonlinearCoverageMetrics MultiCoverage;
            internal int MultiWitnessesBeforeHelper;
            internal int MultiWitnessesCleared;
            internal (int Cell, int Weight)[][]? MultiBaseWitnesses;
            internal int[]? MultiBlockTargets;
            internal int[]? MultiBlockProtected;

            internal bool RecruitAccepted;
            // The exact flat solver proved that no replacement of this window's products closes the parent.
            internal bool FlatDead;
            internal bool RetainedGain;
            internal bool ErrorGain;
            internal bool ParentErrorDrop;
            internal bool ConfirmedMulti;
            internal bool PairedClearedMulti;
            internal bool All216Cleared;
            internal int BeforeCudaErrors;
            internal bool PrecomputedBeforeCudaErrors;
        }

        private struct JointWindow(PlannedJointJob job, int[] x, int[] starts, int[] axes, int[]?[][]? blocks,
            Func<int[], bool>? accept, Random rng, bool perturbed)
        {
            internal readonly int P = job.P;
            internal readonly int ParentRank = job.ParentRank;
            internal readonly Entry Parent = job.Parent;
            internal readonly LiveState.PrimeLane? PrimeLane = job.PrimeLane;
            internal int[] X = x;
            internal JointResidual? Residual;
            internal readonly int[] Starts = starts;
            internal readonly int[] Axes = axes;
            internal readonly int[]?[][]? Blocks = blocks;
            internal readonly Func<int[], bool>? Accept = accept;
            internal readonly Random Rng = rng;
            internal readonly bool Perturbed = perturbed;

            // Measure improvements against the original parent, including when
            // the first pass starts from a higher-error perturbation.
            internal int Best = job.Parent.Errors;
            internal int[]? Winner;
            internal int[]? StructWinner;
            internal int StructErrors = 4097;
        }

        private sealed record PreparedJointBatch(int Rank, int RequestedCount, PlannedJointJob[] Jobs,
            JointProgress[] Progress, JointWindow[] ActiveStates, int[] LiveMap, JointPrepared[] Pass0Preps,
            int Trials = 0)
        {
            internal List<(LiveState Sink, int P, int[] Factors)> PublishedEndpoints { get; } = [];
        }

        private static void InitializePreparedWindow(ref JointWindow st, ref JointProgress state)
        {
            st.Residual = new(st.P);
            bool changed = state.BlockRecruitMode || state.WitnessEscaped || state.ExactSeededFirstPassViable ||
                !SameParentFactors(st.X, st.Parent.Factors);
            state.BeforeCudaErrors = changed ? CountJointErrors(st.X, st.P, st.Residual) : st.Parent.Errors;
            state.PrecomputedBeforeCudaErrors = true;
        }

        private static JointPrepared PrepareInitialJointPass(ref JointWindow st, int trials) =>
            PrepareJoint(st.X, st.P, st.Starts, st.Axes, null, st.Rng.Next(), trials,
                blocks: st.Blocks, accept: st.Accept, knownSparseSupport: st.Perturbed ? null : st.Parent.Support,
                residual: st.Residual, collectChangedTie: st.PrimeLane != null && st.Accept != null);

        private static PreparedJointBatch BuildPreparedJointBatch(int rank, int requestedCount, PlannedJointJob[] jobs, int trials)
        {
            var progress = new JointProgress[jobs.Length];
            var windows = new JointWindow[jobs.Length];
            var preps = new JointPrepared[jobs.Length];
            void PrepareJob(int k)
            {
                bool alive = TryPrepareJointJob(jobs[k], k, ref progress[k], out windows[k]);
                progress[k].Alive = alive;
                if (alive)
                {
                    InitializePreparedWindow(ref windows[k], ref progress[k]);
                    preps[k] = PrepareInitialJointPass(ref windows[k], trials);
                }
            }

            if (jobs.Length == 1)
                PrepareJob(0);
            else if (jobs.Length > 1)
                Parallel.For(0, jobs.Length, PrepareJob);

            // All workers have joined. Compact their independent systems in job order.
            int count = 0;
            foreach (ref readonly var state in progress.AsSpan())
                if (state.Alive)
                    count++;
            int[] liveMap = new int[count];
            for (int k = 0, index = 0; k < jobs.Length; k++)
                if (progress[k].Alive)
                    liveMap[index++] = k;
            if (count != preps.Length)
            {
                var live = new JointPrepared[count];
                for (int i = 0; i < count; i++)
                    live[i] = preps[liveMap[i]];
                preps = live;
            }
            return new(rank, requestedCount, jobs, progress, windows, liveMap, preps, trials);
        }

        private static bool TryPrepareJointJob(PlannedJointJob job, int k, ref JointProgress state, out JointWindow window)
        {
            var rng = new Random(job.Seed ^ 0x5bd1e995);
            int p = job.P;
            var parent = job.Parent;
            var primeLane = job.PrimeLane;
            int desiredWidth = 12 + 4 * job.WidthIdx;
            int cell = parent.Support[rng.Next(parent.Errors)] >> 8;
            int[] ids;
            if (primeLane != null)
            {
                if (job.BlockRecruit && TryRecruitWindow(job, primeLane, rng, ref state, out window))
                    return true;
                ids = SelectPrimeWindow(job, k, primeLane, rng, ref state);
            }
            else
            {
                ids = SelectOrdinaryWindow(job, desiredWidth, cell, rng);
                if ((job.CutTurn / 4 + job.CutTurn % 4) % 4 == 0)
                    state.Escaped = true;
                else if (Screen(parent, p, ToMask(ids), out _))
                {
                    state.Screened = true;
                    window = default;
                    return false;
                }
            }

            int[] x = Array.ConvertAll(parent.Factors, v => (int)v);
            int[] starts = Array.ConvertAll(ids, static t => t * Width);
            var axes = primeLane != null
                ? LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng)
                : Array.ConvertAll(ids, _ => rng.Next(3));
            bool perturbed = false;
            LiveState.FlatVerdict? knownFlatVerdict = null;
            int minCrossRankGuard = 0;

            if (primeLane != null && !state.BlockRecruitMode && primeLane.FeasibleErrors > 1)
            {
                bool fromFloorBest = primeLane.HasActiveFloorEscape && SameParentFactors(primeLane.FloorBest, parent.Factors);
                bool pinnedEscapeTurn = !fromFloorBest &&
                    primeLane.IsPinnedAtCrossFloor &&
                    SameParentFactors(primeLane.FeasibleBest, parent.Factors) &&
                    ((job.CutTurn / 3 + k) & 3) == 1;
                if (fromFloorBest || pinnedEscapeTurn)
                {
                    int targetMinCf = Math.Min(64, Math.Max(64 - primeLane.FeasibleCrossFloor + 1, 64 - primeLane.FeasibleErrors + 1));
                    int curMinCf = LiveState.MinCrossFlatteningRank(x, p);
                    if (curMinCf < targetMinCf &&
                        LiveState.TryLiftCrossFlatteningFloor(x, p, targetMinCf, rng, out int[] liftedFloorX, out _, out curMinCf))
                    {
                        x = liftedFloorX;
                        perturbed = true;
                        int targetW = Math.Max(ids.Length, 16);
                        ids = LiveState.SelectQuotientWindow(x, FieldResidual(x, p), p, Math.Min(job.ParentRank, targetW), rng, out _);
                        starts = Array.ConvertAll(ids, static t => t * Width);
                        axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                    }
                    if (curMinCf >= targetMinCf)
                    {
                        minCrossRankGuard = targetMinCf;
                        state.WitnessEscaped = perturbed;
                    }
                }
            }

            // If Kruskal-pencil / shrunk-subspace / Tucker-core compound exterior screening already proves
            // this ExactMode window cannot close even with all three legs free, redraw or escalate width (12 -> 16 -> 20 -> 24).
            if (primeLane != null && state.ExactMode && starts.Length <= LiveState.FlatMaxProducts &&
                (knownFlatVerdict = LiveState.CheckJointWindow(x, p, starts)) == LiveState.FlatVerdict.Dead)
            {
                var prof = LiveState.GetQuotientProfile(null, null, p, parent, primeLane.BasisInv);
                bool replaced = false;
                for (int r = 0; r < 2 && !replaced; r++)
                {
                    int[] altIds = LiveState.SelectQuotientWindowCore(prof, p, ids.Length, rng, out _, diversify: true);
                    ulong altMask = ToMask(altIds);
                    if (!primeLane.SeenRecentWindow(altMask) && !Screen(parent, p, altMask, out _))
                    {
                        int[] altStarts = Array.ConvertAll(altIds, static t => t * Width);
                        var altVerdict = LiveState.CheckJointWindow(x, p, altStarts);
                        if (altVerdict != LiveState.FlatVerdict.Dead)
                        {
                            ids = altIds;
                            starts = altStarts;
                            knownFlatVerdict = altVerdict;
                            axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                            primeLane.RememberWindow(altMask);
                            replaced = true;
                        }
                    }
                }
                int maxW = Math.Min(job.ParentRank, 24);
                int[]? widestFallbackIds = null;
                LiveState.FlatVerdict? widestFallbackVerdict = null;
                for (int stepW = ((ids.Length / 4) + 1) * 4; !replaced && ids.Length < maxW; stepW += 4)
                {
                    int wider = Math.Min(maxW, stepW);
                    int drawsAtWidth = wider == maxW ? 2 : 1;
                    for (int dr = 0; dr < drawsAtWidth && !replaced; dr++)
                    {
                        int[] wideIds = LiveState.SelectQuotientWindowCore(prof, p, wider, rng, out _, diversify: true);
                        ulong wideMask = ToMask(wideIds);
                        if (!Screen(parent, p, wideMask, out _))
                        {
                            widestFallbackIds = wideIds;
                            int[] wideStarts = Array.ConvertAll(wideIds, static t => t * Width);
                            LiveState.FlatVerdict? wideVerdict = wider > LiveState.FlatMaxProducts
                                ? null
                                : LiveState.CheckJointWindow(x, p, wideStarts);
                            widestFallbackVerdict = wideVerdict;
                            if (wideVerdict != LiveState.FlatVerdict.Dead)
                            {
                                ids = wideIds;
                                starts = wideStarts;
                                knownFlatVerdict = wideVerdict;
                                axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                                primeLane.RememberWindow(wideMask);
                                replaced = true;
                            }
                        }
                    }
                    if (wider == maxW)
                        break;
                }
                if (!replaced && widestFallbackIds != null && widestFallbackIds.Length > ids.Length)
                {
                    ids = widestFallbackIds;
                    starts = Array.ConvertAll(ids, static t => t * Width);
                    knownFlatVerdict = widestFallbackVerdict;
                    axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                    primeLane.RememberWindow(ToMask(ids));
                }
                if (!replaced && starts.Length <= LiveState.FlatMaxProducts &&
                    LiveState.TryExchangeDeadJointWindowByTuckerCore(x, p, ids, 0UL, rng, out int[] coreIds,
                        out var coreVerdict, acceptMask: m => !Screen(parent, p, m, out _)))
                {
                    ids = coreIds;
                    starts = Array.ConvertAll(ids, static t => t * Width);
                    knownFlatVerdict = coreVerdict;
                    axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
                    primeLane.RememberWindow(ToMask(ids));
                    replaced = true;
                }
                if (replaced)
                {
                    state.ExactViable = true;
                    state.ExactFallback = false;
                    int acceptedWidthIdx = Math.Clamp((ids.Length - 12) / 4, 0, 3);
                    if (state.RetryScreen is { } retry && retry.Width == acceptedWidthIdx)
                        state.RetryScreen = retry with { Viable = true };
                    else if (state.InitialScreen is { } init && init.Width == acceptedWidthIdx)
                        state.InitialScreen = init with { Viable = true };
                    else
                        state.RetryScreen = new(acceptedWidthIdx, Excluded: false, Viable: true);
                }
            }

            // Measure raw single-pass viability before any changes to the parent.
            if (primeLane != null && state.ExactMode)
            {
                bool okRaw0 = LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out int obs0);
                for (int attempt = 0; !okRaw0 && attempt < 3; attempt++)
                {
                    var altAxes = attempt < 2
                        ? LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng)
                        : Array.ConvertAll(axes, static a => (a + 1) % 3);
                    bool okAlt = LiveState.CanCloseAll216InOnePass(x, p, starts, altAxes, null, out int obsAlt);
                    if (okAlt || obsAlt < obs0)
                    {
                        axes = altAxes;
                        obs0 = obsAlt;
                        okRaw0 = okAlt;
                    }
                }
                if (okRaw0 && state.ExactViable)
                {
                    state.ExactRawFirstPassViable = true;
                    state.ExactFirstPassViable = true;
                }
            }

            bool holdClean = (state.ParentFourLawClean && state.ExactMode && ((job.CutTurn + k) & 1) == 0) || minCrossRankGuard > 0;
            if (job.Perturb && !holdClean)
            {
                for (int i = 0; i < Math.Min(2, starts.Length); i++)
                    for (int a = 0; a < 3; a++)
                        if (a != axes[i])
                        {
                            int pos = starts[i] + 16 * a + ((cell >> (8 - 4 * a)) & 15);
                            if (x[pos] == 0)
                            {
                                x[pos] = rng.Next(1, p);
                                perturbed = true;
                                knownFlatVerdict = null;
                            }
                        }
            }

            if (primeLane != null && state.ExactMode)
            {
                bool okCur0 = LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out int obsCur);
                if (!okCur0 && state.ExactViable && (job.CutTurn & 3) != 3 &&
                    LiveState.TrySeedExactWindowDonors(x, p, ids, axes, rng, out int[] seededExactX) &&
                    (minCrossRankGuard <= 0 || LiveState.MinCrossFlatteningRank(seededExactX, p) >= minCrossRankGuard))
                {
                    var seededAxes = LiveState.SelectBlockAwareJointAxes(seededExactX, p, ids, null, rng);
                    bool okSeeded = LiveState.CanCloseAll216InOnePass(seededExactX, p, starts, seededAxes, null, out int obsSeeded);
                    if (okSeeded || obsSeeded < obsCur)
                    {
                        x = seededExactX;
                        axes = seededAxes;
                        obsCur = obsSeeded;
                        perturbed = true;
                        knownFlatVerdict = null;
                        if (okSeeded)
                        {
                            state.ExactSeededFirstPassViable = true;
                            state.ExactFirstPassViable = true;
                        }
                    }
                }
                if (obsCur > 0)
                    state.OnePassBlocked = true;
            }

            if (primeLane != null)
            {
                if (!holdClean && (state.ExploratoryMode || state.OnePassBlocked))
                {
                    bool multi = ((job.CutTurn + k) & 3) != 0;
                    bool strict = ((job.CutTurn + (k >> 1)) & 3) != 0;
                    if (TryEscapeWindow(primeLane, p, ids, rng, multi, strict, ref state, ref x, ref starts, ref axes))
                    {
                        perturbed = true;
                        knownFlatVerdict = null;
                    }
                }
                else if (state.ExactMode && minCrossRankGuard == 0 && ((job.CutTurn + k) & 1) == 1)
                {
                    if (TryEscapeWindow(primeLane, p, ids, rng, false, false, ref state, ref x, ref starts, ref axes))
                    {
                        perturbed = true;
                        knownFlatVerdict = null;
                    }
                }

                if (state.ExactMode && starts.Length <= LiveState.FlatMaxProducts && starts.Length < Math.Min(job.ParentRank, 24) &&
                    (knownFlatVerdict ??= LiveState.CheckJointWindow(x, p, starts)) == LiveState.FlatVerdict.Dead)
                {
                    int padTarget = Math.Min(job.ParentRank, starts.Length < 20 ? 20 : 24);
                    int[] curIds = Array.ConvertAll(starts, static s => s / Width);
                    int[] padQuot = LiveState.SelectQuotientWindow(x, FieldResidual(x, p), p, padTarget, rng, out _);
                    var merged = new List<int>(padTarget);
                    merged.AddRange(curIds);
                    foreach (int t in padQuot)
                    {
                        if (merged.Count >= padTarget)
                            break;
                        if ((state.StrictNonlinearMask & (1UL << t)) == 0 && !merged.Contains(t))
                            merged.Add(t);
                    }
                    for (int t = 0; t < job.ParentRank && merged.Count < padTarget; t++)
                        if ((state.StrictNonlinearMask & (1UL << t)) == 0 && !merged.Contains(t))
                            merged.Add(t);
                    if (merged.Count > starts.Length)
                    {
                        int[] mergedIds = [.. merged];
                        starts = Array.ConvertAll(mergedIds, static t => t * Width);
                        knownFlatVerdict = null;
                        int[] expandedAxes = LiveState.SelectBlockAwareJointAxes(x, p, mergedIds, null, rng);
                        if (state.StrictNonlinearMask != 0)
                            axes.CopyTo(expandedAxes, 0);
                        axes = expandedAxes;
                    }
                }
                if (state.ExactMode && starts.Length <= LiveState.FlatMaxProducts &&
                    (knownFlatVerdict ??= LiveState.CheckJointWindow(x, p, starts)) == LiveState.FlatVerdict.Dead)
                {
                    int[] curIds = Array.ConvertAll(starts, static s => s / Width);
                    if (LiveState.TryExchangeDeadJointWindowByTuckerCore(x, p, curIds, state.StrictNonlinearMask, rng,
                        out int[] coreMergedIds, out var coreMergedVerdict))
                    {
                        starts = Array.ConvertAll(coreMergedIds, static t => t * Width);
                        knownFlatVerdict = coreMergedVerdict;
                        int[] coreAxes = LiveState.SelectBlockAwareJointAxes(x, p, coreMergedIds, null, rng);
                        axes = PreserveStrictHelperAxesOnExchange(curIds, axes, coreMergedIds, coreAxes, state.StrictNonlinearMask);
                    }
                }

                state.ExactDispatchedFirstPassViable = state.ExactMode && state.ExactViable &&
                    LiveState.CanCloseAll216InOnePass(x, p, starts, axes, null, out _);
            }
            // Can the window's products be replaced, all legs free? A live verdict is an exact endpoint.
            var finalFlatVerdict = knownFlatVerdict ?? LiveState.CheckJointWindow(x, p, starts);
            state.FlatDead = finalFlatVerdict == LiveState.FlatVerdict.Dead;
            var accept = primeLane != null ? BuildWindowGuard(x, p, primeLane, minCrossRankGuard) : null;
            window = new(job, x, starts, axes, null, accept, rng, perturbed);
            return true;
        }

        internal static (bool Alive, bool ExactMode, bool ExactViable, bool ExactFallback, bool ScreenViable, bool FlatDead, int Width)
            ProbePrimeJointWindow(LiveState.PrimeLane lane, int seed, long cutTurn)
        {
            var (_, _, parent) = lane.SelectFeasibleParentEntry(cutTurn);
            int widthIdx = (int)(((cutTurn / 6) + cutTurn) & 3);
            bool perturb = (((cutTurn / 12) + cutTurn) & 1) == 1;
            var job = new PlannedJointJob(
                SourceKind: 1,
                Target: -1,
                P: lane.P,
                ParentRank: lane.Rank,
                WidthIdx: widthIdx,
                Perturb: perturb,
                UseQuotient: true,
                Exploratory: false,
                BlockRecruit: false,
                MultiBlockRecruit: false,
                CutTurn: cutTurn,
                Parent: parent,
                PrimeLane: lane,
                Seed: seed);
            JointProgress state = default;
            bool alive = TryPrepareJointJob(job, 0, ref state, out var win);
            bool screenViable = (state.RetryScreen?.Viable ?? false) || (state.InitialScreen?.Viable ?? false);
            return (alive, state.ExactMode, state.ExactViable, state.ExactFallback, screenViable, state.FlatDead,
                alive ? win.Starts.Length : 0);
        }

        internal static (bool Alive, bool Perturb, bool ExactSeededFirstPassViable, ulong StrictNonlinearMask,
            int[] Starts, int[] Axes, int[] X, (int Cell, int Weight)[][]? MultiBaseWitnesses, Func<int[], bool>? Accept)
            ProbeStrictNonlinearJointWindowForTest(LiveState.PrimeLane lane, int seed, long cutTurn, int slotIndex = 0)
        {
            var (_, _, parent) = lane.SelectFeasibleParentEntry(cutTurn);
            int widthIdx = (int)(((cutTurn / 6) + cutTurn) & 3);
            bool perturb = (((cutTurn / 12) + cutTurn) & 1) == 1;
            var job = new PlannedJointJob(
                SourceKind: 1,
                Target: -1,
                P: lane.P,
                ParentRank: lane.Rank,
                WidthIdx: widthIdx,
                Perturb: perturb,
                UseQuotient: true,
                Exploratory: false,
                BlockRecruit: false,
                MultiBlockRecruit: false,
                CutTurn: cutTurn,
                Parent: parent,
                PrimeLane: lane,
                Seed: seed);
            JointProgress state = default;
            bool alive = TryPrepareJointJob(job, slotIndex, ref state, out var win);
            return (alive, perturb, state.ExactSeededFirstPassViable, state.StrictNonlinearMask,
                alive ? win.Starts : [], alive ? win.Axes : [], alive ? win.X : [], state.MultiBaseWitnesses,
                alive ? win.Accept : null);
        }

        internal static int[] PreserveStrictHelperAxesOnExchange(
            ReadOnlySpan<int> prevIds,
            ReadOnlySpan<int> prevAxes,
            ReadOnlySpan<int> nextIds,
            int[] candidateAxes,
            ulong strictNonlinearMask)
        {
            if (strictNonlinearMask == 0)
                return candidateAxes;
            for (int i = 0; i < nextIds.Length; i++)
            {
                int prevIdx = prevIds.IndexOf(nextIds[i]);
                if (prevIdx >= 0 && prevIdx < prevAxes.Length)
                    candidateAxes[i] = prevAxes[prevIdx];
            }
            return candidateAxes;
        }

        internal static bool SameParentFactors(int[] x, byte[] parent)
        {
            if (x.Length != parent.Length)
                return false;
            for (int i = 0; i < x.Length; i++)
                if (x[i] != parent[i])
                    return false;
            return true;
        }

        // Try a coupled update first on selected turns. On failure, the one-product
        // escape uses the same RNG and inserts its product into the repair window.
        private static bool TryEscapeWindow(LiveState.PrimeLane lane, int p, int[] ids, Random rng, bool multi,
            bool strict, ref JointProgress state, ref int[] x, ref int[] starts, ref int[] axes)
        {
            if (multi)
            {
                state.MultiNonlinearTried = true;
                if (LiveState.TryMultiProductNonlinearRepair(x, p, lane.BasisInv, [], rng,
                    out int[] multiNlX, out ulong nonlinearMask, out int[] helperIds, out int[] helperAxes,
                    out int beforeHelperCleared, out int witCleared, out bool stillObs,
                    out var baseWits, out var nlOutcome, out var nlCov, out bool enforcedSingleLeg,
                    strictSingleLegHelpers: strict, allowPartialCover: true, trace: state.Shortlist, targetCoupled: true))
                {
                    x = multiNlX;
                    state.WitnessEscaped = true;
                    state.MultiNonlinearApplied = true;
                    state.StrictNonlinearMask = enforcedSingleLeg ? nonlinearMask : 0;
                    state.MultiNonlinearStrictCovered = nlOutcome == LiveState.NonlinearRepairOutcome.StrictFullCover;
                    state.MultiNonlinearStillObstructed = stillObs;
                    state.MultiCoverage = nlCov;
                    state.MultiWitnessesBeforeHelper = beforeHelperCleared;
                    state.MultiWitnessesCleared = witCleared;
                    state.MultiBaseWitnesses = baseWits;
                    if (helperIds.Length > 0)
                    {
                        starts = Array.ConvertAll(helperIds, static t => t * Width);
                        axes = helperAxes.Length == helperIds.Length
                            ? helperAxes
                            : LiveState.SelectBlockAwareJointAxes(x, p, helperIds, null, rng);
                    }
                    return true;
                }
            }
            if (!LiveState.TryApplyWitnessCoupledEscape(x, p, lane.BasisInv, [], rng, out var escaped, out int product))
                return false;
            x = escaped;
            state.WitnessEscaped = true;
            if (!ids.Contains(product) && ids.Length > 0)
            {
                ids[^1] = product;
                starts[^1] = product * Width;
                axes = LiveState.SelectBlockAwareJointAxes(x, p, ids, null, rng);
            }
            return true;
        }

        internal static Func<int[], bool> BuildWindowGuardForTest(int[] x, int p, LiveState.PrimeLane lane, int minCrossRankGuard = 0) =>
            BuildWindowGuard(x, p, lane, minCrossRankGuard);

        private static Func<int[], bool> BuildWindowGuard(int[] x, int p, LiveState.PrimeLane lane, int minCrossRankGuard = 0)
        {
            var basis = lane.BasisInv;
            int enforcedMinCf = minCrossRankGuard > 0 && LiveState.MinCrossFlatteningRank(x, p) >= minCrossRankGuard
                ? minCrossRankGuard
                : 0;
            LiveState.Evaluate216FastGate(x, p, basis, out int parentDef, out int parentSpanDef);
            if (parentDef == 0 && parentSpanDef == 0)
            {
                var parent = LiveState.Evaluate216(x, p, basis);
                int capPaired = parent.PairedDeficientBlocks, capRankSum = parent.LocalRankSumDeficientBlocks;
                return y =>
                {
                    if (!LiveState.FullFeasible(y, p))
                        return false;
                    if (enforcedMinCf > 0 && LiveState.MinCrossFlatteningRank(y, p) < enforcedMinCf)
                        return false;
                    LiveState.Evaluate216FastGate(y, p, basis, out int deficient, out int span);
                    if (deficient != 0 || span != 0)
                        return false;
                    if (capPaired > 8)
                        return true;
                    var next = LiveState.Evaluate216(y, p, basis);
                    return next.PairedDeficientBlocks <= capPaired && next.LocalRankSumDeficientBlocks <= capRankSum;
                };
            }
            if (parentDef >= lane.FeasibleDeficientBlocks)
            {
                return enforcedMinCf > 0
                    ? y => LiveState.FullFeasible(y, p) && LiveState.MinCrossFlatteningRank(y, p) >= enforcedMinCf
                    : y => LiveState.FullFeasible(y, p);
            }
            return y =>
            {
                if (!LiveState.FullFeasible(y, p))
                    return false;
                if (enforcedMinCf > 0 && LiveState.MinCrossFlatteningRank(y, p) < enforcedMinCf)
                    return false;
                LiveState.Evaluate216FastGate(y, p, basis, out int deficient, out _);
                return deficient <= parentDef;
            };
        }
    }
}
