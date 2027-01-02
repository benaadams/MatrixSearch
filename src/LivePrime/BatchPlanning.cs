internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private sealed record PrimeSlotPlan(
            PrimeLane Lane,
            int[] BaseFactors,
            int[] AnchorFactors,
            int[] BaselineSupport,
            int[] BasisInv,
            int Axis,
            int StepSeed,
            long Visit,
            bool Burst,
            bool FinishBurst,
            bool FreshReseed,
            long NextReseeds,
            bool UseAnchor,
            bool PerturbAnchor,
            bool AnchorKnownFeasible,
            bool CleanGuard,
            bool FloorGuard,
            int FloorGuardMinRank,
            bool AtCrossFloor,
            int CrossFloorTargetMinRank,
            bool IsContinuation,
            long ExpectedGeneration,
            long ExpectedExternalGeneration);

        private sealed record PrimeBatchPlan(
            int Rank,
            int Seed,
            int Trials,
            long ExpectedPrimeDispatches,
            long NextPrimeDispatches,
            PrimeSlotPlan[] Slots);

        private sealed record PreparedPrimeBatch(
            PrimeBatchPlan Plan,
            int[][] Inputs,
            ModePrepared[] Preps,
            int TotalOff,
            int TotalTerms);

        internal static readonly bool DisablePrimeFloorGuard =
            Environment.GetEnvironmentVariable("MATRIX_DISABLE_FLOOR_GUARD") == "1";

        private readonly Queue<(PrimeBatchPlan Plan, Task<PreparedPrimeBatch> Work)>[] stagedPrime = [new(), new()];
        private readonly PrimeBatchPlan?[] launchingPrime = new PrimeBatchPlan?[2];
        // The index of the prime engine among Engines.
        private const int PrimeEngine = 7;
        private const int LowerPrimePendingLimit = 3;
        private readonly HashSet<PrimeLane> lastPlannedPrimeLanes = [];
        private readonly List<int> lastPlannedPrimeIndices = new(16);
        private readonly HashSet<PrimeLane> cleanAnchoredInSession = [];
        private readonly HashSet<PrimeLane> floorAnchoredInSession = [];
        private PrimeLane[][]? cachedLowerPrimeLanes;
        private int cachedPrimeLaneCount = -1;

        private void EnsurePrimeLaneIndex()
        {
            int n = PrimeLanes.Count;
            if (cachedLowerPrimeLanes != null && cachedPrimeLaneCount == n &&
                (n == 0 || (PrimeLanes[0].CachedLaneIndex == 0 && PrimeLanes[n - 1].CachedLaneIndex == n - 1)))
            {
                return;
            }
            var buckets = new List<PrimeLane>[7];
            for (int r = 0; r < 7; r++)
                buckets[r] = new List<PrimeLane>(40);
            for (int i = 0; i < n; i++)
            {
                var lane = PrimeLanes[i];
                lane.CachedLaneIndex = i;
                if (lane.Rank is >= 40 and <= 46)
                    buckets[lane.Rank - 40].Add(lane);
            }
            var built = new PrimeLane[7][];
            for (int r = 0; r < 7; r++)
                built[r] = [.. buckets[r]];
            cachedLowerPrimeLanes = built;
            cachedPrimeLaneCount = n;
        }

        private PrimeBatchPlan PlanPrimeJobsReadOnly(int rank, int seed, int batchCount, int trials, int slot = -1)
        {
            EnsurePrimeLaneIndex();
            int totalLanes = PrimeLanes.Count;
            int maxLowerRank = Math.Min(rank, 46);
            int available = 0;
            if (Skip47)
            {
                EnsurePrimeSessionBaselines();
                var lower = cachedLowerPrimeLanes!;
                for (int rIdx = 0; rIdx <= maxLowerRank - 40; rIdx++)
                    available += lower[rIdx].Length;
            }
            else
            {
                available = totalLanes;
            }
            int count = Math.Clamp(batchCount, 1, Math.Max(1, available));
            HashSet<PrimeLane>? picked = !Skip47 && count > 1 ? new(count) : null;
            Span<bool> pickedMask = Skip47 && totalLanes <= 512 ? stackalloc bool[totalLanes] : (Skip47 ? new bool[totalLanes] : default);
            Span<bool> inFlightMask = Skip47 && totalLanes <= 512 ? stackalloc bool[totalLanes] : (Skip47 ? new bool[totalLanes] : default);
            Span<int> stagedVisits = totalLanes <= 512 ? stackalloc int[totalLanes] : new int[totalLanes];
            Span<int> stagedBursts = totalLanes <= 512 ? stackalloc int[totalLanes] : new int[totalLanes];
            pickedMask.Clear();
            inFlightMask.Clear();
            stagedVisits.Clear();
            stagedBursts.Clear();

            var slots = new PrimeSlotPlan[count];
            long startDispatches = PrimeDispatches;
            Span<int> simRankOffsets = stackalloc int[8];
            simRankOffsets.Clear();
            Span<int> issued = stackalloc int[8];
            issued.Clear();
            bool hasSlotPipeline = (uint)slot < 2 &&
                (pendingPrime[slot].Count > 0 || stagedPrime[slot].Count > 0 || launchingPrime[slot] != null);

            if ((uint)slot < 2 && stagedPrime[slot].Count > 0)
            {
                foreach (var st in stagedPrime[slot])
                {
                    foreach (var sl in st.Plan.Slots)
                    {
                        int idx = sl.Lane.CachedLaneIndex;
                        if ((uint)idx < (uint)totalLanes)
                        {
                            stagedVisits[idx]++;
                            if (sl.Burst)
                                stagedBursts[idx]++;
                        }
                    }
                }
            }

            if (Skip47)
            {
                if (hasSlotPipeline)
                {
                    foreach (var pend in pendingPrime[slot])
                    {
                        foreach (var sl in pend.Batch.Plan.Slots)
                        {
                            int idx = sl.Lane.CachedLaneIndex;
                            if ((uint)idx < (uint)totalLanes)
                                inFlightMask[idx] = true;
                            if (sl.Lane.Rank is >= 40 and <= 46)
                                issued[sl.Lane.Rank - 40]++;
                        }
                    }
                    if (launchingPrime[slot] is { } launching)
                    {
                        foreach (var sl in launching.Slots)
                        {
                            int idx = sl.Lane.CachedLaneIndex;
                            if ((uint)idx < (uint)totalLanes)
                                inFlightMask[idx] = true;
                            if (sl.Lane.Rank is >= 40 and <= 46)
                                issued[sl.Lane.Rank - 40]++;
                        }
                    }
                    issued.CopyTo(simRankOffsets);
                    foreach (var st in stagedPrime[slot])
                    {
                        startDispatches = st.Plan.NextPrimeDispatches;
                        foreach (var sl in st.Plan.Slots)
                        {
                            int idx = sl.Lane.CachedLaneIndex;
                            if ((uint)idx < (uint)totalLanes)
                                inFlightMask[idx] = true;
                            if (sl.Lane.Rank is >= 40 and <= 46)
                                simRankOffsets[sl.Lane.Rank - 40]++;
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < lastPlannedPrimeIndices.Count; i++)
                    {
                        int idx = lastPlannedPrimeIndices[i];
                        if ((uint)idx < (uint)totalLanes)
                            inFlightMask[idx] = true;
                    }
                }
            }

            HashSet<PrimeLane>? excludeInFlight = null;
            if (!Skip47)
            {
                excludeInFlight = lastPlannedPrimeLanes;
                if (hasSlotPipeline)
                {
                    excludeInFlight = new HashSet<PrimeLane>(64);
                    foreach (var pend in pendingPrime[slot])
                        foreach (var sl in pend.Batch.Plan.Slots)
                            excludeInFlight.Add(sl.Lane);
                    if (launchingPrime[slot] is { } launching)
                        foreach (var sl in launching.Slots)
                            excludeInFlight.Add(sl.Lane);
                    foreach (var st in stagedPrime[slot])
                    {
                        startDispatches = st.Plan.NextPrimeDispatches;
                        foreach (var sl in st.Plan.Slots)
                            excludeInFlight.Add(sl.Lane);
                    }
                }
            }

            Span<long> baseRankSessionVisits = stackalloc long[7];
            baseRankSessionVisits.Clear();
            if (Skip47)
            {
                var lower = cachedLowerPrimeLanes!;
                for (int rIdx = 0; rIdx < 7; rIdx++)
                {
                    var arr = lower[rIdx];
                    long sum = 0;
                    for (int i = 0; i < arr.Length; i++)
                        sum += arr[i].SessionPrimeVisits;
                    baseRankSessionVisits[rIdx] = sum;
                }
            }

            long simDispatches = startDispatches;
            Span<int> wave = stackalloc int[8];
            wave.Clear();

            for (int s = 0; s < count; s++)
            {
                int stepSeed = s == 0 ? seed : unchecked(seed + s * 1000000007) & int.MaxValue;
                PrimeLane lane;
                bool laneInFlight = false;
                if (Skip47)
                {
                    lane = ChooseLowerPrimeFast(rank, pickedMask, inFlightMask, baseRankSessionVisits,
                        ref simDispatches, simRankOffsets, wave, issued, stagedVisits, stagedBursts,
                        hasSlotPipeline ? inFlightMask : default);
                    int lIdx = lane.CachedLaneIndex;
                    if ((uint)lIdx < (uint)totalLanes)
                    {
                        pickedMask[lIdx] = true;
                        laneInFlight = inFlightMask[lIdx];
                    }
                }
                else
                {
                    lane = ChoosePrimeAt(rank, picked, ref simDispatches, excludeInFlight, simRankOffsets, wave, issued,
                        stagedVisits, stagedBursts, hasSlotPipeline);
                    picked?.Add(lane);
                }
                int r = lane.Rank;
                int laneIdx = lane.CachedLaneIndex;
                int stVis = (uint)laneIdx < (uint)stagedVisits.Length ? stagedVisits[laneIdx] : 0;
                int stBurst = (uint)laneIdx < (uint)stagedBursts.Length ? stagedBursts[laneIdx] : 0;
                if ((uint)laneIdx < (uint)stagedVisits.Length)
                    stagedVisits[laneIdx]++;
                int remBurst = Math.Max(0, lane.PendingBurst - stBurst);
                long visit = lane.Visits + stVis;
                bool burst = remBurst > 0;
                bool finishBurst = remBurst == 1;
                if (burst && (uint)laneIdx < (uint)stagedBursts.Length)
                    stagedBursts[laneIdx]++;
                int axis = (int)((visit + visit / 6 + (laneInFlight ? (s & 1) + 1 : 0)) % 3);
                int[] anchor = lane.Current;
                bool anchorKnownFeasible = false;
                bool fresh = false, useAnchor = false, perturb = false, cleanGuard = false, floorGuard = false, atCrossFloor = false;
                int floorGuardMinRank = 0, crossFloorTargetMinRank = 0;
                long nextReseeds = lane.Reseeds;

                if (!burst)
                {
                    long cycle = visit / 6;
                    bool cleanAboveCeil = lane.HasActiveProtectedClean && lane.CleanBestErrors > BlockErrorCeiling(r);
                    bool feasibleAtCrossFloor = lane.FeasibleBest.Length == r * Width &&
                        lane.FeasibleCrossFloor > 0 &&
                        lane.FeasibleErrors <= lane.FeasibleCrossFloor + 2;
                    switch (cycle % 8)
                    {
                        case 1 or 3 when !DisablePrimeFloorGuard && feasibleAtCrossFloor && lane.HasActiveFloorEscape:
                            if (visit % 3 == 0 || floorAnchoredInSession.Contains(lane))
                            {
                                anchor = lane.FloorBest;
                                anchorKnownFeasible = true;
                                floorGuard = true;
                                floorGuardMinRank = lane.FloorBestMinCrossRank;
                            }
                            else
                            {
                                anchor = lane.FeasibleBest;
                                anchorKnownFeasible = true;
                            }
                            break;
                        case 1 when DisablePrimeFloorGuard && feasibleAtCrossFloor && lane.HasActiveFloorEscape:
                            anchor = lane.FloorBest;
                            anchorKnownFeasible = true;
                            break;
                        case 1 when feasibleAtCrossFloor && lane.CrossBest.Length == r * Width && 64 - lane.CrossBestMinRank < lane.FeasibleCrossFloor:
                        case 2 or 3 when lane.CrossBest.Length == r * Width:
                            anchor = lane.CrossBest;
                            anchorKnownFeasible = true;
                            break;
                        case 4 when r <= 41 && cleanAboveCeil:
                        case 5 when cleanAboveCeil:
                        case 6 when lane.HasActiveProtectedClean:
                            if (visit % 3 == 0 || cleanAnchoredInSession.Contains(lane))
                            {
                                long cleanSlot = (cycle / 8) & 3;
                                bool useStruct = lane.HasActiveCleanStruct && cleanSlot == 2;
                                bool useCleanAlt = lane.HasActiveCleanAlt && cleanSlot == 3;
                                anchor = useStruct ? lane.CleanStructBest : useCleanAlt ? lane.CleanAlt : lane.CleanBest;
                                anchorKnownFeasible = true;
                                cleanGuard = true;
                            }
                            else if (lane.FeasibleBest.Length == r * Width)
                            {
                                anchor = lane.FeasibleBest;
                                anchorKnownFeasible = true;
                            }
                            else
                            {
                                anchor = lane.Best;
                            }
                            break;
                        case 4 when lane.RepairBest.Length == r * Width:
                            anchor = lane.RepairBest;
                            anchorKnownFeasible = true;
                            break;
                        case 5 or 6 when lane.BlockBest.Length == r * Width && !lane.BlockBest.AsSpan().SequenceEqual(lane.FeasibleBest):
                            anchor = lane.BlockBest;
                            anchorKnownFeasible = true;
                            break;
                        case 7 when lane.ParetoFrontier.Count > 0:
                            anchor = lane.ParetoFrontier[(int)((cycle / 8) % lane.ParetoFrontier.Count)].Factors;
                            anchorKnownFeasible = true;
                            break;
                        default:
                            if (lane.FeasibleBest.Length == r * Width)
                            {
                                anchor = lane.FeasibleBest;
                                anchorKnownFeasible = true;
                            }
                            else
                            {
                                anchor = lane.Best;
                            }
                            break;
                    }
                    fresh = !cleanGuard && !floorGuard && visit - Math.Max(lane.LastGain, lane.LastReseed) >= 48;
                    if (fresh)
                    {
                        nextReseeds = lane.Reseeds + 1;
                    }
                    else if (visit % 6 == 0 && (cleanGuard || floorGuard || visit - lane.LastReseed >= 12))
                    {
                        useAnchor = true;
                    }
                    if (!fresh && visit % 6 == 3 && (cleanGuard || floorGuard || visit - lane.LastReseed >= 12))
                    {
                        perturb = true;
                    }
                    // When a merit slot overlaps an in-flight batch on the same lane, anchor on the immutable
                    // champion rather than lane.Current so parallel fibre draws stay 100% free of stale continuations.
                    if (laneInFlight && !fresh && !useAnchor && !perturb)
                        useAnchor = true;
                    if (cleanGuard && (useAnchor || perturb))
                        cleanAnchoredInSession.Add(lane);
                    if (floorGuard)
                    {
                        if (useAnchor || perturb)
                            floorAnchoredInSession.Add(lane);
                    }
                    else
                    {
                        floorAnchoredInSession.Remove(lane);
                    }
                    atCrossFloor = feasibleAtCrossFloor && ReferenceEquals(anchor, lane.FeasibleBest);
                    if (atCrossFloor && perturb && !cleanGuard && !floorGuard && !lane.HasActiveFloorEscape &&
                        (cycle & 1) == 1 && lane.FeasibleErrors > 1)
                    {
                        crossFloorTargetMinRank = Math.Min(64,
                            Math.Max(64 - lane.FeasibleCrossFloor + 1, 64 - lane.FeasibleErrors + 1));
                    }
                }

                bool isContinuation = !burst && !fresh && !useAnchor && !perturb;
                slots[s] = new PrimeSlotPlan(
                    lane,
                    lane.Current,
                    anchor,
                    lane.BaselineSupport,
                    lane.BasisInv,
                    axis,
                    stepSeed,
                    visit,
                    burst,
                    finishBurst,
                    fresh,
                    nextReseeds,
                    useAnchor,
                    perturb,
                    anchorKnownFeasible && useAnchor && !perturb,
                    cleanGuard,
                    floorGuard,
                    floorGuardMinRank,
                    atCrossFloor,
                    crossFloorTargetMinRank,
                    isContinuation,
                    lane.CurrentGeneration,
                    lane.ExternalCurrentGeneration);
            }

            if (Skip47)
            {
                lastPlannedPrimeIndices.Clear();
                for (int s = 0; s < count; s++)
                    lastPlannedPrimeIndices.Add(slots[s].Lane.CachedLaneIndex);
            }
            else
            {
                lastPlannedPrimeLanes.Clear();
                for (int s = 0; s < count; s++)
                    lastPlannedPrimeLanes.Add(slots[s].Lane);
            }

            return new PrimeBatchPlan(rank, seed, trials, startDispatches, simDispatches, slots);
        }

        internal void SetInFlightLanesForTest(params PrimeLane[] lanes)
        {
            EnsurePrimeLaneIndex();
            lastPlannedPrimeIndices.Clear();
            lastPlannedPrimeLanes.Clear();
            foreach (var l in lanes)
            {
                if (l.CachedLaneIndex >= 0)
                    lastPlannedPrimeIndices.Add(l.CachedLaneIndex);
                lastPlannedPrimeLanes.Add(l);
            }
        }

        internal (PrimeLane Lane, bool UseAnchor, bool IsContinuation, int Axis)[] PlanPrimeSlotsForTest(
            int rank, int seed, int batchCount, int trials, int slot = -1, bool advanceVisits = false)
        {
            var plan = PlanPrimeJobsReadOnly(rank, seed, batchCount, trials, slot);
            if (advanceVisits)
            {
                PrimeDispatches = plan.NextPrimeDispatches;
                for (int i = 0; i < plan.Slots.Length; i++)
                    plan.Slots[i].Lane.Visits++;
            }
            var res = new (PrimeLane Lane, bool UseAnchor, bool IsContinuation, int Axis)[plan.Slots.Length];
            for (int i = 0; i < plan.Slots.Length; i++)
            {
                var sl = plan.Slots[i];
                res[i] = (sl.Lane, sl.UseAnchor, sl.IsContinuation, sl.Axis);
            }
            return res;
        }

        internal (int CrossFloorTargetMinRank, int[] PreparedInput) ProbePrimeCrossFloorSnapshotForTest(
            int rank, int seed, Action mutateLaneBeforePrepare)
        {
            var plan = PlanPrimeJobsReadOnly(rank, seed, batchCount: 1, trials: 64);
            mutateLaneBeforePrepare();
            var prepared = BuildPreparedPrimeBatch(plan);
            return (plan.Slots[0].CrossFloorTargetMinRank, prepared.Inputs[0]);
        }

        internal (bool FloorGuard, int MinCrossRankGuard, bool UseAnchor, bool PerturbAnchor, bool IsContinuation, int Axis, int[] Input)
            ProbePrimeFloorGuardStepForTest(int rank, int seed)
        {
            var plan = PlanPrimeJobsReadOnly(rank, seed, batchCount: 1, trials: 64);
            var prepared = BuildPreparedPrimeBatch(plan);
            var sl = plan.Slots[0];
            PrimeDispatches = plan.NextPrimeDispatches;
            sl.Lane.Visits++;
            return (sl.FloorGuard, prepared.Preps[0].MinCrossRankGuard, sl.UseAnchor, sl.PerturbAnchor,
                sl.IsContinuation, sl.Axis, prepared.Inputs[0]);
        }

        private static PreparedPrimeBatch BuildPreparedPrimeBatch(PrimeBatchPlan plan)
        {
            var slots = plan.Slots;
            int count = slots.Length, trials = plan.Trials;
            var inputs = new int[count][];
            var preps = new ModePrepared[count];

            void BuildSlot(int s)
            {
                var sl = slots[s];
                int r = sl.Lane.Rank, p = sl.Lane.P;
                int[] x = sl.BaseFactors;
                bool knownFeasible = false;
                int minCrossRankGuard = !sl.Burst && sl.FloorGuard ? sl.FloorGuardMinRank : 0;
                if (!sl.Burst)
                {
                    if (sl.FreshReseed)
                    {
                        x = TraceStart(r, p, new Random(sl.StepSeed), sl.NextReseeds % 4 != 0);
                        minCrossRankGuard = 0;
                    }
                    else if (sl.UseAnchor)
                    {
                        x = sl.AnchorFactors;
                        knownFeasible = sl.AnchorKnownFeasible;
                    }
                    if (sl.PerturbAnchor)
                    {
                        if (sl.CleanGuard || sl.FloorGuard)
                        {
                            // Keep PrimeBatchStep staging non-blocking; PostProcessModeSystemTop applies bounded
                            // zero-delta structure- or cross-rank-preserving GPU fibre plateau steps directly from CUDA top-k columns.
                            x = sl.AnchorFactors;
                            knownFeasible = true;
                        }
                        else
                        {
                            var rng = new Random(sl.StepSeed);
                            long cycle = sl.Visit / 6;
                            x = sl.AnchorFactors.ToArray();
                            int[]? resA = null;
                            bool floorLiftedOk = false;
                            if (sl.AtCrossFloor)
                            {
                                if (sl.CrossFloorTargetMinRank > 0 &&
                                    TryLiftCrossFlatteningFloor(sl.AnchorFactors, p, sl.CrossFloorTargetMinRank, rng,
                                        out int[] floorLifted, out _, out int liftedMinCf))
                                {
                                    x = floorLifted;
                                    knownFeasible = true;
                                    floorLiftedOk = true;
                                    minCrossRankGuard = DisablePrimeFloorGuard ? 0 : liftedMinCf;
                                }
                                else
                                {
                                    // Fallback: lift 1-2 rank-one 4x4 factors on (bLeg, cLeg) along unsolved target monomials.
                                    resA = FieldResidual(x, p);
                                    Span<int> missingTargets = stackalloc int[64];
                                    int missingCount = 0;
                                    for (int i = 0; i < 4; i++)
                                        for (int j = 0; j < 4; j++)
                                            for (int l = 0; l < 4; l++)
                                            {
                                                int tc = ((4 * i + j) << 8) | ((4 * j + l) << 4) | (4 * l + i);
                                                if (resA[tc] != 0)
                                                    missingTargets[missingCount++] = tc;
                                            }
                                    if (missingCount > 0)
                                    {
                                        int bLeg = (sl.Axis + 1) % 3, cLeg = (sl.Axis + 2) % 3;
                                        int shB = 8 - 4 * bLeg, shC = 8 - 4 * cLeg;
                                        int lifts = 1 + (int)(cycle & 1);
                                        for (int q = 0; q < lifts; q++)
                                        {
                                            int tc = missingTargets[rng.Next(missingCount)];
                                            int ib = (tc >> shB) & 15, ic = (tc >> shC) & 15;
                                            int t = FindCrossLiftProduct(x, r, bLeg, cLeg, ib, ic, rng);
                                            int offB = Width * t + 16 * bLeg, offC = Width * t + 16 * cLeg;
                                            if (x[offB + ib] == 0)
                                                x[offB + ib] = rng.Next(1, p);
                                            if (x[offC + ic] == 0)
                                                x[offC + ic] = rng.Next(1, p);
                                            int jb = (((ib >> 2) + 1 + rng.Next(3)) & 3) * 4 + (((ib & 3) + 1 + rng.Next(3)) & 3);
                                            int jc = (((ic >> 2) + 1 + rng.Next(3)) & 3) * 4 + (((ic & 3) + 1 + rng.Next(3)) & 3);
                                            if (x[offB + jb] == 0)
                                                x[offB + jb] = rng.Next(1, p);
                                            if (x[offC + jc] == 0)
                                                x[offC + jc] = rng.Next(1, p);
                                        }
                                    }
                                }
                            }
                            if (!floorLiftedOk)
                            {
                                if ((cycle & 1) == 0 && sl.BaselineSupport.Length > 0)
                                {
                                    resA ??= FieldResidual(x, p);
                                    var activeInh = sl.BaselineSupport.Where(u => resA[u] != 0).ToArray();
                                    if (activeInh.Length > 0)
                                    {
                                        int cell = activeInh[rng.Next(activeInh.Length)];
                                        int bLeg = (sl.Axis + 1) % 3, cLeg = (sl.Axis + 2) % 3;
                                        int ib = (cell >> (8 - 4 * bLeg)) & 15, ic = (cell >> (8 - 4 * cLeg)) & 15;
                                        int injectCount = 1 + (int)(cycle / 2 % 2);
                                        for (int q = 0; q < injectCount; q++)
                                        {
                                            int t = rng.Next(r);
                                            int pb = Width * t + 16 * bLeg + ib, pc = Width * t + 16 * cLeg + ic;
                                            if (x[pb] == 0)
                                                x[pb] = rng.Next(1, p);
                                            if (x[pc] == 0)
                                                x[pc] = rng.Next(1, p);
                                        }
                                    }
                                }
                                for (int j = 0; j < 1 + cycle % 3; j++)
                                {
                                    int i = rng.Next(x.Length);
                                    x[i] = (x[i] + rng.Next(1, p)) % p;
                                }
                                if (!HasProducts(x))
                                    x = sl.AnchorFactors;
                            }
                        }
                    }
                }
                inputs[s] = x;
                preps[s] = PrepareModeSystem(x, p, sl.Axis, sl.StepSeed, trials, knownFeasible, sl.CleanGuard, sl.BasisInv, minCrossRankGuard);
            }

            if (count == 1)
                BuildSlot(0);
            else
                Parallel.For(0, count, BuildSlot);

            int totalOff = 0, totalTerms = 0;
            for (int s = 0; s < count; s++)
            {
                totalOff += preps[s].Rank + 1;
                totalTerms += preps[s].Terms.Length;
            }
            return new PreparedPrimeBatch(plan, inputs, preps, totalOff, totalTerms);

            static int FindCrossLiftProduct(int[] factors, int rank, int bLeg, int cLeg, int ib, int ic, Random rng)
            {
                int start = rng.Next(rank);
                for (int k = 0; k < rank; k++)
                {
                    int t = (start + k) % rank;
                    int offB = Width * t + 16 * bLeg, offC = Width * t + 16 * cLeg;
                    if ((factors[offB + ib] != 0) ^ (factors[offC + ic] != 0))
                        return t;
                }
                return start;
            }
        }

        internal void StagePrimeBatch(int slot, int rank, int seed, int batchCount = 16, int trials = 2048, int maxDepth = 1)
        {
            if ((uint)slot >= 2 || stagedPrime[slot].Count >= maxDepth || PrimeLanes.Count == 0)
                return;
            var plan = PlanPrimeJobsReadOnly(rank, seed, batchCount, trials, slot);
            stagedPrime[slot].Enqueue((plan, Task.Run(() => BuildPreparedPrimeBatch(plan))));
        }

        internal (int[]? Hit, double Ms, double Reward) ConsumeOrRunPrimeBatch(int slot, int rank, int seed,
            int batchCount = 16, int trials = 2048, Action? beforeLaunch = null, int ceiling = 0)
        {
            CollectPrimeWorkers(finish: false, ceiling: ceiling);
            // Under --skip-47 all field dispatches use slot 1; keep a 3-deep lane-disjoint post-processing
            // pipeline so consecutive Prime rounds overlap CPU ProcessPrimeSlots with the next CUDA kernel.
            // Keep earned batch rewards parked in pendingPrimeReward until a normal return so a Lift I/O fault
            // never drops committed rewards before the caller can charge Allocation.
            if ((uint)slot < 2)
            {
                int maxPending = Skip47 ? LowerPrimePendingLimit : 1;
                var q = pendingPrime[slot];
                while (q.Count > 0 && (q.Peek().Work.IsCompleted || q.Count >= maxPending))
                {
                    var prior = q.Dequeue();
                    var (priorHit, _, _) = FinishPrimeBatch(prior, ceiling: ceiling);
                    if (priorHit is not null)
                        return (priorHit, 0, ClaimPendingPrimeReward());
                }
            }
            if (TakeWorkerProof(ceiling) is { } workerHit)
                return (workerHit, 0, ClaimPendingPrimeReward());
            while ((uint)slot < 2 && stagedPrime[slot].TryDequeue(out var staged))
            {
                long waitStart = System.Diagnostics.Stopwatch.GetTimestamp();
                var prepared = staged.Work.GetAwaiter().GetResult();
                PrimePrepWaitMs += System.Diagnostics.Stopwatch.GetElapsedTime(waitStart).TotalMilliseconds;
                Phases.Add(PrimeEngine, Phases.Stage, waitStart);
                if (prepared.Plan.Rank == rank && prepared.Plan.Trials == trials)
                {
                    if (DrainUncommittedBurstPredecessors(slot, prepared.Plan.Slots, ceiling) is { } predHit)
                        return (predHit, 0, ClaimPendingPrimeReward());
                    long refreshStart = System.Diagnostics.Stopwatch.GetTimestamp();
                    prepared = ValidateOrRefreshPrefetchedContinuations(prepared);
                    PrimePrepWaitMs += System.Diagnostics.Stopwatch.GetElapsedTime(refreshStart).TotalMilliseconds;
                    Phases.Add(PrimeEngine, Phases.Rebuild, refreshStart);
                    return Launch(prepared);
                }
            }
            if ((uint)slot < 2 && pendingPrime[slot].Count > 0 && AllEligibleLanesAreUncommittedBursts(slot, rank))
            {
                var prior = pendingPrime[slot].Dequeue();
                var (priorHit, _, _) = FinishPrimeBatch(prior, ceiling: ceiling);
                if (priorHit is not null)
                    return (priorHit, 0, ClaimPendingPrimeReward());
            }
            long syncStart = System.Diagnostics.Stopwatch.GetTimestamp();
            var syncPlan = PlanPrimeJobsReadOnly(rank, seed, batchCount, trials, slot);
            if ((uint)slot < 2 && DrainUncommittedBurstPredecessors(slot, syncPlan.Slots, ceiling) is { } syncPredHit)
                return (syncPredHit, 0, ClaimPendingPrimeReward());
            var syncPrepared = BuildPreparedPrimeBatch(syncPlan);
            syncPrepared = ValidateOrRefreshPrefetchedContinuations(syncPrepared);
            PrimePrepWaitMs += System.Diagnostics.Stopwatch.GetElapsedTime(syncStart).TotalMilliseconds;
            Phases.Add(PrimeEngine, Phases.Rebuild, syncStart);
            return Launch(syncPrepared);

            (int[]? Hit, double Ms, double Reward) Launch(PreparedPrimeBatch prepared)
            {
                if ((uint)slot >= 2)
                    return Defer(LaunchPrimeBatch(prepared, beforeLaunch));
                launchingPrime[slot] = prepared.Plan;
                try
                {
                    return Defer(LaunchPrimeBatch(prepared, beforeLaunch));
                }
                finally
                {
                    launchingPrime[slot] = null;
                }
            }

            (int[]? Hit, double Ms, double Reward) Defer(PrimePending launched)
            {
                if ((uint)slot >= 2)
                {
                    // Without a slot to remember it, the batch finishes now.
                    launched.Work.GetAwaiter().GetResult();
                    var (own, ms, _) = FinishPrimeBatch(launched, ceiling: ceiling);
                    return (own, ms, ClaimPendingPrimeReward());
                }
                pendingPrime[slot].Enqueue(launched);
                return (null, launched.BatchMs, ClaimPendingPrimeReward());
            }
        }

        // Commit every batch still waiting for the scheduler. Verified proofs persist in
        // PendingWorkerHits with P = 0, and earned rewards accumulate into pendingPrimeReward.
        private double pendingPrimeReward;

        private int[]? DrainUncommittedBurstPredecessors(int slot, ReadOnlySpan<PrimeSlotPlan> nextSlots, int ceiling = 0)
        {
            if ((uint)slot >= 2 || pendingPrime[slot].Count == 0)
                return null;
            var q = pendingPrime[slot];
            while (q.Count > 0 && BatchTouchesPendingBurstLane(q.Peek().Batch.Plan.Slots, nextSlots))
            {
                var prior = q.Dequeue();
                var (priorHit, _, _) = FinishPrimeBatch(prior, ceiling: ceiling);
                if (priorHit is not null)
                    return priorHit;
            }
            // If an uncommitted burst predecessor sits behind an older batch in FIFO order, drain up through it.
            while (q.Count > 0)
            {
                bool anyRemainingMatch = false;
                foreach (var pend in q)
                {
                    if (BatchTouchesPendingBurstLane(pend.Batch.Plan.Slots, nextSlots))
                    {
                        anyRemainingMatch = true;
                        break;
                    }
                }
                if (!anyRemainingMatch)
                    break;
                var prior = q.Dequeue();
                var (priorHit, _, _) = FinishPrimeBatch(prior, ceiling: ceiling);
                if (priorHit is not null)
                    return priorHit;
            }
            return null;

            static bool BatchTouchesPendingBurstLane(ReadOnlySpan<PrimeSlotPlan> pendingSlots, ReadOnlySpan<PrimeSlotPlan> upcoming)
            {
                for (int i = 0; i < upcoming.Length; i++)
                {
                    var lane = upcoming[i].Lane;
                    if (!upcoming[i].Burst && lane.PendingBurst <= 0)
                        continue;
                    for (int j = 0; j < pendingSlots.Length; j++)
                        if (ReferenceEquals(pendingSlots[j].Lane, lane))
                            return true;
                }
                return false;
            }
        }

        private bool AllEligibleLanesAreUncommittedBursts(int slot, int maxRank)
        {
            if ((uint)slot >= 2 || pendingPrime[slot].Count == 0 || PrimeLanes.Count == 0)
                return false;
            for (int i = 0; i < PrimeLanes.Count; i++)
            {
                var lane = PrimeLanes[i];
                if (Skip47 ? lane.Rank > Math.Min(maxRank, 46) || lane.Rank < 40 : (lane.Rank > maxRank || (maxRank - lane.Rank) % 2 != 0))
                    continue;
                if (lane.PendingBurst <= 0)
                    return false;
                bool inPending = false;
                foreach (var pend in pendingPrime[slot])
                {
                    foreach (var sl in pend.Batch.Plan.Slots)
                    {
                        if (ReferenceEquals(sl.Lane, lane))
                        {
                            inPending = true;
                            break;
                        }
                    }
                    if (inPending)
                        break;
                }
                if (!inPending)
                    return false;
            }
            return true;
        }

        private void FinishPendingPrime(int ceiling)
        {
            List<Exception>? batchErrors = null;
            for (int slot = 0; slot < 2; slot++)
            {
                while (pendingPrime[slot].TryDequeue(out var pending))
                {
                    try
                    {
                        _ = FinishPrimeBatch(pending, retainAllInQueue: true, ceiling: ceiling);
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

        private static bool PrimeInputIsStale(PrimeSlotPlan sl, int[] input, out bool burstChanged)
        {
            bool liveBurst = sl.Lane.PendingBurst > 0;
            burstChanged = sl.Burst != liveBurst || sl.FinishBurst != (sl.Lane.PendingBurst == 1);
            return burstChanged || (sl.IsContinuation || sl.Burst) &&
                (sl.Lane.CurrentGeneration != sl.ExpectedGeneration || !ReferenceEquals(input, sl.Lane.Current));
        }

        private PreparedPrimeBatch ValidateOrRefreshPrefetchedContinuations(PreparedPrimeBatch prepared)
        {
            var slots = prepared.Plan.Slots;
            bool anyStale = false;
            for (int s = 0; s < slots.Length; s++)
            {
                var sl = slots[s];
                if (!PrimeInputIsStale(sl, prepared.Inputs[s], out bool burstChanged))
                    continue;
                bool liveBurst = sl.Lane.PendingBurst > 0;
                bool liveFinishBurst = liveBurst && sl.Lane.PendingBurst == 1;

                bool nextContinuation = !liveBurst && !sl.FreshReseed && !sl.UseAnchor && !sl.PerturbAnchor;
                if (burstChanged)
                {
                    sl = sl with
                    {
                        BaseFactors = sl.Lane.Current,
                        Burst = liveBurst,
                        FinishBurst = liveFinishBurst,
                        IsContinuation = nextContinuation,
                        ExpectedGeneration = sl.Lane.CurrentGeneration,
                        ExpectedExternalGeneration = sl.Lane.ExternalCurrentGeneration,
                    };
                    slots[s] = sl;
                }
                if (liveBurst || nextContinuation)
                {
                    if (!burstChanged)
                    {
                        sl = sl with
                        {
                            ExpectedGeneration = sl.Lane.CurrentGeneration,
                            ExpectedExternalGeneration = sl.Lane.ExternalCurrentGeneration,
                        };
                        slots[s] = sl;
                    }
                    int[] freshX = sl.Lane.Current;
                    prepared.Inputs[s] = freshX;
                    prepared.Preps[s] = PrepareModeSystem(freshX, sl.Lane.P, sl.Axis, sl.StepSeed,
                        prepared.Plan.Trials, inputKnownFeasible: false, !liveBurst && sl.CleanGuard, sl.Lane.BasisInv,
                        !liveBurst && sl.FloorGuard ? sl.FloorGuardMinRank : 0);
                }
                PrimeStalePrefetchRebuilt++;
                anyStale = true;
            }
            if (!anyStale)
                return prepared;
            int totalOff = 0, totalTerms = 0;
            for (int s = 0; s < slots.Length; s++)
            {
                totalOff += prepared.Preps[s].Rank + 1;
                totalTerms += prepared.Preps[s].Terms.Length;
            }
            return prepared with { TotalOff = totalOff, TotalTerms = totalTerms };
        }

        internal (PrimeLane Lane, bool Burst, bool FinishBurst, long Visit, int[] Input)[]
            DequeueAndValidateStagedPrimeForTest(int slot, bool drainUncommittedBurstPredecessors = false)
        {
            var staged = stagedPrime[slot].Dequeue();
            var prepared = staged.Work.GetAwaiter().GetResult();
            if (drainUncommittedBurstPredecessors)
                _ = DrainUncommittedBurstPredecessors(slot, prepared.Plan.Slots);
            prepared = ValidateOrRefreshPrefetchedContinuations(prepared);
            var slots = prepared.Plan.Slots;
            var res = new (PrimeLane Lane, bool Burst, bool FinishBurst, long Visit, int[] Input)[slots.Length];
            for (int i = 0; i < slots.Length; i++)
            {
                var sl = slots[i];
                res[i] = (sl.Lane, sl.Burst, sl.FinishBurst, sl.Visit, prepared.Inputs[i]);
            }
            return res;
        }

        internal void EnqueueUncommittedStagedPrimeForTest(int slot, (PrimeLane Lane, int[] OutputY, int Errors)[] outputs, Task work)
        {
            var staged = stagedPrime[slot].Dequeue();
            var prepared = staged.Work.GetAwaiter().GetResult();
            for (int s = 0; s < prepared.Plan.Slots.Length; s++)
            {
                var sl = prepared.Plan.Slots[s];
                sl.Lane.Visits++;
                if (sl.Burst && sl.Lane.PendingBurst > 0)
                    sl.Lane.PendingBurst--;
            }
            var buf = RentPrimeBuffers();
            var pending = new PrimePending(prepared, buf, batchMs: 1.0f)
            {
                Results = outputs.Select(o =>
                    (o.OutputY, (int[]?)null, o.Errors, 0, false, false, (int[]?)null, (int?)null, 0, (SubproblemSummary?)null, (PrecomputedCleanInfo?)null)).ToArray(),
                Work = work,
            };
            pendingPrime[slot].Enqueue(pending);
        }
    }
}
