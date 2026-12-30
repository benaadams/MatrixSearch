internal static partial class RankGpu
{
    sealed partial class LiveDefect
    {
        private readonly record struct PlannedJointJob(
            int SourceKind, // 0 = Target, 1 = PrimeLane, 2 = Pool
            int Target,
            int P,
            int ParentRank,
            int WidthIdx,
            bool Perturb,
            bool UseQuotient,
            bool Exploratory,
            bool BlockRecruit,
            bool MultiBlockRecruit,
            long CutTurn,
            Entry Parent,
            LiveState.PrimeLane? PrimeLane,
            int Seed)
        {
            internal int[]? WidthAnchor { get; } = PrimeLane?.FeasibleBest;
        }

        private (int RequestedCount, PlannedJointJob[] Jobs) PlanJointJobsReadOnly(
            int rank, int seed, int batchSize, IReadOnlyList<LiveState.PrimeLane>? feasibleLanes, int slotBias = 0,
            long triedAdvance = 0, long primeAdvance = 0, long poolAdvance = 0, long target47Advance = 0,
            HashSet<LiveState.PrimeLane>? reservedLanes = null)
        {
            int count = Math.Clamp(batchSize, 1, 8);
            var pickedLanes = (count > 1 || reservedLanes is { Count: > 0 }) && feasibleLanes != null
                ? (reservedLanes != null ? new HashSet<LiveState.PrimeLane>(reservedLanes) : new HashSet<LiveState.PrimeLane>(count))
                : null;
            var pickedTargets = count > 1 ? new HashSet<int>(count) : null;
            var jobs = new List<PlannedJointJob>(count);

            long simTried = JointTried + slotBias * 4 + triedAdvance;
            long sim47 = Joint47 + target47Advance;
            long simPrime = JointPrimeSelected + (LowerRankRotation ? 0 : slotBias) + primeAdvance;
            long simPoolTurn = JointPoolTurn + slotBias + poolAdvance;

            for (int s = 0; s < count; s++)
            {
                int itemSeed = s == 0 ? seed : unchecked(seed + s * 1000000007) & int.MaxValue;
                var rng = new Random(itemSeed);
                int sourceKind, target = -1, p = 7, parentRank = rank, widthIdx;
                bool perturb, useQuotient, exploratory = false, blockRecruit = false, multiBlockRecruit = false;
                long slotTurn = simTried++, cutTurn;
                long srcMod = slotTurn & 3;
                long src8 = slotTurn & 7;
                long src16 = slotTurn & 15;
                Entry parent;
                LiveState.PrimeLane? primeLane = null;
                // Reallocate live Rank-47 joint share when feasibleLanes are present:
                // Targets 6.25% (1/16, down from 50%), PrimeLanes 68.75% (11/16), Pool 25% (4/16);
                // below R47: PrimeLanes 87.5% (7/8) in --skip-47 LowerRankRotation (avoiding R46-only pool waste), 75% otherwise.
                bool pickTarget = !LowerRankRotation && rank == 47 && Targets.Length > 0 &&
                    (feasibleLanes == null ? (srcMod & 1) == 0 : src16 == 0);
                bool pickPrime = feasibleLanes != null && !pickTarget &&
                    (rank == 47 ? src16 <= 11 : LowerRankRotation ? src8 != 7 : srcMod != 3);
                if (pickTarget)
                {
                    sourceKind = 0;
                    long visit = sim47++;
                    target = (int)(visit % Targets.Length);
                    if (pickedTargets != null && !pickedTargets.Add(target))
                        target = Enumerable.Range(0, Targets.Length).FirstOrDefault(t => pickedTargets.Add(t), target);
                    var lane = Targets[target];
                    parent = lane.Leader;
                    p = lane.P;
                    long lv = lane.Visits;
                    widthIdx = (int)(lv & 3);
                    perturb = ((lv >> 2) & 1) == 1;
                    useQuotient = ((lv + target) & 1) == 0;
                    cutTurn = lv + target;
                }
                else if (pickPrime)
                {
                    bool reserveTopFrontier = s <= 2 && (slotTurn & 3) == 1;
                    LiveState.PrimeLane? SelectLane(bool topOnly) => feasibleLanes!
                        .Where(l => (pickedLanes == null || !pickedLanes.Contains(l)) &&
                            l.Rank <= rank && (rank - l.Rank) % 2 == 0 &&
                            l.FeasibleBest.Length == l.Rank * Width &&
                            (!topOnly || l.IsPriorityFrontier || l.FeasibleErrors <= 20 ||
                             (l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient == 0 && l.BlockBestErrors is > 0 and <= 72)) &&
                            (l.FeasibleErrors is > 0 and <= 44 ||
                             (l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient == 0 && l.BlockBestErrors is > 0 and <= 72)))
                        .MinBy(l => (l.JointVisits / l.FrontierWeight,
                            l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient == 0 ? 0 : 1,
                            l.BlockBest.Length == l.Rank * Width && l.BlockBestDeficient < l.FeasibleDeficientBlocks ? 0 : 1,
                            l.IsPriorityFrontier ? 0 : 1,
                            l.P == 13 ? 1 : 0,
                            l.FeasibleErrors + l.FeasibleCrossFloor));
                    if (LowerRankRotation)
                    {
                        primeLane = LiveState.LowerRepairLane(feasibleLanes!, simPrime, pickedLanes, sat: false);
                    }
                    else
                        primeLane = reserveTopFrontier ? (SelectLane(true) ?? SelectLane(false)) : SelectLane(false);
                    if (primeLane != null)
                    {
                        sourceKind = 1;
                        pickedLanes?.Add(primeLane);
                        long primeTurn = simPrime++;
                        long jv = primeLane.JointVisits;
                        parentRank = primeLane.Rank;
                        p = primeLane.P;
                        widthIdx = (int)(((jv / 6) + jv) & 3);
                        perturb = (((jv / 12) + jv) & 1) == 1;
                        useQuotient = true;
                        // Orthogonalize recruitment schedule against jv % 6 and use an independent
                        // RecruitParentCursor so all distinct champion slots receive recruitment.
                        bool wantRecruit = primeLane.NeedsBlockOrSpanRecruit &&
                            (primeLane.StagnantJointStreak >= 12
                                ? ((jv + primeTurn) & 1) == 0
                                : (LowerRankRotation ? ((jv / 6) + jv) : primeTurn + jv) % 3 == 1);
                        if (wantRecruit)
                        {
                            long rc = primeLane.RecruitParentCursor;
                            (_, _, parent) = primeLane.SelectRecruitParentEntry(rc);
                            blockRecruit = true;
                            multiBlockRecruit = primeLane.StagnantJointStreak >= 8 || ((rc + primeTurn) % 3 == 0);
                        }
                        else
                        {
                            (_, _, parent) = primeLane.SelectFeasibleParentEntry(jv);
                        }
                        bool parentIsSpanPassingClean =
                            (primeLane.BlockBestDeficient == 0 && primeLane.BlockBestSpanDeficient == 0 &&
                             parent.Errors == primeLane.BlockBestErrors && parent.Errors <= LiveState.BlockErrorCeiling(parentRank)) ||
                            (primeLane.CleanBest.Length == parentRank * Width &&
                             parent.Errors == primeLane.CleanBestErrors && parent.Errors <= LiveState.CleanErrorCeiling(parentRank));
                        exploratory = !blockRecruit &&
                            ((!parentIsSpanPassingClean && LowerRankRotation && parent.Errors > 44) ||
                             ((primeTurn + (jv >> 2) + (jv >> 4)) & 3) == 3);
                        cutTurn = jv;
                    }
                    else
                    {
                        var pool = Pool(7, rank);
                        var all = pool.Archive.Concat(pool.Starts).Where(e => e.Errors > 0).ToArray();
                        var parents = all.Where(e => e.Errors <= 64).ToArray();
                        if (parents.Length == 0)
                            parents = all.OrderBy(e => e.Errors).Take(4).ToArray();
                        if (parents.Length == 0)
                            continue;
                        sourceKind = 2;
                        long pt = simPoolTurn++;
                        parent = parents[rng.Next(parents.Length)];
                        widthIdx = (int)(pt & 3);
                        perturb = ((pt >> 2) & 1) == 1;
                        useQuotient = ((pt >> 3) & 1) == 0;
                        cutTurn = pt;
                    }
                }
                else
                {
                    var pool = Pool(7, rank);
                    var all = pool.Archive.Concat(pool.Starts).Where(e => e.Errors > 0).ToArray();
                    var parents = all.Where(e => e.Errors <= 64).ToArray();
                    if (parents.Length == 0)
                        parents = all.OrderBy(e => e.Errors).Take(4).ToArray();
                    if (parents.Length == 0)
                        continue;
                    sourceKind = 2;
                    long pt = simPoolTurn++;
                    parent = parents[rng.Next(parents.Length)];
                    widthIdx = (int)(pt & 3);
                    perturb = ((pt >> 2) & 1) == 1;
                    useQuotient = ((pt >> 3) & 1) == 0;
                    cutTurn = pt;
                }
                jobs.Add(new(sourceKind, target, p, parentRank, widthIdx, perturb, useQuotient, exploratory,
                    blockRecruit, multiBlockRecruit, cutTurn, parent, primeLane, itemSeed));
            }
            return (count, [.. jobs]);
        }
    }
}
