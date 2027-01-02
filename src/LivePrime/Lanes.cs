using System.Text.Json.Serialization;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Keep six independent champions plus a bounded Pareto frontier per origin:
        // (1) Best / Errors: minimum raw tensor errors (preserving partial identities),
        // (2) FeasibleBest / FeasibleErrors: minimum errors under FullFeasible (>=64 matrix-rank sums),
        // (3) RepairBest / MinRepairBound: minimum local replacement lower bound under FullFeasible,
        // (4) CrossBest / CrossBestMinRank: maximum 64x64 cross-flattening rank and net target-monomial recovery,
        // (5) BlockBest / BlockBestDeficient: minimum deficient & 4D-span-deficient 2x2x2 subproblems under FullFeasible,
        // (6) ExactBlockBest / ExactBlockBestCount: maximum exact 2x2x2 multiplication blocks under FullFeasible.
        public sealed class PrimeLane
        {
            public sealed record ParetoPoint(
                int[] Factors,
                int Errors,
                int MinCrossRank,
                int RepairBound,
                int DeficientBlocks,
                int BlockDeficit,
                int TargetHoles,
                int SpanDeficientBlocks = 216,
                int ExactBlocks = 0,
                int PairedDeficientBlocks = 216,
                int LocalRankSumDeficientBlocks = 216);

            public int P { get; init; }
            public int Rank { get; init; }
            public string Origin { get; init; } = "";
            public int[] BasisInv { get; set; } = [];
            public int[] Best { get; set; } = [];
            public int[] Current
            {
                get;
                set
                {
                    if (!ReferenceEquals(field, value))
                    {
                        field = value;
                        CurrentGeneration++;
                        ExternalCurrentGeneration++;
                    }
                }
            } = [];
            public int Errors { get; set; }

            // Ordered FIFO Prime commits advance CurrentGeneration (so prefetched continuations refresh)
            // without incrementing ExternalCurrentGeneration (so overlapping anchored Prime commits are not suppressed).
            internal void CommitOrderedPrimeCurrent(int[] next)
            {
                if (!ReferenceEquals(Current, next))
                {
                    long extGen = ExternalCurrentGeneration;
                    Current = next;
                    ExternalCurrentGeneration = extGen;
                }
            }

            [JsonIgnore]
            internal LiveState? OwnerState;
            [JsonIgnore]
            internal int CachedLaneIndex = -1;
            [JsonIgnore]
            internal long CurrentGeneration;
            [JsonIgnore]
            internal long ExternalCurrentGeneration;
            [JsonIgnore]
            internal long BaselinePrimeVisits = -1;
            [JsonIgnore]
            internal long BaselineJointVisits = -1;
            [JsonIgnore]
            internal long BaselineSatRequests = -1;
            [JsonIgnore]
            internal ulong LastCleanPolishedHash;
            [JsonIgnore]
            internal int CleanPolishWaves;

            internal long SessionPrimeVisits => BaselinePrimeVisits < 0 ? 0 : Math.Max(0, Visits - BaselinePrimeVisits);
            internal long SessionJointVisits => BaselineJointVisits < 0 ? 0 : Math.Max(0, JointVisits - BaselineJointVisits);
            internal long SessionSatRequests => BaselineSatRequests < 0 ? 0 : Math.Max(0, SatRequests - BaselineSatRequests);

            internal void EnsureSessionBaselines()
            {
                if (BaselinePrimeVisits < 0)
                    BaselinePrimeVisits = Visits;
                if (BaselineJointVisits < 0)
                    BaselineJointVisits = JointVisits;
                if (BaselineSatRequests < 0)
                    BaselineSatRequests = SatRequests;
            }
            public int[] BaselineSupport { get; set; } = [];
            public int BaselineErrors { get; set; }
            public int BaselineTargetHoles { get; set; } = 64;
            public int BaselineMinCrossRank { get; set; }
            public int[] FeasibleBest { get; set; } = [];
            public int[] FeasibleCrossRanks { get; set; } = [];
            public int FeasibleErrors { get; set; } = 4097;
            public int FeasibleCrossFloor { get; set; } = 64;
            public int FeasibleInherited { get; set; } = 4097;
            public int FeasibleTargetHoles { get; set; } = 64;
            public int FeasibleDeficientBlocks { get; set; } = 217;
            public int FeasibleBlockDeficit { get; set; } = 1512;
            public int FeasibleMinBlockActive { get; set; }
            public int FeasibleSpanDeficient { get; set; } = 217;
            public int FeasiblePairedDeficient { get; set; } = 217;
            public int FeasibleLocalRankSumDeficient { get; set; } = 217;
            public int FeasibleExactBlocks { get; set; }
            public int FeasibleInvisibleErrors { get; set; } = 4097;
            public int FeasibleNonlinearCover { get; set; } = 99;
            public long FeasibleGains { get; set; }
            public int[] FloorBest { get; set; } = [];
            public int FloorBestErrors { get; set; } = 4097;
            public int FloorBestCrossFloor { get; set; } = 64;
            public int FloorBestMinCrossRank { get; set; }
            public long FloorEscapeGains { get; set; }
            public int[] RepairBest { get; set; } = [];
            public int RepairErrors { get; set; } = 4097;
            public int MinRepairBound { get; set; } = 48;
            public int[] CrossBest { get; set; } = [];
            public int CrossBestMinRank { get; set; }
            public int CrossBestInherited { get; set; } = 4097;
            public int CrossBestTargetHoles { get; set; } = 64;
            public int CrossBestErrors { get; set; } = 4097;
            public long CrossRankGains { get; set; }
            public long TargetRecoveryGains { get; set; }
            public int[] BlockBest { get; set; } = [];
            public int BlockBestDeficient { get; set; } = 217;
            public int BlockBestDeficit { get; set; } = 1512;
            public int BlockBestMinActive { get; set; }
            public int BlockBestSpanDeficient { get; set; } = 217;
            public int BlockBestSpanDeficit { get; set; } = 2592;
            public int BlockBestPairedDeficient { get; set; } = 217;
            public int BlockBestLocalRankSumDeficient { get; set; } = 217;
            public int BlockBestExactBlocks { get; set; }
            public int BlockBestErrors { get; set; } = 4097;
            public long BlockGains { get; set; }
            public int[] ExactBlockBest { get; set; } = [];
            public int ExactBlockBestCount { get; set; }
            public int ExactBlockBestDeficient { get; set; } = 217;
            public int ExactBlockBestSpanDeficient { get; set; } = 217;
            public int ExactBlockBestPairedDeficient { get; set; } = 217;
            public int ExactBlockBestLocalRankSumDeficient { get; set; } = 217;
            public int ExactBlockBestErrors { get; set; } = 4097;
            public long ExactBlockGains { get; set; }
            public int[] CleanBest { get; set; } = [];
            public int CleanBestErrors { get; set; } = 4097;
            public int CleanBestTargetHoles { get; set; } = 64;
            public int CleanBestExactBlocks { get; set; }
            public int CleanBestInvisibleErrors { get; set; } = 4097;
            public int CleanBestNonlinearCover { get; set; } = 99;
            public int CleanBestNormalWeight { get; set; } = 4097;
            public int CleanBestMaxResidualRank { get; set; } = 17;
            public int CleanBestShearFailures { get; set; } = 9;
            public int CleanFirstFailingShear { get; set; } = -1;
            public int CleanBestPlaneCutFailures { get; set; } = 13;
            public int CleanFirstFailingPlaneCut { get; set; } = -1;
            public int[] CleanStructBest { get; set; } = [];
            public int CleanStructErrors { get; set; } = 4097;
            public int CleanStructTargetHoles { get; set; } = 64;
            public int CleanStructExactBlocks { get; set; }
            public int CleanStructMaxResidualRank { get; set; } = 17;
            public int CleanStructShearFailures { get; set; } = 9;
            public int CleanStructPlaneCutFailures { get; set; } = 13;
            public int[] CleanAlt { get; set; } = [];
            public int CleanAltErrors { get; set; } = 4097;
            public int CleanAltExactBlocks { get; set; }
            public int CleanAltNonlinearCover { get; set; } = 99;
            public int CleanExploreBudget { get; set; }
            public long CleanGains { get; set; }
            public long CleanAboveCeilingOffers { get; set; }
            public long CleanBelowCeilingReturns { get; set; }
            public long BlockRecruitVisits { get; set; }
            public long BlockRecruitGains { get; set; }
            public long MultiBlockRecruitVisits { get; set; }
            public long MultiBlockRecruitGains { get; set; }
            public long RecruitParentCursor { get; set; }
            public long RecentJointVisits { get; set; }
            public long RecentJointGains { get; set; }
            public long RecentSatRequests { get; set; }
            public int StagnantJointStreak { get; set; }
            public List<ParetoPoint> ParetoFrontier { get; set; } = [];
            public long JointVisits { get; set; }
            public long Visits { get; set; }
            public long Gains { get; set; }
            public long Restarts { get; set; }
            public long LastGain { get; set; }
            public long Reseeds { get; set; }
            public long LastReseed { get; set; }
            public long SatRequests { get; set; }
            public int OrbitErrors { get; set; }
            public int BasisErrors { get; set; }
            public long Absorptions { get; set; }
            public int PendingBurst { get; set; }
            public double KernelMs { get; set; }
            public int[] WidthTested { get; set => field = value is { Length: 4 } ? value : new int[4]; } = new int[4];
            public int[] WidthExcluded { get; set => field = value is { Length: 4 } ? value : new int[4]; } = new int[4];

            internal readonly object windowGate = new();
            private readonly bool[] widthHasViable = new bool[4];
            private readonly ulong[] recentMasks = new ulong[16];
            private int recentCursor;
            private readonly (int[]? Factors, LiveDefect.Entry? Entry)[] cachedEntries = new (int[]?, LiveDefect.Entry?)[18];

            internal bool IsPinnedAtCrossFloor =>
                FeasibleBest.Length == Rank * Width && FeasibleCrossFloor > 0 && FeasibleErrors <= FeasibleCrossFloor + 1;

            internal bool HasActiveFloorEscape =>
                FeasibleBest.Length == Rank * Width && FeasibleCrossFloor > 0 && FeasibleErrors <= FeasibleCrossFloor + 2 &&
                FloorBest.Length == Rank * Width && FloorBestErrors > 0 &&
                FloorBestCrossFloor < Math.Min(FeasibleCrossFloor, FeasibleErrors) &&
                FloorBestErrors <= FeasibleErrors + 16;

            internal bool HasPermanentCleanFocus =>
                CleanBestErrors <= BlockErrorCeiling(Rank) ||
                CleanBestShearFailures <= 1 ||
                CleanBestTargetHoles <= 2 ||
                (CleanStructBest.Length == Rank * Width && CleanStructErrors > 0 && CleanStructShearFailures == 0);

            internal bool HasActiveProtectedClean =>
                CleanBest.Length == Rank * Width && CleanBestErrors > 0 &&
                (HasPermanentCleanFocus || CleanExploreBudget > 0);

            internal bool HasActiveCleanStruct =>
                CleanStructBest.Length == Rank * Width && CleanStructErrors > 0 &&
                (HasPermanentCleanFocus || CleanStructErrors <= BlockErrorCeiling(Rank) || CleanExploreBudget > 0);

            internal bool HasActiveCleanAlt =>
                CleanAlt.Length == Rank * Width && CleanAltErrors > 0 &&
                (HasPermanentCleanFocus || CleanAltErrors <= BlockErrorCeiling(Rank) || CleanExploreBudget > 0);

            internal bool NeedsBlockOrSpanRecruit =>
                FeasibleDeficientBlocks > 0 || FeasibleSpanDeficient > 0 ||
                FeasiblePairedDeficient > 0 || FeasibleLocalRankSumDeficient > 0 ||
                HasActiveProtectedClean ||
                (BlockBest.Length == Rank * Width && (BlockBestDeficient > 0 || BlockBestSpanDeficient > 0 ||
                    BlockBestPairedDeficient > 0 || BlockBestLocalRankSumDeficient > 0));

            internal bool IsPriorityFrontier =>
                P is 7 or 11 or 13 && FeasibleBest.Length == Rank * Width &&
                ((FeasibleErrors is > 0 and <= 28 &&
                  ((P == 7 && Rank == 47 && Origin == "orbit/SkewS3") ||
                   (P == 11 && Rank == 46 && Origin == "allgpu") ||
                   FeasibleNonlinearCover <= 2 ||
                   (BlockBest.Length == Rank * Width && (BlockBestDeficient < FeasibleDeficientBlocks || BlockBestSpanDeficient < FeasibleSpanDeficient)) ||
                   (CrossBest.Length == Rank * Width && BaselineMinCrossRank > 0 &&
                    ((CrossBestMinRank > BaselineMinCrossRank &&
                      (CrossBestTargetHoles < BaselineTargetHoles || CrossBestInherited < BaselineSupport.Length)) ||
                     (BaselineTargetHoles < 64 && CrossBestTargetHoles < BaselineTargetHoles))))) ||
                 HasActiveProtectedClean ||
                 (Rank <= 45 &&
                  ((BlockBest.Length == Rank * Width && BlockBestDeficient == 0 && BlockBestSpanDeficient < 96) ||
                   FeasibleNonlinearCover <= 3 ||
                   (CrossBest.Length == Rank * Width && CrossBestMinRank >= Rank + 4) ||
                   ExactBlockBestCount >= 16)));

            internal int FrontierWeight
            {
                get
                {
                    int w = IsPriorityFrontier ? 3 : 1;
                    int rankOffset = Math.Max(0, 46 - Rank);
                    if (FeasibleBest.Length == Rank * Width && FeasibleErrors is > 0 && FeasibleErrors <= 20 + 2 * rankOffset)
                        w++;
                    if ((CleanBest.Length == Rank * Width && CleanBestErrors > 0 &&
                         (CleanBestErrors <= 48 + 10 * rankOffset || CleanBestShearFailures == 0)) ||
                        (CleanStructBest.Length == Rank * Width && CleanStructErrors > 0 && CleanStructShearFailures == 0))
                    {
                        w++;
                    }
                    return Math.Min(5, w);
                }
            }

            internal int EffectiveRecentWeight
            {
                get
                {
                    int w = FrontierWeight;
                    if (RecentJointGains > 0)
                        w += (int)Math.Min(2, RecentJointGains);
                    if (StagnantJointStreak >= 24 && w > 1)
                        w--;
                    return Math.Clamp(w, 1, 6);
                }
            }

            private (int Slot, int[] Factors, int Errors) ResolveFeasibleSlot(long turn)
            {
                int width = Rank * Width;
                long mod = turn % 6;
                if (mod == 1)
                {
                    if (HasActiveProtectedClean && BlockBestDeficient == 0 && ((turn / 6) & 1) == 1)
                        return (14, CleanBest, CleanBestErrors);
                    if (BlockBest.Length == width && !BlockBest.AsSpan().SequenceEqual(FeasibleBest))
                        return (4, BlockBest, BlockBestErrors);
                }
                if (mod == 2)
                {
                    if (HasActiveFloorEscape && ((!DisablePrimeFloorGuard && IsPinnedAtCrossFloor) || ((turn / 6) & 1) == 1))
                        return (16, FloorBest, FloorBestErrors);
                    if (CrossBest.Length == width)
                        return (2, CrossBest, CrossBestErrors);
                }
                if (mod == 3)
                {
                    if (!DisablePrimeFloorGuard && IsPinnedAtCrossFloor && HasActiveFloorEscape && ((turn / 6) & 1) == 1)
                        return (16, FloorBest, FloorBestErrors);
                    if (RepairBest.Length == width)
                        return (3, RepairBest, RepairErrors);
                }
                if (mod == 4 && ParetoFrontier.Count > 0)
                {
                    int pi = (int)((turn / 6) % ParetoFrontier.Count);
                    var pt = ParetoFrontier[pi];
                    if (pt.Factors.Length == width)
                        return (6 + Math.Min(pi, 7), pt.Factors, pt.Errors);
                }
                if (mod == 5)
                {
                    bool cleanAboveBlockCeil = HasActiveProtectedClean && CleanBestErrors > BlockErrorCeiling(Rank);
                    if (HasActiveProtectedClean && (cleanAboveBlockCeil ? (turn / 6) % 3 != 0 : (turn / 6) % 3 != 2))
                    {
                        long cPick = (turn / 12) & 3;
                        if (cPick == 2 && HasActiveCleanStruct)
                            return (13, CleanStructBest, CleanStructErrors);
                        bool useAlt = HasActiveCleanAlt && cPick == 3;
                        return useAlt ? (15, CleanAlt, CleanAltErrors) : (14, CleanBest, CleanBestErrors);
                    }
                    bool hasDistinctExact = ExactBlockBest.Length == width && !ExactBlockBest.AsSpan().SequenceEqual(FeasibleBest);
                    bool hasDistinctBlock = BlockBest.Length == width &&
                        (BlockBestDeficient < FeasibleDeficientBlocks || BlockBestSpanDeficient < FeasibleSpanDeficient);
                    if (hasDistinctExact && (!hasDistinctBlock || ((turn / 6) & 1) == 1))
                        return (5, ExactBlockBest, ExactBlockBestErrors);
                    if (hasDistinctBlock)
                        return (4, BlockBest, BlockBestErrors);
                }
                if (mod == 0 && HasActiveFloorEscape && ((turn / 6) & 1) == 1)
                    return (16, FloorBest, FloorBestErrors);
                if (FeasibleBest.Length == width)
                    return (1, FeasibleBest, FeasibleErrors);
                return (0, Best, Errors);
            }

            // Independent, deduplicated parent rotation exclusively for BlockRecruit / MultiBlockRecruit,
            // decoupling recruitment from jv % 6 so FeasibleBest, CrossBest, RepairBest, ExactBlockBest,
            // BlockBest, and Pareto points all receive direct recruitment coverage without collision.
            internal (int[] Factors, int Errors, LiveDefect.Entry Entry) SelectRecruitParentEntry(long recruitTurn)
            {
                int width = Rank * Width;
                var options = new List<(int Slot, int[] Factors, int Errors)>(8);
                void TryAddOption(int slot, int[] cand, int err)
                {
                    if (cand.Length != width || err <= 0 || err > 4096)
                        return;
                    for (int i = 0; i < options.Count; i++)
                        if (options[i].Factors.AsSpan().SequenceEqual(cand))
                            return;
                    options.Add((slot, cand, err));
                }

                TryAddOption(1, FeasibleBest, FeasibleErrors);
                TryAddOption(4, BlockBest, BlockBestErrors);
                if (HasActiveProtectedClean)
                {
                    TryAddOption(14, CleanBest, CleanBestErrors);
                    if (HasActiveCleanStruct)
                        TryAddOption(13, CleanStructBest, CleanStructErrors);
                    if (HasActiveCleanAlt && ((recruitTurn & 1) == 1))
                        TryAddOption(15, CleanAlt, CleanAltErrors);
                }
                TryAddOption(5, ExactBlockBest, ExactBlockBestErrors);
                if (HasActiveFloorEscape)
                    TryAddOption(16, FloorBest, FloorBestErrors);
                TryAddOption(2, CrossBest, CrossBestErrors);
                TryAddOption(3, RepairBest, RepairErrors);
                if (ParetoFrontier.Count > 0)
                {
                    int pIdx = (int)((recruitTurn / 4) % ParetoFrontier.Count);
                    var pt = ParetoFrontier[pIdx];
                    TryAddOption(6 + Math.Min(pIdx, 7), pt.Factors, pt.Errors);
                }
                if (options.Count == 0)
                    return SelectFeasibleParentEntry(recruitTurn);

                var chosen = options[(int)(recruitTurn % options.Count)];
                lock (windowGate)
                {
                    var cached = cachedEntries[chosen.Slot];
                    if (ReferenceEquals(cached.Factors, chosen.Factors) && cached.Entry != null)
                        return (chosen.Factors, chosen.Errors, cached.Entry);
                    var entry = LiveDefect.Inspect(LiveDefect.Pack(chosen.Factors), chosen.Errors, [], P);
                    cachedEntries[chosen.Slot] = (chosen.Factors, entry);
                    return (chosen.Factors, chosen.Errors, entry);
                }
            }

            internal (int[] Factors, int Errors) SelectFeasibleParent(long turn)
            {
                var (_, factors, errors) = ResolveFeasibleSlot(turn);
                return (factors, errors);
            }

            internal (int[] Factors, int Errors, LiveDefect.Entry Entry) SelectFeasibleParentEntry(long turn)
            {
                var (slot, factors, errors) = ResolveFeasibleSlot(turn);
                lock (windowGate)
                {
                    var cached = cachedEntries[slot];
                    if (ReferenceEquals(cached.Factors, factors) && cached.Entry != null)
                        return (factors, errors, cached.Entry);
                    var entry = LiveDefect.Inspect(LiveDefect.Pack(factors), errors, [], P);
                    cachedEntries[slot] = (factors, entry);
                    return (factors, errors, entry);
                }
            }

            internal int ComputeMaxUsefulRepairBound(int errors, int cfMin, in SubproblemSummary sub, int targetHoles)
            {
                int repCeil = RepairErrorCeiling(Rank);
                int maxUseful = 0;
                if (errors <= repCeil)
                {
                    maxUseful = RepairBest.Length != Rank * Width
                        ? 48
                        : (errors < RepairErrors ? MinRepairBound : MinRepairBound - 1);
                }
                if (!IsParetoEligible(this, in sub, errors))
                    return maxUseful;
                lock (windowGate)
                {
                    if (ParetoFrontier.Count == 0)
                        return Math.Max(maxUseful, MaxParetoUsefulRepairBound);
                    int neededForPareto = MaxParetoUsefulRepairBound;
                    bool dominatedOnOthers = false;
                    for (int i = 0; i < ParetoFrontier.Count; i++)
                    {
                        var pt = ParetoFrontier[i];
                        if (pt.Errors <= errors &&
                            pt.MinCrossRank >= cfMin &&
                            pt.DeficientBlocks <= sub.DeficientBlocks &&
                            pt.BlockDeficit <= sub.TotalDeficit &&
                            pt.SpanDeficientBlocks <= sub.SpanDeficientBlocks &&
                            pt.PairedDeficientBlocks <= sub.PairedDeficientBlocks &&
                            pt.LocalRankSumDeficientBlocks <= sub.LocalRankSumDeficientBlocks &&
                            pt.ExactBlocks >= sub.ExactBlocks &&
                            pt.TargetHoles <= targetHoles)
                        {
                            dominatedOnOthers = true;
                            int ptCap = Math.Min(pt.RepairBound, ParetoRepairBoundCap);
                            bool exact9Tie = pt.Errors == errors &&
                                pt.MinCrossRank == cfMin &&
                                pt.DeficientBlocks == sub.DeficientBlocks &&
                                pt.BlockDeficit == sub.TotalDeficit &&
                                pt.SpanDeficientBlocks == sub.SpanDeficientBlocks &&
                                pt.PairedDeficientBlocks == sub.PairedDeficientBlocks &&
                                pt.LocalRankSumDeficientBlocks == sub.LocalRankSumDeficientBlocks &&
                                pt.ExactBlocks == sub.ExactBlocks &&
                                pt.TargetHoles == targetHoles;
                            int needAgainstPt = exact9Tie && ptCap < ParetoRepairBoundCap ? ptCap : ptCap - 1;
                            neededForPareto = Math.Min(neededForPareto, needAgainstPt);
                        }
                    }
                    return dominatedOnOthers
                        ? Math.Max(maxUseful, neededForPareto)
                        : Math.Max(maxUseful, MaxParetoUsefulRepairBound);
                }
            }

            internal bool SeenRecentWindow(ulong mask)
            {
                lock (windowGate)
                {
                    for (int i = 0; i < recentMasks.Length; i++)
                        if (recentMasks[i] == mask)
                            return true;
                    return false;
                }
            }

            internal void RememberWindow(ulong mask)
            {
                if (mask == 0)
                    return;
                lock (windowGate)
                {
                    recentMasks[recentCursor] = mask;
                    recentCursor = (recentCursor + 1) & 15;
                }
            }

            internal void RecordWindowScreen(int widthIdx, bool firstExcluded, bool foundViable)
            {
                if ((uint)widthIdx >= 4)
                    return;
                lock (windowGate)
                {
                    WidthTested[widthIdx]++;
                    if (firstExcluded)
                        WidthExcluded[widthIdx]++;
                    if (foundViable)
                        widthHasViable[widthIdx] = true;
                    if (WidthTested[widthIdx] >= 256)
                    {
                        WidthTested[widthIdx] >>= 1;
                        WidthExcluded[widthIdx] >>= 1;
                    }
                }
            }

            internal bool HasKnownAllExcludedMaxWidth
            {
                get
                {
                    lock (windowGate)
                        return WidthTested[3] >= 4 && !widthHasViable[3] && WidthExcluded[3] == WidthTested[3];
                }
            }

            internal void ResetWindowStats()
            {
                lock (windowGate)
                {
                    Array.Clear(WidthTested);
                    Array.Clear(WidthExcluded);
                    Array.Clear(widthHasViable);
                }
            }

            // Copy every mutable champion, counter, and window-history ring while sharing
            // immutable factor vectors so PlannedJointJob.WidthAnchor reference identity holds.
            internal PrimeLane CloneForReplay()
            {
                var copy = new PrimeLane
                {
                    P = P,
                    Rank = Rank,
                    Origin = Origin,
                    BasisInv = BasisInv,
                    Best = Best,
                    Current = Current,
                    Errors = Errors,
                    BaselineSupport = BaselineSupport,
                    BaselineErrors = BaselineErrors,
                    BaselineTargetHoles = BaselineTargetHoles,
                    BaselineMinCrossRank = BaselineMinCrossRank,
                    FeasibleBest = FeasibleBest,
                    FeasibleCrossRanks = FeasibleCrossRanks,
                    FeasibleErrors = FeasibleErrors,
                    FeasibleCrossFloor = FeasibleCrossFloor,
                    FeasibleInherited = FeasibleInherited,
                    FeasibleTargetHoles = FeasibleTargetHoles,
                    FeasibleDeficientBlocks = FeasibleDeficientBlocks,
                    FeasibleBlockDeficit = FeasibleBlockDeficit,
                    FeasibleMinBlockActive = FeasibleMinBlockActive,
                    FeasibleSpanDeficient = FeasibleSpanDeficient,
                    FeasiblePairedDeficient = FeasiblePairedDeficient,
                    FeasibleLocalRankSumDeficient = FeasibleLocalRankSumDeficient,
                    FeasibleExactBlocks = FeasibleExactBlocks,
                    FeasibleInvisibleErrors = FeasibleInvisibleErrors,
                    FeasibleNonlinearCover = FeasibleNonlinearCover,
                    FeasibleGains = FeasibleGains,
                    FloorBest = FloorBest,
                    FloorBestErrors = FloorBestErrors,
                    FloorBestCrossFloor = FloorBestCrossFloor,
                    FloorBestMinCrossRank = FloorBestMinCrossRank,
                    FloorEscapeGains = FloorEscapeGains,
                    RepairBest = RepairBest,
                    RepairErrors = RepairErrors,
                    MinRepairBound = MinRepairBound,
                    CrossBest = CrossBest,
                    CrossBestMinRank = CrossBestMinRank,
                    CrossBestInherited = CrossBestInherited,
                    CrossBestTargetHoles = CrossBestTargetHoles,
                    CrossBestErrors = CrossBestErrors,
                    CrossRankGains = CrossRankGains,
                    TargetRecoveryGains = TargetRecoveryGains,
                    BlockBest = BlockBest,
                    BlockBestDeficient = BlockBestDeficient,
                    BlockBestDeficit = BlockBestDeficit,
                    BlockBestMinActive = BlockBestMinActive,
                    BlockBestSpanDeficient = BlockBestSpanDeficient,
                    BlockBestSpanDeficit = BlockBestSpanDeficit,
                    BlockBestPairedDeficient = BlockBestPairedDeficient,
                    BlockBestLocalRankSumDeficient = BlockBestLocalRankSumDeficient,
                    BlockBestExactBlocks = BlockBestExactBlocks,
                    BlockBestErrors = BlockBestErrors,
                    BlockGains = BlockGains,
                    ExactBlockBest = ExactBlockBest,
                    ExactBlockBestCount = ExactBlockBestCount,
                    ExactBlockBestDeficient = ExactBlockBestDeficient,
                    ExactBlockBestSpanDeficient = ExactBlockBestSpanDeficient,
                    ExactBlockBestPairedDeficient = ExactBlockBestPairedDeficient,
                    ExactBlockBestLocalRankSumDeficient = ExactBlockBestLocalRankSumDeficient,
                    ExactBlockBestErrors = ExactBlockBestErrors,
                    ExactBlockGains = ExactBlockGains,
                    CleanBest = CleanBest,
                    CleanBestErrors = CleanBestErrors,
                    CleanBestTargetHoles = CleanBestTargetHoles,
                    CleanBestExactBlocks = CleanBestExactBlocks,
                    CleanBestInvisibleErrors = CleanBestInvisibleErrors,
                    CleanBestNonlinearCover = CleanBestNonlinearCover,
                    CleanBestNormalWeight = CleanBestNormalWeight,
                    CleanBestMaxResidualRank = CleanBestMaxResidualRank,
                    CleanBestShearFailures = CleanBestShearFailures,
                    CleanFirstFailingShear = CleanFirstFailingShear,
                    CleanBestPlaneCutFailures = CleanBestPlaneCutFailures,
                    CleanFirstFailingPlaneCut = CleanFirstFailingPlaneCut,
                    CleanStructBest = CleanStructBest,
                    CleanStructErrors = CleanStructErrors,
                    CleanStructTargetHoles = CleanStructTargetHoles,
                    CleanStructExactBlocks = CleanStructExactBlocks,
                    CleanStructMaxResidualRank = CleanStructMaxResidualRank,
                    CleanStructShearFailures = CleanStructShearFailures,
                    CleanStructPlaneCutFailures = CleanStructPlaneCutFailures,
                    CleanAlt = CleanAlt,
                    CleanAltErrors = CleanAltErrors,
                    CleanAltExactBlocks = CleanAltExactBlocks,
                    CleanAltNonlinearCover = CleanAltNonlinearCover,
                    CleanExploreBudget = CleanExploreBudget,
                    CleanGains = CleanGains,
                    CleanAboveCeilingOffers = CleanAboveCeilingOffers,
                    CleanBelowCeilingReturns = CleanBelowCeilingReturns,
                    BlockRecruitVisits = BlockRecruitVisits,
                    BlockRecruitGains = BlockRecruitGains,
                    MultiBlockRecruitVisits = MultiBlockRecruitVisits,
                    MultiBlockRecruitGains = MultiBlockRecruitGains,
                    RecruitParentCursor = RecruitParentCursor,
                    RecentJointVisits = RecentJointVisits,
                    RecentJointGains = RecentJointGains,
                    RecentSatRequests = RecentSatRequests,
                    StagnantJointStreak = StagnantJointStreak,
                    JointVisits = JointVisits,
                    Visits = Visits,
                    Gains = Gains,
                    Restarts = Restarts,
                    LastGain = LastGain,
                    Reseeds = Reseeds,
                    LastReseed = LastReseed,
                    SatRequests = SatRequests,
                    OrbitErrors = OrbitErrors,
                    BasisErrors = BasisErrors,
                    Absorptions = Absorptions,
                    PendingBurst = PendingBurst,
                    KernelMs = KernelMs,
                    WidthTested = WidthTested.ToArray(),
                    WidthExcluded = WidthExcluded.ToArray(),
                    CachedLaneIndex = CachedLaneIndex,
                    BaselinePrimeVisits = BaselinePrimeVisits,
                    BaselineJointVisits = BaselineJointVisits,
                    BaselineSatRequests = BaselineSatRequests,
                };
                lock (windowGate)
                {
                    copy.ParetoFrontier = [.. ParetoFrontier];
                    widthHasViable.CopyTo(copy.widthHasViable, 0);
                    recentMasks.CopyTo(copy.recentMasks, 0);
                    copy.recentCursor = recentCursor;
                    cachedEntries.CopyTo(copy.cachedEntries, 0);
                }
                copy.CurrentGeneration = CurrentGeneration;
                copy.ExternalCurrentGeneration = ExternalCurrentGeneration;
                return copy;
            }

            internal int SelectExactWidthIndex(int baseWidthIdx, long turn, int parentSpecificBound = 0)
            {
                int w = Math.Clamp(baseWidthIdx, 0, 3);
                int effectiveBound = parentSpecificBound > 0
                    ? parentSpecificBound
                    : (MinRepairBound is >= 1 and <= 47 ? MinRepairBound : 0);
                if (effectiveBound is >= 1 and <= 47)
                    w = Math.Max(w, Math.Clamp((effectiveBound - 9) / 4, 0, 3));
                // Prioritize widths 20-24 on Split and Skew where narrower windows are excluded.
                if (Origin is "orbit/Split" or "orbit/Skew" && w < 2)
                    w = 2 + (int)(turn & 1);
                lock (windowGate)
                {
                    while (w < 3 && WidthTested[w] >= 4 && WidthExcluded[w] * 8 >= WidthTested[w] * 7)
                    {
                        if ((turn & 15) == 15)
                            break;
                        w++;
                    }
                }
                return w;
            }
        }

        public List<PrimeLane> PrimeLanes { get; set; } = [];
    }
}
