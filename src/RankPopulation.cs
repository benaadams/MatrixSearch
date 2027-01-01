internal static partial class RankGpu
{
    private const int PopulationLimit = 32;
    private const int BoundaryPolicy = 1024;
    private const int StagedFraction = 4096, DyadicFraction = 8192;
    private static bool IsStaged(int policy) => (policy & (SavedLimit | StagedFraction | 4)) == (StagedFraction | 4);

    private static FieldState[] CreateFieldStates() =>
        FieldPrimes.Select(p => new FieldState { Modulus = p }).ToArray();

    internal sealed partial class Progress
    {
        public Island Sparse { get; set; } = new();
        public Island Cyclic { get; set; } = new();
        public Island Dense { get; set; } = new();
        public Island Dyadic { get; set; } = new();
        public Refinement Jacobian { get; set; } = new();
        public FieldState[] Fields { get; set; } = CreateFieldStates();
        public long Starts { get; set; }
        public long Deletions { get; set; }
        public long Reductions { get; set; }
        public long Probes { get; set; }
        public int LearnedMask { get; set; }
        public int[]? PairOrder { get; set; }
        public double SymmetryScore { get; set; }
        public double Gain { get; set; }
        public int LastBatch { get; set; }
        public long Rebuilds { get; set; }
        public long Expansions { get; set; }
        public long RepairStarts { get; set; }
        public long Traps { get; set; }
        public long TrappedAlternatives { get; set; }
        public long Duplicates { get; set; }
        public long Quartets { get; set; }
        public long GradientStarts { get; set; }
        public long RegularizedStarts { get; set; }
        public long RationalStarts { get; set; }
        public ulong[] Recent { get; set; } = [];
        public HashSet<ulong> Tested { get; set; } = [];
        public long ArchiveHits { get; set; }
        public int Injected { get; set; }
        public long DownStarts { get; set; }
        public long Exchanges { get; set; }
        public long Correlated { get; set; }
        public long MultiStarts { get; set; }
        public long MultiSeeds { get; set; }
        public long FractionStarts { get; set; }
        public long Recoveries { get; set; }
        public int DryBatches { get; set; }
        public int TierCursor { get; set; }
        public double YieldRate { get; set; }
        public double Credit { get; set; }
        public Arm[] Arms { get; set; } = [new(), new(), new()];
        public List<Parent> Parents { get; set; } = [];
        public long Visits { get; set; }
        public int Stale { get; set; }
        public int ConsecutiveTraps { get; set; }
        public long CompressionBatches { get; set; }
        public long Refined { get; set; }
        public long Endpoints { get; set; }
        public long RejectedEndpoints { get; set; }
        public long BoundedStarts { get; set; }
        public long BoundaryStarts { get; set; }
        public long BoundedTraps { get; set; }
        public long BoundedRepairs { get; set; }
        public long AugmentedStarts { get; set; }
        public long NormStarts { get; set; }
        public TierState[] Tiers { get; set; } = NormLimits.Select(_ => new TierState()).ToArray();
        public long ShearStarts { get; set; }
        public long ShearReductions { get; set; }
        public double?[] WarmNormLoss { get; set; } = [];
        public int WarmCount { get; set; }
        public bool WarmContinued { get; set; }
        public double? WarmLoss { get; set; }
        public double? WarmBoundedLoss { get; set; }
        public bool Stalled => Stale >= 12 || ConsecutiveTraps >= 4;
    }

    private static int[] ParseRanks(string value)
    {
        if (value == "both")
            return [47, 46];
        if (value == "all")
            return Enumerable.Range(34, 15).Reverse().ToArray();
        SortedSet<int> ranks = [];
        foreach (string part in value.Split(','))
        {
            string[] ends = part.Split('-');
            if (ends.Length > 2 || !int.TryParse(ends[0], out int first) || !int.TryParse(ends[^1], out int last) ||
                first < 34 || last > 48 || first > last)
                throw new ArgumentException("Use ranks 34–48, e.g. 34-38,44,47");
            for (int rank = first; rank <= last; rank++)
                ranks.Add(rank);
        }
        return ranks.Reverse().ToArray();
    }

    private static int[] Allocate(int walks, Progress[] history)
    {
        int floor = Math.Max(4, walks / 2);
        int[] sizes = Enumerable.Repeat(floor, history.Length).ToArray();
        int remaining = (walks - floor) * sizes.Length;
        while (remaining > 0)
        {
            double total = 0;
            for (int index = 0; index < sizes.Length; index++)
                if (sizes[index] < 8192)
                    total += .02 + history[index].Gain;
            int budget = remaining;
            for (int index = 0; index < sizes.Length && remaining > 0; index++)
            {
                int share = (int)Math.Round(budget * (.02 + history[index].Gain) / total);
                int add = Math.Min(8192 - sizes[index], Math.Min(remaining, Math.Max(1, share)));
                sizes[index] += add;
                remaining -= add;
            }
        }
        return sizes;
    }

    private static long Choose(int total, int selected)
    {
        long result = 1;
        for (int index = 1; index <= selected; index++)
            result = result * (total + 1 - index) / index;
        return result;
    }

    private static void Absorb(ReadOnlySpan<double> removed, Span<double> target)
    {
        Span<double> projection = stackalloc double[3];
        Span<double> alignment = stackalloc double[3];
        double best = 0, scale = 0;
        int destination = 0;
        for (int offset = 0; offset < target.Length; offset += Width)
        {
            for (int leg = 0; leg < 3; leg++)
            {
                double dot = 0, left = 0, right = 0;
                for (int index = leg * 16; index < (leg + 1) * 16; index++)
                {
                    double value = target[offset + index];
                    dot += value * removed[index];
                    left += value * value;
                    right += removed[index] * removed[index];
                }
                projection[leg] = left > 0 ? dot / left : 0;
                alignment[leg] = right > 0 ? dot * projection[leg] / right : 0;
            }
            for (int leg = 0; leg < 3; leg++)
            {
                int first = (leg + 1) % 3, second = (leg + 2) % 3;
                double score = alignment[first] * alignment[second];
                if (score <= best)
                    continue;
                best = score;
                destination = offset + leg * 16;
                scale = projection[first] * projection[second];
            }
        }
        for (int index = 0; index < 16; index++)
            target[destination + index] += scale * removed[destination % Width + index];
    }

    private static bool DeleteTerms(ReadOnlySpan<double> source, Span<double> target, long ordinal, bool absorb = false)
    {
        int count = source.Length / Width;
        int remove = count - target.Length / Width;
        if (remove < 1 || target.Length % Width != 0)
            throw new ArgumentException("Reduction needs a larger parent");
        long combinations = Choose(count, remove);
        long code = (long)((Int128)ordinal * 104729 % combinations);
        Span<int> removed = stackalloc int[remove];
        int position = 0;
        for (int term = 0; term < count; term++)
        {
            if (remove > 0)
            {
                long block = Choose(count - term - 1, remove - 1);
                if (code < block)
                {
                    removed[--remove] = term;
                    continue;
                }
                code -= block;
            }
            source.Slice(term * Width, Width).CopyTo(target[position..]);
            position += Width;
        }
        if (absorb)
            foreach (int term in removed)
                Absorb(source.Slice(term * Width, Width), target);
        return ordinal >= combinations;
    }

    private static int Mask(int code) => ((code & 7) << 1) | ((code & 56) << 2) | ((code & 448) << 3);

    private static void Pair(Span<double> values, int mask)
    {
        int group = mask >> 12 == 0 ? 2 : 4;
        for (int offset = 0; offset < values.Length; offset += Width * group)
            for (int index = 0; index < Width; index++)
            {
                int first = Sign(mask, index), second = Sign(mask >> 12, index);
                int remaining = (values.Length - offset) / Width;
                if (remaining >= 4 && group == 4)
                {
                    values[offset + Width + index] = first * values[offset + index];
                    values[offset + 2 * Width + index] = second * values[offset + index];
                    values[offset + 3 * Width + index] = first * second * values[offset + index];
                }
                else
                {
                    if (remaining >= 2)
                    {
                        if (second < 0)
                            values[offset + index] = 0;
                        values[offset + Width + index] = first * values[offset + index];
                    }
                    if ((remaining == 1 || remaining == 3 && group == 4) && (first < 0 || second < 0))
                        values[values.Length - Width + index] = 0;
                }
            }
    }

    private static Batch Initialize(Options options, int round, int rank, double[]? source, Candidate[] elites,
        Progress history, Candidate[] parents, int count, bool structural = false, bool trapped = false, Candidate[]? lower = null,
        Candidate[]? bridges = null)
    {
        Batch batch = Batch.Create(count, rank);
        batch.IslandWidth = options.Explore && !structural && rank < 48 && count >= 64 ? count / 8 : 0;
        batch.ColonyWidth = batch.IslandWidth >= 32 ? count / 32 : 0;
        batch.IslandWidth -= batch.ColonyWidth;
        Random sparseRandom = new(unchecked(options.Seed + rank * 13331 + round * 89041));
        Random cyclicRandom = new(unchecked(options.Seed + rank * 39029 + round * 15485863));
        Random random = new(unchecked(options.Seed + round * 100003 + rank * 7919));
        Candidate? bounded = elites.FirstOrDefault(item => FitsScale(item.Factors));
        if (options.Explore && history.Throttled && bounded != null && history.Visits % 8 != 0)
            elites = elites.Where(c => FitsScale(c.Factors)).ToArray();
        bool guided = !structural && rank is >= 42 and <= 47;
        bool adaptive = options.Explore && !structural && rank is >= 34 and <= 47;
        bool restart = adaptive && history.DryBatches >= 12;
        if (restart)
        {
            history.Recoveries++;
            history.DryBatches = 0;
        }
        Candidate[] additions = (guided || adaptive) && lower != null ? Transfers(TransferParents(lower, rank - 1), rank, round) : [];
        Candidate[] reductions = adaptive ? Transfers(TransferParents(parents, rank + 1), rank, round) : [];
        Wave? wave = adaptive ? history.PendingWave : null;
        if (wave != null)
        {
            history.PendingWave = wave.Remaining == 1 ? null : wave with { Remaining = wave.Remaining - 1 };
            if (wave.Remaining == 3 && wave.Seed.Trace?.Recent[^1].Operation == "bridge")
                batch.Transfers.Add(Link(wave.Seed with { Round = round }, wave.Seed, "wave-seed"));
        }
        Candidate?[] exchangeParents = new Candidate?[6];
        int[] assigned = new int[3];
        Random armRandom = new(unchecked(options.Seed + round * 31771 + rank * 1069));
        double[]?[] exchanges = new double[exchangeParents.Length][];
        if (adaptive)
        {
            if (bridges != null)
            {
                batch.Transfers.AddRange(bridges);
                history.MultiSeeds += bridges.Length;
            }
            batch.Transfers.AddRange(additions);
            batch.Transfers.AddRange(reductions);
        }
        Candidate?[] limited = guided ? NormLeaders(elites) : [];
        double[]?[] tierRepairs = limited.Select(item => item == null ? null : MissingProducts(item, true)).ToArray();
        int mainCount = batch.MainCount;
        int[] alternatives = adaptive && mainCount >= 128 ? AlternativeLanes(count, mainCount) : [];
        Random denseRandom = new(unchecked(options.Seed + rank * 51031 + round * 84017));
        Random dyadicRandom = new(unchecked(options.Seed + rank * 10037 + round * 97003));
        Random blocks = new(unchecked(options.Seed + rank * 8209 + round * 82421));
        Random merged = new(unchecked(options.Seed + rank * 6701 + round * 79139));
        GridLeader[] grids = adaptive ? history.GridLeaders.OfType<GridLeader>().ToArray() : [];
        int[] plan = guided && elites.Length > 0 ? TierPlan(history, tierRepairs, (mainCount + 5) / 16) : [];
        int[] visits = new int[NormLimits.Length];
        Candidate?[] lowerLimits = guided ? NormLeaders(lower ?? []) : [];
        double[]?[] smaller = guided ? AugmentNormLeaders(lowerLimits) : [];
        double[]? repair = guided && bounded != null ? MissingProducts(bounded) : null;
        if (repair != null)
            history.BoundedTraps++;
        for (int lane = 0; lane < count; lane++)
        {
            Span<double> values = batch.Factors.AsSpan(lane * rank * Width, rank * Width);
            if (lane >= mainCount)
            {
                if (lane < mainCount + 2 * batch.ColonyWidth)
                {
                    bool dyadic = lane >= mainCount + batch.ColonyWidth;
                    SeedColony(batch, lane, values, history, dyadic, dyadic ? dyadicRandom : denseRandom);
                    continue;
                }
                bool cyclic = lane >= count - batch.IslandWidth;
                SeedIsland(batch, lane, values, cyclic ? history.Cyclic : history.Sparse, cyclic,
                    cyclic ? cyclicRandom : sparseRandom);
                continue;
            }
            if (alternatives.Length != 0 && alternatives[lane] != 0)
            {
                SeedBoundPool(history, batch, lane, values, round, alternatives[lane] - 1);
                continue;
            }
            if (adaptive && rank == 47 && lane % 64 == 31 && history.CurveArchive.Count != 0 && CurveRoute(history) is int route && route >= 0)
            {
                SeedCurve(history, batch, lane, values, round, route);
                continue;
            }
            if (adaptive && rank is 46 or 47 && lane % 128 == 67 && SeedReleased(history, batch, lane, values, round))
                continue;
            if (adaptive && count >= 64 && lane % 16 == 8)
            {
                bool combine = lane % 32 == 24;
                SeedStructured(batch, lane, values, combine ? history.Merged : history.Blocks,
                    combine, combine ? merged : blocks);
                continue;
            }
            if (lane % 64 == 11 && grids.Length != 0)
            {
                // Release the frozen complement for a full-rank refinement.
                if (history.PendingLocal is { } local)
                {
                    local.Factors.CopyTo(values);
                    batch.Parents[lane] = local;
                    batch.Operations[lane] = "group-refit";
                    batch.Families[lane] = 4;
                    batch.Policies[lane] = 16 | BoundaryPolicy;
                    history.GroupRefits++;
                    history.PendingLocal = null;
                    continue;
                }
                GridLeader leader = grids[history.GridSeeds++ % grids.Length];
                for (int j = 0; j < values.Length; j++)
                    values[j] = leader.Values[j] / (double)leader.Denominator + .0001 * (random.NextDouble() - .5);
                batch.Operations[lane] = "grid-refit";
                batch.Families[lane] = 4;
                batch.Policies[lane] = 16 | BoundaryPolicy | (lane % 128 == 11 ? StagedFraction | 4 : 0);
                continue;
            }
            double noise = .45;
            int family = 1;
            int group = lane / 8;
            int policy = (lane + group + round) & 7;
            if ((policy & 2) != 0 && (group + round) % 2 == 0)
                policy = (policy & ~2) | 8;
            int kind = structural ? ((lane % 3) switch { 0 => 5, 1 => 1, _ => 9 }) : lane % 8;
            if (trapped && !structural && group % 4 != 3 && kind is 0 or 3 or 7)
                kind = kind == 3 ? 9 : 1;
            if (!structural && elites.Length != 0 && lane == 3 && history.WarmCount > 0 && !history.WarmContinued)
            {
                kind = 10;
                history.WarmContinued = true;
            }
            if (guided && elites.Length > 0 && lane % 8 == 5)
                kind = 11;
            if (additions.Length > 0 && lane % 16 == 0)
                kind = 12;
            if (guided && elites.Length > 0 && lane % 16 is 10 or 14)
                kind = 13;
            if (rank is >= 42 and <= 47 && elites.Length > 0 &&
                (structural ? lane % 6 == 2 : lane % 32 == 17))
                kind = 14;
            if (adaptive && elites.Length > 0 && lane % 16 is 9 or 15)
                kind = 15;
            if (adaptive && bridges is { Length: > 0 } && lane % 32 == 7)
                kind = 16;
            if (adaptive && elites.Length > 0 && lane % 32 == 23)
                kind = 17;
            if (restart && lane % 8 == 3 && kind != 10)
                kind = 18;
            if (wave != null && lane % 8 == (mainCount < 5 ? 1 : 4) && lane < 768)
                kind = 19;
            switch (kind)
            {
                case 19:
                    Candidate propagated = wave!.Seed;
                    batch.Parents[lane] = propagated;
                    batch.Operations[lane] = "wave";
                    propagated.Factors.CopyTo(values);
                    family = Array.IndexOf(Modes, propagated.Mode);
                    int version = lane / 8 + 96 * (3 - wave.Remaining);
                    policy = (version % 6) switch
                    {
                        0 => 0,
                        1 => 16 | BoundaryPolicy,
                        2 => RatioPolicy(NormRatio(propagated.Factors) * .98),
                        3 => TierPolicy(version / 6 % NormLimits.Length) | 256,
                        4 => TierPolicy(version / 6 % NormLimits.Length) | BoundaryPolicy,
                        _ => 16 | BoundaryPolicy | StagedFraction | 4
                    };
                    noise = version < 6 ? 0 : .000001 * (1 << (version / 6 % 15));
                    history.WaveStarts++;
                    if (IsStaged(policy))
                        history.FractionStarts++;
                    break;
                case 18:
                    family = 1;
                    policy = group % 2 == 0 ? 16 : 0;
                    break;
                case 17:
                    int variantIndex = lane / 32;
                    Candidate fractionSeed = variantIndex % 3 == 0 ? bounded ?? elites[0] :
                        limited.OfType<Candidate>().ElementAtOrDefault(variantIndex % NormLimits.Length) ?? elites[variantIndex % elites.Length];
                    batch.Parents[lane] = fractionSeed;
                    batch.Operations[lane] = "fraction";
                    fractionSeed.Factors.CopyTo(values);
                    policy = BoundaryPolicy | 16 | 4 | StagedFraction | ((variantIndex & 1) == 1 ? DyadicFraction : 0);
                    family = Array.IndexOf(Modes, fractionSeed.Mode);
                    noise = variantIndex < 2 ? 0 : .0001 * (1 << (variantIndex % 9));
                    history.FractionStarts++;
                    break;
                case 16:
                    int bridgeIndex = lane / 32;
                    Candidate bridge = bridges![bridgeIndex % bridges.Length];
                    batch.Parents[lane] = bridge;
                    batch.Operations[lane] = "multi-transfer";
                    bridge.Factors.CopyTo(values);
                    family = Array.IndexOf(Modes, bridge.Mode);
                    policy = ((bridgeIndex / bridges.Length) % 2 == 0 ? 0 : 16 | BoundaryPolicy);
                    noise = bridgeIndex < 2 * bridges.Length ? 0 : .0001 * (1 << (bridgeIndex % 9));
                    history.MultiStarts++;
                    break;
                case 15:
                    int arm = ChooseArm(history.Arms, assigned, reductions.Length + additions.Length > 0);
                    int visit = assigned[arm]++;
                    batch.Arms[lane] = arm + 1;
                    noise = visit < 2 ? 0 : .00001 * (1 << (visit % 10));
                    policy = 16 | BoundaryPolicy | (visit & 1);
                    if (arm == 0)
                    {
                        int choice = visit % exchanges.Length;
                        Candidate donor = choice == 0 ? bounded ?? elites[0] : elites[0];
                        if (exchanges[choice] == null)
                        {
                            if (choice == 1 || choice == 5)
                                donor = elites[armRandom.Next(elites.Length)];
                            if (choice is 2 or 3 && limited.Length > 0)
                                donor = limited[armRandom.Next(limited.Length)] ?? bounded ?? donor;
                            bool correlated = choice != 5;
                            exchangeParents[choice] = donor;
                            exchanges[choice] = Exchange(donor, armRandom, choice >= 3 ? armRandom.Next(5, 10) : armRandom.Next(2, 6), correlated);
                            if (correlated && exchanges[choice] != null)
                                history.Correlated++;
                            if (exchanges[choice] != null)
                                history.Exchanges++;
                        }
                        batch.Parents[lane] = exchanges[choice] == null ? donor : exchangeParents[choice];
                        (exchanges[choice] ?? donor.Factors).CopyTo(values);
                        family = ExchangeMode;
                        if (visit % 4 == 1)
                            policy = 0;
                    }
                    else if (arm == 1)
                    {
                        bool down = reductions.Length > 0 && (additions.Length == 0 || visit % 2 == 0);
                        Candidate[] seeds = down ? reductions : additions;
                        Candidate transferred = seeds[(visit / 2) % seeds.Length];
                        batch.Parents[lane] = transferred;
                        transferred.Factors.CopyTo(values);
                        if (down)
                            history.DownStarts++;
                        else
                            history.AugmentedStarts++;
                        family = down ? 3 : AugmentMode;
                        if (visit % 4 < 2)
                            policy = 0;
                    }
                    else
                    {
                        Candidate stable = bounded ?? elites[0];
                        if (limited.Length > 0 && visit % 3 != 0)
                        {
                            int level = (round + visit) % limited.Length;
                            if (limited[level] != null && tierRepairs[level] == null)
                                stable = limited[level]!;
                        }
                        batch.Parents[lane] = stable;
                        stable.Factors.CopyTo(values);
                        family = Array.IndexOf(Modes, stable.Mode);
                        policy = RatioPolicy(NormRatio(stable.Factors) * (visit % 4 == 3 ? .97 : 1));
                        if (visit > 0)
                            noise = Math.Max(1e-8, noise * .01);
                    }
                    break;
                case 14:
                    int pick = structural ? lane / 6 : lane / 32;
                    Candidate input = (pick % 3) switch
                    {
                        0 => elites[0],
                        1 => bounded ?? elites[0],
                        _ => elites[pick % elites.Length]
                    };
                    batch.Parents[lane] = input;
                    input.Factors.CopyTo(values);
                    batch.Shear[lane] = true;
                    family = ShearMode;
                    policy = (pick % 3 == 0 ? 0 : 16) | (pick & 1);
                    noise = 0;
                    break;
                case 13:
                    int tier = plan[lane / 16];
                    TierState stats = history.Tiers[tier];
                    batch.Operations[lane] = "limit";
                    int cycle = visits[tier]++ / 2;
                    bool alternative = lane % 16 == 14;
                    bool tighten = alternative || cycle % 4 == 3;
                    noise = cycle == 0 ? 0 : .00005 * (1 << ((cycle - 1) % 10));
                    if (tierRepairs[tier] is double[] missing && !alternative && !tighten)
                    {
                        Span<double> keptTerms = values[..^missing.Length];
                        batch.Parents[lane] = limited[tier];
                        DeleteTerms(limited[tier]!.Factors, keptTerms, stats.Repairs++, true);
                        missing.CopyTo(values[keptTerms.Length..]);
                        family = 6;
                        noise = .001 * (1 << (cycle % 7));
                    }
                    else if (alternative && smaller[tier] is double[] grown && cycle % 4 == 2)
                    {
                        batch.Parents[lane] = lowerLimits[tier];
                        grown.CopyTo(values);
                        family = AugmentMode;
                        history.AugmentedStarts++;
                    }
                    else
                    {
                        Candidate? next = tier + 1 < limited.Length ? limited[tier + 1] : bounded;
                        Candidate basis = tighten ? next ?? bounded ?? elites[0] : limited[tier] ?? bounded ?? elites[0];
                        if (tighten && (tierRepairs[tier] != null && basis == limited[tier] || cycle % 4 == 1))
                            basis = bounded != null && bounded != limited[tier] ? bounded : elites[0];
                        batch.Parents[lane] = basis;
                        basis.Factors.CopyTo(values);
                        family = Array.IndexOf(Modes, basis.Mode);
                    }
                    policy = TierPolicy(tier) | (cycle & 1) | (tighten ? 256 : 0);
                    if (options.Explore && !tighten && tierRepairs[tier] == null && cycle % 2 == 0)
                        policy |= BoundaryPolicy;
                    if (tighten)
                        stats.Tightened++;
                    stats.Starts++;
                    history.NormStarts++;
                    break;
                case 10:
                    batch.Parents[lane] = elites[0];
                    batch.Operations[lane] = "warm";
                    elites[0].Factors.CopyTo(values);
                    family = Array.IndexOf(Modes, elites[0].Mode);
                    policy = 0;
                    noise = 0;
                    break;
                case 11:
                    Candidate seed = group % 3 == 0 ? bounded ?? elites[0] : group % 3 == 1 ? elites[0] : elites[group % elites.Length];
                    batch.Parents[lane] = seed;
                    batch.Operations[lane] = "bounded";
                    if (repair != null && seed == bounded)
                    {
                        // Keep the missing terms and absorb other products into the survivors.
                        Span<double> kept = values[..^repair.Length];
                        DeleteTerms(seed.Factors, kept, history.BoundedRepairs++, true);
                        repair.CopyTo(values[kept.Length..]);
                        family = 6;
                        noise = .002 * (1 << (group % 7));
                    }
                    else
                    {
                        seed.Factors.CopyTo(values);
                        family = Array.IndexOf(Modes, seed.Mode);
                        noise = group < 2 ? 0 : .0001 * (1 << (group % 10));
                    }
                    policy = 16 | (group % 4);
                    if ((policy & 2) != 0)
                        policy = (policy & ~2) | 8;
                    if (options.Explore && repair == null && seed == bounded && group % 2 == 0)
                        policy = 16 | BoundaryPolicy;
                    break;
                case 12:
                    int indexOfSeed = lane / 16;
                    int variant = indexOfSeed / additions.Length;
                    Candidate added = additions[indexOfSeed % additions.Length];
                    batch.Parents[lane] = added;
                    added.Factors.CopyTo(values);
                    family = AugmentMode;
                    policy = ((variant & 1) == 0 ? 0 : 16) | ((variant >> 1) & 1);
                    noise = variant < 2 ? 0 : .0001 * (1 << ((variant / 2 - 1) % 10));
                    history.AugmentedStarts++;
                    break;
                case 1 when elites.Length > 0 || source != null && rank < 48:
                    family = 4;
                    if (elites.Length > 0 && (group % 2 == 0 || source == null || rank == 48))
                    {
                        batch.Parents[lane] = elites[group % elites.Length];
                        elites[group % elites.Length].Factors.CopyTo(values);
                    }
                    else
                        DeleteTerms(source!, values, random.NextInt64());
                    Rebuild(values, random, random.Next(13, 33));
                    history.Rebuilds++;
                    noise = 0;
                    break;
                case 5 when structural || group % 2 == 0:
                    family = 5;
                    int first = random.Next(1, 512);
                    int second = random.Next(1, 511);
                    if (second >= first)
                        second++;
                    batch.Masks[lane] = Mask(first) | (Mask(second) << 12);
                    history.Quartets++;
                    break;
                case 9 or 7 when elites.Length > 0 && (kind == 9 || group % 2 == 0):
                    family = 6;
                    batch.Lift[lane] = true;
                    batch.Parents[lane] = elites[trapped ? 0 : group % elites.Length];
                    batch.Parents[lane]!.Factors.CopyTo(values);
                    noise = .002 * (1 << (group % 7));
                    break;
                case 0 when count == 4 && parents.Length > 0 && (source == null || round % 2 == 0):
                case 4 when parents.Length > 0:
                    family = 3;
                    long ordinal = history.Reductions++;
                    Candidate parent = parents[ordinal % parents.Length];
                    batch.Parents[lane] = parent;
                    noise = DeleteTerms(parent.Factors, values, ordinal / parents.Length, true) ? .005 * (1 + group % 8) : 0;
                    break;
                case 0 when source != null && rank < 48:
                    family = 0;
                    noise = DeleteTerms(source, values, history.Deletions++) ? .02 * (1 + group % 5) : 0;
                    break;
                case 2:
                case 6:
                    family = 2;
                    bool learned = (lane % 8 == 6 || count <= 6 && round % 2 == 1) && history.LearnedMask != 0 && elites.Length > 0;
                    batch.Masks[lane] = learned ? history.LearnedMask : Mask(1 + (int)(history.Probes++ % 511));
                    if (learned && group % 2 == 0)
                    {
                        batch.Parents[lane] = elites[0];
                        for (int term = 0; term < rank; term++)
                        {
                            int original = history.PairOrder?[term] ?? term;
                            elites[0].Factors.AsSpan(original * Width, Width).CopyTo(values[(term * Width)..]);
                        }
                        noise = .002 * (1 << (group / 2 % 7));
                    }
                    break;
                case 3 or 7 when elites.Length > 0:
                    int position = group + group / 2 + (lane % 8 == 7 ? 1 : 0);
                    Candidate elite = elites[position % elites.Length];
                    family = Array.IndexOf(Modes, elite.Mode);
                    batch.Parents[lane] = elite;
                    batch.Operations[lane] = "continuation";
                    elite.Factors.CopyTo(values);
                    noise = position < elites.Length ? 0 : .001 * (1 << (position / elites.Length % 8));
                    break;
            }
            batch.Families[lane] = family;
            batch.Policies[lane] = policy;
            batch.Repeatable[lane] = noise == 0 && !batch.Shear[lane] && !batch.Lift[lane];
            if ((policy & 16) != 0)
                history.BoundedStarts++;
            if ((policy & BoundaryPolicy) != 0)
                history.BoundaryStarts++;
            if ((policy & 1) != 0)
                history.GradientStarts++;
            if ((policy & 26) != 0)
                history.RegularizedStarts++;
            if ((policy & 4) != 0)
                history.RationalStarts++;
            if (noise != 0)
                for (int index = 0; index < values.Length; index++)
                    values[index] += noise * (2 * random.NextDouble() - 1);
            if (batch.Masks[lane] != 0)
                Pair(values, batch.Masks[lane]);
        }
        return batch;
    }

    private static (int Mask, double Score, int[]? Order) InferSymmetry(double[] values)
    {
        int rank = values.Length / Width;
        double[] normalized = new double[values.Length];
        for (int offset = 0; offset < values.Length; offset += 16)
        {
            double squared = 0;
            for (int index = offset; index < offset + 16; index++)
                squared += values[index] * values[index];
            if (squared == 0)
                continue;
            double scale = 1 / Math.Sqrt(squared);
            for (int index = offset; index < offset + 16; index++)
                normalized[index] = scale * values[index];
        }
        List<(int First, int Second, double Similarity)> pairs = new(rank * (rank - 1) / 2);
        for (int first = 0; first < rank; first++)
            for (int second = first + 1; second < rank; second++)
            {
                double similarity = 0;
                for (int index = 0; index < Width; index++)
                    similarity += Math.Abs(normalized[first * Width + index] * normalized[second * Width + index]);
                pairs.Add((first, second, similarity));
            }
        int[] order = new int[rank];
        int count = 0;
        bool[] assigned = new bool[rank];
        foreach (var pair in pairs.OrderByDescending(pair => pair.Similarity))
        {
            if (assigned[pair.First] || assigned[pair.Second])
                continue;
            order[count++] = pair.First;
            order[count++] = pair.Second;
            assigned[pair.First] = assigned[pair.Second] = true;
        }
        if (count < rank)
            order[count] = Array.IndexOf(assigned, false);
        var adjacent = ScorePairs(normalized, null);
        var matched = ScorePairs(normalized, order);
        return matched.Score > adjacent.Score ? matched : adjacent;
    }

    private static (int Mask, double Score, int[]? Order) ScorePairs(double[] normalized, int[]? order)
    {
        int rank = normalized.Length / Width;
        double[] products = new double[Width];
        for (int term = 0; term < rank; term += 2)
        {
            int partner = Math.Min(term + 1, rank - 1);
            int first = (order?[term] ?? term) * Width, second = (order?[partner] ?? partner) * Width;
            for (int index = 0; index < Width; index++)
                products[index] += normalized[first + index] * normalized[second + index];
        }
        int best = 0;
        double highest = double.NegativeInfinity;
        for (int code = 1; code <= 511; code++)
        {
            int mask = Mask(code);
            double score = 0;
            for (int index = 0; index < Width; index++)
                score += Sign(mask, index) * products[index];
            if (score > highest)
            {
                highest = score;
                best = mask;
            }
        }
        return (best, highest / (3 * ((rank + 1) / 2)), order);
    }

    private static double[] Profile(Candidate candidate)
    {
        double[] norms = new double[candidate.Rank];
        for (int term = 0; term < candidate.Rank; term++)
            norms[term] = Math.Log(1 + TermNorm(candidate.Factors, term * Width));
        Array.Sort(norms);
        return norms;
    }

    private static Candidate[] SelectPopulation(IEnumerable<Candidate> candidates, Progress? progress = null)
    {
        Candidate[] ordered = candidates.OrderBy(item => item.Loss).DistinctBy(item => Fingerprint(item.Factors)).ToArray();
        if (ordered.Length == 0)
            return [];
        Candidate? bounded = ordered.FirstOrDefault(item => FitsScale(item.Factors));
        Candidate?[] limited = NormLeaders(ordered);
        bool trapped = MissingProducts(ordered[0]) != null;
        bool boundedTrap = bounded != null && (bounded == ordered[0] ? trapped : MissingProducts(bounded) != null);
        if (trapped || boundedTrap)
        {
            Candidate[] diverse = [ordered[0], .. ordered.Skip(1).Where(item =>
                item == bounded || limited.Contains(item) || (!trapped && !FitsScale(item.Factors)) || MissingProducts(item) == null)];
            if (progress != null)
                progress.TrappedAlternatives += ordered.Length - diverse.Length;
            ordered = diverse;
        }
        List<Candidate> selected = ordered.DistinctBy(item => item.Mode).ToList();
        Candidate compact = ordered.MinBy(item => CompactScore(item.Factors, item.Loss))!;
        if (!selected.Contains(compact))
            selected.Add(compact);
        if (bounded != null && !selected.Contains(bounded))
            selected.Add(bounded);
        if (progress != null && bounded != null && QualityLeader(ordered, bounded) is { } preferred && !selected.Contains(preferred))
            selected.Add(preferred);
        foreach (Candidate candidate in limited.OfType<Candidate>())
            if (!selected.Contains(candidate))
                selected.Add(candidate);
        if (boundedTrap)
        {
            Candidate? alternate = ordered.FirstOrDefault(item => item != bounded && FitsScale(item.Factors) && MissingProducts(item) == null);
            if (alternate != null && !selected.Contains(alternate))
                selected.Add(alternate);
        }
        List<double[]> profiles = selected.Select(Profile).ToList();
        foreach (Candidate candidate in ordered)
        {
            if (selected.Count >= PopulationLimit)
                break;
            double[] profile = Profile(candidate);
            if (profiles.Any(other =>
            {
                double distance = 0;
                for (int index = 0; index < profile.Length; index++)
                    distance += Math.Abs(profile[index] - other[index]);
                return distance < .025 * profile.Length;
            }))
                continue;
            selected.Add(candidate);
            profiles.Add(profile);
        }
        return selected.OrderBy(item => item.Loss).ToArray();
    }

    private static void TestPopulation()
    {
        if (!ParseRanks("34-36,47,35").SequenceEqual(new[] { 47, 36, 35, 34 }) || ParseRanks("all").Length != 15)
            throw new InvalidOperationException("Incorrect rank selection");
        Progress[] progress = [new() { Gain = 1 }, new(), new()];
        foreach (int walks in new[] { 4, 5, 128, 8191, 8192 })
        {
            int[] sizes = Allocate(walks, progress);
            if (sizes.Sum() != walks * progress.Length || sizes.Any(size => size < Math.Max(4, walks / 2) || size > 8192) ||
                walks == 128 && sizes[0] <= sizes[1])
                throw new InvalidOperationException("Invalid adaptive budget");
        }
        double[] labels = new double[48 * Width];
        for (int term = 0; term < 48; term++)
            labels[term * Width] = term;
        foreach (int rank in new[] { 46, 47 })
        {
            HashSet<long> seen = [];
            double[] remaining = new double[rank * Width];
            int count = rank == 46 ? 1128 : 48;
            for (int ordinal = 0; ordinal < count; ordinal++)
            {
                if (DeleteTerms(labels, remaining, ordinal))
                    throw new InvalidOperationException("Deletion cycle ended early");
                long bits = 0;
                for (int term = 0; term < rank; term++)
                    bits |= 1L << (int)remaining[term * Width];
                if (!seen.Add(bits))
                    throw new InvalidOperationException("Repeated deletion");
            }
            if (!DeleteTerms(labels, remaining, count))
                throw new InvalidOperationException("Incorrect deletion cycle");
        }
        double[] shared = new double[2 * Width], merged = new double[Width];
        shared[0] = 2;
        shared[16] = -3;
        shared[32] = shared[Width] = shared[Width + 16] = shared[Width + 33] = 1;
        DeleteTerms(shared, merged, 0, true);
        if (merged[32] != -6 || merged[33] != 1)
            throw new InvalidOperationException("Incorrect shared-factor merge");
        Random random = new(123);
        double[] factors = Enumerable.Range(0, 36 * Width).Select(_ => random.NextDouble()).ToArray();
        Pair(factors, Mask(321));
        for (int index = 0; index < Width; index++)
            (factors[index], factors[Width * 2 + index]) = (factors[Width * 2 + index], factors[index]);
        (int mask, double score, int[]? order) = InferSymmetry(factors);
        if (mask != Mask(321) || Math.Abs(1 - score) > 1e-12 || order == null)
            throw new InvalidOperationException("Failed to infer paired signs");
        Candidate parent = new(36, 0, 0, mask, 0, "paired", 1, factors);
        Candidate[] parents = SelectPopulation([parent, parent with { Loss = 2 }, parent with { Mode = "random", Loss = 3 }]);
        if (parents.Length != 1 || parents[0] != parent)
            throw new InvalidOperationException("Population selection failed");
        Progress state = new();
        Batch batch = Initialize(new(1, 8, 32, [36, 34], null), 0, 34, null, [], state, parents, 8);
        if (state.Reductions != 1 || batch.Families[4] != 3)
            throw new InvalidOperationException("No progressive reduction");
    }
}
