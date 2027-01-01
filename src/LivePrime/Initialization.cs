using System.Text.Json;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Compress an orbit residual using a linked row and inverse
        // column shear. Score the sparse tensor first and replay the full
        // factors after each accepted move. This is a change of basis only;
        // BasisInv records H_a = M_a^{-1} so original <2, 2, 2> projections stay preserved.
        internal static (int[] X, int Errors) SparseOrbit(int[] x, int p, int initial, int maxSteps = 64)
        {
            var (sparse, errors, _) = SparseOrbitWithFrame(x, p, initial, maxSteps);
            return (sparse, errors);
        }

        internal static (int[] X, int Errors, int[] BasisInv48) SparseOrbitWithFrame(int[] x, int p, int initial, int maxSteps = 64)
        {
            if (initial is < 1 or > 4096 || maxSteps < 1 || x.Length % Width != 0 || x.Length / Width is < 40 or > 47 ||
                x.Any(v => v < 0 || v >= p) || !HasProducts(x))
                throw new InvalidDataException("Invalid orbit start");
            int[] residual = FieldResidual(x, p);
            if (CountNonzero(residual) != initial)
                throw new InvalidDataException("Orbit error mismatch");
            int[] basisInv = IdentityFrame48();
            int errors = initial;
            var delta = new int[4096];
            var changed = new int[3 * initial];
            for (int step = 0; step < maxSteps && errors > 1; step++)
            {
                var ids = Enumerable.Range(0, 4096).Where(i => residual[i] != 0).ToArray();
                int best = errors;
                (int Axis, int I, int J, int Scale) move = default;
                for (int a = 0; a < 3; a++)
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            if (i != j)
                                for (int v = 1; v < p; v++)
                                {
                                    int row = 10 - 4 * a, col = 8 - 4 * ((a + 2) % 3);
                                    int count = 0;
                                    foreach (int id in ids)
                                    {
                                        bool left = ((id >> row) & 3) == j, right = ((id >> col) & 3) == i;
                                        int u = (i - j) << row, w = (j - i) << col;
                                        if (left)
                                        {
                                            changed[count++] = id + u;
                                            delta[id + u] += v * residual[id];
                                        }
                                        if (right)
                                        {
                                            changed[count++] = id + w;
                                            delta[id + w] -= v * residual[id];
                                        }
                                        if (left && right)
                                        {
                                            changed[count++] = id + u + w;
                                            delta[id + u + w] -= v * v * residual[id];
                                        }
                                    }
                                    int score = errors;
                                    for (int k = 0; k < count; k++)
                                    {
                                        int h = changed[k];
                                        if (delta[h] == 0)
                                            continue;
                                        if (residual[h] == 0)
                                            score++;
                                        if ((residual[h] + delta[h]) % p == 0)
                                            score--;
                                        delta[h] = 0;
                                    }
                                    if (score >= best)
                                        continue;
                                    best = score;
                                    move = (a, i, j, v);
                                }
                if (best == errors)
                    break;
                var y = x.ToArray();
                for (int t = 0; t < x.Length; t += Width)
                    for (int k = 0; k < 4; k++)
                    {
                        int row = t + 16 * move.Axis + k, col = t + 16 * ((move.Axis + 2) % 3) + 4 * k;
                        y[row + 4 * move.I] = Mod(x[row + 4 * move.I] + move.Scale * x[row + 4 * move.J], p);
                        y[col + move.J] = Mod(x[col + move.J] - move.Scale * x[col + move.I], p);
                    }
                for (int r = 0; r < 4; r++)
                    basisInv[16 * move.Axis + 4 * r + move.J] =
                        Mod(basisInv[16 * move.Axis + 4 * r + move.J] - move.Scale * basisInv[16 * move.Axis + 4 * r + move.I], p);
                x = y;
                residual = FieldResidual(x, p);
                if (CountNonzero(residual) != best)
                    throw new InvalidDataException("Orbit basis replay");
                errors = best;
            }
            return (x, errors, basisInv);
        }

        internal void RefreshLaneDualFrameMetrics(PrimeLane lane)
        {
            int w = lane.Rank * Width, p = lane.P;
            if (lane.FeasibleBest.Length == w)
            {
                var sub = Evaluate216(lane.FeasibleBest, p, lane.BasisInv, FieldResidual(lane.FeasibleBest, p));
                lane.FeasibleDeficientBlocks = sub.DeficientBlocks;
                lane.FeasibleBlockDeficit = sub.TotalDeficit;
                lane.FeasibleMinBlockActive = sub.MinActive;
                lane.FeasibleSpanDeficient = sub.SpanDeficientBlocks;
                lane.FeasiblePairedDeficient = sub.PairedDeficientBlocks;
                lane.FeasibleLocalRankSumDeficient = sub.LocalRankSumDeficientBlocks;
                lane.FeasibleExactBlocks = sub.ExactBlocks;
            }
            var prevFloorBest = lane.FloorBest;
            var prevBlockBest = lane.BlockBest;
            var prevExactBest = lane.ExactBlockBest;
            var prevCleanBest = lane.CleanBest;
            var prevCleanStruct = lane.CleanStructBest;
            var prevCleanAlt = lane.CleanAlt;
            lane.FloorBest = [];
            lane.FloorBestErrors = 4097;
            lane.FloorBestCrossFloor = 64;
            lane.FloorBestMinCrossRank = 0;
            lane.BlockBest = [];
            lane.BlockBestDeficient = 217;
            lane.BlockBestDeficit = 1512;
            lane.BlockBestMinActive = 0;
            lane.BlockBestSpanDeficient = 217;
            lane.BlockBestSpanDeficit = 2592;
            lane.BlockBestPairedDeficient = 217;
            lane.BlockBestLocalRankSumDeficient = 217;
            lane.BlockBestExactBlocks = 0;
            lane.BlockBestErrors = 4097;
            lane.ExactBlockBest = [];
            lane.ExactBlockBestCount = 0;
            lane.ExactBlockBestDeficient = 217;
            lane.ExactBlockBestSpanDeficient = 217;
            lane.ExactBlockBestPairedDeficient = 217;
            lane.ExactBlockBestLocalRankSumDeficient = 217;
            lane.ExactBlockBestErrors = 4097;
            lane.CleanBest = [];
            lane.CleanBestErrors = 4097;
            lane.CleanBestTargetHoles = 64;
            lane.CleanBestExactBlocks = 0;
            lane.CleanBestInvisibleErrors = 4097;
            lane.CleanBestNonlinearCover = 99;
            lane.CleanBestNormalWeight = 4097;
            lane.CleanBestMaxResidualRank = 17;
            lane.CleanBestShearFailures = 9;
            lane.CleanFirstFailingShear = -1;
            lane.CleanBestPlaneCutFailures = 13;
            lane.CleanFirstFailingPlaneCut = -1;
            lane.CleanStructBest = [];
            lane.CleanStructErrors = 4097;
            lane.CleanStructTargetHoles = 64;
            lane.CleanStructExactBlocks = 0;
            lane.CleanStructMaxResidualRank = 17;
            lane.CleanStructShearFailures = 9;
            lane.CleanStructPlaneCutFailures = 13;
            lane.CleanAlt = [];
            lane.CleanAltErrors = 4097;
            lane.CleanAltExactBlocks = 0;
            lane.CleanAltNonlinearCover = 99;
            PrimeLane.ParetoPoint[] prevPareto;
            lock (lane.windowGate)
            {
                prevPareto = lane.ParetoFrontier.ToArray();
                lane.ParetoFrontier.Clear();
            }
            long savedFeasGains = lane.FeasibleGains, savedFloorGains = lane.FloorEscapeGains, savedCrossGains = lane.CrossRankGains;
            long savedTargetGains = lane.TargetRecoveryGains, savedBlockGains = lane.BlockGains;
            long savedExactGains = lane.ExactBlockGains, savedCleanGains = lane.CleanGains;
            long savedCleanOffers = lane.CleanAboveCeilingOffers, savedCleanReturns = lane.CleanBelowCeilingReturns;
            long savedLastGain = lane.LastGain;
            int savedStagnantStreak = lane.StagnantJointStreak;
            int savedCleanBudget = lane.CleanExploreBudget;
            foreach (var cand in new[] { lane.FeasibleBest, prevFloorBest, prevBlockBest, prevExactBest, lane.CrossBest, lane.RepairBest, prevCleanBest, prevCleanStruct, prevCleanAlt })
            {
                if (cand.Length != w)
                    continue;
                int[] cRes = FieldResidual(cand, p);
                UpdateFeasibleChampions(lane, cand, cRes.Count(v => v != 0), out _, residual: cRes, isRefresh: true);
            }
            foreach (var pt in prevPareto)
            {
                if (pt.Factors.Length != w)
                    continue;
                int[] cRes = FieldResidual(pt.Factors, p);
                UpdateFeasibleChampions(lane, pt.Factors, cRes.Count(v => v != 0), out _,
                    residual: cRes, isRefresh: true);
            }
            lane.FeasibleGains = savedFeasGains;
            lane.FloorEscapeGains = savedFloorGains;
            lane.CrossRankGains = savedCrossGains;
            lane.TargetRecoveryGains = savedTargetGains;
            lane.BlockGains = savedBlockGains;
            lane.ExactBlockGains = savedExactGains;
            lane.CleanGains = savedCleanGains;
            lane.CleanAboveCeilingOffers = savedCleanOffers;
            lane.CleanBelowCeilingReturns = savedCleanReturns;
            lane.CleanExploreBudget = savedCleanBudget;
            lane.LastGain = savedLastGain;
            lane.StagnantJointStreak = savedStagnantStreak;
            RevalidateCleanStructBest(lane, prevCleanBest, prevCleanStruct);
            RevalidateCleanAlt(lane, prevCleanBest, prevCleanAlt);
        }

        private void AddPrime(int p, string name, int[] x, int errors, int[]? basisInv = null)
        {
            int rank = x.Length / Width;
            if (rank is < 40 or > 47 || rank * Width != x.Length || !HasProducts(x) ||
                x.Any(v => v < 0 || v >= p) || CountFieldErrors(x, p) != errors)
                throw new InvalidDataException($"Invalid prime start {name} mod {p}");
            var lane = PrimeLanes.Find(l => l.P == p && l.Rank == rank && l.Origin == name);
            if (lane == null)
            {
                lane = new() { P = p, Rank = rank, Origin = name, Errors = 4097 };
                PrimeLanes.Add(lane);
            }
            lane.OwnerState = this;
            lane.EnsureSessionBaselines();
            bool bridged = name.StartsWith("loop/", StringComparison.Ordinal) || name.StartsWith("tied/", StringComparison.Ordinal);
            bool rawImproved = !(lane.Best.Length > 0 && FullStructure(lane.Best, p) && !FullStructure(x, p)) && errors < lane.Errors;
            bool changedFrame = false;
            // Store explicit 48-int frames verbatim (including IdentityFrame48()) so an explicit identity frame
            // is distinguished from an unknown empty [] frame and is never overwritten by a weaker sheared orbit.
            // Restrict unknown-frame backfills to fresh lanes or candidates matching the incumbent leader.
            bool canBackfillUnknownFrame = lane.BasisInv.Length != 48 &&
                (lane.Best.Length != rank * Width || x.AsSpan().SequenceEqual(lane.Best));
            if (basisInv is { Length: 48 } && (rawImproved || canBackfillUnknownFrame))
            {
                bool prevIsId = IsIdentityFrame48(lane.BasisInv);
                bool nextIsId = IsIdentityFrame48(basisInv);
                changedFrame = prevIsId != nextIsId ||
                    (!nextIsId && !lane.BasisInv.AsSpan().SequenceEqual(basisInv));
                lane.BasisInv = (int[])basisInv.Clone();
            }
            if (rawImproved)
            {
                lane.Current = lane.Best = x;
                lane.Errors = errors;
                EnsureBaselineSupport(lane);
                lane.LastGain = lane.Visits;
                if (bridged)
                    lane.PendingBurst = 6;
            }
            if (changedFrame)
                RefreshLaneDualFrameMetrics(lane);
            UpdateFeasibleChampions(lane, x, errors, out bool feasRecord);
            if (feasRecord && bridged)
            {
                lane.Current = x;
                lane.PendingBurst = 6;
            }
        }

        internal void AddPrimeForTest(int p, string name, int[] x, int errors, int[]? basisInv = null) =>
            AddPrime(p, name, x, errors, basisInv);

        private void ImportCleanLowerSeeds()
        {
            if (!Skip47)
                return;
            const string seedPath = "fixtures/field/clean_lower40_45.json";
            if (!File.Exists(seedPath))
                return;
            using var doc = JsonDocument.Parse(File.ReadAllBytes(seedPath));
            if (!doc.RootElement.TryGetProperty("Live", out var liveEl) ||
                !liveEl.TryGetProperty("PrimeLanes", out var lanesEl))
                return;
            foreach (var row in lanesEl.EnumerateArray())
            {
                int p = row.GetProperty("P").GetInt32();
                int r = row.GetProperty("Rank").GetInt32();
                string origin = row.GetProperty("Origin").GetString() ?? "";
                int[] f = row.GetProperty("FeasibleBest").Deserialize<int[]>() ?? [];
                if (r is < 40 or > 46 || f.Length != r * Width || !FullFeasible(f, p))
                    throw new InvalidDataException($"Invalid clean lower seed {origin} R{r} mod {p}");
                int[] res = FieldResidual(f, p);
                int err = res.Count(v => v != 0);
                var sub = Evaluate216(f, p, null, res);
                if (sub.DeficientBlocks != 0 || sub.SpanDeficientBlocks != 0 ||
                    sub.PairedDeficientBlocks != 0 || sub.LocalRankSumDeficientBlocks != 0)
                    throw new InvalidDataException($"Clean lower seed {origin} R{r} mod {p} fails four-law verification");

                string groupTag = origin.Contains('/', StringComparison.Ordinal)
                    ? origin[(origin.LastIndexOf('/') + 1)..]
                    : origin;
                var lane = PrimeLanes
                    .Where(l => l.P == p && l.Rank == r && l.Origin != "trace" &&
                        (l.BasisInv.Length != 48 || IsIdentityFrame48(l.BasisInv)))
                    .OrderBy(l => l.Origin == origin ? 0 : l.Origin.EndsWith("/" + groupTag, StringComparison.Ordinal) ? 1 : 2)
                    .ThenBy(l => l.FeasibleErrors)
                    .FirstOrDefault();
                if (lane == null)
                {
                    if (!Skip47)
                        continue;
                    string cleanOrigin = $"clean/{groupTag}";
                    AddPrime(p, cleanOrigin, f, err);
                    lane = PrimeLanes.Find(l => l.P == p && l.Rank == r && l.Origin == cleanOrigin)!;
                }
                lane.OwnerState = this;
                lane.EnsureSessionBaselines();
                if (lane.CleanBest.Length != r * Width || err < lane.CleanBestErrors)
                {
                    UpdateProtectedCleanArchive(lane, f, err, res, in sub, isRefresh: true, out bool seeded);
                    if (seeded && lane.CleanExploreBudget == 0)
                        lane.CleanExploreBudget = 16;
                    if (err <= BlockErrorCeiling(r))
                        UpdateFeasibleChampions(lane, f, err, out _, residual: res, precheckedFeasible: true, precomputedSub216: sub, isRefresh: true);
                }
            }
        }

        private void ImportLowerFrontierSeeds()
        {
            if (!Skip47)
                return;
            const string frontierPath = "fixtures/field/lower_frontier40_46.json";
            if (!File.Exists(frontierPath))
                return;
            using var doc = JsonDocument.Parse(File.ReadAllBytes(frontierPath));
            if (!doc.RootElement.TryGetProperty("FrontierLanes", out var lanesEl))
                return;

            foreach (var row in lanesEl.EnumerateArray())
            {
                int p = row.GetProperty("P").GetInt32();
                int r = row.GetProperty("Rank").GetInt32();
                string origin = row.GetProperty("Origin").GetString() ?? "clean/frontier";
                if (r is < 40 or > 46)
                    continue;
                string groupTag = origin.Contains('/', StringComparison.Ordinal)
                    ? origin[(origin.LastIndexOf('/') + 1)..]
                    : origin;

                if (row.TryGetProperty("CleanBest", out var cleanEl) && cleanEl.ValueKind == JsonValueKind.Array)
                {
                    int[] f = cleanEl.Deserialize<int[]>() ?? [];
                    if (f.Length != r * Width || !FullFeasible(f, p))
                        throw new InvalidDataException($"Invalid frontier clean seed {origin} R{r} mod {p}");
                    int[] res = FieldResidual(f, p);
                    int err = res.Count(v => v != 0);
                    var sub = Evaluate216(f, p, null, res);
                    if (sub.DeficientBlocks != 0 || sub.SpanDeficientBlocks != 0 ||
                        sub.PairedDeficientBlocks != 0 || sub.LocalRankSumDeficientBlocks != 0)
                        throw new InvalidDataException($"Frontier clean seed {origin} R{r} mod {p} fails four-law verification");

                    var lane = PrimeLanes
                        .Where(l => l.P == p && l.Rank == r && l.Origin != "trace" &&
                            (l.BasisInv.Length != 48 || IsIdentityFrame48(l.BasisInv)))
                        .OrderBy(l => l.Origin == origin ? 0 : l.Origin.EndsWith("/" + groupTag, StringComparison.Ordinal) ? 1 : 2)
                        .ThenBy(l => l.CleanBest.Length == r * Width ? l.CleanBestErrors : 4097)
                        .FirstOrDefault();
                    if (lane == null)
                    {
                        string cleanOrigin = $"clean/{groupTag}";
                        AddPrime(p, cleanOrigin, f, err);
                        lane = PrimeLanes.Find(l => l.P == p && l.Rank == r && l.Origin == cleanOrigin)!;
                    }
                    lane.OwnerState = this;
                    lane.EnsureSessionBaselines();
                    if (lane.CleanBest.Length != r * Width || err < lane.CleanBestErrors)
                    {
                        UpdateProtectedCleanArchive(lane, f, err, res, in sub, isRefresh: true, out bool seeded);
                        if (seeded && lane.CleanExploreBudget == 0)
                            lane.CleanExploreBudget = 16;
                        if (err <= BlockErrorCeiling(r))
                            UpdateFeasibleChampions(lane, f, err, out _, residual: res, precheckedFeasible: true, precomputedSub216: sub, isRefresh: true);
                    }

                    if (row.TryGetProperty("CleanAlt", out var altEl) && altEl.ValueKind == JsonValueKind.Array)
                    {
                        int[] altF = altEl.Deserialize<int[]>() ?? [];
                        if (altF.Length == r * Width && FullFeasible(altF, p))
                        {
                            int[] altRes = FieldResidual(altF, p);
                            int altErr = altRes.Count(v => v != 0);
                            var altSub = Evaluate216(altF, p, null, altRes);
                            if (altSub.DeficientBlocks == 0 && altSub.SpanDeficientBlocks == 0 &&
                                altSub.PairedDeficientBlocks == 0 && altSub.LocalRankSumDeficientBlocks == 0)
                            {
                                UpdateProtectedCleanArchive(lane, altF, altErr, altRes, in altSub, isRefresh: true, out _);
                            }
                        }
                    }
                }

                if (row.TryGetProperty("FeasibleBest", out var feasEl) && feasEl.ValueKind == JsonValueKind.Array)
                {
                    int[] feasF = feasEl.Deserialize<int[]>() ?? [];
                    string feasOrig = row.TryGetProperty("FeasibleOrigin", out var foEl)
                        ? (foEl.GetString() ?? origin)
                        : origin;
                    if (feasF.Length == r * Width && FullFeasible(feasF, p))
                    {
                        int[] feasRes = FieldResidual(feasF, p);
                        int feasErr = feasRes.Count(v => v != 0);
                        var fLane = PrimeLanes
                            .Where(l => l.P == p && l.Rank == r && l.Origin != "trace" &&
                                (l.BasisInv.Length != 48 || IsIdentityFrame48(l.BasisInv)))
                            .OrderBy(l => l.Origin == feasOrig ? 0 : 1)
                            .ThenBy(l => l.FeasibleErrors)
                            .FirstOrDefault();
                        if (fLane == null)
                        {
                            AddPrime(p, feasOrig, feasF, feasErr);
                            fLane = PrimeLanes.Find(l => l.P == p && l.Rank == r && l.Origin == feasOrig)!;
                        }
                        fLane.OwnerState = this;
                        fLane.EnsureSessionBaselines();
                        if (feasErr < fLane.FeasibleErrors)
                            UpdateFeasibleChampions(fLane, feasF, feasErr, out _, residual: feasRes, precheckedFeasible: true, isRefresh: true);
                    }
                }
            }
        }

        private void SeedColdStartFeasibleLanes()
        {
            if (PrimeLanes.Any(l => l.Visits > 0))
                return;
            var pending = PrimeLanes
                .Where(l => (!Skip47 || l.Rank <= 46) && l.Rank >= 40 &&
                    l.Best.Length == l.Rank * Width &&
                    (l.FeasibleBest.Length != l.Rank * Width || !FullFeasible(l.Best, l.P)))
                .ToArray();
            if (pending.Length == 0)
                return;

            var repaired = new (int[] Fx, int Ferr, int Absorbed)[pending.Length];
            Parallel.For(0, pending.Length, i =>
            {
                var lane = pending[i];
                var (fx, ferr, abs) = AbsorbAndRefill(lane.Best, lane.P);
                if (ferr > 0)
                    CanonicalizeProductGaugeHeight(fx, lane.P);
                repaired[i] = (fx, ferr, abs);
            });

            for (int i = 0; i < pending.Length; i++)
            {
                var lane = pending[i];
                var (fx, ferr, abs) = repaired[i];
                lane.Absorptions += abs;
                if (ferr == 0)
                {
                    QueueWorkerHit(fx, lane.P);
                    continue;
                }
                if (FullFeasible(fx, lane.P))
                    UpdateFeasibleChampions(lane, fx, ferr, out _, isRefresh: true);
            }
        }

        internal void InitializePrimes()
        {
            InitializeIndependent();
            foreach (var lane in PrimeLanes)
            {
                lane.OwnerState = this;
                lane.EnsureSessionBaselines();
                if (Skip47 && lane.Rank == 47)
                    continue;
                EnsureBaselineSupport(lane);
                if (lane.CrossBest.Length == lane.Rank * Width && lane.CrossBestTargetHoles >= 64)
                    lane.CrossBestTargetHoles = CountTargetHoles(FieldResidual(lane.CrossBest, lane.P));
                if (lane.RepairBest.Length == lane.Rank * Width)
                    lane.MinRepairBound = MinReplacementBound(lane.RepairBest, lane.P, basisInv48: lane.BasisInv);
                RefreshLaneDualFrameMetrics(lane);
                if (lane.Best.Length == lane.Rank * Width && FullFeasible(lane.Best, lane.P))
                    UpdateFeasibleChampions(lane, lane.Best, lane.Errors, out _);
            }
            ImportCleanLowerSeeds();
            ImportLowerFrontierSeeds();
            SeedPanel244LowerLanes();
            RunInitialCrossPrimeCleanTransfer();
            if (Skip47)
            {
                foreach (var lane in PrimeLanes)
                {
                    if (lane.Rank is >= 40 and <= 46 && lane.CleanBest.Length == lane.Rank * Width)
                        EnqueueCleanCpuPolish(lane, lane.CleanBest, lane.CleanBestErrors);
                }
            }
            if (!PrimeLanes.Any(l => l.Origin == "allgpu" && l.Rank == (Skip47 ? 46 : 47)))
            {
                foreach (int p in new[] { 7, 11, 13 })
                    foreach (string name in new[] { "allgpu", "sparse", "groups/D4", "groups/S3xC2", "groups/A4" })
                    {
                        using var file = File.OpenRead($"fixtures/field/{name}/p{p}.json");
                        using var doc = JsonDocument.Parse(file);
                        var row = doc.RootElement;
                        int[] x = row.GetProperty("factors").Deserialize<int[]>()!;
                        if (row.GetProperty("prime").GetInt32() != p || x.Length != 47 * Width)
                            throw new InvalidDataException("Incompatible prime controls");
                        if (!Skip47)
                            AddPrime(p, name, x, row.GetProperty("errors").GetInt32());
                        var y = x[..(46 * Width)];
                        AddPrime(p, name, y, CountFieldErrors(y, p));
                    }
            }
            SeedColdStartFeasibleLanes();
        }
    }
}
