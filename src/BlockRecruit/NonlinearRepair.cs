internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        internal enum NonlinearRepairOutcome
        {
            Failed = 0,
            StrictFullCover = 1,
            PartialExploratory = 2,
        }

        internal readonly record struct NonlinearCoverageMetrics(
            int InvisibleErrors,
            int ColdErrors,
            int SelectedSupportCovered,
            int ActualContribCovered,
            int ExactCoeffCleared,
            int HomogeneousQuiet = 0,
            HomogeneousCheck FullCheck = default,
            bool AdaptiveTried = false,
            bool AdaptiveKept = false,
            bool ProjectedTested = false,
            bool ProjectedInitialCompatible = false,
            bool ProjectedCompatible = false,
            int ProjectedReselections = 0,
            bool AlternatingCokernelTried = false,
            bool AlternatingCokernelQuiet = false,
            bool EnforcedSingleLegHelpers = false,
            bool ShortlistSwitched = false,
            bool CoupledTried = false,
            int CoupledEvaluated = 0,
            bool CoupledKept = false,
            int CoupledProjected = 0,
            int CoupledPairs = 0,
            int CoupledCompletePairs = 0,
            bool CoupledPairKept = false,
            int CoupledRowsCleared = 0);

        private readonly record struct NonlinearTrial(NonlinearScore Score, ulong Mask, bool AdaptivePivot, bool FromAlt);

        internal readonly record struct NonlinearScore(int Errors, int Invisible, int Cold, int Cleared,
            bool FullCover, int Covered, int Exact, HomogeneousCheck Check)
        {
            internal bool Improves(NonlinearScore best, int target)
            {
                if (best.Errors == 0)
                    return false;
                if (Errors == 0)
                    return true;
                if (FullCover != best.FullCover)
                    return FullCover;
                if (!FullCover && Covered != best.Covered)
                    return Covered > best.Covered;
                if (Check.LinearCompatible != best.Check.LinearCompatible)
                    return Check.LinearCompatible;
                if (Cold != best.Cold)
                    return Cold < best.Cold;
                return Cost(target) < best.Cost(target);
            }

            // Keep one alternative that reduces the full parent-quotient discrepancy.
            // Allow the same four-error margin as the early exit and preserve the
            // incumbent's progress up to the witness target.
            internal bool ShortlistAgainst(NonlinearScore incumbent, NonlinearScore? other, int target)
            {
                if (incumbent.Errors == 0 || Errors > incumbent.Errors + 4 ||
                    FullCover != incumbent.FullCover || Covered != incumbent.Covered ||
                    Check.LinearCompatible != incumbent.Check.LinearCompatible ||
                    Cold > incumbent.Cold || Invisible > incumbent.Invisible ||
                    Exact < incumbent.Exact || Cleared < Math.Min(incumbent.Cleared, target) ||
                    Check.Violations >= incumbent.Check.Violations)
                    return false;
                return other is not { } rival || Check.Violations < rival.Check.Violations ||
                    (Check.Violations == rival.Check.Violations && Improves(rival, target));
            }

            // The discrepancy count depends on pivot order. After checking actual
            // linear compatibility, value one error as two discrepancies.
            private int Cost(int target) =>
                2 * (Errors + 8 * Invisible - 6 * Cleared - 6 * Exact - (Cleared >= target ? 8 : 0)) + Check.Violations;
        }

        internal static int TargetNonlinearProductWidth(int rank, int coverMin, Random rng, bool initClean = false,
            bool allowPartialCover = false, int witnessCount = 0)
        {
            int safeRank = Math.Max(1, rank);
            if (initClean && coverMin == 0)
            {
                if (witnessCount > 0)
                {
                    int maxW = Math.Clamp(safeRank - 10, Math.Min(safeRank, 2), Math.Min(safeRank, 12));
                    return Math.Clamp(8 + rng.Next(5), Math.Min(8, maxW), maxW);
                }
                int maxSmall = Math.Min(safeRank, 4);
                return Math.Clamp(2 + rng.Next(3), Math.Min(2, maxSmall), maxSmall);
            }
            int band = safeRank >= 46
                ? 2 + rng.Next(3)
                : safeRank == 45
                    ? 3 + rng.Next(3)
                    : safeRank >= 42
                        ? 4 + rng.Next(3)
                        : 6 + rng.Next(3);
            int maxCap = allowPartialCover
                ? Math.Max(2, Math.Min(safeRank - 10, 8))
                : Math.Max(2, Math.Min(safeRank - 8, 16));
            maxCap = Math.Min(safeRank, maxCap);
            if (witnessCount > 0 && (!allowPartialCover || initClean))
                band = Math.Max(band, 8 + rng.Next(5));
            return Math.Clamp(Math.Max(band, coverMin), Math.Min(2, maxCap), maxCap);
        }

        internal static int TargetLinearHelperWidth(int rank, Random rng) =>
            Math.Min(rank, rank >= 45 ? 12 + 4 * rng.Next(3) : 16 + 4 * rng.Next(3));

        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds,
            out int witnessesCleared, out bool stillObstructed) =>
            TryMultiProductNonlinearRepair(baseX, p, evalBasis, lockedExactBlocks, rng,
                out escapedX, out nonlinearMask, out helperWindowIds, out _,
                out _, out witnessesCleared, out stillObstructed, out _,
                out _, out _, strictSingleLegHelpers: true, allowPartialCover: false);

        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds, out int[] helperAxes,
            out int beforeHelperWitnessesCleared, out int witnessesCleared, out bool stillObstructed,
            out (int Cell, int Weight)[][] baseWitnesses, bool strictSingleLegHelpers = true) =>
            TryMultiProductNonlinearRepair(baseX, p, evalBasis, lockedExactBlocks, rng,
                out escapedX, out nonlinearMask, out helperWindowIds, out helperAxes,
                out beforeHelperWitnessesCleared, out witnessesCleared, out stillObstructed,
                out baseWitnesses, out _, out _, strictSingleLegHelpers, allowPartialCover: !strictSingleLegHelpers);

        // Pick disjoint products, apply two-leg changes to clear the selected
        // witnesses, then reduce collateral with linear helpers outside the cover.
        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds, out int[] helperAxes,
            out int beforeHelperWitnessesCleared, out int witnessesCleared, out bool stillObstructed,
            out (int Cell, int Weight)[][] baseWitnesses, out NonlinearRepairOutcome outcome,
            out NonlinearCoverageMetrics coverageMetrics, bool strictSingleLegHelpers = true, bool allowPartialCover = false) =>
            TryMultiProductNonlinearRepair(baseX, p, evalBasis, lockedExactBlocks, rng,
                out escapedX, out nonlinearMask, out helperWindowIds, out helperAxes,
                out beforeHelperWitnessesCleared, out witnessesCleared, out stillObstructed,
                out baseWitnesses, out outcome, out coverageMetrics, out _,
                strictSingleLegHelpers, allowPartialCover);

        internal static bool TryMultiProductNonlinearRepair(
            int[] baseX, int p, int[]? evalBasis, ReadOnlySpan<int> lockedExactBlocks, Random rng,
            out int[] escapedX, out ulong nonlinearMask, out int[] helperWindowIds, out int[] helperAxes,
            out int beforeHelperWitnessesCleared, out int witnessesCleared, out bool stillObstructed,
            out (int Cell, int Weight)[][] baseWitnesses, out NonlinearRepairOutcome outcome,
            out NonlinearCoverageMetrics coverageMetrics, out bool enforcedSingleLegHelpers,
            bool strictSingleLegHelpers = true, bool allowPartialCover = false, ShortlistTrace? trace = null,
            bool targetCoupled = false)
        {
            escapedX = baseX;
            nonlinearMask = 0;
            helperWindowIds = [];
            helperAxes = [];
            beforeHelperWitnessesCleared = 0;
            witnessesCleared = 0;
            stillObstructed = true;
            enforcedSingleLegHelpers = false;
            baseWitnesses = [];
            outcome = NonlinearRepairOutcome.Failed;
            coverageMetrics = default;
            if (p < 2 || baseX.Length == 0 || baseX.Length % Width != 0)
                return false;

            Span<bool> lockedCol48 = stackalloc bool[Width];
            lockedCol48.Clear();
            for (int ei = 0; ei < lockedExactBlocks.Length; ei++)
            {
                int eb = lockedExactBlocks[ei];
                if ((uint)eb >= 216)
                    continue;
                var ebc = BlockCoords216[eb];
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 4; h++)
                        lockedCol48[16 * a + ebc[a][h]] = true;
            }

            int[] res = FieldResidual(baseX, p);
            int initErr = res.Length - res.AsSpan().Count(0);
            var mw = GetMultiWitnessObstructionBasis(baseX, p, maxWitnesses: 20, res, out HomogeneousQuotient? retainedQuotient);
            int m = mw.Witnesses.Length;
            baseWitnesses = mw.Witnesses;
            if (mw.NormalWeight == 0 || m == 0)
            {
                stillObstructed = false;
                return false;
            }

            var initSub = Evaluate216(baseX, p, evalBasis);
            bool initClean = initSub.DeficientBlocks == 0 && initSub.SpanDeficientBlocks == 0 &&
                initSub.PairedDeficientBlocks == 0 && initSub.LocalRankSumDeficientBlocks == 0;
            var initCover = ComputeNonlinearSupportCover(baseX, p, res);
            int[] invCells = initCover.InvisibleCells ?? [];
            int invCount = invCells.Length;
            coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, 0, 0, 0);

            // By Proposition 1(2), any cold residual coordinate (0 nonzero legs on every product) cannot be closed
            // by a 2-leg + 1-leg helper decomposition; strict full-cover calls explicitly fail rather than claiming coverage.
            if (!allowPartialCover && (initCover.ColdErrors > 0 || !initCover.IsExact || invCount != initCover.InvisibleErrors))
                return false;

            var support = SelectNonlinearSupport(baseX, p, evalBasis, lockedCol48, mw, initCover, invCells,
                initClean, allowPartialCover, rng, res, out int selectedSupportCovered);
            if (support == null)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered, 0, 0);
                return false;
            }
            int retryNormCap = (!allowPartialCover || initClean) ? 12 : 4;
            bool shouldRetryProjection = !support.FinalProjectedCompatible &&
                (!allowPartialCover || initClean || initErr <= 36) &&
                (!support.StalledAtMaxWidth || support.ReducedNormalWeight <= retryNormCap || selectedSupportCovered < initCover.InvisibleErrors);
            if (shouldRetryProjection)
            {
                bool origInitCompat = support.InitialProjectedCompatible;
                int totalResel = support.ProjectedReselections;
                int maxRetries = support.StalledAtMaxWidth && support.ReducedNormalWeight > 6 ? 1 : 2;
                for (int retry = 0; retry < maxRetries && !support.FinalProjectedCompatible; retry++)
                {
                    var altSupport = SelectNonlinearSupport(baseX, p, evalBasis, lockedCol48, mw, initCover, invCells,
                        initClean, allowPartialCover, rng, res, out int altCovered);
                    if (altSupport == null)
                        continue;
                    totalResel += altSupport.ProjectedReselections + 1;
                    if (altSupport.FinalProjectedCompatible || altCovered > selectedSupportCovered ||
                        (altCovered == selectedSupportCovered && altSupport.ReducedNormalWeight < support.ReducedNormalWeight))
                    {
                        support = altSupport with
                        {
                            InitialProjectedCompatible = origInitCompat,
                            ProjectedReselections = totalResel
                        };
                        selectedSupportCovered = altCovered;
                    }
                    else
                    {
                        support = support with { ProjectedReselections = totalResel };
                    }
                }
            }
            int k = support.Slots.Count, reqCoverSlots = support.RequiredCount;
            var homWits = mw.HomogeneousGuards ?? [];
            using var system = new NonlinearSystem(baseX, p, res, support, mw);
            system.Initialize(mw, lockedCol48);

            int[] cand = new int[baseX.Length];
            int[] cRes = new int[4096];
            int pivotBudget = Math.Max(k + 2, (16 * k - reqCoverSlots) / 4);
            int primaryMSolve = initClean
                ? Math.Min(m, Math.Max(4, Math.Min(mw.NormalWeight, pivotBudget)))
                : Math.Min(m, Math.Max(Math.Max(4, reqCoverSlots), Math.Min(mw.NormalWeight, pivotBudget)));
            int sparseMSolve = Math.Min(m, Math.Max(Math.Max(2, reqCoverSlots), primaryMSolve / 2));
            bool checkFullSub = initClean || initSub.PairedDeficientBlocks <= 8;
            int[]? bestCand = null;
            int[]? bestRes = null;
            NonlinearTrial winner = default;
            NonlinearTrial? alternate = null;
            HomogeneousQuotient? solveQuotient = (initClean || support.FinalProjectedCompatible) && PrimeFieldSimd.IsSmallPrime(p)
                ? (retainedQuotient ?? ParentReduction(mw, baseX, res))
                : null;
            HomogeneousQuotient? evalQuotient = solveQuotient ?? retainedQuotient;
            bool adaptiveTried = false, altCokernelTried = false;
            int[] altCand = new int[baseX.Length];
            int[] altRes = new int[4096];
            int[]? lockedExactArr = lockedExactBlocks.IsEmpty ? null : lockedExactBlocks.ToArray();
            int feedbackRounds = 0;

            for (int trial = 0; trial < 14; trial++)
            {
                bool useSparsePivots = trial is 7 or 11;
                int mSolve = trial >= 10 && bestCand == null
                    ? Math.Min(m, Math.Max(2, reqCoverSlots))
                    : useSparsePivots
                        ? sparseMSolve
                        : primaryMSolve;
                int errCap = (!allowPartialCover && trial >= 10 && !winner.Score.FullCover)
                    ? 4096
                    : initErr + 64 * Math.Max(mSolve, k) + 128;

                if (!system.TryGenerate(trial, mSolve, lockedCol48, rng, cand, cRes,
                    out ulong activeNlMask, out bool adaptivePivot, ref adaptiveTried, cokernelQuotient: solveQuotient))
                    continue;
                int cErr = cRes.Length - cRes.AsSpan().Count(0);
                if (cErr > errCap)
                    continue;
                if (cErr != 0)
                {
                    if (activeNlMask == 0 || !FullFeasible(cand, p))
                        continue;
                    Evaluate216FastGate(cand, p, evalBasis, out int dOut, out int sOut);
                    if (dOut > initSub.DeficientBlocks || sOut > initSub.SpanDeficientBlocks)
                        continue;
                }
                if (checkFullSub && cErr != 0)
                {
                    var cSub = Evaluate216(cand, p, evalBasis);
                    if (cSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks)
                        continue;
                    if (initClean && cSub.LocalRankSumDeficientBlocks > 0)
                        continue;
                }
                if (lockedExactBlocks.Length > 0 && !BlocksAreExact(cand, p, lockedExactBlocks, cRes))
                    continue;

                CountOriginalInvisibleCoverage(cand, p, cRes, invCells, out int actualContrib, out int exactCleared);
                bool candComplete = initCover.ColdErrors == 0 && invCount == initCover.InvisibleErrors &&
                    actualContrib == initCover.InvisibleErrors;

                int cleared = CountAnnihilatedWitnesses(mw.Witnesses, cRes, p);
                evalQuotient ??= ParentReduction(mw, baseX, res);
                var quotient = evalQuotient;
                var check = quotient.Check(cRes);
                CountInvisibleAndColdFast(cand, p, cRes, out int invNow, out int coldNow);

                // When the selected support is projected-compatible in the quotient yet one-shot DrawFirstLeg + DrawSecondLeg
                // still violates full-cokernel compatibility, run two fast alternating (B <-> A) full-cokernel minimum-spill
                // half-steps on the first two trials while retaining the best eligible intermediate half-step.
                bool trialFromAlt = false;
                if (!check.LinearCompatible && support.FinalProjectedCompatible && trial < 2)
                {
                    cand.CopyTo(altCand, 0);
                    cRes.CopyTo(altRes, 0);
                    altCokernelTried = true;
                    var bestHalfSc = new NonlinearScore(cErr, invNow, coldNow, cleared, candComplete, actualContrib, exactCleared, check);
                    int evalCap = errCap;
                    system.TryAlternatingCokernelRefine(
                        trial, lockedCol48, quotient, mw.Witnesses, rng, altCand, altRes, ref adaptiveTried,
                        (stepCand, stepRes, stepMask, stepAdaptive) =>
                        {
                            int altErr = stepRes.Length - stepRes.AsSpan().Count(0);
                            bool altFeas = altErr == 0 || (altErr <= evalCap && stepMask != 0 && FullFeasible(stepCand, p));
                            if (altFeas && altErr != 0)
                            {
                                Evaluate216FastGate(stepCand, p, evalBasis, out int adOut, out int asOut);
                                if (adOut > initSub.DeficientBlocks || asOut > initSub.SpanDeficientBlocks)
                                    altFeas = false;
                                if (altFeas && checkFullSub)
                                {
                                    var aSub = Evaluate216(stepCand, p, evalBasis);
                                    if (aSub.PairedDeficientBlocks > initSub.PairedDeficientBlocks ||
                                        (initClean && aSub.LocalRankSumDeficientBlocks > 0))
                                        altFeas = false;
                                }
                                if (altFeas && lockedExactArr != null && !BlocksAreExact(stepCand, p, lockedExactArr, stepRes))
                                    altFeas = false;
                            }
                            if (!altFeas)
                                return (false, false);

                            var altCheck = quotient.Check(stepRes);
                            CountOriginalInvisibleCoverage(stepCand, p, stepRes, invCells, out int altContrib, out int altExact);
                            bool altComplete = initCover.ColdErrors == 0 && invCount == initCover.InvisibleErrors &&
                                altContrib == initCover.InvisibleErrors;
                            int altCleared = CountAnnihilatedWitnesses(mw.Witnesses, stepRes, p);
                            CountInvisibleAndColdFast(stepCand, p, stepRes, out int altInvNow, out int altColdNow);
                            var altSc = new NonlinearScore(altErr, altInvNow, altColdNow, altCleared, altComplete, altContrib, altExact, altCheck);
                            if (!altSc.Improves(bestHalfSc, primaryMSolve))
                                return (false, altErr == 0 || altCheck.LinearCompatible);

                            bestHalfSc = altSc;
                            stepCand.CopyTo(cand, 0);
                            stepRes.CopyTo(cRes, 0);
                            cErr = altErr;
                            activeNlMask = stepMask;
                            adaptivePivot |= stepAdaptive;
                            check = altCheck;
                            actualContrib = altContrib;
                            exactCleared = altExact;
                            candComplete = altComplete;
                            cleared = altCleared;
                            invNow = altInvNow;
                            coldNow = altColdNow;
                            trialFromAlt = true;
                            return (true, altErr == 0 || altCheck.LinearCompatible);
                        });
                }

                var score = new NonlinearScore(cErr, invNow, coldNow, cleared, candComplete, actualContrib, exactCleared, check);
                var current = new NonlinearTrial(score, activeNlMask, adaptivePivot, trialFromAlt);
                // The first two trials borrow altCand/altRes for alternating refinement.
                // A second finalist can first exist after both refinements have finished.
                if (bestCand != null && !score.Improves(winner.Score, primaryMSolve))
                {
                    if (activeNlMask != 0 && score.ShortlistAgainst(winner.Score, alternate?.Score, primaryMSolve))
                    {
                        cand.CopyTo(altCand, 0);
                        cRes.CopyTo(altRes, 0);
                        alternate = current;
                    }
                    continue;
                }

                if (alternate is { } saved && !saved.Score.ShortlistAgainst(score, null, primaryMSolve))
                    alternate = null;
                if (bestCand != null && winner.Mask != 0 && winner.Score.ShortlistAgainst(score, alternate?.Score, primaryMSolve))
                {
                    (bestCand, altCand) = (altCand, bestCand);
                    (bestRes, altRes) = (altRes, bestRes!);
                    alternate = winner;
                }
                bestCand ??= new int[cand.Length];
                cand.CopyTo(bestCand, 0);
                bestRes ??= new int[cRes.Length];
                cRes.CopyTo(bestRes, 0);
                winner = current;
                if (cErr == 0 || (check.Quiet && candComplete && cleared >= mSolve && invNow == 0 && cErr <= initErr + 4))
                    break;

                // Add a first batch of violated cokernel cuts unconditionally, and a second batch only
                // when RatioMismatch dominates NewSpill so extra guard pivots do not inflate NewSpill.
                if (!check.Quiet && feedbackRounds < NonlinearSystem.MaxFeedbackRounds &&
                    (feedbackRounds == 0 || check.NewSpill <= check.RatioMismatch) &&
                    system.AddedGuards < system.MaxAdaptiveGuards && trial < 13)
                {
                    List<(int Cell, int Weight)[]> cuts = [];
                    quotient.Check(cRes, cuts);
                    bool anyAdded = false;
                    foreach (var cut in cuts)
                        anyAdded |= system.AddGuard(cut, lockedCol48);
                    if (anyAdded)
                        feedbackRounds++;
                }
            }

            // Leave trial generation and feedback cuts driven by the original score.
            bool shortlistSwitched = false;
            int[]? precomputedHelperAxis = null;
            int[]? precomputedHelperIds = null;
            bool precomputedEnforcedHelpers = false;
            int[]? precomputedBeforeHelperRes = null;
            if (alternate is { } candAlt && bestCand != null && bestRes != null && winner.Mask != 0 &&
                (allowPartialCover || (winner.Score.FullCover && candAlt.Score.FullCover)))
            {
                if (trace != null)
                {
                    trace.Incumbent = winner.Score;
                    trace.Alternate = candAlt.Score;
                }

                // Run linear helper projection on both finalists with a matched RNG seed in both
                // live search and paired trace replay so helper outcomes, window sizing, and RNG
                // advancement stay identical between production and replay.
                evalQuotient ??= ParentReduction(mw, baseX, res);
                int helperSeed = rng.Next();

                bool winSingleLeg = strictSingleLegHelpers || winner.Score.Check.LinearCompatible || winner.Score.Check.Violations <= 8;
                int[]? winBeforeHelperRes = targetCoupled && !winSingleLeg ? bestRes.ToArray() : null;
                int[] winHelperAxis = ProjectLinearHelpers(bestCand, bestRes, p, evalBasis, winner.Score.Errors, winner.Mask,
                    lockedCol48, initSub, initClean, checkFullSub, winSingleLeg, new Random(helperSeed), out int[] winHelperIds);
                var winPostScore = ScorePostHelperFinalist(bestCand, bestRes, p, invCells, initCover.ColdErrors, initCover.InvisibleErrors, mw.Witnesses, evalQuotient);

                bool altSingleLeg = strictSingleLegHelpers || candAlt.Score.Check.LinearCompatible || candAlt.Score.Check.Violations <= 8;
                int[]? altBeforeHelperRes = targetCoupled && !altSingleLeg ? altRes.ToArray() : null;
                int[] altHelperAxis = ProjectLinearHelpers(altCand, altRes, p, evalBasis, candAlt.Score.Errors, candAlt.Mask,
                    lockedCol48, initSub, initClean, checkFullSub, altSingleLeg, new Random(helperSeed), out int[] altHelperIds);
                var altPostScore = ScorePostHelperFinalist(altCand, altRes, p, invCells, initCover.ColdErrors, initCover.InvisibleErrors, mw.Witnesses, evalQuotient);

                bool keepAlt = (allowPartialCover || altPostScore.FullCover) &&
                    (altPostScore.Improves(winPostScore, primaryMSolve) ||
                     (altPostScore.Check.Quiet && !winPostScore.Check.Quiet && altPostScore.Errors <= winPostScore.Errors + 2) ||
                     (altPostScore.Errors <= winPostScore.Errors &&
                      altPostScore.Invisible <= winPostScore.Invisible &&
                      altPostScore.Cold <= winPostScore.Cold &&
                      altPostScore.Cleared >= Math.Min(winPostScore.Cleared, primaryMSolve) &&
                      altPostScore.Check.Violations < winPostScore.Check.Violations));

                if (trace != null)
                    trace.LiveSwitched = keepAlt;

                bool selectAlt = trace != null
                    ? (trace.RequireLiveSwitch ? (trace.UseAlternate && keepAlt) : trace.UseAlternate)
                    : keepAlt;
                if (selectAlt)
                {
                    winner = candAlt;
                    bestCand = altCand;
                    (bestRes, altRes) = (altRes, bestRes!);
                    precomputedHelperAxis = altHelperAxis;
                    precomputedHelperIds = altHelperIds;
                    precomputedEnforcedHelpers = altSingleLeg;
                    precomputedBeforeHelperRes = altBeforeHelperRes;
                    shortlistSwitched = true;
                }
                else
                {
                    precomputedHelperAxis = winHelperAxis;
                    precomputedHelperIds = winHelperIds;
                    precomputedEnforcedHelpers = winSingleLeg;
                    precomputedBeforeHelperRes = winBeforeHelperRes;
                }
            }
            else if (trace != null)
            {
                trace.Incumbent = winner.Score;
                trace.Alternate = null;
                trace.LiveSwitched = false;
            }
            var best = winner.Score;
            if (bestCand == null || bestRes == null || winner.Mask == 0)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered, 0, 0,
                    ProjectedTested: support.ProjectedTested, ProjectedInitialCompatible: support.InitialProjectedCompatible,
                    ProjectedCompatible: support.FinalProjectedCompatible, ProjectedReselections: support.ProjectedReselections);
                return false;
            }
            if (!allowPartialCover && !best.FullCover)
            {
                coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered,
                    Math.Max(0, best.Covered), Math.Max(0, best.Exact),
                    ProjectedTested: support.ProjectedTested, ProjectedInitialCompatible: support.InitialProjectedCompatible,
                    ProjectedCompatible: support.FinalProjectedCompatible, ProjectedReselections: support.ProjectedReselections);
                return false;
            }

            nonlinearMask = winner.Mask;
            beforeHelperWitnessesCleared = Math.Max(0, best.Cleared);

            bool enforceSingleLegHelpers;
            int[] lockedHelperAxis;
            if (precomputedHelperAxis != null && precomputedHelperIds != null)
            {
                enforceSingleLegHelpers = precomputedEnforcedHelpers;
                lockedHelperAxis = precomputedHelperAxis;
                helperWindowIds = precomputedHelperIds;
                if (precomputedBeforeHelperRes != null)
                    precomputedBeforeHelperRes.CopyTo(altRes, 0);
            }
            else
            {
                enforceSingleLegHelpers = strictSingleLegHelpers || best.Check.LinearCompatible || best.Check.Violations <= 8;
                if (targetCoupled && !enforceSingleLegHelpers)
                    bestRes.CopyTo(altRes, 0);
                lockedHelperAxis = ProjectLinearHelpers(bestCand, bestRes, p, evalBasis, best.Errors, nonlinearMask,
                    lockedCol48, initSub, initClean, checkFullSub, enforceSingleLegHelpers, rng, out helperWindowIds);
            }
            enforcedSingleLegHelpers = enforceSingleLegHelpers;

            bool coupledTried = false, coupledKept = false;
            CoupledStats coupled = default;
            if (targetCoupled)
            {
                // This is the same reduction used by the final obstruction check. Never edit
                // these factors after caching their Jacobian. Trials use separate scratch.
                var fresh = GetMultiWitnessObstructionBasis(bestCand, p, precomputedResidual: bestRes);
                stillObstructed = fresh.NormalWeight != 0;
                if (stillObstructed && fresh.Witnesses.Length != 0)
                {
                    coupledTried = true;
                    coupledKept = system.TryRefineCoupled(bestCand, bestRes, nonlinearMask, fresh, mw, evalQuotient!,
                        evalBasis, lockedCol48, lockedExactBlocks, invCells, initSub, initClean, checkFullSub,
                        cand, cRes, out int[] acceptedCoupledCand, out coupled, out stillObstructed);
                    if (coupledKept)
                    {
                        // Nonlinear edits commute with the disjoint helpers. Report the revised
                        // nonlinear-only witness count even if a helper used multiple legs.
                        if (!enforceSingleLegHelpers)
                            for (int u = 0; u < altRes.Length; u++)
                                altRes[u] = Mod(altRes[u] + cRes[u] - bestRes[u], p);
                        beforeHelperWitnessesCleared = CountAnnihilatedWitnesses(mw.Witnesses,
                            enforceSingleLegHelpers ? cRes : altRes, p);
                        bestCand = acceptedCoupledCand;
                        bestRes = cRes;
                    }
                }
            }

            // Independently replay the returned residual after the incremental edits.
            if (!FieldResidual(bestCand, p).AsSpan().SequenceEqual(bestRes))
                throw new InvalidOperationException("Nonlinear repair residual drift.");
            CountOriginalInvisibleCoverage(bestCand, p, bestRes, invCells, out int finalActualContrib, out int finalExactCleared);
            int finalHomQuiet = CountAnnihilatedWitnesses(homWits, bestRes, p);
            bool finalComplete = initCover.ColdErrors == 0 && invCount == initCover.InvisibleErrors &&
                finalActualContrib == initCover.InvisibleErrors;
            var finalFullCheck = evalQuotient!.Check(bestRes);
            coverageMetrics = new(initCover.InvisibleErrors, initCover.ColdErrors, selectedSupportCovered,
                finalActualContrib, finalExactCleared, finalHomQuiet, finalFullCheck, adaptiveTried, winner.AdaptivePivot,
                support.ProjectedTested, support.InitialProjectedCompatible, support.FinalProjectedCompatible,
                support.ProjectedReselections, altCokernelTried,
                winner.FromAlt && (best.Check.Quiet || finalFullCheck.Quiet),
                enforceSingleLegHelpers, ShortlistSwitched: shortlistSwitched,
                CoupledTried: coupledTried, CoupledEvaluated: coupled.Evaluated, CoupledKept: coupledKept,
                CoupledProjected: coupled.Projected, CoupledPairs: coupled.Pairs,
                CoupledCompletePairs: coupled.CompletePairs, CoupledPairKept: coupled.PairKept,
                CoupledRowsCleared: coupled.RowsCleared);
            if (!allowPartialCover && !finalComplete)
            {
                escapedX = baseX;
                nonlinearMask = 0;
                helperWindowIds = [];
                helperAxes = [];
                beforeHelperWitnessesCleared = 0;
                witnessesCleared = 0;
                enforcedSingleLegHelpers = false;
                outcome = NonlinearRepairOutcome.Failed;
                return false;
            }

            helperAxes = helperWindowIds.Length > 0
                ? SelectBlockAwareJointAxes(bestCand, p, helperWindowIds, null, rng)
                : [];
            for (int hi = 0; hi < lockedHelperAxis.Length; hi++)
                if (lockedHelperAxis[hi] >= 0)
                    helperAxes[hi] = lockedHelperAxis[hi];

            escapedX = bestCand;
            witnessesCleared = CountAnnihilatedWitnesses(mw.Witnesses, bestRes, p);
            if (!targetCoupled)
                stillObstructed = GetJacobianObstructionWitness(bestCand, p, bestRes).Obstructed;
            outcome = finalComplete ? NonlinearRepairOutcome.StrictFullCover : NonlinearRepairOutcome.PartialExploratory;
            return true;
        }

        private static NonlinearScore ScorePostHelperFinalist(int[] candX, int[] candRes, int p, int[] invCells,
            int initColdErrors, int initInvisibleErrors, (int Cell, int Weight)[][] baseWitnesses, HomogeneousQuotient quotient)
        {
            int err = candRes.Length - candRes.AsSpan().Count(0);
            CountOriginalInvisibleCoverage(candX, p, candRes, invCells, out int contrib, out int exactCleared);
            bool complete = initColdErrors == 0 && invCells.Length == initInvisibleErrors &&
                contrib == initInvisibleErrors;
            int cleared = CountAnnihilatedWitnesses(baseWitnesses, candRes, p);
            var check = quotient.Check(candRes);
            CountInvisibleAndColdFast(candX, p, candRes, out int invNow, out int coldNow);
            return new(err, invNow, coldNow, cleared, complete, contrib, exactCleared, check);
        }

        private static void CountOriginalInvisibleCoverage(int[] candX, int prime, int[] candRes, int[] origInvCells,
            out int actualContributing, out int exactCoeffZero)
        {
            int nProd = candX.Length / Width;
            actualContributing = 0;
            exactCoeffZero = 0;
            for (int i = 0; i < origInvCells.Length; i++)
            {
                int u = origInvCells[i];
                if (Mod(candRes[u], prime) == 0)
                    exactCoeffZero++;
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                for (int t = 0; t < nProd; t++)
                {
                    int bt = Width * t;
                    if (Mod(candX[bt + u0], prime) != 0 &&
                        Mod(candX[bt + 16 + u1], prime) != 0 &&
                        Mod(candX[bt + 32 + u2], prime) != 0)
                    {
                        actualContributing++;
                        break;
                    }
                }
            }
        }

        private static void CountInvisibleAndColdFast(int[] x, int prime, int[] residual, out int invisibleCount, out int coldCount)
        {
            int nProd = x.Length / Width;
            invisibleCount = 0;
            coldCount = 0;
            for (int cell = 0; cell < 4096; cell++)
            {
                if (Mod(residual[cell], prime) == 0)
                    continue;
                int i0 = cell >> 8, i1 = (cell >> 4) & 15, i2 = cell & 15;
                int maxActive = 0;
                for (int t = 0; t < nProd; t++)
                {
                    int baseT = Width * t;
                    int cnt = (Mod(x[baseT + i0], prime) != 0 ? 1 : 0) +
                              (Mod(x[baseT + 16 + i1], prime) != 0 ? 1 : 0) +
                              (Mod(x[baseT + 32 + i2], prime) != 0 ? 1 : 0);
                    if (cnt > maxActive)
                    {
                        maxActive = cnt;
                        if (maxActive >= 2)
                            break;
                    }
                }
                if (maxActive <= 1)
                {
                    invisibleCount++;
                    if (maxActive == 0)
                        coldCount++;
                }
            }
        }

        internal static int CountAnnihilatedWitnesses((int Cell, int Weight)[][] witnesses, ReadOnlySpan<int> residual, int p)
        {
            if (witnesses.Length == 0 || residual.Length < 4096 || p < 2)
                return 0;
            int cleared = 0;
            for (int q = 0; q < witnesses.Length; q++)
            {
                int dot = 0;
                var wq = witnesses[q];
                for (int wi = 0; wi < wq.Length; wi++)
                    dot += wq[wi].Weight * Mod(residual[wq[wi].Cell], p);
                if (dot % p == 0)
                    cleared++;
            }
            return cleared;
        }
    }
}
