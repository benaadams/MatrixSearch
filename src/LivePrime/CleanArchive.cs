using System.Buffers;
using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static int FactorHammingDistance(ReadOnlySpan<int> a, ReadOnlySpan<int> b)
        {
            int len = Math.Min(a.Length, b.Length);
            int diff = Math.Abs(a.Length - b.Length);
            for (int i = 0; i < len; i++)
                if (a[i] != b[i])
                    diff++;
            return diff;
        }

        internal readonly record struct PrecomputedCleanInfo(
            int InvisibleErrors,
            int NonlinearCover,
            int TargetHoles,
            int MaxResidualModeRank = -1,
            int? ShearFailures = null,
            int FirstFailingShear = -1,
            int NormalWeight = -1,
            int? PlaneCutFailures = null,
            int FirstFailingPlaneCut = -1);

        // Exact GL_16(F_p)^3-invariant mode-flattening ranks r_a(E) = rk_{16x256}((T_4 - P)_{(a)}) in [0, 16]:
        // invariant under arbitrary invertible basis transformations (including ShearPanel8), with max_a r_a(E) <= R(T_4 - P).
        internal static int ComputeResidualMaxModeRank(ReadOnlySpan<int> res, int p, out int modeRankSum)
        {
            modeRankSum = 0;
            if (p < 2 || res.Length != 4096)
                return 0;

            if (PrimeFieldSimd.IsSmallPrime(p) && PrimeFieldSimd.AllInCanonicalRange(res, p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                byte[] matArr = ArrayPool<byte>.Shared.Rent(4096);
                Span<byte> mat = matArr.AsSpan(0, 4096);

                // Axis 0: res is already laid out as (i << 8) | h.
                PrimeFieldSimd.NarrowCanonicalIntsToBytes(res, mat);
                int rk0 = PrimeFieldSimd.RowRankBytes16x256(mat, tbl);

                // Axis 1: Index47(1, i, h) = ((h & 15) << 8) | (i << 4) | (h >> 4).
                for (int i = 0; i < 16; i++)
                {
                    int rowOff = i << 8;
                    int iShift = i << 4;
                    for (int h = 0; h < 256; h++)
                        mat[rowOff + h] = (byte)res[((h & 15) << 8) | iShift | (h >> 4)];
                }
                int rk1 = PrimeFieldSimd.RowRankBytes16x256(mat, tbl);

                // Axis 2: Index47(2, i, h) = (h << 4) | i.
                for (int i = 0; i < 16; i++)
                {
                    int rowOff = i << 8;
                    for (int h = 0; h < 256; h++)
                        mat[rowOff + h] = (byte)res[(h << 4) | i];
                }
                int rk2 = PrimeFieldSimd.RowRankBytes16x256(mat, tbl);

                ArrayPool<byte>.Shared.Return(matArr);
                modeRankSum = rk0 + rk1 + rk2;
                return Math.Max(rk0, Math.Max(rk1, rk2));
            }

            return ComputeResidualMaxModeRankGeneral(res, p, out modeRankSum);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ComputeResidualMaxModeRankGeneral(ReadOnlySpan<int> res, int p, out int modeRankSum)
        {
            modeRankSum = 0;
            int[]? cachedInv = PrimeFieldSimd.TryGetInverseTable(p);
            int[]? invArr = cachedInv is null ? new int[p] : null;
            if (invArr is not null)
                for (int v = 1; v < p; v++)
                    invArr[v] = Reciprocal(v, p);
            ReadOnlySpan<int> inv = cachedInv ?? invArr!;
            int[] matArr = ArrayPool<int>.Shared.Rent(16 * 256);
            Span<int> mat = matArr.AsSpan(0, 16 * 256);
            int maxRk = 0;
            for (int a = 0; a < 3; a++)
            {
                for (int i = 0; i < 16; i++)
                {
                    int rowOff = i << 8;
                    for (int h = 0; h < 256; h++)
                        mat[rowOff + h] = Mod(res[Index47(a, i, h)], p);
                }
                int rk = 0;
                for (int col = 0; col < 256 && rk < 16; col++)
                {
                    int piv = -1;
                    for (int r = rk; r < 16; r++)
                        if (mat[(r << 8) + col] != 0)
                        {
                            piv = r;
                            break;
                        }
                    if (piv < 0)
                        continue;
                    if (piv != rk)
                    {
                        for (int c = col; c < 256; c++)
                            (mat[(rk << 8) + c], mat[(piv << 8) + c]) = (mat[(piv << 8) + c], mat[(rk << 8) + c]);
                    }
                    int invPiv = inv[mat[(rk << 8) + col]];
                    for (int c = col; c < 256; c++)
                        mat[(rk << 8) + c] = mat[(rk << 8) + c] * invPiv % p;
                    for (int r = rk + 1; r < 16; r++)
                    {
                        int factor = mat[(r << 8) + col];
                        if (factor == 0)
                            continue;
                        for (int c = col; c < 256; c++)
                            mat[(r << 8) + c] = Mod(mat[(r << 8) + c] - factor * mat[(rk << 8) + c], p);
                    }
                    rk++;
                }
                modeRankSum += rk;
                if (rk > maxRk)
                    maxRk = rk;
            }
            ArrayPool<int>.Shared.Return(matArr);
            return maxRk;
        }

        internal static bool MayNeedCleanShearPanel(PrimeLane lane, int errors, int targetHoles, int exactBlocks, int maxResRank = 17)
        {
            int w = lane.Rank * Width;
            if (lane.CleanBest.Length != w || errors <= lane.CleanBestErrors)
                return true;
            if (targetHoles < lane.CleanBestTargetHoles || exactBlocks > lane.CleanBestExactBlocks ||
                maxResRank < lane.CleanBestMaxResidualRank)
                return true;
            return (lane.CleanBestShearFailures > 0 || lane.CleanBestPlaneCutFailures > 0) &&
                (lane.CleanStructBest.Length != w ||
                 targetHoles <= lane.CleanStructTargetHoles);
        }

        internal static bool MayEnterProtectedCleanArchive(PrimeLane lane, int[] y, int errors,
            ReadOnlySpan<int> res, in SubproblemSummary sub216)
        {
            if (errors <= 0 || errors > CleanErrorCeiling(lane.Rank))
                return false;
            int w = lane.Rank * Width;
            int[] curCleanBest = lane.CleanBest;
            if (curCleanBest.Length != w || errors <= lane.CleanBestErrors)
                return true;
            int[] curCleanAlt = lane.CleanAlt;
            if ((curCleanAlt.Length != w || errors <= lane.CleanAltErrors) &&
                FactorHammingDistance(curCleanBest, y) >= 24)
            {
                return true;
            }
            int holes = CountTargetHoles(res);
            bool couldBeatMainStruct = holes < lane.CleanBestTargetHoles ||
                sub216.ExactBlocks > lane.CleanBestExactBlocks ||
                lane.CleanBestShearFailures > 0 ||
                lane.CleanBestPlaneCutFailures > 0 ||
                lane.CleanBestMaxResidualRank > 1;
            if (!couldBeatMainStruct)
                return false;
            int[] curCleanStruct = lane.CleanStructBest;
            return curCleanStruct.Length != w || holes <= lane.CleanStructTargetHoles;
        }

        internal static PrecomputedCleanInfo BuildPrecomputedCleanInfo(PrimeLane lane, int[] y, int p, int errors,
            int[] res, in SubproblemSummary sub216)
        {
            var cover = ComputeNonlinearSupportCover(y, p, res);
            int nlCover = cover.TwoLegCoverSize + cover.ColdErrors;
            int targetHoles = CountTargetHoles(res);
            int maxResRank = ComputeResidualMaxModeRank(res, p, out _);
            int w = lane.Rank * Width;
            int normWeight = lane.CleanBest.Length != w || errors <= lane.CleanBestErrors
                ? GetJacobianObstructionWitness(y, p, res).NormalWeight
                : -1;
            if (MayNeedCleanShearPanel(lane, errors, targetHoles, sub216.ExactBlocks, maxResRank))
            {
                int shearFail = EvaluateShearPanel8(y, p, out int firstFail);
                int firstPlaneFail = -1;
                int planeFail = shearFail == 0
                    ? EvaluateSecondaryPlaneCutPanel12(y, p, out firstPlaneFail)
                    : 12;
                return new(cover.InvisibleErrors, nlCover, targetHoles, maxResRank,
                    shearFail, firstFail, normWeight, planeFail, firstPlaneFail);
            }
            return new(cover.InvisibleErrors, nlCover, targetHoles, maxResRank, NormalWeight: normWeight);
        }

        // Protected structural archive for four-law complete (0/0/0/0) candidates up to CleanErrorCeiling(rank),
        // keeping the least-error clean record plus a structurally distinct alternative with a bounded exploration budget
        // that renews only on falling errors, improved nonlinear support cover, reduced normal weight, or additional exact blocks.
        internal static double UpdateProtectedCleanArchive(PrimeLane lane, int[] y, int errors, ReadOnlySpan<int> res,
            in SubproblemSummary sub216, bool isRefresh, out bool cleanRecord, bool allowCrossPrimeTransfer = true,
            PrecomputedCleanInfo? precomputedClean = null)
        {
            cleanRecord = false;
            int w = lane.Rank * Width;
            if (y.Length != w || errors <= 0 || errors > CleanErrorCeiling(lane.Rank))
                return 0;
            if (sub216.DeficientBlocks != 0 || sub216.SpanDeficientBlocks != 0 ||
                sub216.PairedDeficientBlocks != 0 || sub216.LocalRankSumDeficientBlocks != 0)
                return 0;

            int blockCeil = BlockErrorCeiling(lane.Rank);
            if (!isRefresh && errors > blockCeil)
                lane.CleanAboveCeilingOffers++;
            if (precomputedClean == null && !MayEnterProtectedCleanArchive(lane, y, errors, res, in sub216))
                return 0;

            int invErrors, nlCover, targetHoles, maxResRank;
            if (precomputedClean is { } pre)
            {
                invErrors = pre.InvisibleErrors;
                nlCover = pre.NonlinearCover;
                targetHoles = pre.TargetHoles;
                maxResRank = pre.MaxResidualModeRank >= 0 ? pre.MaxResidualModeRank : ComputeResidualMaxModeRank(res, lane.P, out _);
            }
            else
            {
                var cover = ComputeNonlinearSupportCover(y, lane.P, res);
                invErrors = cover.InvisibleErrors;
                nlCover = cover.TwoLegCoverSize + cover.ColdErrors;
                targetHoles = CountTargetHoles(res);
                maxResRank = ComputeResidualMaxModeRank(res, lane.P, out _);
            }
            int exactBlocks = sub216.ExactBlocks;
            int firstFailIdx = precomputedClean?.FirstFailingShear ?? -1;
            int shearFail = precomputedClean?.ShearFailures is { } sPre
                ? sPre
                : MayNeedCleanShearPanel(lane, errors, targetHoles, exactBlocks, maxResRank)
                    ? EvaluateShearPanel8(y, lane.P, out firstFailIdx)
                    : 8;
            int firstPlaneFailIdx = precomputedClean?.FirstFailingPlaneCut ?? -1;
            int planeCutFail = shearFail > 0
                ? 12
                : precomputedClean?.PlaneCutFailures is { } pcPre
                    ? pcPre
                    : EvaluateSecondaryPlaneCutPanel12(y, lane.P, out firstPlaneFailIdx);
            bool hadAboveCeil = lane.CleanBest.Length == w && lane.CleanBestErrors > blockCeil;
            double reward = 0;

            bool primaryTied = lane.CleanBest.Length == w &&
                errors == lane.CleanBestErrors &&
                nlCover == lane.CleanBestNonlinearCover &&
                invErrors == lane.CleanBestInvisibleErrors &&
                shearFail == lane.CleanBestShearFailures &&
                planeCutFail == lane.CleanBestPlaneCutFailures &&
                maxResRank == lane.CleanBestMaxResidualRank &&
                exactBlocks == lane.CleanBestExactBlocks &&
                targetHoles == lane.CleanBestTargetHoles;

            bool betterOnPrimaryTie = false;
            if (primaryTied && !lane.CleanBest.AsSpan().SequenceEqual(y))
            {
                long yHeight = ComputeBalancedFactorHeight(y, lane.P);
                long incHeight = ComputeBalancedFactorHeight(lane.CleanBest, lane.P);
                betterOnPrimaryTie = yHeight != incHeight
                    ? yHeight < incHeight
                    : y.AsSpan().SequenceCompareTo(lane.CleanBest) < 0;
            }

            bool betterMain = lane.CleanBest.Length != w ||
                errors < lane.CleanBestErrors ||
                (errors == lane.CleanBestErrors && (nlCover < lane.CleanBestNonlinearCover ||
                    (nlCover == lane.CleanBestNonlinearCover && (invErrors < lane.CleanBestInvisibleErrors ||
                        (invErrors == lane.CleanBestInvisibleErrors && (shearFail < lane.CleanBestShearFailures ||
                            (shearFail == lane.CleanBestShearFailures && (planeCutFail < lane.CleanBestPlaneCutFailures ||
                                (planeCutFail == lane.CleanBestPlaneCutFailures && (maxResRank < lane.CleanBestMaxResidualRank ||
                                    (maxResRank == lane.CleanBestMaxResidualRank && (exactBlocks > lane.CleanBestExactBlocks ||
                                        (exactBlocks == lane.CleanBestExactBlocks && targetHoles < lane.CleanBestTargetHoles))))))))))))) ||
                betterOnPrimaryTie;

            if (betterMain)
            {
                int[] prevClean = lane.CleanBest;
                int[] prevStruct = lane.CleanStructBest;
                int[] prevAlt = lane.CleanAlt;
                int prevErr = lane.CleanBestErrors;
                int prevHoles = lane.CleanBestTargetHoles;
                int prevExact = lane.CleanBestExactBlocks;
                int prevNlCov = lane.CleanBestNonlinearCover;
                int prevShear = lane.CleanBestShearFailures;
                int prevPlane = lane.CleanBestPlaneCutFailures;
                int prevNormW = lane.CleanBestNormalWeight;
                int prevMaxResRk = lane.CleanBestMaxResidualRank;
                int prevStructErr = lane.CleanStructErrors;
                int prevStructHoles = lane.CleanStructTargetHoles;
                int prevStructExact = lane.CleanStructExactBlocks;
                int prevStructShear = lane.CleanStructShearFailures;
                int prevStructPlane = lane.CleanStructPlaneCutFailures;
                int prevStructMaxRk = lane.CleanStructMaxResidualRank;
                int prevAltErr = lane.CleanAltErrors;
                int prevAltExact = lane.CleanAltExactBlocks;
                int prevAltNlCov = lane.CleanAltNonlinearCover;

                bool renewBudget = lane.CleanBest.Length != w ||
                    errors < lane.CleanBestErrors ||
                    nlCover < lane.CleanBestNonlinearCover ||
                    shearFail < lane.CleanBestShearFailures ||
                    planeCutFail < lane.CleanBestPlaneCutFailures ||
                    maxResRank < lane.CleanBestMaxResidualRank ||
                    exactBlocks > lane.CleanBestExactBlocks;

                int normWeight = precomputedClean is { NormalWeight: >= 0 and int preNw }
                    ? preNw
                    : GetJacobianObstructionWitness(y, lane.P).NormalWeight;
                if (normWeight > 0 && normWeight < prevNormW)
                    renewBudget = true;

                lane.CleanBest = y;
                lane.CleanBestErrors = errors;
                lane.CleanBestTargetHoles = targetHoles;
                lane.CleanBestExactBlocks = exactBlocks;
                lane.CleanBestInvisibleErrors = invErrors;
                lane.CleanBestNonlinearCover = nlCover;
                lane.CleanBestNormalWeight = normWeight;
                lane.CleanBestMaxResidualRank = maxResRank;
                lane.CleanBestShearFailures = shearFail;
                lane.CleanFirstFailingShear = firstFailIdx;
                lane.CleanBestPlaneCutFailures = planeCutFail;
                lane.CleanFirstFailingPlaneCut = firstPlaneFailIdx;

                if (!isRefresh)
                {
                    lane.CleanGains++;
                    if (hadAboveCeil && errors <= blockCeil)
                        lane.CleanBelowCeilingReturns++;
                    if (renewBudget)
                        lane.CleanExploreBudget = 16;
                    if (prevErr < 4097 && errors < prevErr)
                        reward = 0.35 * Math.Log((prevErr + 1.0) / (errors + 1));
                    else if (prevErr == 4097)
                        reward = 0.5;
                    if (prevShear <= 8 && shearFail < prevShear)
                        reward += 0.12 * (prevShear - shearFail);
                    if (shearFail == 0 && prevPlane <= 12 && planeCutFail < prevPlane)
                        reward += 0.05 * (prevPlane - planeCutFail);
                    if (prevMaxResRk <= 16 && maxResRank < prevMaxResRk)
                        reward += 0.08 * (prevMaxResRk - maxResRank);
                    if (prevNormW < 4097 && normWeight > 0 && normWeight < prevNormW)
                        reward += 0.06;
                }

                RevalidateCleanStructBestOnPromotion(lane,
                    prevClean, prevErr, prevHoles, prevExact, prevShear, prevPlane, prevMaxResRk,
                    prevStruct, prevStructErr, prevStructHoles, prevStructExact, prevStructShear, prevStructPlane, prevStructMaxRk);
                RevalidateCleanAltOnPromotion(lane,
                    prevClean, prevErr, prevNlCov, prevExact,
                    prevAlt, prevAltErr, prevAltNlCov, prevAltExact,
                    prevStruct, prevStructErr, prevStructExact);
                if (!isRefresh)
                {
                    lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);
                    bool improvedTransferableStructure = errors == prevErr &&
                        (shearFail < prevShear ||
                         (shearFail == 0 && planeCutFail < prevPlane) ||
                         targetHoles < prevHoles ||
                         nlCover < prevNlCov ||
                         maxResRank < prevMaxResRk);
                    if (allowCrossPrimeTransfer && (prevErr == 4097 || errors < prevErr || improvedTransferableStructure))
                        lane.OwnerState?.ScheduleOrRunCrossPrimeCleanTransfer(lane, y);
                }

                cleanRecord = true;
                return reward;
            }

            if (!lane.CleanBest.AsSpan().SequenceEqual(y) &&
                TryConsiderCleanStructCandidate(lane, y, errors, targetHoles, exactBlocks, shearFail, planeCutFail, maxResRank))
            {
                if (!isRefresh)
                {
                    lane.CleanGains++;
                    lane.CleanExploreBudget = Math.Max(lane.CleanExploreBudget, 8);
                    lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);
                }
                cleanRecord = true;
            }

            if (FactorHammingDistance(lane.CleanBest, y) >= 24)
            {
                bool betterAlt = lane.CleanAlt.Length != w ||
                    BetterCleanAltOrder(y, errors, nlCover, exactBlocks,
                        lane.CleanAlt, lane.CleanAltErrors, lane.CleanAltNonlinearCover, lane.CleanAltExactBlocks, lane.P);
                if (betterAlt)
                {
                    bool renewAlt = lane.CleanAlt.Length != w ||
                        nlCover < lane.CleanAltNonlinearCover ||
                        errors < lane.CleanAltErrors;
                    lane.CleanAlt = y;
                    lane.CleanAltErrors = errors;
                    lane.CleanAltExactBlocks = exactBlocks;
                    lane.CleanAltNonlinearCover = nlCover;
                    if (!isRefresh)
                    {
                        lane.CleanGains++;
                        if (renewAlt)
                            lane.CleanExploreBudget = Math.Max(lane.CleanExploreBudget, 8);
                        lane.OwnerState?.EnqueueCleanCpuPolish(lane, y, errors);
                    }
                    cleanRecord = true;
                }
            }

            return reward;
        }

        private static bool BetterCleanAltOrder(
            int[] cand, int cErr, int cCov, int cExact,
            int[] incumbent, int incErr, int incCov, int incExact, int p)
        {
            if (cErr != incErr)
                return cErr < incErr;
            if (cCov != incCov)
                return cCov < incCov;
            if (cExact != incExact)
                return cExact > incExact;
            if (cand.AsSpan().SequenceEqual(incumbent))
                return false;
            long cHeight = ComputeBalancedFactorHeight(cand, p);
            long incHeight = ComputeBalancedFactorHeight(incumbent, p);
            if (cHeight != incHeight)
                return cHeight < incHeight;
            return cand.AsSpan().SequenceCompareTo(incumbent) < 0;
        }

        // Ensure CleanAlt always satisfies FactorHammingDistance(CleanBest, CleanAlt) >= 24 after CleanBest
        // promotion or checkpoint restore, repopulating from old primary/alternative and all retained lane records.
        internal static void RevalidateCleanAlt(PrimeLane lane, int[]? extra1 = null, int[]? extra2 = null)
        {
            int w = lane.Rank * Width, p = lane.P;
            if (lane.CleanBest.Length != w)
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
                return;
            }

            int cleanCeil = CleanErrorCeiling(lane.Rank);
            int[]? bestAlt = null;
            int bestErr = 4097, bestEx = -1, bestCov = 99;

            void Consider(int[]? cand)
            {
                if (cand == null || cand.Length != w)
                    return;
                if (FactorHammingDistance(lane.CleanBest, cand) < 24)
                    return;
                Evaluate216FastGate(cand, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !FullFeasible(cand, p))
                    return;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Length - cRes.AsSpan().Count(0);
                if (cErr <= 0 || cErr > cleanCeil || (bestAlt != null && cErr > bestErr))
                    return;
                var cSub = Evaluate216(cand, p, lane.BasisInv, cRes);
                if (cSub.DeficientBlocks != 0 || cSub.SpanDeficientBlocks != 0 ||
                    cSub.PairedDeficientBlocks != 0 || cSub.LocalRankSumDeficientBlocks != 0)
                    return;
                var cov = ComputeNonlinearSupportCover(cand, p, cRes);
                int nlCov = cov.TwoLegCoverSize + cov.ColdErrors;
                if (bestAlt == null || BetterCleanAltOrder(cand, cErr, nlCov, cSub.ExactBlocks, bestAlt, bestErr, bestCov, bestEx, p))
                {
                    bestAlt = cand;
                    bestCov = nlCov;
                    bestEx = cSub.ExactBlocks;
                    bestErr = cErr;
                }
            }

            Consider(lane.CleanAlt);
            Consider(lane.CleanStructBest);
            Consider(extra1);
            Consider(extra2);
            Consider(lane.FeasibleBest);
            Consider(lane.FloorBest);
            Consider(lane.BlockBest);
            Consider(lane.ExactBlockBest);
            Consider(lane.CrossBest);
            Consider(lane.RepairBest);
            PrimeLane.ParetoPoint[] paretoSnap;
            lock (lane.windowGate)
                paretoSnap = [.. lane.ParetoFrontier];
            for (int i = 0; i < paretoSnap.Length; i++)
                Consider(paretoSnap[i].Factors);

            if (bestAlt != null)
            {
                lane.CleanAlt = bestAlt;
                lane.CleanAltErrors = bestErr;
                lane.CleanAltExactBlocks = bestEx;
                lane.CleanAltNonlinearCover = bestCov;
            }
            else
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
            }
        }

        // Preserve a distinct four-law clean record regardless of Hamming distance whenever
        // it strictly improves wrong-target holes, 8-shear panel invariance, basis-invariant
        // residual mode-flattening rank, or exact <2, 2, 2> blocks over CleanBest.
        private static bool TryConsiderCleanStructCandidate(PrimeLane lane, int[] cand, int errors,
            int targetHoles, int exactBlocks, int shearFailures, int planeCutFailures, int maxResRank)
        {
            int w = lane.Rank * Width;
            if (lane.CleanBest.Length != w || cand.Length != w || errors <= 0 || errors > CleanErrorCeiling(lane.Rank))
                return false;
            bool beatsMainOnStructure = targetHoles < lane.CleanBestTargetHoles ||
                shearFailures < lane.CleanBestShearFailures ||
                (shearFailures == 0 && planeCutFailures < lane.CleanBestPlaneCutFailures) ||
                maxResRank < lane.CleanBestMaxResidualRank ||
                exactBlocks > lane.CleanBestExactBlocks;
            if (!beatsMainOnStructure)
                return false;

            bool betterStruct;
            if (lane.CleanStructBest.Length != w)
            {
                betterStruct = true;
            }
            else if (targetHoles != lane.CleanStructTargetHoles)
            {
                betterStruct = targetHoles < lane.CleanStructTargetHoles;
            }
            else if (shearFailures != lane.CleanStructShearFailures)
            {
                betterStruct = shearFailures < lane.CleanStructShearFailures;
            }
            else if (planeCutFailures != lane.CleanStructPlaneCutFailures)
            {
                betterStruct = planeCutFailures < lane.CleanStructPlaneCutFailures;
            }
            else if (maxResRank != lane.CleanStructMaxResidualRank)
            {
                betterStruct = maxResRank < lane.CleanStructMaxResidualRank;
            }
            else if (exactBlocks != lane.CleanStructExactBlocks)
            {
                betterStruct = exactBlocks > lane.CleanStructExactBlocks;
            }
            else if (errors != lane.CleanStructErrors)
            {
                betterStruct = errors < lane.CleanStructErrors;
            }
            else if (cand.AsSpan().SequenceEqual(lane.CleanStructBest))
            {
                betterStruct = false;
            }
            else
            {
                long cHeight = ComputeBalancedFactorHeight(cand, lane.P);
                long incHeight = ComputeBalancedFactorHeight(lane.CleanStructBest, lane.P);
                betterStruct = cHeight != incHeight
                    ? cHeight < incHeight
                    : cand.AsSpan().SequenceCompareTo(lane.CleanStructBest) < 0;
            }
            if (!betterStruct)
                return false;

            lane.CleanStructBest = cand;
            lane.CleanStructErrors = errors;
            lane.CleanStructTargetHoles = targetHoles;
            lane.CleanStructExactBlocks = exactBlocks;
            lane.CleanStructMaxResidualRank = maxResRank;
            lane.CleanStructShearFailures = shearFailures;
            lane.CleanStructPlaneCutFailures = planeCutFailures;
            return true;
        }

        internal static void RevalidateCleanStructBest(PrimeLane lane, int[]? extra1 = null, int[]? extra2 = null)
        {
            int w = lane.Rank * Width, p = lane.P;
            int[] prevStruct = lane.CleanStructBest;
            lane.CleanStructBest = [];
            lane.CleanStructErrors = 4097;
            lane.CleanStructTargetHoles = 64;
            lane.CleanStructExactBlocks = 0;
            lane.CleanStructMaxResidualRank = 17;
            lane.CleanStructShearFailures = 9;
            lane.CleanStructPlaneCutFailures = 13;
            if (lane.CleanBest.Length != w)
                return;

            int cleanCeil = CleanErrorCeiling(lane.Rank);
            void Consider(int[]? cand)
            {
                if (cand == null || cand.Length != w || cand.AsSpan().SequenceEqual(lane.CleanBest))
                    return;
                Evaluate216FastGate(cand, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !FullFeasible(cand, p))
                    return;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Length - cRes.AsSpan().Count(0);
                if (cErr <= 0 || cErr > cleanCeil)
                    return;
                var cSub = Evaluate216(cand, p, lane.BasisInv, cRes);
                if (cSub.DeficientBlocks != 0 || cSub.SpanDeficientBlocks != 0 ||
                    cSub.PairedDeficientBlocks != 0 || cSub.LocalRankSumDeficientBlocks != 0)
                    return;
                int holes = CountTargetHoles(cRes);
                int maxRk = ComputeResidualMaxModeRank(cRes, p, out _);
                int shear = EvaluateShearPanel8(cand, p, out _);
                int plane = shear == 0 ? EvaluateSecondaryPlaneCutPanel12(cand, p, out _) : 12;
                TryConsiderCleanStructCandidate(lane, cand, cErr, holes, cSub.ExactBlocks, shear, plane, maxRk);
            }

            Consider(prevStruct);
            Consider(extra1);
            Consider(extra2);
            Consider(lane.CleanAlt);
            Consider(lane.FeasibleBest);
            Consider(lane.FloorBest);
            Consider(lane.BlockBest);
            Consider(lane.ExactBlockBest);
            Consider(lane.CrossBest);
            Consider(lane.RepairBest);
            PrimeLane.ParetoPoint[] paretoSnap;
            lock (lane.windowGate)
                paretoSnap = [.. lane.ParetoFrontier];
            for (int i = 0; i < paretoSnap.Length; i++)
                Consider(paretoSnap[i].Factors);
        }

        // Fast-path promotion revalidation reusing already-verified metrics of outgoing CleanBest, CleanStructBest, and CleanAlt
        // without repeating 8-frame shear panels or nonlinear support covers on unchanged arrays.
        private static void RevalidateCleanStructBestOnPromotion(PrimeLane lane,
            int[] prevClean, int prevErr, int prevHoles, int prevExact, int prevShear, int prevPlane, int prevMaxRk,
            int[] prevStruct, int prevStructErr, int prevStructHoles, int prevStructExact, int prevStructShear, int prevStructPlane, int prevStructMaxRk)
        {
            int w = lane.Rank * Width;
            lane.CleanStructBest = [];
            lane.CleanStructErrors = 4097;
            lane.CleanStructTargetHoles = 64;
            lane.CleanStructExactBlocks = 0;
            lane.CleanStructMaxResidualRank = 17;
            lane.CleanStructShearFailures = 9;
            lane.CleanStructPlaneCutFailures = 13;
            if (lane.CleanBest.Length != w)
                return;

            if (prevStruct.Length == w && prevStructErr > 0 && prevStructShear <= 8 && prevStructMaxRk <= 16 &&
                !prevStruct.AsSpan().SequenceEqual(lane.CleanBest))
            {
                TryConsiderCleanStructCandidate(
                    lane, prevStruct, prevStructErr, prevStructHoles, prevStructExact,
                    prevStructShear, prevStructShear == 0 && prevStructPlane <= 12 ? prevStructPlane : 12, prevStructMaxRk);
            }
            if (prevClean.Length == w && prevErr > 0 && prevShear <= 8 && prevMaxRk <= 16 &&
                !prevClean.AsSpan().SequenceEqual(lane.CleanBest))
            {
                TryConsiderCleanStructCandidate(
                    lane, prevClean, prevErr, prevHoles, prevExact,
                    prevShear, prevShear == 0 && prevPlane <= 12 ? prevPlane : 12, prevMaxRk);
            }

            int p = lane.P, cleanCeil = CleanErrorCeiling(lane.Rank);
            void ConsiderOther(int[] cand, int knownErr)
            {
                if (cand.Length != w || (knownErr is > 0 and < 4097 && knownErr > cleanCeil) ||
                    cand.AsSpan().SequenceEqual(lane.CleanBest) ||
                    cand.AsSpan().SequenceEqual(prevStruct) ||
                    cand.AsSpan().SequenceEqual(prevClean))
                {
                    return;
                }
                Evaluate216FastGate(cand, p, lane.BasisInv, out int dFast, out int sFast);
                if (dFast != 0 || sFast != 0 || !FullFeasible(cand, p))
                    return;
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Length - cRes.AsSpan().Count(0);
                if (cErr <= 0 || cErr > cleanCeil)
                    return;
                var cSub = Evaluate216(cand, p, lane.BasisInv, cRes);
                if (cSub.DeficientBlocks != 0 || cSub.SpanDeficientBlocks != 0 ||
                    cSub.PairedDeficientBlocks != 0 || cSub.LocalRankSumDeficientBlocks != 0)
                {
                    return;
                }
                int holes = CountTargetHoles(cRes);
                int maxRk = ComputeResidualMaxModeRank(cRes, p, out _);
                int shear = EvaluateShearPanel8(cand, p, out _);
                int plane = shear == 0 ? EvaluateSecondaryPlaneCutPanel12(cand, p, out _) : 12;
                TryConsiderCleanStructCandidate(lane, cand, cErr, holes, cSub.ExactBlocks, shear, plane, maxRk);
            }

            ConsiderOther(lane.CleanAlt, lane.CleanAltErrors);
            ConsiderOther(lane.FeasibleBest, lane.FeasibleErrors);
            ConsiderOther(lane.FloorBest, lane.FloorBestErrors);
            ConsiderOther(lane.BlockBest, lane.BlockBestErrors);
            ConsiderOther(lane.ExactBlockBest, lane.ExactBlockBestErrors);
            ConsiderOther(lane.CrossBest, lane.CrossBestErrors);
            ConsiderOther(lane.RepairBest, lane.RepairErrors);
            PrimeLane.ParetoPoint[] paretoSnap;
            lock (lane.windowGate)
                paretoSnap = [.. lane.ParetoFrontier];
            for (int i = 0; i < paretoSnap.Length; i++)
                ConsiderOther(paretoSnap[i].Factors, paretoSnap[i].Errors);
        }

        private static void RevalidateCleanAltOnPromotion(PrimeLane lane,
            int[] prevClean, int prevErr, int prevNlCov, int prevExact,
            int[] prevAlt, int prevAltErr, int prevAltNlCov, int prevAltExact,
            int[] prevStruct, int prevStructErr, int prevStructExact)
        {
            int w = lane.Rank * Width, p = lane.P;
            if (lane.CleanBest.Length != w)
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
                return;
            }

            int cleanCeil = CleanErrorCeiling(lane.Rank);
            int[]? bestAlt = null;
            int bestErr = 4097, bestCov = 99, bestEx = -1;

            void OfferKnown(int[] cand, int cErr, int nlCov, int ex)
            {
                if (cand.Length != w || cErr <= 0 || cErr > cleanCeil || nlCov >= 99)
                    return;
                if (FactorHammingDistance(lane.CleanBest, cand) < 24)
                    return;
                if (bestAlt == null || BetterCleanAltOrder(cand, cErr, nlCov, ex, bestAlt, bestErr, bestCov, bestEx, p))
                {
                    bestAlt = cand;
                    bestErr = cErr;
                    bestCov = nlCov;
                    bestEx = ex;
                }
            }

            void ConsiderCandidate(int[] cand, int knownErr, bool preverifiedFourLaw)
            {
                if (cand.Length != w || (knownErr is > 0 and < 4097 && (knownErr > cleanCeil || (bestAlt != null && knownErr > bestErr))))
                    return;
                if (cand.AsSpan().SequenceEqual(prevAlt) || cand.AsSpan().SequenceEqual(prevClean))
                    return;
                if (FactorHammingDistance(lane.CleanBest, cand) < 24)
                    return;
                if (!preverifiedFourLaw)
                {
                    Evaluate216FastGate(cand, p, lane.BasisInv, out int dFast, out int sFast);
                    if (dFast != 0 || sFast != 0 || !FullFeasible(cand, p))
                        return;
                }
                int[] cRes = FieldResidual(cand, p);
                int cErr = cRes.Length - cRes.AsSpan().Count(0);
                if (cErr <= 0 || cErr > cleanCeil || (bestAlt != null && cErr > bestErr))
                    return;
                var cSub = Evaluate216(cand, p, lane.BasisInv, cRes);
                if (cSub.DeficientBlocks != 0 || cSub.SpanDeficientBlocks != 0 ||
                    cSub.PairedDeficientBlocks != 0 || cSub.LocalRankSumDeficientBlocks != 0)
                {
                    return;
                }
                var cov = ComputeNonlinearSupportCover(cand, p, cRes);
                OfferKnown(cand, cErr, cov.TwoLegCoverSize + cov.ColdErrors, cSub.ExactBlocks);
            }

            OfferKnown(prevAlt, prevAltErr, prevAltNlCov, prevAltExact);
            ConsiderCandidate(lane.CleanStructBest, lane.CleanStructErrors, preverifiedFourLaw: true);
            OfferKnown(prevClean, prevErr, prevNlCov, prevExact);
            if (prevStruct.Length == w && prevStructErr > 0 &&
                !prevStruct.AsSpan().SequenceEqual(prevAlt) &&
                !prevStruct.AsSpan().SequenceEqual(prevClean) &&
                !prevStruct.AsSpan().SequenceEqual(lane.CleanStructBest) &&
                FactorHammingDistance(lane.CleanBest, prevStruct) >= 24)
            {
                int[] sRes = FieldResidual(prevStruct, p);
                int sErr = sRes.Length - sRes.AsSpan().Count(0);
                if (sErr > 0 && sErr <= cleanCeil && (bestAlt == null || sErr <= bestErr))
                {
                    var sCov = ComputeNonlinearSupportCover(prevStruct, p, sRes);
                    OfferKnown(prevStruct, sErr, sCov.TwoLegCoverSize + sCov.ColdErrors, prevStructExact);
                }
            }

            ConsiderCandidate(lane.FeasibleBest, lane.FeasibleErrors, preverifiedFourLaw: false);
            ConsiderCandidate(lane.FloorBest, lane.FloorBestErrors, preverifiedFourLaw: false);
            ConsiderCandidate(lane.BlockBest, lane.BlockBestErrors, preverifiedFourLaw: false);
            ConsiderCandidate(lane.ExactBlockBest, lane.ExactBlockBestErrors, preverifiedFourLaw: false);
            ConsiderCandidate(lane.CrossBest, lane.CrossBestErrors, preverifiedFourLaw: false);
            ConsiderCandidate(lane.RepairBest, lane.RepairErrors, preverifiedFourLaw: false);

            PrimeLane.ParetoPoint[] paretoSnap;
            lock (lane.windowGate)
                paretoSnap = [.. lane.ParetoFrontier];
            for (int i = 0; i < paretoSnap.Length; i++)
                ConsiderCandidate(paretoSnap[i].Factors, paretoSnap[i].Errors, preverifiedFourLaw: false);

            if (bestAlt != null)
            {
                lane.CleanAlt = bestAlt;
                lane.CleanAltErrors = bestErr;
                lane.CleanAltNonlinearCover = bestCov;
                lane.CleanAltExactBlocks = bestEx;
            }
            else
            {
                lane.CleanAlt = [];
                lane.CleanAltErrors = 4097;
                lane.CleanAltExactBlocks = 0;
                lane.CleanAltNonlinearCover = 99;
            }
        }
    }
}
