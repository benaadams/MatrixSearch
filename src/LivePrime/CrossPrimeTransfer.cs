internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        public long CrossPrimeTransfersTried { get; set; }
        public long CrossPrimeFourLawPreserved { get; set; }
        public long CrossPrimeGains { get; set; }
        public long CrossPrimePolishRescued { get; set; }

        internal static int BalancedResidueMagnitude(int v, int p)
        {
            int m = Mod(v, p);
            return Math.Min(m, p - m);
        }

        internal static int ComputeBalancedFactorHeight(ReadOnlySpan<int> x, int p)
        {
            int sum = 0;
            for (int i = 0; i < x.Length; i++)
                sum += BalancedResidueMagnitude(x[i], p);
            return sum;
        }

        // Exact Delta P == 0 (mod p) 2-torus projective gauge canonicalization:
        // for each product t, chooses (s0, s1) in (F_p^*)^2 with s2 = (s0 * s1)^{-1} mod p
        // maximizing entries in {-1, 0, 1} mod p, tie-broken by minimum balanced L1 height
        // and canonical positive-first-nonzero sign orientation.
        internal static void CanonicalizeProductGaugeHeight(Span<int> x, int p)
        {
            if (p <= 2 || x.Length == 0 || x.Length % Width != 0)
                return;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            int rank = x.Length / Width;
            for (int t = 0; t < rank; t++)
            {
                int baseT = Width * t;
                int bestS0 = 1, bestS1 = 1;
                int bestUnitCount = -1, bestHeight = int.MaxValue, bestPosLead = -1;

                for (int s0 = 1; s0 < p; s0++)
                {
                    int h0 = 0, u0 = 0, lead0 = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        int v = Mod(x[baseT + c], p) * s0 % p;
                        if (lead0 == 0 && v != 0)
                            lead0 = v <= p / 2 ? 2 : 1;
                        int bv = Math.Min(v, p - v);
                        h0 += bv;
                        if (bv <= 1)
                            u0++;
                    }

                    for (int s1 = 1; s1 < p; s1++)
                    {
                        int s2 = inv[s0 * s1 % p];
                        int h = h0, u = u0, lead1 = 0, lead2 = 0;
                        for (int c = 0; c < 16; c++)
                        {
                            int v1 = Mod(x[baseT + 16 + c], p) * s1 % p;
                            if (lead1 == 0 && v1 != 0)
                                lead1 = v1 <= p / 2 ? 2 : 1;
                            int bv1 = Math.Min(v1, p - v1);
                            h += bv1;
                            if (bv1 <= 1)
                                u++;

                            int v2 = Mod(x[baseT + 32 + c], p) * s2 % p;
                            if (lead2 == 0 && v2 != 0)
                                lead2 = v2 <= p / 2 ? 2 : 1;
                            int bv2 = Math.Min(v2, p - v2);
                            h += bv2;
                            if (bv2 <= 1)
                                u++;
                        }
                        int posLead = (lead0 << 4) | (lead1 << 2) | lead2;
                        if (u > bestUnitCount ||
                            (u == bestUnitCount && (h < bestHeight ||
                                (h == bestHeight && (posLead > bestPosLead ||
                                    (posLead == bestPosLead && CompareScaledProductLex(x.Slice(baseT, Width), p, s0, s1, s2, bestS0, bestS1, inv[bestS0 * bestS1 % p]) < 0))))))
                        {
                            bestUnitCount = u;
                            bestHeight = h;
                            bestPosLead = posLead;
                            bestS0 = s0;
                            bestS1 = s1;
                        }
                    }
                }

                int bestS2 = inv[bestS0 * bestS1 % p];
                if (bestS0 == 1 && bestS1 == 1 && bestS2 == 1)
                    continue;
                for (int c = 0; c < 16; c++)
                {
                    x[baseT + c] = Mod(x[baseT + c], p) * bestS0 % p;
                    x[baseT + 16 + c] = Mod(x[baseT + 16 + c], p) * bestS1 % p;
                    x[baseT + 32 + c] = Mod(x[baseT + 32 + c], p) * bestS2 % p;
                }
            }

            static int CompareScaledProductLex(ReadOnlySpan<int> term, int mod, int a0, int a1, int a2, int b0, int b1, int b2)
            {
                for (int leg = 0; leg < 3; leg++)
                {
                    int sa = leg == 0 ? a0 : (leg == 1 ? a1 : a2);
                    int sb = leg == 0 ? b0 : (leg == 1 ? b1 : b2);
                    int off = 16 * leg;
                    for (int c = 0; c < 16; c++)
                    {
                        int va = Mod(term[off + c], mod) * sa % mod;
                        int vb = Mod(term[off + c], mod) * sb % mod;
                        if (va != vb)
                            return va.CompareTo(vb);
                    }
                }
                return 0;
            }
        }

        internal static int ComputeGaugeCanonicalHeight(ReadOnlySpan<int> x, int p)
        {
            if (p <= 2 || x.Length == 0 || x.Length % Width != 0)
                return ComputeBalancedFactorHeight(x, p);
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            int rank = x.Length / Width;
            int totalHeight = 0;
            for (int t = 0; t < rank; t++)
            {
                int baseT = Width * t;
                int bestUnitCount = -1, bestHeight = int.MaxValue;
                for (int s0 = 1; s0 < p; s0++)
                {
                    int h0 = 0, u0 = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        int v = Mod(x[baseT + c], p) * s0 % p;
                        int bv = Math.Min(v, p - v);
                        h0 += bv;
                        if (bv <= 1)
                            u0++;
                    }
                    for (int s1 = 1; s1 < p; s1++)
                    {
                        int s2 = inv[s0 * s1 % p];
                        int h = h0, u = u0;
                        for (int c = 0; c < 16; c++)
                        {
                            int v1 = Mod(x[baseT + 16 + c], p) * s1 % p;
                            int bv1 = Math.Min(v1, p - v1);
                            h += bv1;
                            if (bv1 <= 1)
                                u++;
                            int v2 = Mod(x[baseT + 32 + c], p) * s2 % p;
                            int bv2 = Math.Min(v2, p - v2);
                            h += bv2;
                            if (bv2 <= 1)
                                u++;
                        }
                        if (u > bestUnitCount || (u == bestUnitCount && h < bestHeight))
                        {
                            bestUnitCount = u;
                            bestHeight = h;
                        }
                    }
                }
                totalHeight += bestHeight;
            }
            return totalHeight;
        }

        private static readonly int[] TransferDenominators = [1, 2, 4, 8, 16, 3, 6, 12];

        private static int ComputeTransferFractionCost(int absNum, int den)
        {
            bool isPow2 = (den & (den - 1)) == 0;
            int denCost = isPow2 ? System.Numerics.BitOperations.Log2((uint)den) : 10 + den;
            int numCost = absNum == 1 ? 0 : (absNum == 2 ? 1 : 6 + 2 * absNum);
            return denCost + numCost;
        }

        // Projective WeightedSamples cross-prime structural transfer (inspired by constantterm/gln
        // WeightedSamples & SameSmallRelations): independently normalizes all three projective legs of
        // each rank-one product mod pSrc to minimal peak-and-L1 balanced-height signed integers and reconstructs
        // the single scalar product weight gamma_t = (s0 * s1 * s2)^{-1} == num / den (mod pSrc) across
        // dyadic-prioritized smooth denominators coprime to both pSrc and pDst before reducing mod pDst.
        internal static bool TransferWeightedSamplesAcrossPrimes(
            ReadOnlySpan<int> x, int pSrc, int pDst, out int[] transferred)
        {
            transferred = [];
            if (pSrc <= 2 || pDst <= 2 || pSrc == pDst || x.Length == 0 || x.Length % Width != 0)
                return false;

            int rank = x.Length / Width;
            int[] dst = new int[x.Length];
            Span<int> normLegs = stackalloc int[Width];
            Span<int> legNnz = stackalloc int[3];

            for (int t = 0; t < rank; t++)
            {
                int baseT = Width * t;
                int prodScale = 1;
                legNnz.Clear();

                for (int a = 0; a < 3; a++)
                {
                    int off = baseT + 16 * a;
                    int nnz = 0;
                    for (int c = 0; c < 16; c++)
                        if (Mod(x[off + c], pSrc) != 0)
                            nnz++;
                    if (nnz == 0)
                        return false;
                    legNnz[a] = nnz;

                    int bestS = 1, bestScore = int.MaxValue;
                    for (int s = 1; s < pSrc; s++)
                    {
                        int nonUnit = 0, h = 0, maxA = 0, signPen = 0;
                        for (int c = 0; c < 16; c++)
                        {
                            int v = Mod(x[off + c], pSrc) * s % pSrc;
                            if (signPen == 0 && v != 0)
                                signPen = v <= pSrc / 2 ? 1 : 2;
                            int bv = Math.Min(v, pSrc - v);
                            h += bv;
                            if (bv > 1)
                                nonUnit++;
                            if (bv > maxA)
                                maxA = bv;
                        }
                        int sc = (maxA << 16) + (nonUnit << 11) + (h << 2) + signPen;
                        if (sc < bestScore)
                        {
                            bestScore = sc;
                            bestS = s;
                        }
                    }

                    for (int c = 0; c < 16; c++)
                    {
                        int v = Mod(x[off + c], pSrc) * bestS % pSrc;
                        normLegs[16 * a + c] = v > pSrc / 2 ? v - pSrc : v;
                    }
                    prodScale = prodScale * bestS % pSrc;
                }

                int gammaSrc = Reciprocal(prodScale, pSrc);
                int bestNum = 0, bestDen = 1, bestCost = int.MaxValue;
                for (int di = 0; di < TransferDenominators.Length; di++)
                {
                    int den = TransferDenominators[di];
                    if (den % pSrc == 0 || den % pDst == 0)
                        continue;
                    int num = gammaSrc * den % pSrc;
                    if (num > pSrc / 2)
                        num -= pSrc;
                    if (num == 0)
                        continue;
                    int cost = ComputeTransferFractionCost(Math.Abs(num), den);
                    if (cost < bestCost)
                    {
                        bestCost = cost;
                        bestNum = num;
                        bestDen = den;
                    }
                }
                if (bestCost == int.MaxValue)
                    return false;

                int gammaDst = Mod(bestNum, pDst) * Reciprocal(bestDen % pDst, pDst) % pDst;
                int carry = legNnz[0] <= legNnz[1] && legNnz[0] <= legNnz[2]
                    ? 0
                    : (legNnz[1] <= legNnz[2] ? 1 : 2);

                for (int a = 0; a < 3; a++)
                {
                    int mul = a == carry ? gammaDst : 1;
                    bool anyNz = false;
                    for (int c = 0; c < 16; c++)
                    {
                        int v = Mod(normLegs[16 * a + c], pDst) * mul % pDst;
                        dst[baseT + 16 * a + c] = v;
                        if (v != 0)
                            anyNz = true;
                    }
                    if (!anyNz)
                        return false;
                }
            }

            transferred = dst;
            return true;
        }

        // Transfers a four-law (0/0/0/0) clean record from sourceLane to sibling prime lanes in {7, 11, 13},
        // unapplying any sheared working frame first so T_4 is expressed in the universal standard basis,
        // and checking degree-<=2 SameRelations invariants (FullFeasible + all four local <2, 2, 2> laws) on F_q.
        internal void TryTransferCleanRecordAcrossPrimes(PrimeLane sourceLane, int[] sourceFactors, bool isRefresh = false)
        {
            int rank = sourceLane.Rank, pSrc = sourceLane.P, w = rank * Width;
            if (rank is < 40 or > 47 || (Skip47 && rank >= 47) || sourceFactors.Length != w)
                return;

            int[] stdFactors = sourceLane.BasisInv.Length == 48 && !IsIdentityFrame48(sourceLane.BasisInv)
                ? UnapplyBasisFrame(sourceFactors, sourceLane.BasisInv, pSrc)
                : sourceFactors;

            string origin = sourceLane.Origin;
            string groupTag = origin.Contains('/', StringComparison.Ordinal)
                ? origin[(origin.LastIndexOf('/') + 1)..]
                : origin;

            ReadOnlySpan<int> targetPrimes = [7, 11, 13];
            // Snapshot independent pre-existing clean peers before target-prime transfers mutate sibling lanes,
            // so a newly single-prime-copied target is not immediately self-CRT'd onto the remaining prime.
            var preExistingAux = new Dictionary<int, int[]>(2);
            for (int pi = 0; pi < targetPrimes.Length; pi++)
            {
                int pAux = targetPrimes[pi];
                if (pAux == pSrc)
                    continue;
                var auxLane = PrimeLanes
                    .Where(l => l.P == pAux && l.Rank == rank && l.CleanBest.Length == w && l.CleanBestErrors > 0)
                    .OrderBy(l => l.Origin == origin ? 0 : l.Origin.EndsWith("/" + groupTag, StringComparison.Ordinal) ? 1 : 2)
                    .ThenBy(l => l.CleanBestErrors)
                    .FirstOrDefault();
                if (auxLane != null)
                {
                    int[] auxStd = auxLane.BasisInv.Length == 48 && !IsIdentityFrame48(auxLane.BasisInv)
                        ? UnapplyBasisFrame(auxLane.CleanBest, auxLane.BasisInv, pAux)
                        : auxLane.CleanBest.ToArray();
                    preExistingAux[pAux] = auxStd;
                }
            }

            for (int pi = 0; pi < targetPrimes.Length; pi++)
            {
                int q = targetPrimes[pi];
                if (q == pSrc)
                    continue;
                CrossPrimeTransfersTried++;
                int[]? singleCanon = null;
                if (TransferWeightedSamplesAcrossPrimes(stdFactors, pSrc, q, out int[] xfer))
                {
                    singleCanon = xfer.ToArray();
                    CanonicalizeProductGaugeHeight(singleCanon, q);
                    OfferTransferredCleanCandidate(rank, origin, groupTag, q, xfer, isRefresh, fromMultiPrimeCrt: false);
                }

                // When the third prime pAux in {7, 11, 13} \ {pSrc, q} already held a standard-basis four-law
                // record at this rank, run shared-pivot two-prime CRT + 2D lattice synthesis modulo pSrc * pAux
                // and count CRT attempts in CrossPrimeTransfersTried as well as CrossPrimeCrtTried.
                int pAux = 7 + 11 + 13 - pSrc - q;
                if (preExistingAux.TryGetValue(pAux, out int[]? auxStd))
                {
                    CrossPrimeTransfersTried++;
                    CrossPrimeCrtTried++;
                    if (TrySynthesizeHybridMultiPrimeTransfer(stdFactors, pSrc, auxStd, pAux, q, out int[] crtXfer, out _))
                    {
                        int[] crtCanon = crtXfer.ToArray();
                        CanonicalizeProductGaugeHeight(crtCanon, q);
                        if (singleCanon == null || !crtCanon.AsSpan().SequenceEqual(singleCanon))
                            OfferTransferredCleanCandidate(rank, origin, groupTag, q, crtXfer, isRefresh, fromMultiPrimeCrt: true);
                    }
                }
            }
        }

        private void OfferTransferredCleanCandidate(
            int rank, string origin, string groupTag, int q, int[] xfer, bool isRefresh, bool fromMultiPrimeCrt)
        {
            int w = rank * Width;
            if (!FullFeasible(xfer, q))
                return;

            int[] qRes = FieldResidual(xfer, q);
            int qErr = qRes.Length - qRes.AsSpan().Count(0);
            if (qErr == 0)
            {
                CrossPrimeFourLawPreserved++;
                CrossPrimeGains++;
                if (fromMultiPrimeCrt)
                {
                    CrossPrimeCrtPreserved++;
                    CrossPrimeCrtGains++;
                }
                QueueWorkerHit(xfer, q);
                return;
            }
            int cleanCeil = CleanErrorCeiling(rank);
            if (qErr > 1200)
                return;

            Evaluate216FastGate(xfer, q, null, out int dFast, out int sFast);
            var qSub = dFast == 0 && sFast == 0
                ? Evaluate216(xfer, q, null, qRes)
                : Evaluate216(xfer, q, null, qRes);
            int totalDef = qSub.DeficientBlocks + qSub.SpanDeficientBlocks +
                qSub.PairedDeficientBlocks + qSub.LocalRankSumDeficientBlocks;
            if (totalDef is > 0 and <= 12)
            {
                var repairRng = new Random(unchecked(rank * 131 + q * 37 + qErr));
                int[] repaired = xfer;
                bool fixedOk = qSub.DeficientBlocks == 0 && qSub.SpanDeficientBlocks == 0
                    ? TryOpenPairedAndRankSumDeficits(xfer, q, null, [], includeRankSums: true,
                        maxOpenSteps: 16, maxPolishSteps: 24, repairRng, out repaired, out _)
                    : TrySimultaneousFourLawGrowAndSwap(xfer, q, null,
                        maxGrowSteps: 28, maxSwapSteps: 20, repairRng, out repaired, out _);
                if (fixedOk && FullFeasible(repaired, q))
                {
                    int[] repRes = FieldResidual(repaired, q);
                    int repErr = repRes.Length - repRes.AsSpan().Count(0);
                    if (repErr == 0)
                    {
                        CrossPrimeFourLawPreserved++;
                        CrossPrimeGains++;
                        if (fromMultiPrimeCrt)
                        {
                            CrossPrimeCrtPreserved++;
                            CrossPrimeCrtGains++;
                        }
                        CrossPrimePolishRescued++;
                        QueueWorkerHit(repaired, q);
                        return;
                    }
                    var repSub = Evaluate216(repaired, q, null, repRes);
                    if (repSub.DeficientBlocks == 0 && repSub.SpanDeficientBlocks == 0 &&
                        repSub.PairedDeficientBlocks == 0 && repSub.LocalRankSumDeficientBlocks == 0)
                    {
                        xfer = repaired;
                        qRes = repRes;
                        qErr = repErr;
                        qSub = repSub;
                        totalDef = 0;
                    }
                }
            }
            if (totalDef != 0)
                return;

            // Projective cross-prime transfers of approximate rational basins often preserve all four local
            // <2, 2, 2> laws (0/0/0/0) immediately while starting at 200-800 residual errors before scalar
            // adaptation in F_q; one bounded four-law-preserving descent brings viable basins below CleanErrorCeiling.
            if (qErr > cleanCeil)
            {
                int polSeed = unchecked(rank * 997 + q * 31 + qErr);
                if (!PolishCleanRecordCpu(xfer, q, null, polSeed, out int[] polX, out int polErr,
                    maxDescentSteps: 56, maxPlateauSteps: 16))
                {
                    return;
                }
                if (polErr == 0)
                {
                    CrossPrimeFourLawPreserved++;
                    CrossPrimeGains++;
                    if (fromMultiPrimeCrt)
                    {
                        CrossPrimeCrtPreserved++;
                        CrossPrimeCrtGains++;
                    }
                    CrossPrimePolishRescued++;
                    QueueWorkerHit(polX, q);
                    return;
                }
                if (polErr > cleanCeil)
                    return;
                xfer = polX;
                qRes = FieldResidual(xfer, q);
                qErr = polErr;
                qSub = Evaluate216(xfer, q, null, qRes);
                if (qSub.DeficientBlocks != 0 || qSub.SpanDeficientBlocks != 0 ||
                    qSub.PairedDeficientBlocks != 0 || qSub.LocalRankSumDeficientBlocks != 0)
                {
                    return;
                }
                CrossPrimePolishRescued++;
            }

            CrossPrimeFourLawPreserved++;
            if (fromMultiPrimeCrt)
                CrossPrimeCrtPreserved++;
            CanonicalizeProductGaugeHeight(xfer, q);

            var dstLane = PrimeLanes
                .Where(l => l.P == q && l.Rank == rank && l.Origin != "trace" &&
                    (l.BasisInv.Length != 48 || IsIdentityFrame48(l.BasisInv)))
                .OrderBy(l => l.Origin == origin ? 0 : l.Origin.EndsWith("/" + groupTag, StringComparison.Ordinal) ? 1 : 2)
                .ThenBy(l => l.CleanBest.Length == w ? l.CleanBestErrors : 4097)
                .FirstOrDefault();

            if (dstLane == null)
            {
                if (!Skip47)
                    return;
                string cleanOrigin = $"clean/{groupTag}";
                dstLane = new PrimeLane
                {
                    P = q,
                    Rank = rank,
                    Origin = cleanOrigin,
                    Current = xfer,
                    Best = xfer,
                    Errors = qErr,
                };
                PrimeLanes.Add(dstLane);
                EnsureBaselineSupport(dstLane);
            }

            dstLane.OwnerState = this;
            dstLane.EnsureSessionBaselines();
            UpdateProtectedCleanArchive(dstLane, xfer, qErr, qRes, in qSub, isRefresh, out bool cleanRec, allowCrossPrimeTransfer: false);
            if (cleanRec && dstLane.CleanExploreBudget == 0)
                dstLane.CleanExploreBudget = 16;

            bool feasRec = false;
            if (qErr <= BlockErrorCeiling(rank))
            {
                UpdateFeasibleChampions(dstLane, xfer, qErr, out feasRec,
                    residual: qRes, precheckedFeasible: true, precomputedSub216: qSub, isRefresh: isRefresh,
                    allowCrossPrimeTransfer: false);
            }

            if (cleanRec || feasRec)
            {
                CrossPrimeGains++;
                if (fromMultiPrimeCrt)
                    CrossPrimeCrtGains++;
            }
        }

        internal void RunInitialCrossPrimeCleanTransfer()
        {
            var leaders = PrimeLanes
                .Where(l => (!Skip47 || l.Rank <= 46) && l.Rank >= 40 &&
                    l.CleanBest.Length == l.Rank * Width && l.CleanBestErrors > 0)
                .GroupBy(l => (l.Rank, l.P))
                .Select(g => g.OrderBy(l => l.CleanBestErrors).First())
                .ToArray();
            for (int i = 0; i < leaders.Length; i++)
                TryTransferCleanRecordAcrossPrimes(leaders[i], leaders[i].CleanBest, isRefresh: true);
        }
    }
}
