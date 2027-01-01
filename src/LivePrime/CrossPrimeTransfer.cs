using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        public long CrossPrimeTransfersTried { get; set; }
        public long CrossPrimeFourLawPreserved { get; set; }
        public long CrossPrimeGains { get; set; }
        public long CrossPrimePolishRescued { get; set; }
        public long CrossPrimeAdelicLowHeightHits { get; set; }
        public long DyadicCrtBridgesTried { get; set; }
        public long DyadicCrtBridgesPreserved { get; set; }
        public long LiveScaledBridgeAdmissions { get; set; }

        // Average per-product base-2 adelic projective height threshold (6.5 bits = 6,500 milli-bits)
        // identifying sparse Z[1/6] / dyadic CRT reconstructions vs high-height modular aliases.
        internal const long LowAdelicProductHeightCutoffMilli = 6500;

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
        [SkipLocalsInit]
        internal static void CanonicalizeProductGaugeHeight(Span<int> x, int p)
        {
            if (p <= 2 || x.Length == 0 || x.Length % Width != 0)
                return;
            if (PrimeFieldSimd.IsSmallOddPrime(p))
            {
                CanonicalizeProductGaugeHeightSmall(x, PrimeFieldSimd.GetSmallTable(p));
                return;
            }
            CanonicalizeProductGaugeHeightGeneral(x, p);
        }

        [SkipLocalsInit]
        private static void CanonicalizeProductGaugeHeightSmall(Span<int> x, PrimeFieldSimd.SmallModTable tbl)
        {
            int p = tbl.P;
            int halfP = p >> 1;
            byte[] inv = tbl.Inv;
            byte[] mulMod = tbl.MulMod;
            InlineBuf16<byte> balH = default;
            InlineBuf16<byte> isUnit = default;
            for (int v = 0; v < p; v++)
            {
                int bv = v <= halfP ? v : p - v;
                balH[v] = (byte)bv;
                isUnit[v] = (byte)(bv <= 1 ? 1 : 0);
            }

            InlineBuf48<byte> uTbl = default, hTbl = default, lTbl = default;
            InlineBuf48<byte> norm = default;
            InlineBuf16<byte> nz = default;

            int rank = x.Length / Width;
            for (int t = 0; t < rank; t++)
            {
                int baseT = Width * t;
                for (int leg = 0; leg < 3; leg++)
                {
                    int off = baseT + (leg << 4);
                    int nzCount = 0;
                    int firstVal = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        int raw = x[off + c];
                        byte v = (uint)raw < (uint)p ? (byte)raw : (byte)Mod(raw, p);
                        norm[(leg << 4) + c] = v;
                        if (v != 0)
                        {
                            if (firstVal == 0)
                                firstVal = v;
                            nz[nzCount++] = v;
                        }
                    }
                    int zeros = 16 - nzCount;
                    int tOff = leg << 4;
                    for (int s = 1; s < p; s++)
                    {
                        int sRow = s << 4;
                        int u = zeros, h = 0;
                        for (int k = 0; k < nzCount; k++)
                        {
                            int sv = mulMod[sRow | nz[k]];
                            h += balH[sv];
                            u += isUnit[sv];
                        }
                        uTbl[tOff + s] = (byte)u;
                        hTbl[tOff + s] = (byte)h;
                        lTbl[tOff + s] = firstVal == 0 ? (byte)0 : (byte)(mulMod[sRow | firstVal] <= halfP ? 2 : 1);
                    }
                }

                int bestS0 = 1, bestS1 = 1, bestS2 = 1;
                int bestUnitCount = -1, bestHeight = int.MaxValue, bestPosLead = -1;
                for (int s0 = 1; s0 < p; s0++)
                {
                    int s0Row = s0 << 4;
                    int u0v = uTbl[s0], h0v = hTbl[s0], l0Shifted = lTbl[s0] << 4;
                    for (int s1 = 1; s1 < p; s1++)
                    {
                        int s2 = inv[mulMod[s0Row | s1]];
                        int u = u0v + uTbl[16 + s1] + uTbl[32 + s2];
                        if (u < bestUnitCount)
                            continue;
                        int h = h0v + hTbl[16 + s1] + hTbl[32 + s2];
                        if (u == bestUnitCount && h > bestHeight)
                            continue;
                        int posLead = l0Shifted | (lTbl[16 + s1] << 2) | lTbl[32 + s2];
                        if (u > bestUnitCount ||
                            h < bestHeight ||
                            posLead > bestPosLead ||
                            (posLead == bestPosLead && CompareScaledNormLex(norm, mulMod, s0, s1, s2, bestS0, bestS1, bestS2) < 0))
                        {
                            bestUnitCount = u;
                            bestHeight = h;
                            bestPosLead = posLead;
                            bestS0 = s0;
                            bestS1 = s1;
                            bestS2 = s2;
                        }
                    }
                }

                if (bestS0 == 1 && bestS1 == 1 && bestS2 == 1)
                    continue;
                int b0Row = bestS0 << 4, b1Row = bestS1 << 4, b2Row = bestS2 << 4;
                for (int c = 0; c < 16; c++)
                {
                    x[baseT + c] = mulMod[b0Row | norm[c]];
                    x[baseT + 16 + c] = mulMod[b1Row | norm[16 + c]];
                    x[baseT + 32 + c] = mulMod[b2Row | norm[32 + c]];
                }
            }

            static int CompareScaledNormLex(ReadOnlySpan<byte> norm, byte[] mulMod,
                int a0, int a1, int a2, int b0, int b1, int b2)
            {
                int a0R = a0 << 4, b0R = b0 << 4;
                for (int c = 0; c < 16; c++)
                {
                    byte nc = norm[c];
                    int va = mulMod[a0R | nc], vb = mulMod[b0R | nc];
                    if (va != vb)
                        return va - vb;
                }
                int a1R = a1 << 4, b1R = b1 << 4;
                for (int c = 0; c < 16; c++)
                {
                    byte nc = norm[16 + c];
                    int va = mulMod[a1R | nc], vb = mulMod[b1R | nc];
                    if (va != vb)
                        return va - vb;
                }
                int a2R = a2 << 4, b2R = b2 << 4;
                for (int c = 0; c < 16; c++)
                {
                    byte nc = norm[32 + c];
                    int va = mulMod[a2R | nc], vb = mulMod[b2R | nc];
                    if (va != vb)
                        return va - vb;
                }
                return 0;
            }
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void CanonicalizeProductGaugeHeightGeneral(Span<int> x, int p)
        {
            int[]? cachedInv = PrimeFieldSimd.TryGetInverseTable(p);
            int[]? invArr = cachedInv is null ? new int[p] : null;
            if (invArr is not null)
                for (int v = 1; v < p; v++)
                    invArr[v] = Reciprocal(v, p);
            ReadOnlySpan<int> inv = cachedInv ?? invArr!;

            int halfP = p >> 1;
            int[] uTbl = new int[3 * p];
            int[] hTbl = new int[3 * p];
            int[] lTbl = new int[3 * p];
            InlineBuf48<int> norm = default;
            InlineBuf16<int> nz = default;

            int rank = x.Length / Width;
            for (int t = 0; t < rank; t++)
            {
                int baseT = Width * t;
                for (int leg = 0; leg < 3; leg++)
                {
                    int off = baseT + (leg << 4);
                    int nzCount = 0, firstVal = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        int v = Mod(x[off + c], p);
                        norm[(leg << 4) + c] = v;
                        if (v != 0)
                        {
                            if (firstVal == 0)
                                firstVal = v;
                            nz[nzCount++] = v;
                        }
                    }
                    int zeros = 16 - nzCount;
                    int tOff = leg * p;
                    for (int s = 1; s < p; s++)
                    {
                        int u = zeros, h = 0;
                        for (int k = 0; k < nzCount; k++)
                        {
                            int sv = (int)((long)nz[k] * s % p);
                            int bv = sv <= halfP ? sv : p - sv;
                            h += bv;
                            if (bv <= 1)
                                u++;
                        }
                        uTbl[tOff + s] = u;
                        hTbl[tOff + s] = h;
                        lTbl[tOff + s] = firstVal == 0 ? 0 : ((int)((long)firstVal * s % p) <= halfP ? 2 : 1);
                    }
                }

                int bestS0 = 1, bestS1 = 1, bestS2 = 1;
                int bestUnitCount = -1, bestHeight = int.MaxValue, bestPosLead = -1;
                for (int s0 = 1; s0 < p; s0++)
                {
                    int u0v = uTbl[s0], h0v = hTbl[s0], l0Shifted = lTbl[s0] << 4;
                    for (int s1 = 1; s1 < p; s1++)
                    {
                        int s2 = inv[(int)((long)s0 * s1 % p)];
                        int u = u0v + uTbl[p + s1] + uTbl[2 * p + s2];
                        if (u < bestUnitCount)
                            continue;
                        int h = h0v + hTbl[p + s1] + hTbl[2 * p + s2];
                        if (u == bestUnitCount && h > bestHeight)
                            continue;
                        int posLead = l0Shifted | (lTbl[p + s1] << 2) | lTbl[2 * p + s2];
                        if (u > bestUnitCount ||
                            h < bestHeight ||
                            posLead > bestPosLead ||
                            (posLead == bestPosLead && CompareScaledProductLex(norm, p, s0, s1, s2, bestS0, bestS1, bestS2) < 0))
                        {
                            bestUnitCount = u;
                            bestHeight = h;
                            bestPosLead = posLead;
                            bestS0 = s0;
                            bestS1 = s1;
                            bestS2 = s2;
                        }
                    }
                }

                if (bestS0 == 1 && bestS1 == 1 && bestS2 == 1)
                    continue;
                for (int c = 0; c < 16; c++)
                {
                    x[baseT + c] = (int)((long)norm[c] * bestS0 % p);
                    x[baseT + 16 + c] = (int)((long)norm[16 + c] * bestS1 % p);
                    x[baseT + 32 + c] = (int)((long)norm[32 + c] * bestS2 % p);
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
                        int va = (int)((long)term[off + c] * sa % mod);
                        int vb = (int)((long)term[off + c] * sb % mod);
                        if (va != vb)
                            return va.CompareTo(vb);
                    }
                }
                return 0;
            }
        }

        [SkipLocalsInit]
        internal static int ComputeGaugeCanonicalHeight(ReadOnlySpan<int> x, int p)
        {
            if (p <= 2 || x.Length == 0 || x.Length % Width != 0)
                return ComputeBalancedFactorHeight(x, p);
            if (PrimeFieldSimd.IsSmallOddPrime(p))
                return ComputeGaugeCanonicalHeightSmall(x, PrimeFieldSimd.GetSmallTable(p));
            return ComputeGaugeCanonicalHeightGeneral(x, p);
        }

        [SkipLocalsInit]
        private static int ComputeGaugeCanonicalHeightSmall(ReadOnlySpan<int> x, PrimeFieldSimd.SmallModTable tbl)
        {
            int p = tbl.P;
            int halfP = p >> 1;
            byte[] inv = tbl.Inv;
            byte[] mulMod = tbl.MulMod;
            InlineBuf16<byte> balH = default;
            InlineBuf16<byte> isUnit = default;
            for (int v = 0; v < p; v++)
            {
                int bv = v <= halfP ? v : p - v;
                balH[v] = (byte)bv;
                isUnit[v] = (byte)(bv <= 1 ? 1 : 0);
            }

            InlineBuf48<byte> uTbl = default, hTbl = default;
            InlineBuf16<byte> nz = default;

            int rank = x.Length / Width;
            int totalHeight = 0;
            for (int t = 0; t < rank; t++)
            {
                int baseT = Width * t;
                for (int leg = 0; leg < 3; leg++)
                {
                    int off = baseT + (leg << 4);
                    int nzCount = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        int raw = x[off + c];
                        byte v = (uint)raw < (uint)p ? (byte)raw : (byte)Mod(raw, p);
                        if (v != 0)
                            nz[nzCount++] = v;
                    }
                    int zeros = 16 - nzCount;
                    int tOff = leg << 4;
                    for (int s = 1; s < p; s++)
                    {
                        int sRow = s << 4;
                        int u = zeros, h = 0;
                        for (int k = 0; k < nzCount; k++)
                        {
                            int sv = mulMod[sRow | nz[k]];
                            h += balH[sv];
                            u += isUnit[sv];
                        }
                        uTbl[tOff + s] = (byte)u;
                        hTbl[tOff + s] = (byte)h;
                    }
                }

                int bestUnitCount = -1, bestHeight = int.MaxValue;
                for (int s0 = 1; s0 < p; s0++)
                {
                    int s0Row = s0 << 4;
                    int u0v = uTbl[s0], h0v = hTbl[s0];
                    for (int s1 = 1; s1 < p; s1++)
                    {
                        int s2 = inv[mulMod[s0Row | s1]];
                        int u = u0v + uTbl[16 + s1] + uTbl[32 + s2];
                        if (u < bestUnitCount)
                            continue;
                        int h = h0v + hTbl[16 + s1] + hTbl[32 + s2];
                        if (u > bestUnitCount || h < bestHeight)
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

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static int ComputeGaugeCanonicalHeightGeneral(ReadOnlySpan<int> x, int p)
        {
            int[]? cachedInv = PrimeFieldSimd.TryGetInverseTable(p);
            int[]? invArr = cachedInv is null ? new int[p] : null;
            if (invArr is not null)
                for (int v = 1; v < p; v++)
                    invArr[v] = Reciprocal(v, p);
            ReadOnlySpan<int> inv = cachedInv ?? invArr!;

            int halfP = p >> 1;
            int[] uTbl = new int[3 * p];
            int[] hTbl = new int[3 * p];
            InlineBuf16<int> nz = default;

            int rank = x.Length / Width;
            int totalHeight = 0;
            for (int t = 0; t < rank; t++)
            {
                int baseT = Width * t;
                for (int leg = 0; leg < 3; leg++)
                {
                    int off = baseT + (leg << 4);
                    int nzCount = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        int v = Mod(x[off + c], p);
                        if (v != 0)
                            nz[nzCount++] = v;
                    }
                    int zeros = 16 - nzCount;
                    int tOff = leg * p;
                    for (int s = 1; s < p; s++)
                    {
                        int u = zeros, h = 0;
                        for (int k = 0; k < nzCount; k++)
                        {
                            int sv = (int)((long)nz[k] * s % p);
                            int bv = sv <= halfP ? sv : p - sv;
                            h += bv;
                            if (bv <= 1)
                                u++;
                        }
                        uTbl[tOff + s] = u;
                        hTbl[tOff + s] = h;
                    }
                }

                int bestUnitCount = -1, bestHeight = int.MaxValue;
                for (int s0 = 1; s0 < p; s0++)
                {
                    int u0v = uTbl[s0], h0v = hTbl[s0];
                    for (int s1 = 1; s1 < p; s1++)
                    {
                        int s2 = inv[(int)((long)s0 * s1 % p)];
                        int u = u0v + uTbl[p + s1] + uTbl[2 * p + s2];
                        if (u < bestUnitCount)
                            continue;
                        int h = h0v + hTbl[p + s1] + hTbl[2 * p + s2];
                        if (u > bestUnitCount || h < bestHeight)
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

        private readonly record struct CrossPrimeTransferWorkItem(
            int Rank,
            int PSrc,
            string Origin,
            string GroupTag,
            int[] SourceFactors,
            int[] SourceBasisInv,
            (int PAux, int[] AuxFactors, int[] AuxBasisInv)[] PreExistingAux);

        private readonly record struct PreparedCrossPrimeCandidate(
            int Rank,
            string Origin,
            string GroupTag,
            int TargetPrime,
            int[] Factors,
            int Errors,
            int[]? Residual,
            SubproblemSummary Sub216,
            PrecomputedCleanInfo? CleanInfo,
            bool FromMultiPrimeCrt,
            bool PolishRescued,
            long AvgAdelicHeightMilli = long.MaxValue,
            bool FromDyadicBridge = false);

        private readonly record struct CrossPrimeTransferBatchResult(
            int TransfersTried,
            int CrtTried,
            int DyadicTried,
            int[]? ExactRationalProof,
            List<(int Rank, int Q, int[] Factors)> ScaledCandidates,
            List<PreparedCrossPrimeCandidate> Candidates);

        private readonly Queue<CrossPrimeTransferWorkItem> crossTransferPending = new();
        private readonly System.Collections.Concurrent.ConcurrentQueue<CrossPrimeTransferBatchResult> crossTransferDone = new();
        private readonly Queue<Task> crossTransferFaulted = new();
        private readonly object crossTransferGate = new();
        internal Task? crossTransferWorker;
        internal Action<int, string>? beforeCrossTransferItemForTest;

        private (int PAux, int[] AuxFactors, int[] AuxBasisInv)[] CollectSiblingCleanAux(
            int rank, int pSrc, string origin, string groupTag, bool cloneArrays)
        {
            int w = rank * Width;
            ReadOnlySpan<int> targetPrimes = [7, 11, 13];
            var auxList = new List<(int PAux, int[] AuxFactors, int[] AuxBasisInv)>(4);
            for (int pi = 0; pi < targetPrimes.Length; pi++)
            {
                int pAux = targetPrimes[pi];
                if (pAux == pSrc)
                    continue;
                PrimeLane? bestOverall = null;
                (int Err, int Shear, int Holes, int Tier, int Height) bestOverallKey =
                    (int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue);
                PrimeLane? bestSameGroup = null;
                (int Err, int Shear, int Holes, int Tier, int Height) bestGroupKey =
                    (int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue, int.MaxValue);

                for (int i = 0; i < PrimeLanes.Count; i++)
                {
                    var l = PrimeLanes[i];
                    if (l.P != pAux || l.Rank != rank || l.CleanBest.Length != w || l.CleanBestErrors <= 0)
                        continue;
                    int tier = l.Origin == origin ? 0 : l.Origin.EndsWith("/" + groupTag, StringComparison.Ordinal) ? 1 : 2;
                    int height = ComputeGaugeCanonicalHeight(l.CleanBest, pAux);
                    var key = (l.CleanBestErrors, l.CleanBestShearFailures, l.CleanBestTargetHoles, tier, height);
                    if (key.CompareTo(bestOverallKey) < 0)
                    {
                        bestOverall = l;
                        bestOverallKey = key;
                    }
                    if (tier <= 1 && key.CompareTo(bestGroupKey) < 0)
                    {
                        bestSameGroup = l;
                        bestGroupKey = key;
                    }
                }

                if (bestOverall != null)
                {
                    auxList.Add((pAux,
                        cloneArrays ? bestOverall.CleanBest.ToArray() : bestOverall.CleanBest,
                        cloneArrays ? bestOverall.BasisInv.ToArray() : bestOverall.BasisInv));
                }
                if (bestSameGroup != null &&
                    !ReferenceEquals(bestSameGroup, bestOverall) &&
                    (bestOverall == null || !bestSameGroup.CleanBest.AsSpan().SequenceEqual(bestOverall.CleanBest)))
                {
                    auxList.Add((pAux,
                        cloneArrays ? bestSameGroup.CleanBest.ToArray() : bestSameGroup.CleanBest,
                        cloneArrays ? bestSameGroup.BasisInv.ToArray() : bestSameGroup.BasisInv));
                }
            }
            return [.. auxList];
        }

        // Offload multi-prime CRT synthesis and 56-step four-law CPU polish rescue onto a background worker
        // during live runs (directory.Length > 0) so UpdateProtectedCleanArchive never stalls CUDA dispatch,
        // while keeping unit-test and startup refresh transfers synchronous and deterministic.
        internal void ScheduleOrRunCrossPrimeCleanTransfer(PrimeLane sourceLane, int[] sourceFactors)
        {
            if (directory.Length == 0)
            {
                TryTransferCleanRecordAcrossPrimes(sourceLane, sourceFactors, isRefresh: false);
                return;
            }
            int rank = sourceLane.Rank, pSrc = sourceLane.P, w = rank * Width;
            if (rank is < 40 or > 47 || (Skip47 && rank >= 47) || sourceFactors.Length != w)
                return;

            string origin = sourceLane.Origin;
            string groupTag = origin.Contains('/', StringComparison.Ordinal)
                ? origin[(origin.LastIndexOf('/') + 1)..]
                : origin;

            var item = new CrossPrimeTransferWorkItem(
                rank, pSrc, origin, groupTag,
                sourceFactors.ToArray(), sourceLane.BasisInv.ToArray(),
                CollectSiblingCleanAux(rank, pSrc, origin, groupTag, cloneArrays: true));

            lock (crossTransferGate)
            {
                if (suppressNewBackgroundCpu || crossTransferPending.Count >= 64)
                    return;
                crossTransferPending.Enqueue(item);
                crossTransferWorker ??= Task.Run(RunCrossPrimeTransferLoop);
            }
        }

        private void RunCrossPrimeTransferLoop()
        {
            bool retired = false;
            try
            {
                while (true)
                {
                    CrossPrimeTransferWorkItem item;
                    lock (crossTransferGate)
                    {
                        if (!crossTransferPending.TryDequeue(out item))
                        {
                            crossTransferWorker = null;
                            retired = true;
                            return;
                        }
                    }
                    beforeCrossTransferItemForTest?.Invoke(item.PSrc, item.Origin);
                    crossTransferDone.Enqueue(ExecuteCrossPrimeTransferWorkItem(item));
                }
            }
            finally
            {
                if (!retired)
                {
                    lock (crossTransferGate)
                    {
                        if (crossTransferWorker != null)
                            crossTransferFaulted.Enqueue(crossTransferWorker);
                        crossTransferWorker = crossTransferPending.Count > 0
                            ? Task.Run(RunCrossPrimeTransferLoop)
                            : null;
                    }
                }
            }
        }

        private static CrossPrimeTransferBatchResult ExecuteCrossPrimeTransferWorkItem(in CrossPrimeTransferWorkItem item)
        {
            int rank = item.Rank, pSrc = item.PSrc;
            string itemOrigin = item.Origin, itemGroup = item.GroupTag;
            int[] stdFactors = item.SourceBasisInv.Length == 48 && !IsIdentityFrame48(item.SourceBasisInv)
                ? UnapplyBasisFrame(item.SourceFactors, item.SourceBasisInv, pSrc)
                : item.SourceFactors;

            var preExistingAux = new Dictionary<int, List<int[]>>(2);
            for (int i = 0; i < item.PreExistingAux.Length; i++)
            {
                var (pAux, auxFactors, auxBasis) = item.PreExistingAux[i];
                int[] stdAux = auxBasis.Length == 48 && !IsIdentityFrame48(auxBasis)
                    ? UnapplyBasisFrame(auxFactors, auxBasis, pAux)
                    : auxFactors;
                if (!preExistingAux.TryGetValue(pAux, out var list))
                {
                    list = new List<int[]>(2);
                    preExistingAux[pAux] = list;
                }
                bool dupAux = false;
                for (int j = 0; j < list.Count; j++)
                    if (list[j].AsSpan().SequenceEqual(stdAux))
                    {
                        dupAux = true;
                        break;
                    }
                if (!dupAux)
                    list.Add(stdAux);
            }

            int tried = 0, crtTried = 0, dyadicTried = 0;
            int[]? exactRationalProof = null;
            var scaledCandidates = new List<(int Rank, int Q, int[] Factors)>(2);
            var prepared = new List<PreparedCrossPrimeCandidate>(8);
            var singleCanons = new Dictionary<int, int[]>(2);
            var freshSingleAux = new Dictionary<int, int[]>(2);
            ReadOnlySpan<int> targetPrimes = [7, 11, 13];

            // Phase 1: Single-prime WeightedSamples transfers across both sibling primes.
            // Any successful four-law candidate immediately becomes a fresh CRT partner for Phase 2
            // so pSrc -> q1 cascades directly into (pSrc, q1) -> q2 within the same work item.
            for (int pi = 0; pi < targetPrimes.Length; pi++)
            {
                int q = targetPrimes[pi];
                if (q == pSrc)
                    continue;
                tried++;
                if (TransferWeightedSamplesAcrossPrimes(stdFactors, pSrc, q, out int[] xfer))
                {
                    int[] singleCanon = xfer.ToArray();
                    CanonicalizeProductGaugeHeight(singleCanon, q);
                    singleCanons[q] = singleCanon;
                    if (TryPrepareTransferredCleanCandidate(rank, item.Origin, item.GroupTag, q, xfer, fromMultiPrimeCrt: false, out var cand))
                    {
                        prepared.Add(cand);
                        // An unedited single-prime transfer has the exact same balanced integer lift as pSrc,
                        // so 2-prime CRT with pSrc adds new information only when q's four-law repair or polish moved it.
                        if (cand.Errors > 0 && !cand.Factors.AsSpan().SequenceEqual(singleCanon))
                            freshSingleAux[q] = cand.Factors;
                    }
                }
            }

            static (int Errors, int Shear, int Holes, long AdelicHeight) CandidateQuality(in PreparedCrossPrimeCandidate c) =>
                (c.Errors, c.CleanInfo?.ShearFailures ?? 8, c.CleanInfo?.TargetHoles ?? 64, c.AvgAdelicHeightMilli);

            // Phase 2: Two-prime shared-pivot InChart CRT synthesis using retained sibling CleanBest records first
            // (rank-wide leader + same-group leader), followed by any distinct fresh Phase-1 single-prime transfer.
            var bestFreshCrt = new Dictionary<int, PreparedCrossPrimeCandidate>(2);
            var seenCrtCanons = new Dictionary<int, List<int[]>>(2);
            for (int pi = 0; pi < targetPrimes.Length; pi++)
            {
                int q = targetPrimes[pi];
                if (q == pSrc)
                    continue;
                int pAux = 7 + 11 + 13 - pSrc - q;
                singleCanons.TryGetValue(q, out int[]? singleCanon);
                var qSeen = new List<int[]>(4);
                seenCrtCanons[q] = qSeen;

                void TryCrtWithPartner(int[] auxStd)
                {
                    tried++;
                    crtTried++;
                    if (TrySynthesizeHybridMultiPrimeTransfer(
                        stdFactors, pSrc, auxStd, pAux, q, out int[] crtXfer, out _, out long avgAdelicH))
                    {
                        int[] crtCanon = crtXfer.ToArray();
                        CanonicalizeProductGaugeHeight(crtCanon, q);
                        bool dupCrt = singleCanon != null && crtCanon.AsSpan().SequenceEqual(singleCanon);
                        for (int si = 0; !dupCrt && si < qSeen.Count; si++)
                            if (crtCanon.AsSpan().SequenceEqual(qSeen[si]))
                                dupCrt = true;
                        if (!dupCrt)
                        {
                            qSeen.Add(crtCanon);
                            if (TryPrepareTransferredCleanCandidate(
                                rank, itemOrigin, itemGroup, q, crtXfer, fromMultiPrimeCrt: true, out var crtCand, avgAdelicH))
                            {
                                prepared.Add(crtCand);
                                if (crtCand.Errors > 0 &&
                                    (!bestFreshCrt.TryGetValue(q, out var prevBest) ||
                                     CandidateQuality(in crtCand).CompareTo(CandidateQuality(in prevBest)) < 0))
                                {
                                    bestFreshCrt[q] = crtCand;
                                }
                            }
                        }
                    }

                    // Dyadic (mod 2q, q in {2, 4, 8}) centered-residue bridge across (pSrc, pAux):
                    // checks exact Z[1/2] rational closure, admits parity-invariant Rank-46/47 candidates into LiveScaled,
                    // and projects the centered-residue-polished dyadic approximation onto the third odd prime q.
                    dyadicTried++;
                    if (TrySynthesizeDyadicCenteredCandidate(
                        stdFactors, pSrc, auxStd, pAux,
                        out int[] dyadicY, out int dyadicQ,
                        out int mod2Err, out _, out _, out _,
                        out int[]? exactDyadic, out long dyadicHeightMilli))
                    {
                        if (exactDyadic != null)
                            exactRationalProof ??= exactDyadic;
                        if (mod2Err == 0 && rank is 46 or 47)
                            scaledCandidates.Add((rank, dyadicQ, dyadicY));
                        if (ProjectDyadicCandidateModOddPrime(dyadicY, dyadicQ, q, out int[] dyadicModQ))
                        {
                            int[] dyadicCanon = dyadicModQ.ToArray();
                            CanonicalizeProductGaugeHeight(dyadicCanon, q);
                            bool dupDyadic = singleCanon != null && dyadicCanon.AsSpan().SequenceEqual(singleCanon);
                            for (int si = 0; !dupDyadic && si < qSeen.Count; si++)
                                if (dyadicCanon.AsSpan().SequenceEqual(qSeen[si]))
                                    dupDyadic = true;
                            if (!dupDyadic)
                            {
                                qSeen.Add(dyadicCanon);
                                tried++;
                                if (TryPrepareTransferredCleanCandidate(
                                    rank, itemOrigin, itemGroup, q, dyadicModQ,
                                    fromMultiPrimeCrt: false, out var dyadicCand, dyadicHeightMilli, fromDyadicBridge: true))
                                {
                                    prepared.Add(dyadicCand);
                                    if (dyadicCand.Errors > 0 &&
                                        (!bestFreshCrt.TryGetValue(q, out var prevBest) ||
                                         CandidateQuality(in dyadicCand).CompareTo(CandidateQuality(in prevBest)) < 0))
                                    {
                                        bestFreshCrt[q] = dyadicCand;
                                    }
                                }
                            }
                        }
                    }
                }

                preExistingAux.TryGetValue(pAux, out var preList);
                if (preList != null)
                {
                    for (int i = 0; i < preList.Count; i++)
                        TryCrtWithPartner(preList[i]);
                }
                if (freshSingleAux.TryGetValue(pAux, out int[]? freshAux))
                {
                    bool dupWithPre = false;
                    if (preList != null)
                    {
                        for (int i = 0; i < preList.Count; i++)
                            if (preList[i].AsSpan().SequenceEqual(freshAux))
                            {
                                dupWithPre = true;
                                break;
                            }
                    }
                    if (!dupWithPre)
                        TryCrtWithPartner(freshAux);
                }
            }

            // Phase 3: One-hop CRT round-trip back-propagation — when (pSrc, pAux_old) -> q1 synthesizes a cleaner
            // four-law record on q1 (e.g., 0/8 shear or fewer target holes), pair (pSrc, q1_new) -> pAux to upgrade
            // pAux into the same shared-pivot rational gauge within the same bounded work item.
            if (bestFreshCrt.Count > 0)
            {
                for (int pi = 0; pi < targetPrimes.Length; pi++)
                {
                    int q = targetPrimes[pi];
                    if (q == pSrc)
                        continue;
                    int pAux = 7 + 11 + 13 - pSrc - q;
                    if (!bestFreshCrt.TryGetValue(pAux, out var bestPartnerCand))
                        continue;
                    int[] crtPartner = bestPartnerCand.Factors;
                    if (freshSingleAux.TryGetValue(pAux, out int[]? fSing) && crtPartner.AsSpan().SequenceEqual(fSing))
                        continue;
                    bool dupPre = false;
                    if (preExistingAux.TryGetValue(pAux, out var preList))
                    {
                        for (int i = 0; i < preList.Count; i++)
                            if (crtPartner.AsSpan().SequenceEqual(preList[i]))
                            {
                                dupPre = true;
                                break;
                            }
                    }
                    if (dupPre)
                        continue;

                    tried++;
                    crtTried++;
                    if (!TrySynthesizeHybridMultiPrimeTransfer(
                        stdFactors, pSrc, crtPartner, pAux, q, out int[] backXfer, out _, out long backAdelicH))
                    {
                        continue;
                    }
                    int[] backCanon = backXfer.ToArray();
                    CanonicalizeProductGaugeHeight(backCanon, q);
                    if (singleCanons.TryGetValue(q, out int[]? sCan) && backCanon.AsSpan().SequenceEqual(sCan))
                        continue;
                    var qSeen = seenCrtCanons[q];
                    bool dup = false;
                    for (int si = 0; si < qSeen.Count; si++)
                        if (backCanon.AsSpan().SequenceEqual(qSeen[si]))
                        {
                            dup = true;
                            break;
                        }
                    if (dup)
                        continue;
                    qSeen.Add(backCanon);
                    if (TryPrepareTransferredCleanCandidate(
                        rank, itemOrigin, itemGroup, q, backXfer, fromMultiPrimeCrt: true, out var backCand, backAdelicH))
                    {
                        prepared.Add(backCand);
                    }
                }
            }
            return new(tried, crtTried, dyadicTried, exactRationalProof, scaledCandidates, prepared);
        }

        private static bool TryPrepareTransferredCleanCandidate(
            int rank, string origin, string groupTag, int q, int[] xfer, bool fromMultiPrimeCrt,
            out PreparedCrossPrimeCandidate prepared, long avgAdelicHeightMilli = long.MaxValue,
            bool fromDyadicBridge = false)
        {
            prepared = default;
            if (!FullFeasible(xfer, q))
                return false;

            int[] qRes = FieldResidual(xfer, q);
            int qErr = qRes.Length - qRes.AsSpan().Count(0);
            if (qErr == 0)
            {
                prepared = new(rank, origin, groupTag, q, xfer, 0, null, default, null,
                    fromMultiPrimeCrt, PolishRescued: false, avgAdelicHeightMilli, fromDyadicBridge);
                return true;
            }
            int cleanCeil = CleanErrorCeiling(rank);
            if (qErr > 1200)
                return false;

            var qSub = Evaluate216(xfer, q, null, qRes);
            int totalDef = qSub.DeficientBlocks + qSub.SpanDeficientBlocks +
                qSub.PairedDeficientBlocks + qSub.LocalRankSumDeficientBlocks;
            bool rescued = false;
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
                        prepared = new(rank, origin, groupTag, q, repaired, 0, null, default, null,
                            fromMultiPrimeCrt, PolishRescued: true, avgAdelicHeightMilli, fromDyadicBridge);
                        return true;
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
                return false;

            if (qErr > cleanCeil)
            {
                int polSeed = unchecked(rank * 997 + q * 31 + qErr);
                if (!PolishCleanRecordCpu(xfer, q, null, polSeed, out int[] polX, out int polErr,
                    maxDescentSteps: 56, maxPlateauSteps: 16))
                {
                    return false;
                }
                if (polErr == 0)
                {
                    prepared = new(rank, origin, groupTag, q, polX, 0, null, default, null,
                        fromMultiPrimeCrt, PolishRescued: true, avgAdelicHeightMilli, fromDyadicBridge);
                    return true;
                }
                if (polErr > cleanCeil)
                    return false;
                xfer = polX;
                qRes = FieldResidual(xfer, q);
                qErr = polErr;
                qSub = Evaluate216(xfer, q, null, qRes);
                if (qSub.DeficientBlocks != 0 || qSub.SpanDeficientBlocks != 0 ||
                    qSub.PairedDeficientBlocks != 0 || qSub.LocalRankSumDeficientBlocks != 0)
                {
                    return false;
                }
                rescued = true;
            }

            CanonicalizeProductGaugeHeight(xfer, q);
            var cover = ComputeNonlinearSupportCover(xfer, q, qRes);
            int nlCover = cover.TwoLegCoverSize + cover.ColdErrors;
            int holes = CountTargetHoles(qRes);
            int maxResRk = ComputeResidualMaxModeRank(qRes, q, out _);
            int normW = GetJacobianObstructionWitness(xfer, q, qRes).NormalWeight;
            int shearFail = EvaluateShearPanel8(xfer, q, out int firstFail);
            int firstPlaneFail = -1;
            int planeFail = shearFail == 0 ? EvaluateSecondaryPlaneCutPanel12(xfer, q, out firstPlaneFail) : 12;
            var preInfo = new PrecomputedCleanInfo(
                cover.InvisibleErrors, nlCover, holes, maxResRk,
                shearFail, firstFail, normW, planeFail, firstPlaneFail);
            prepared = new(rank, origin, groupTag, q, xfer, qErr, qRes, qSub, preInfo,
                fromMultiPrimeCrt, rescued, avgAdelicHeightMilli, fromDyadicBridge);
            return true;
        }

        private void CommitPreparedCrossPrimeCandidate(in PreparedCrossPrimeCandidate cand, bool isRefresh)
        {
            int rank = cand.Rank, q = cand.TargetPrime, w = rank * Width;
            if (cand.PolishRescued)
                CrossPrimePolishRescued++;
            CrossPrimeFourLawPreserved++;
            if (cand.FromDyadicBridge)
                DyadicCrtBridgesPreserved++;
            if (cand.FromMultiPrimeCrt)
                CrossPrimeCrtPreserved++;
            if ((cand.FromMultiPrimeCrt || cand.FromDyadicBridge) &&
                cand.AvgAdelicHeightMilli <= LowAdelicProductHeightCutoffMilli)
            {
                CrossPrimeAdelicLowHeightHits++;
            }
            if (cand.Errors == 0)
            {
                CrossPrimeGains++;
                if (cand.FromMultiPrimeCrt)
                    CrossPrimeCrtGains++;
                QueueWorkerHit(cand.Factors, q);
                return;
            }

            string candOrigin = cand.Origin, candGroup = cand.GroupTag;
            PrimeLane? dstLane = null;
            int bestTier = int.MaxValue, bestErr = int.MaxValue;
            for (int i = 0; i < PrimeLanes.Count; i++)
            {
                var l = PrimeLanes[i];
                if (l.P != q || l.Rank != rank || l.Origin == "trace" ||
                    (l.BasisInv.Length == 48 && !IsIdentityFrame48(l.BasisInv)))
                {
                    continue;
                }
                int tier = l.Origin == candOrigin ? 0 : l.Origin.EndsWith("/" + candGroup, StringComparison.Ordinal) ? 1 : 2;
                int err = l.CleanBest.Length == w ? l.CleanBestErrors : 4097;
                if (tier < bestTier || (tier == bestTier && err < bestErr))
                {
                    dstLane = l;
                    bestTier = tier;
                    bestErr = err;
                }
            }

            if (dstLane == null)
            {
                if (!Skip47)
                    return;
                string cleanOrigin = $"clean/{candGroup}";
                dstLane = new PrimeLane
                {
                    P = q,
                    Rank = rank,
                    Origin = cleanOrigin,
                    Current = cand.Factors,
                    Best = cand.Factors,
                    Errors = cand.Errors,
                };
                PrimeLanes.Add(dstLane);
                EnsureBaselineSupport(dstLane);
            }

            dstLane.OwnerState = this;
            dstLane.EnsureSessionBaselines();
            int[] qRes = cand.Residual ?? FieldResidual(cand.Factors, q);
            var qSub = cand.Sub216;
            UpdateProtectedCleanArchive(dstLane, cand.Factors, cand.Errors, qRes, in qSub, isRefresh,
                out bool cleanRec, allowCrossPrimeTransfer: false, precomputedClean: cand.CleanInfo);
            if (cleanRec && dstLane.CleanExploreBudget == 0)
                dstLane.CleanExploreBudget = 16;

            bool feasRec = false;
            if (cand.Errors <= BlockErrorCeiling(rank))
            {
                UpdateFeasibleChampions(dstLane, cand.Factors, cand.Errors, out feasRec,
                    residual: qRes, precheckedFeasible: true, precomputedSub216: qSub, isRefresh: isRefresh,
                    allowCrossPrimeTransfer: false, precomputedClean: cand.CleanInfo);
            }

            if (cleanRec || feasRec)
            {
                CrossPrimeGains++;
                if (cand.FromMultiPrimeCrt)
                    CrossPrimeCrtGains++;
            }
        }

        private void ApplyCrossPrimeTransferBatchResult(in CrossPrimeTransferBatchResult batch, bool isRefresh)
        {
            CrossPrimeTransfersTried += batch.TransfersTried;
            CrossPrimeCrtTried += batch.CrtTried;
            DyadicCrtBridgesTried += batch.DyadicTried;
            if (batch.ExactRationalProof is { } proof && HasProducts(proof) && Exact(proof))
            {
                MultiPrimeCrtLifts++;
                PendingWorkerHits.Enqueue(new(0, proof));
            }
            for (int i = 0; i < batch.ScaledCandidates.Count; i++)
            {
                var (sRank, sQ, sFactors) = batch.ScaledCandidates[i];
                if ((!Skip47 || sRank <= 46) && Scaled.TryAdmitDyadicBridgeCandidate(sRank, sQ, sFactors))
                    LiveScaledBridgeAdmissions++;
            }
            for (int i = 0; i < batch.Candidates.Count; i++)
                CommitPreparedCrossPrimeCandidate(batch.Candidates[i], isRefresh);
        }

        internal void CollectCrossPrimeTransfers(bool finish)
        {
            if (finish)
            {
                while (true)
                {
                    Task? worker;
                    lock (crossTransferGate)
                        worker = crossTransferWorker;
                    if (worker == null)
                        break;
                    try
                    {
                        worker.GetAwaiter().GetResult();
                    }
                    catch
                    {
                        lock (crossTransferGate)
                        {
                            if (!crossTransferFaulted.Contains(worker))
                                crossTransferFaulted.Enqueue(worker);
                        }
                    }
                    lock (crossTransferGate)
                    {
                        if (ReferenceEquals(crossTransferWorker, worker) && crossTransferPending.Count == 0)
                            crossTransferWorker = null;
                    }
                }
            }
            while (crossTransferDone.TryDequeue(out var batch))
                ApplyCrossPrimeTransferBatchResult(in batch, isRefresh: false);
            SurfaceFaultedWorkerTasks(crossTransferFaulted, crossTransferGate, finish);
        }

        // Transfers a four-law (0/0/0/0) clean record from sourceLane to sibling prime lanes in {7, 11, 13},
        // unapplying any sheared working frame first so T_4 is expressed in the universal standard basis,
        // and checking degree-<=2 SameRelations invariants (FullFeasible + all four local <2, 2, 2> laws) on F_q.
        internal void TryTransferCleanRecordAcrossPrimes(PrimeLane sourceLane, int[] sourceFactors, bool isRefresh = false)
        {
            int rank = sourceLane.Rank, pSrc = sourceLane.P, w = rank * Width;
            if (rank is < 40 or > 47 || (Skip47 && rank >= 47) || sourceFactors.Length != w)
                return;

            string origin = sourceLane.Origin;
            string groupTag = origin.Contains('/', StringComparison.Ordinal)
                ? origin[(origin.LastIndexOf('/') + 1)..]
                : origin;

            var result = ExecuteCrossPrimeTransferWorkItem(new(
                rank, pSrc, origin, groupTag,
                sourceFactors, sourceLane.BasisInv,
                CollectSiblingCleanAux(rank, pSrc, origin, groupTag, cloneArrays: false)));
            ApplyCrossPrimeTransferBatchResult(in result, isRefresh);
        }

        internal void RunInitialCrossPrimeCleanTransfer()
        {
            var leaders = PrimeLanes
                .Where(l => (!Skip47 || l.Rank <= 46) && l.Rank >= 40 &&
                    l.CleanBest.Length == l.Rank * Width && l.CleanBestErrors > 0)
                .GroupBy(l => (l.Rank, l.P))
                .Select(g => g
                    .OrderBy(l => l.CleanBestErrors)
                    .ThenBy(l => l.CleanBestShearFailures)
                    .ThenBy(l => l.CleanBestTargetHoles)
                    .First())
                .ToArray();
            for (int i = 0; i < leaders.Length; i++)
                TryTransferCleanRecordAcrossPrimes(leaders[i], leaders[i].CleanBest, isRefresh: true);
        }
    }
}
