using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        public long CrossPrimeCrtTried { get; set; }
        public long CrossPrimeCrtPreserved { get; set; }
        public long CrossPrimeCrtGains { get; set; }
        public long MultiPrimeCrtLifts { get; set; }

        public sealed record SavedModularEndpoint(int Rank, int P, string Key, int[] Factors);
        public List<SavedModularEndpoint> RecentModularEndpoints { get; set; } = [];
        private readonly object crtEndpointsGate = new();
        private const int MaxSavedEndpointsPerRankPrime = 4;

        internal static string ComputeModularEndpointKey(ReadOnlySpan<int> x, int p)
        {
            int[] keySource = x.ToArray();
            if (p > 2 && p != 4 && keySource.Length % Width == 0)
                CanonicalizeProductGaugeHeight(keySource, p);
            return $"{p}-{string.Concat(keySource.Chunk(Width).Select(t => Convert.ToHexString(t.Select(v => (byte)v).ToArray())).Order(StringComparer.Ordinal))}";
        }

        internal bool HasStoredModularEndpoint(int rank, int p, string key)
        {
            lock (crtEndpointsGate)
            {
                for (int i = 0; i < RecentModularEndpoints.Count; i++)
                {
                    var ep = RecentModularEndpoints[i];
                    if (ep.Rank == rank && ep.P == p && ep.Key == key)
                        return true;
                }
                return false;
            }
        }

        private static readonly int[] MultiPrimeSmoothDenominators =
            [1, 2, 4, 8, 16, 32, 64, 3, 6, 12, 24, 48, 9, 18, 36];

        private static int CoprimeModInverse(int a, int m)
        {
            int t = 0, newT = 1, r = m, newR = Mod(a, m);
            while (newR != 0)
            {
                int q = r / newR;
                (t, newT) = (newT, t - q * newT);
                (r, newR) = (newR, r - q * newR);
            }
            if (r != 1)
                throw new InvalidOperationException($"Non-invertible residue {a} mod {m}");
            return t < 0 ? t + m : t;
        }

        private static int IntGcd(int a, int b)
        {
            a = Math.Abs(a);
            b = Math.Abs(b);
            while (b != 0)
                (a, b) = (b, a % b);
            return a == 0 ? 1 : a;
        }

        internal static int CombineCrtResidues(ReadOnlySpan<int> residues, ReadOnlySpan<int> primes, out int modulus)
        {
            int m = 1;
            for (int i = 0; i < primes.Length; i++)
                m *= primes[i];
            modulus = m;
            long acc = 0;
            for (int i = 0; i < primes.Length; i++)
            {
                int pi = primes[i];
                int mi = m / pi;
                int inv = CoprimeModInverse(mi % pi, pi);
                acc += (long)Mod(residues[i], pi) * mi * inv;
            }
            int res = (int)(acc % m);
            return res < 0 ? res + m : res;
        }

        // Deterministic integer fixed-point base-2 logarithm in milli-bits (1000 * log_2(x)) for x >= 1,
        // avoiding libm floating-point rounding drift across x64 and ARM64 platforms.
        internal static long Log2MilliBits(ulong x)
        {
            if (x <= 1)
                return 0;
            int e = BitOperations.Log2(x);
            ulong rem = x - (1UL << e);
            ulong f = e >= 10 ? (rem >> (e - 10)) : (rem << (10 - e));
            long fracMilli = (long)((f * (1370112UL - 338UL * f) + 524288UL) >> 20);
            return 1000L * e + fracMilli;
        }

        // Base-2 adelic logarithmic projective height (in milli-bits) of a reconstructed rational rank-one
        // product (weightNum / weightDen) * (l0 \otimes l1 \otimes l2) with primitive integer legs l_a in Z^{16}:
        // combines Archimedean L2 projective leg heights 1/2 * sum_{a=0}^2 log_2(1 + ||l_a||_2^2),
        // rational scalar weight Weil height log_2 max(1, |weightNum|, |weightDen|), and the non-Z[1/6]
        // finite-place denominator height sum_{p >= 5} v_p(weightDen) * log_2(p).
        internal static long ComputeAdelicProductProjectiveHeightMilli(
            ReadOnlySpan<int> l0, ReadOnlySpan<int> l1, ReadOnlySpan<int> l2, int weightNum, int weightDen)
        {
            ulong n0 = 1, n1 = 1, n2 = 1;
            for (int i = 0; i < l0.Length; i++)
            {
                long v = l0[i];
                n0 += (ulong)(v * v);
            }
            for (int i = 0; i < l1.Length; i++)
            {
                long v = l1[i];
                n1 += (ulong)(v * v);
            }
            for (int i = 0; i < l2.Length; i++)
            {
                long v = l2[i];
                n2 += (ulong)(v * v);
            }

            long archMilli = (Log2MilliBits(n0) + Log2MilliBits(n1) + Log2MilliBits(n2)) / 2;
            ulong absNum = (ulong)Math.Abs((long)weightNum);
            ulong absDen = (ulong)Math.Max(1L, Math.Abs((long)weightDen));
            long weightMilli = Log2MilliBits(Math.Max(1UL, Math.Max(absNum, absDen)));

            ulong nonSmoothDen = absDen;
            while ((nonSmoothDen & 1UL) == 0)
                nonSmoothDen >>= 1;
            while (nonSmoothDen % 3UL == 0)
                nonSmoothDen /= 3UL;
            long placePenaltyMilli = Log2MilliBits(nonSmoothDen);

            return archMilli + weightMilli + placePenaltyMilli;
        }

        // Reconstructs a reduced fraction num / den == gammaModM (mod m) with gcd(den, m) == 1.
        // Gives strict precedence to the mathematically unique 2D Euclidean/Gauss lattice solution inside
        // the Legendre/Wang-Guy-Davenport uniqueness ball (2 * num^2 < m and 2 * den^2 < m), falling back
        // to smooth dyadic/triadic denominators only when no valid fraction lies inside the uniqueness ball.
        internal static bool TryReconstructRationalWeightModM(
            int gammaModM, int m, out int bestNum, out int bestDen, bool requireScaleDivisible = false)
        {
            bestNum = 0;
            bestDen = 1;
            int g0 = Mod(gammaModM, m);
            if (g0 == 0 || m <= 2)
                return false;

            int rPrev = m, rCur = g0, tPrev = 0, tCur = 1;
            while (rCur != 0)
            {
                int d = Math.Abs(tCur);
                int num = tCur < 0 ? -rCur : rCur;
                if (d > 0 && num != 0 && IntGcd(d, m) == 1 && IntGcd(num, d) == 1 &&
                    2L * num * num < m && 2L * d * d < m)
                {
                    if (!requireScaleDivisible || Scale % d == 0)
                    {
                        bestNum = num;
                        bestDen = d;
                        return true;
                    }
                    // When the unique bounded fraction has a denominator outside Scale, no out-of-ball
                    // smooth guess should overwrite it when Scale divisibility is required.
                    return false;
                }
                int q = rPrev / rCur;
                (rPrev, rCur) = (rCur, rPrev - q * rCur);
                (tPrev, tCur) = (tCur, tPrev - q * tCur);
            }

            long bestCost = long.MaxValue;
            for (int di = 0; di < MultiPrimeSmoothDenominators.Length; di++)
            {
                int d = MultiPrimeSmoothDenominators[di];
                if (IntGcd(d, m) != 1 || (requireScaleDivisible && Scale % d != 0))
                    continue;
                int num = (int)((long)g0 * d % m);
                if (2 * num > m)
                    num -= m;
                if (num == 0 || IntGcd(num, d) != 1)
                    continue;
                if (Math.Abs(num) * 2 >= m / Math.Max(1, Math.Min(d, 3)))
                    continue;
                bool pow2 = (d & (d - 1)) == 0;
                long cost = (pow2 ? 2L * BitOperations.Log2((uint)d) : 8L + 2L * d) + 3L * Math.Abs(num);
                if (cost < bestCost)
                {
                    bestCost = cost;
                    bestNum = num;
                    bestDen = d;
                }
            }

            return bestCost < long.MaxValue;
        }

        // Gauge-invariant shared-pivot affine chart (InChart) multi-prime CRT product reconstruction:
        // normalizes each leg a in {0, 1, 2} modulo each prime p_i by a shared nonzero coordinate c_a^*
        // (eliminating arbitrary (F_{p_i}^*)^2 2-torus gauge scalings without sign ambiguity), combines
        // ratios modulo M = prod p_i, recovers primitive common-denominator integer legs u_a in Z^{16},
        // and reconstructs the rational scalar product weight gamma = num / den (mod M).
        internal static bool TryReconstructProductMultiPrimeCrt(
            int[][] prodModPrimes, ReadOnlySpan<int> primes,
            Span<int> leg0, Span<int> leg1, Span<int> leg2,
            out int weightNum, out int weightDen, out long score,
            int forbidDenPrime = 0, bool requireScaleDivisible = false, bool relaxPreMatch = false) =>
            TryReconstructProductMultiPrimeCrt(
                prodModPrimes, primes, leg0, leg1, leg2,
                out weightNum, out weightDen, out score, out _,
                forbidDenPrime, requireScaleDivisible, relaxPreMatch);

        internal static bool TryReconstructProductMultiPrimeCrt(
            int[][] prodModPrimes, ReadOnlySpan<int> primes,
            Span<int> leg0, Span<int> leg1, Span<int> leg2,
            out int weightNum, out int weightDen, out long score, out long adelicHeightMilli,
            int forbidDenPrime = 0, bool requireScaleDivisible = false, bool relaxPreMatch = false)
        {
            weightNum = 0;
            weightDen = 1;
            score = long.MaxValue;
            adelicHeightMilli = long.MaxValue;
            int k = primes.Length;
            if (k < 2 || prodModPrimes.Length < k || leg0.Length < 16 || leg1.Length < 16 || leg2.Length < 16)
                return false;

            int m = 1;
            for (int i = 0; i < k; i++)
            {
                if (primes[i] <= 2 || prodModPrimes[i].Length < Width)
                    return false;
                m *= primes[i];
            }

            Span<int> pivots = stackalloc int[3];
            Span<int> qScales = stackalloc int[3];
            Span<int> resBuf = stackalloc int[4];
            Span<long> crtWeights = stackalloc long[4];
            Span<int> invPivs = stackalloc int[4];
            Span<int> ratios = stackalloc int[16];
            Span<int> candL = stackalloc int[16];
            if (k > 4)
                return false;

            for (int pi = 0; pi < k; pi++)
            {
                int p = primes[pi];
                int mi = m / p;
                crtWeights[pi] = (long)mi * CoprimeModInverse(mi % p, p);
            }

            long legScoreSum = 0;
            int maxQ = Math.Min(48, (m - 1) / 2);
            long boundMult = relaxPreMatch ? 2L : 3L;

            for (int a = 0; a < 3; a++)
            {
                int bestPiv = -1, bestQ = -1, bestMaxA = int.MaxValue;
                long bestLegSc = long.MaxValue;
                int triedPivs = 0;

                for (int cPiv = 0; cPiv < 16 && triedPivs < 6; cPiv++)
                {
                    bool allNz = true;
                    for (int pi = 0; pi < k; pi++)
                    {
                        int pivVal = Mod(prodModPrimes[pi][16 * a + cPiv], primes[pi]);
                        if (pivVal == 0)
                        {
                            allNz = false;
                            break;
                        }
                        invPivs[pi] = CoprimeModInverse(pivVal, primes[pi]);
                    }
                    if (!allNz)
                        continue;
                    triedPivs++;

                    for (int c = 0; c < 16; c++)
                    {
                        long acc = 0;
                        for (int pi = 0; pi < k; pi++)
                        {
                            int p = primes[pi];
                            int r = Mod(prodModPrimes[pi][16 * a + c], p) * invPivs[pi] % p;
                            acc += r * crtWeights[pi];
                        }
                        int combined = (int)(acc % m);
                        ratios[c] = combined < 0 ? combined + m : combined;
                    }

                    for (int q = 1; q <= maxQ; q++)
                    {
                        bool coprime = true;
                        for (int pi = 0; pi < k; pi++)
                        {
                            if (q % primes[pi] == 0)
                            {
                                coprime = false;
                                break;
                            }
                        }
                        if (!coprime)
                            continue;

                        int maxA = 0, l1 = 0, nonUnit = 0, gAll = 0;
                        for (int c = 0; c < 16; c++)
                        {
                            int v = (int)((long)q * ratios[c] % m);
                            if (2 * v > m)
                                v -= m;
                            int av = Math.Abs(v);
                            if (av > maxA)
                                maxA = av;
                            l1 += av;
                            if (av > 1)
                                nonUnit++;
                            if (av != 0)
                                gAll = gAll == 0 ? av : IntGcd(gAll, av);
                        }
                        if (gAll != 1 || boundMult * maxA >= m)
                            continue;

                        long sc = ((long)l1 << 16) + ((long)nonUnit << 10) + maxA;
                        if (sc < bestLegSc)
                        {
                            bestLegSc = sc;
                            bestPiv = cPiv;
                            bestQ = q;
                            bestMaxA = maxA;
                            for (int c = 0; c < 16; c++)
                            {
                                int v = (int)((long)q * ratios[c] % m);
                                if (2 * v > m)
                                    v -= m;
                                candL[c] = v;
                            }
                        }
                    }

                    if (bestMaxA == 1)
                        break;
                }

                if (bestPiv < 0)
                    return false;
                pivots[a] = bestPiv;
                qScales[a] = bestQ;
                legScoreSum += bestLegSc;
                candL.CopyTo(a == 0 ? leg0 : (a == 1 ? leg1 : leg2));
            }

            for (int pi = 0; pi < k; pi++)
            {
                int p = primes[pi];
                int g = 1;
                for (int a = 0; a < 3; a++)
                    g = g * Mod(prodModPrimes[pi][16 * a + pivots[a]], p) % p;
                resBuf[pi] = g;
            }
            int gammaHat = CombineCrtResidues(resBuf[..k], primes, out _);
            int qProd = (int)((long)qScales[0] * qScales[1] % m * qScales[2] % m);
            int gammaTrue = (int)((long)gammaHat * CoprimeModInverse(qProd, m) % m);
            if (!TryReconstructRationalWeightModM(gammaTrue, m, out weightNum, out weightDen, requireScaleDivisible))
            {
                if (!relaxPreMatch)
                    return false;
                weightNum = 1;
                weightDen = 1;
            }
            if (forbidDenPrime > 1 && weightDen % forbidDenPrime == 0)
                return false;

            int suppMismatch = 0;
            for (int i = 0; i < Width; i++)
            {
                int zeros = 0;
                for (int pi = 0; pi < k; pi++)
                {
                    if (Mod(prodModPrimes[pi][i], primes[pi]) == 0)
                        zeros++;
                }
                suppMismatch += zeros * (k - zeros);
            }

            adelicHeightMilli = ComputeAdelicProductProjectiveHeightMilli(
                leg0[..16], leg1[..16], leg2[..16], weightNum, weightDen);
            score = ((long)suppMismatch << 32) + legScoreSum + (Math.Min(adelicHeightMilli, 1L << 24) << 5);
            return true;
        }

        private static uint LegSupportMask(ReadOnlySpan<int> prod, int p, int leg)
        {
            uint mask = 0;
            int off = 16 * leg;
            for (int c = 0; c < 16; c++)
            {
                if (Mod(prod[off + c], p) != 0)
                    mask |= 1u << c;
            }
            return mask;
        }

        // Exact O(R^3) Hungarian shortest-augmenting-path minimum-cost perfect matching on R <= 64 products.
        private static bool TrySolveMinCostPerfectMatching(long[,] cost, int n, long inf, out int[] matchL)
        {
            matchL = new int[n];
            Array.Fill(matchL, -1);
            long[] u = new long[n + 1];
            long[] v = new long[n + 1];
            int[] p = new int[n + 1];
            int[] way = new int[n + 1];
            long[] minv = new long[n + 1];
            bool[] used = new bool[n + 1];

            for (int i = 1; i <= n; i++)
            {
                p[0] = i;
                int j0 = 0;
                Array.Fill(minv, inf);
                Array.Clear(used);
                do
                {
                    used[j0] = true;
                    int i0 = p[j0], j1 = 0;
                    long delta = inf;
                    for (int j = 1; j <= n; j++)
                    {
                        if (used[j])
                            continue;
                        long edge = cost[i0 - 1, j - 1];
                        long cur = edge >= inf ? inf : edge - u[i0] - v[j];
                        if (cur < minv[j])
                        {
                            minv[j] = cur;
                            way[j] = j0;
                        }
                        if (minv[j] < delta)
                        {
                            delta = minv[j];
                            j1 = j;
                        }
                    }
                    if (delta >= inf / 2 || j1 == 0)
                        return false;
                    for (int j = 0; j <= n; j++)
                    {
                        if (used[j])
                        {
                            u[p[j]] += delta;
                            v[j] -= delta;
                        }
                        else
                        {
                            minv[j] -= delta;
                        }
                    }
                    j0 = j1;
                }
                while (p[j0] != 0);

                do
                {
                    int j1 = way[j0];
                    p[j0] = p[j1];
                    j0 = j1;
                }
                while (j0 != 0);
            }

            for (int j = 1; j <= n; j++)
            {
                if (p[j] <= 0 || cost[p[j] - 1, j - 1] >= inf)
                    return false;
                matchL[p[j] - 1] = j - 1;
            }
            return true;
        }

        private readonly record struct CrtProductCandidate(
            int[] L0, int[] L1, int[] L2, int Num, int Den, long Score, long AdelicHeightMilli);

        // Reconstructs P_Q mod pDst from two gauge- and product-order-independent reductions (x0 mod p0, x1 mod p1)
        // via shared-pivot CRT modulo p0 * p1 and exact minimum-cost bipartite product matching.
        internal static bool TryTransferMultiPrimeCrtAcrossPrimes(
            ReadOnlySpan<int> x0, int p0, ReadOnlySpan<int> x1, int p1, int pDst, out int[] transferred) =>
            TryTransferMultiPrimeCrtAcrossPrimes(x0, p0, x1, p1, pDst, out transferred, out _);

        internal static bool TryTransferMultiPrimeCrtAcrossPrimes(
            ReadOnlySpan<int> x0, int p0, ReadOnlySpan<int> x1, int p1, int pDst,
            out int[] transferred, out long totalAdelicHeightMilli)
        {
            transferred = [];
            totalAdelicHeightMilli = long.MaxValue;
            if (p0 <= 2 || p1 <= 2 || pDst <= 2 || p0 == p1 || p0 == pDst || p1 == pDst ||
                x0.Length == 0 || x0.Length != x1.Length || x0.Length % Width != 0)
            {
                return false;
            }

            int rank = x0.Length / Width;
            const long Inf = 1L << 56;
            long[,] cost = new long[rank, rank];
            var table = new CrtProductCandidate?[rank, rank];

            uint[,] masks0 = new uint[rank, 3];
            uint[,] masks1 = new uint[rank, 3];
            for (int t = 0; t < rank; t++)
            {
                for (int a = 0; a < 3; a++)
                {
                    masks0[t, a] = LegSupportMask(x0.Slice(Width * t, Width), p0, a);
                    masks1[t, a] = LegSupportMask(x1.Slice(Width * t, Width), p1, a);
                    if (masks0[t, a] == 0 || masks1[t, a] == 0)
                        return false;
                }
            }

            ReadOnlySpan<int> pairPrimes = [p0, p1];
            int[] prodA = new int[Width];
            int[] prodB = new int[Width];
            int[][] pairArr = [prodA, prodB];
            int[] l0 = new int[16], l1 = new int[16], l2 = new int[16];

            for (int i = 0; i < rank; i++)
            {
                x0.Slice(Width * i, Width).CopyTo(prodA);
                for (int j = 0; j < rank; j++)
                {
                    cost[i, j] = Inf;
                    if ((masks0[i, 0] & masks1[j, 0]) == 0 ||
                        (masks0[i, 1] & masks1[j, 1]) == 0 ||
                        (masks0[i, 2] & masks1[j, 2]) == 0)
                    {
                        continue;
                    }
                    x1.Slice(Width * j, Width).CopyTo(prodB);
                    if (TryReconstructProductMultiPrimeCrt(pairArr, pairPrimes, l0, l1, l2,
                        out int wn, out int wd, out long sc, out long ah, forbidDenPrime: pDst))
                    {
                        cost[i, j] = sc;
                        table[i, j] = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc, ah);
                    }
                }
            }

            if (!TrySolveMinCostPerfectMatching(cost, rank, Inf, out int[] matchL))
                return false;

            int[] dst = new int[x0.Length];
            long heightAcc = 0;
            for (int i = 0; i < rank; i++)
            {
                if (table[i, matchL[i]] is not { } cand)
                    return false;
                if (!WriteCrtProductModPrime(cand, pDst, dst.AsSpan(Width * i, Width)))
                    return false;
                heightAcc += cand.AdelicHeightMilli;
            }
            transferred = dst;
            totalAdelicHeightMilli = heightAcc;
            return true;
        }

        // Hybrid two-prime CRT synthesis for partially aligned lower-rank clean basins:
        // uses exact 2-prime CRT wherever all R products align, or substitutes tightly matched
        // SameRelations CRT products (zero support mismatch, small primitive legs) onto single-prime WeightedSamples.
        internal static bool TrySynthesizeHybridMultiPrimeTransfer(
            ReadOnlySpan<int> x0, int p0, ReadOnlySpan<int> x1, int p1, int pDst,
            out int[] transferred, out int crtMatchedCount) =>
            TrySynthesizeHybridMultiPrimeTransfer(
                x0, p0, x1, p1, pDst, out transferred, out crtMatchedCount, out _);

        internal static bool TrySynthesizeHybridMultiPrimeTransfer(
            ReadOnlySpan<int> x0, int p0, ReadOnlySpan<int> x1, int p1, int pDst,
            out int[] transferred, out int crtMatchedCount, out long avgMatchedAdelicHeightMilli)
        {
            crtMatchedCount = 0;
            avgMatchedAdelicHeightMilli = long.MaxValue;
            if (TryTransferMultiPrimeCrtAcrossPrimes(x0, p0, x1, p1, pDst, out transferred, out long totalAh))
            {
                crtMatchedCount = x0.Length / Width;
                avgMatchedAdelicHeightMilli = totalAh / Math.Max(1, crtMatchedCount);
                return true;
            }

            transferred = [];
            if (!TransferWeightedSamplesAcrossPrimes(x0, p0, pDst, out int[] baseXfer))
                return false;

            int rank = x0.Length / Width;
            ReadOnlySpan<int> pairPrimes = [p0, p1];
            int[] prodA = new int[Width];
            int[] prodB = new int[Width];
            int[][] pairArr = [prodA, prodB];
            int[] l0 = new int[16], l1 = new int[16], l2 = new int[16];
            Span<int> tmpProd = stackalloc int[Width];

            bool[] used1 = new bool[rank];
            int diffProducts = 0;
            long matchedHeightSum = 0;
            int maxTightEntry = Math.Max(2, (p0 * p1) / 8);

            for (int i = 0; i < rank; i++)
            {
                x0.Slice(Width * i, Width).CopyTo(prodA);
                uint m00 = LegSupportMask(prodA, p0, 0), m01 = LegSupportMask(prodA, p0, 1), m02 = LegSupportMask(prodA, p0, 2);
                int bestJ = -1;
                CrtProductCandidate? bestCand = null;
                for (int j = 0; j < rank; j++)
                {
                    if (used1[j])
                        continue;
                    var slice1 = x1.Slice(Width * j, Width);
                    if (LegSupportMask(slice1, p1, 0) != m00 ||
                        LegSupportMask(slice1, p1, 1) != m01 ||
                        LegSupportMask(slice1, p1, 2) != m02)
                    {
                        continue;
                    }
                    slice1.CopyTo(prodB);
                    if (!TryReconstructProductMultiPrimeCrt(pairArr, pairPrimes, l0, l1, l2,
                        out int wn, out int wd, out long sc, out long ah, forbidDenPrime: pDst))
                    {
                        continue;
                    }
                    if (l0.Max(Math.Abs) > maxTightEntry || l1.Max(Math.Abs) > maxTightEntry || l2.Max(Math.Abs) > maxTightEntry)
                        continue;
                    if (bestCand == null || sc < bestCand.Value.Score)
                    {
                        bestCand = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc, ah);
                        bestJ = j;
                    }
                }

                if (bestJ >= 0 && bestCand is { } chosen && WriteCrtProductModPrime(chosen, pDst, tmpProd))
                {
                    used1[bestJ] = true;
                    crtMatchedCount++;
                    matchedHeightSum += chosen.AdelicHeightMilli;
                    if (!tmpProd.SequenceEqual(baseXfer.AsSpan(Width * i, Width)))
                    {
                        tmpProd.CopyTo(baseXfer.AsSpan(Width * i, Width));
                        diffProducts++;
                    }
                }
            }

            if (crtMatchedCount == 0 || diffProducts == 0)
                return false;
            avgMatchedAdelicHeightMilli = matchedHeightSum / crtMatchedCount;
            transferred = baseXfer;
            return true;
        }

        private static bool WriteCrtProductModPrime(in CrtProductCandidate cand, int pDst, Span<int> dstProd)
        {
            if (cand.Den % pDst == 0)
                return false;
            int gammaDst = Mod(cand.Num, pDst) * Reciprocal(cand.Den % pDst, pDst) % pDst;
            int nnz0 = CountNonzero(cand.L0), nnz1 = CountNonzero(cand.L1), nnz2 = CountNonzero(cand.L2);
            int carry = nnz0 <= nnz1 && nnz0 <= nnz2 ? 0 : (nnz1 <= nnz2 ? 1 : 2);

            for (int a = 0; a < 3; a++)
            {
                int[] leg = a == 0 ? cand.L0 : (a == 1 ? cand.L1 : cand.L2);
                int mul = a == carry ? gammaDst : 1;
                bool anyNz = false;
                for (int c = 0; c < 16; c++)
                {
                    int v = Mod(leg[c], pDst) * mul % pDst;
                    dstProd[16 * a + c] = v;
                    if (v != 0)
                        anyNz = true;
                }
                if (!anyNz)
                    return false;
            }
            return true;
        }

        // Direct zero-Hensel multi-prime CRT rational reconstruction into Scale-denominated integer factors
        // across 2 or 3 distinct odd primes (e.g. {7, 11, 13} => M = 1,001), invariant under arrival order,
        // independent per-product (F_p^*)^2 2-torus gauge scramblings, and S_R product permutations on each prime.
        internal static int[]? TryReconstructRationalMultiPrimeCrt(int[][] factorsByPrime, ReadOnlySpan<int> primes)
        {
            int k = primes.Length;
            if (k is < 2 or > 3 || factorsByPrime.Length < k)
                return null;
            int len = factorsByPrime[0].Length;
            if (len == 0 || len % Width != 0)
                return null;
            for (int pi = 0; pi < k; pi++)
            {
                if (primes[pi] <= 2 || factorsByPrime[pi].Length != len)
                    return null;
                for (int pj = pi + 1; pj < k; pj++)
                {
                    if (IntGcd(primes[pi], primes[pj]) != 1)
                        return null;
                }
            }

            // Canonicalize prime order ascending so reconstruction is strictly arrival-order invariant.
            int[] sortedPrimes = primes[..k].ToArray();
            int[][] sortedFactors = new int[k][];
            for (int i = 0; i < k; i++)
                sortedFactors[i] = factorsByPrime[i];
            for (int i = 0; i < k - 1; i++)
            {
                for (int j = i + 1; j < k; j++)
                {
                    if (sortedPrimes[j] < sortedPrimes[i])
                    {
                        (sortedPrimes[i], sortedPrimes[j]) = (sortedPrimes[j], sortedPrimes[i]);
                        (sortedFactors[i], sortedFactors[j]) = (sortedFactors[j], sortedFactors[i]);
                    }
                }
            }

            int rank = len / Width;
            const long Inf = 1L << 56;
            int[] prod0 = new int[Width], prod1 = new int[Width], prod2 = new int[Width];
            int[][] pair01 = [prod0, prod1];
            int[][] triple = [prod0, prod1, prod2];
            int[] l0 = new int[16], l1 = new int[16], l2 = new int[16];

            int[]? BuildScaledIfExact(CrtProductCandidate[] chosen)
            {
                int[] scaled = new int[len];
                for (int t = 0; t < rank; t++)
                {
                    var c = chosen[t];
                    if (c.Den <= 0 || Scale % c.Den != 0)
                        return null;
                    int p0Max = c.L0.Max(Math.Abs), p1Max = c.L1.Max(Math.Abs), p2Max = c.L2.Max(Math.Abs);
                    int carry = p0Max <= p1Max && p0Max <= p2Max ? 0 : (p1Max <= p2Max ? 1 : 2);
                    for (int a = 0; a < 3; a++)
                    {
                        int[] leg = a == 0 ? c.L0 : (a == 1 ? c.L1 : c.L2);
                        long factor = a == carry ? (long)c.Num * (Scale / c.Den) : Scale;
                        for (int j = 0; j < 16; j++)
                        {
                            long val = factor * leg[j];
                            if (Math.Abs(val) > int.MaxValue / 2)
                                return null;
                            scaled[Width * t + 16 * a + j] = (int)val;
                        }
                    }
                }
                return HasProducts(scaled) && Exact(scaled) ? scaled : null;
            }

            if (k == 2)
            {
                long[,] cost01 = new long[rank, rank];
                var table2 = new CrtProductCandidate?[rank, rank];
                ReadOnlySpan<int> p01 = sortedPrimes;
                for (int i = 0; i < rank; i++)
                {
                    sortedFactors[0].AsSpan(Width * i, Width).CopyTo(prod0);
                    uint m00 = LegSupportMask(prod0, sortedPrimes[0], 0);
                    uint m01 = LegSupportMask(prod0, sortedPrimes[0], 1);
                    uint m02 = LegSupportMask(prod0, sortedPrimes[0], 2);
                    for (int j = 0; j < rank; j++)
                    {
                        cost01[i, j] = Inf;
                        var s1 = sortedFactors[1].AsSpan(Width * j, Width);
                        if ((m00 & LegSupportMask(s1, sortedPrimes[1], 0)) == 0 ||
                            (m01 & LegSupportMask(s1, sortedPrimes[1], 1)) == 0 ||
                            (m02 & LegSupportMask(s1, sortedPrimes[1], 2)) == 0)
                        {
                            continue;
                        }
                        s1.CopyTo(prod1);
                        if (TryReconstructProductMultiPrimeCrt(pair01, p01, l0, l1, l2,
                            out int wn, out int wd, out long sc, out long ah, requireScaleDivisible: true))
                        {
                            cost01[i, j] = sc;
                            table2[i, j] = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc, ah);
                        }
                    }
                }

                if (!TrySolveMinCostPerfectMatching(cost01, rank, Inf, out int[] match1))
                    return null;
                var chosen2 = new CrtProductCandidate[rank];
                for (int i = 0; i < rank; i++)
                {
                    if (table2[i, match1[i]] is not { } c2)
                        return null;
                    chosen2[i] = c2;
                }
                return BuildScaledIfExact(chosen2);
            }

            // For k == 3, try all three unordered initial prime pairings (preferring larger pair moduli first),
            // first with strict M_pair / 3 leg pre-matching and then with relaxed M_pair / 2 pre-matching when
            // sheared leg entries exceed one pair's M_pair / 3 bound while remaining well inside M_triple / 3.
            ReadOnlySpan<(int A, int B, int C)> pairings = [(1, 2, 0), (2, 0, 1), (0, 1, 2)];
            long[,] costPair = new long[rank, rank];
            long[,] costTriple = new long[rank, rank];
            var table3 = new CrtProductCandidate?[rank, rank];
            var chosen3 = new CrtProductCandidate[rank];

            for (int relaxPass = 0; relaxPass < 2; relaxPass++)
            {
                bool relaxPre = relaxPass == 1;
                for (int po = 0; po < pairings.Length; po++)
                {
                    var (ia, ib, ic) = pairings[po];
                    int pa = sortedPrimes[ia], pb = sortedPrimes[ib], pc = sortedPrimes[ic];
                    int[] fa = sortedFactors[ia], fb = sortedFactors[ib], fc = sortedFactors[ic];
                    ReadOnlySpan<int> pairP = [pa, pb];
                    ReadOnlySpan<int> tripleP = [pa, pb, pc];

                    for (int i = 0; i < rank; i++)
                    {
                        fa.AsSpan(Width * i, Width).CopyTo(prod0);
                        uint m00 = LegSupportMask(prod0, pa, 0);
                        uint m01 = LegSupportMask(prod0, pa, 1);
                        uint m02 = LegSupportMask(prod0, pa, 2);
                        for (int j = 0; j < rank; j++)
                        {
                            costPair[i, j] = Inf;
                            var s1 = fb.AsSpan(Width * j, Width);
                            if ((m00 & LegSupportMask(s1, pb, 0)) == 0 ||
                                (m01 & LegSupportMask(s1, pb, 1)) == 0 ||
                                (m02 & LegSupportMask(s1, pb, 2)) == 0)
                            {
                                continue;
                            }
                            s1.CopyTo(prod1);
                            if (TryReconstructProductMultiPrimeCrt(pair01, pairP, l0, l1, l2,
                                out _, out _, out long sc, requireScaleDivisible: false, relaxPreMatch: relaxPre))
                            {
                                costPair[i, j] = sc;
                            }
                        }
                    }

                    if (!TrySolveMinCostPerfectMatching(costPair, rank, Inf, out int[] match1))
                        continue;

                    for (int i = 0; i < rank; i++)
                    {
                        for (int u = 0; u < rank; u++)
                            table3[i, u] = null;
                        fa.AsSpan(Width * i, Width).CopyTo(prod0);
                        fb.AsSpan(Width * match1[i], Width).CopyTo(prod1);
                        uint m0 = LegSupportMask(prod0, pa, 0) & LegSupportMask(prod1, pb, 0);
                        uint m1 = LegSupportMask(prod0, pa, 1) & LegSupportMask(prod1, pb, 1);
                        uint m2 = LegSupportMask(prod0, pa, 2) & LegSupportMask(prod1, pb, 2);

                        for (int u = 0; u < rank; u++)
                        {
                            costTriple[i, u] = Inf;
                            var s2 = fc.AsSpan(Width * u, Width);
                            if ((m0 & LegSupportMask(s2, pc, 0)) == 0 ||
                                (m1 & LegSupportMask(s2, pc, 1)) == 0 ||
                                (m2 & LegSupportMask(s2, pc, 2)) == 0)
                            {
                                continue;
                            }
                            s2.CopyTo(prod2);
                            if (TryReconstructProductMultiPrimeCrt(triple, tripleP, l0, l1, l2,
                                out int wn, out int wd, out long sc3, out long ah3, requireScaleDivisible: true))
                            {
                                costTriple[i, u] = sc3;
                                table3[i, u] = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc3, ah3);
                            }
                        }
                    }

                    if (!TrySolveMinCostPerfectMatching(costTriple, rank, Inf, out int[] match2))
                        continue;

                    bool allFound = true;
                    for (int i = 0; i < rank; i++)
                    {
                        if (table3[i, match2[i]] is not { } c3)
                        {
                            allFound = false;
                            break;
                        }
                        chosen3[i] = c3;
                    }
                    if (allFound && BuildScaledIfExact(chosen3) is { } exactScaled)
                        return exactScaled;
                }
            }

            return null;
        }

        internal int[]? RememberAndTryMultiPrimeCrtLift(int[] endpoint, int p, string? precomputedKey = null)
        {
            if (p <= 2 || p == 4 || endpoint.Length == 0 || endpoint.Length % Width != 0)
                return null;
            int rank = endpoint.Length / Width;
            string epKey = precomputedKey ?? ComputeModularEndpointKey(endpoint, p);
            SavedModularEndpoint[] peers;
            lock (crtEndpointsGate)
            {
                RecentModularEndpoints.RemoveAll(e => e.Rank == rank && e.P == p && e.Key == epKey);
                int sameBucketCount = 0;
                for (int i = RecentModularEndpoints.Count - 1; i >= 0; i--)
                {
                    var e = RecentModularEndpoints[i];
                    if (e.Rank == rank && e.P == p)
                    {
                        sameBucketCount++;
                        if (sameBucketCount >= MaxSavedEndpointsPerRankPrime)
                            RecentModularEndpoints.RemoveAt(i);
                    }
                }
                RecentModularEndpoints.Add(new(rank, p, epKey, endpoint.ToArray()));
                peers = RecentModularEndpoints
                    .Where(e => e.Rank == rank && e.P != p && IntGcd(e.P, p) == 1)
                    .Reverse()
                    .ToArray();
            }

            if (peers.Length == 0)
                return null;

            // Enumerate all pairwise-coprime triples (endpoint, peer_i, peer_j) ordered by descending
            // modulus product p * q_i * q_j (and recency on ties), so earlier small primes (3, 5) or
            // incompatible frames never monopolize peer selection over compatible {7, 11, 13} endpoints.
            var triples = new List<(long ModProd, int I, int J)>();
            for (int i = 0; i < peers.Length; i++)
            {
                for (int j = i + 1; j < peers.Length; j++)
                {
                    if (peers[i].P != peers[j].P && IntGcd(peers[i].P, peers[j].P) == 1)
                        triples.Add(((long)p * peers[i].P * peers[j].P, i, j));
                }
            }
            triples.Sort((a, b) =>
            {
                int cmp = b.ModProd.CompareTo(a.ModProd);
                if (cmp != 0)
                    return cmp;
                cmp = a.I.CompareTo(b.I);
                return cmp != 0 ? cmp : a.J.CompareTo(b.J);
            });

            int maxTriples = Math.Min(triples.Count, 16);
            for (int ti = 0; ti < maxTriples; ti++)
            {
                var (_, i, j) = triples[ti];
                ReadOnlySpan<int> tripleP = [p, peers[i].P, peers[j].P];
                if (TryReconstructRationalMultiPrimeCrt([endpoint, peers[i].Factors, peers[j].Factors], tripleP) is { } hit3)
                {
                    MultiPrimeCrtLifts++;
                    return hit3;
                }
            }

            var pairs = new List<(long ModProd, int I)>(peers.Length);
            for (int i = 0; i < peers.Length; i++)
                pairs.Add(((long)p * peers[i].P, i));
            pairs.Sort((a, b) =>
            {
                int cmp = b.ModProd.CompareTo(a.ModProd);
                return cmp != 0 ? cmp : a.I.CompareTo(b.I);
            });

            int maxPairs = Math.Min(pairs.Count, 16);
            for (int pi = 0; pi < maxPairs; pi++)
            {
                int i = pairs[pi].I;
                ReadOnlySpan<int> pairP = [p, peers[i].P];
                if (TryReconstructRationalMultiPrimeCrt([endpoint, peers[i].Factors], pairP) is { } hit2)
                {
                    MultiPrimeCrtLifts++;
                    return hit2;
                }
            }
            return null;
        }
    }
}
