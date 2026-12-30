using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        public long CrossPrimeCrtTried { get; set; }
        public long CrossPrimeCrtPreserved { get; set; }
        public long CrossPrimeCrtGains { get; set; }
        public long MultiPrimeCrtLifts { get; set; }

        private readonly Dictionary<(int Rank, int P), int[]> recentModularEndpoints = [];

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

        // Reconstructs a reduced fraction num / den == gammaModM (mod m) with gcd(den, m) == 1
        // using both smooth dyadic/triadic denominators and exact 2D Euclidean/Gauss lattice reduction
        // on L = {(a, b) in Z^2 : a == b * gammaModM (mod m)} (recovering arbitrary |a|, b < sqrt(m / 2)).
        internal static bool TryReconstructRationalWeightModM(
            int gammaModM, int m, out int bestNum, out int bestDen, bool requireScaleDivisible = false)
        {
            bestNum = 0;
            bestDen = 1;
            long bestCost = long.MaxValue;
            int g0 = Mod(gammaModM, m);
            if (g0 == 0 || m <= 2)
                return false;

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

            int rPrev = m, rCur = g0, tPrev = 0, tCur = 1;
            while (rCur != 0)
            {
                int d = Math.Abs(tCur);
                int num = tCur < 0 ? -rCur : rCur;
                if (d > 0 && num != 0 && IntGcd(d, m) == 1 && IntGcd(num, d) == 1 &&
                    (!requireScaleDivisible || Scale % d == 0) &&
                    2L * num * num < m && 2L * d * d < m)
                {
                    bool pow2 = (d & (d - 1)) == 0;
                    long cost = (pow2 ? 2L * BitOperations.Log2((uint)d) : 8L + 2L * d) + 3L * Math.Abs(num);
                    if (cost < bestCost)
                    {
                        bestCost = cost;
                        bestNum = num;
                        bestDen = d;
                    }
                }
                int q = rPrev / rCur;
                (rPrev, rCur) = (rCur, rPrev - q * rCur);
                (tPrev, tCur) = (tCur, tPrev - q * tCur);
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
            int forbidDenPrime = 0, bool requireScaleDivisible = false)
        {
            weightNum = 0;
            weightDen = 1;
            score = long.MaxValue;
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
            Span<int> ratios = stackalloc int[16];
            Span<int> candL = stackalloc int[16];
            if (k > 4)
                return false;

            long legScoreSum = 0;
            int maxQ = Math.Min(48, (m - 1) / 2);

            for (int a = 0; a < 3; a++)
            {
                int bestPiv = -1, bestQ = -1;
                long bestLegSc = long.MaxValue;
                int triedPivs = 0;

                for (int cPiv = 0; cPiv < 16 && triedPivs < 3; cPiv++)
                {
                    bool allNz = true;
                    for (int pi = 0; pi < k; pi++)
                    {
                        if (Mod(prodModPrimes[pi][16 * a + cPiv], primes[pi]) == 0)
                        {
                            allNz = false;
                            break;
                        }
                    }
                    if (!allNz)
                        continue;
                    triedPivs++;

                    for (int c = 0; c < 16; c++)
                    {
                        for (int pi = 0; pi < k; pi++)
                        {
                            int p = primes[pi];
                            int invPiv = CoprimeModInverse(prodModPrimes[pi][16 * a + cPiv], p);
                            resBuf[pi] = Mod(prodModPrimes[pi][16 * a + c], p) * invPiv % p;
                        }
                        ratios[c] = CombineCrtResidues(resBuf[..k], primes, out _);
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
                        if (gAll != 1 || maxA >= m / 3)
                            continue;

                        long sc = ((long)maxA << 20) + ((long)nonUnit << 12) + l1;
                        if (sc < bestLegSc)
                        {
                            bestLegSc = sc;
                            bestPiv = cPiv;
                            bestQ = q;
                            for (int c = 0; c < 16; c++)
                            {
                                int v = (int)((long)q * ratios[c] % m);
                                if (2 * v > m)
                                    v -= m;
                                candL[c] = v;
                            }
                        }
                    }

                    if (bestLegSc < (2L << 20))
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
                return false;
            if (forbidDenPrime > 1 && weightDen % forbidDenPrime == 0)
                return false;

            int suppMismatch = 0;
            for (int i = 0; i < Width; i++)
            {
                bool z0 = Mod(prodModPrimes[0][i], primes[0]) == 0;
                for (int pi = 1; pi < k; pi++)
                {
                    if ((Mod(prodModPrimes[pi][i], primes[pi]) == 0) != z0)
                        suppMismatch++;
                }
            }

            score = ((long)suppMismatch << 32) + legScoreSum + ((long)(Math.Abs(weightNum) + weightDen) << 16);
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

        private readonly record struct CrtProductCandidate(int[] L0, int[] L1, int[] L2, int Num, int Den, long Score);

        // Reconstructs P_Q mod pDst from two gauge- and product-order-independent reductions (x0 mod p0, x1 mod p1)
        // via shared-pivot CRT modulo p0 * p1 and exact minimum-cost bipartite product matching.
        internal static bool TryTransferMultiPrimeCrtAcrossPrimes(
            ReadOnlySpan<int> x0, int p0, ReadOnlySpan<int> x1, int p1, int pDst, out int[] transferred)
        {
            transferred = [];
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
                        out int wn, out int wd, out long sc, forbidDenPrime: pDst))
                    {
                        cost[i, j] = sc;
                        table[i, j] = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc);
                    }
                }
            }

            if (!TrySolveMinCostPerfectMatching(cost, rank, Inf, out int[] matchL))
                return false;

            int[] dst = new int[x0.Length];
            for (int i = 0; i < rank; i++)
            {
                if (table[i, matchL[i]] is not { } cand)
                    return false;
                if (!WriteCrtProductModPrime(cand, pDst, dst.AsSpan(Width * i, Width)))
                    return false;
            }
            transferred = dst;
            return true;
        }

        // Hybrid two-prime CRT synthesis for partially aligned lower-rank clean basins:
        // uses exact 2-prime CRT wherever all R products align, or substitutes tightly matched
        // SameRelations CRT products (zero support mismatch, small primitive legs) onto single-prime WeightedSamples.
        internal static bool TrySynthesizeHybridMultiPrimeTransfer(
            ReadOnlySpan<int> x0, int p0, ReadOnlySpan<int> x1, int p1, int pDst,
            out int[] transferred, out int crtMatchedCount)
        {
            crtMatchedCount = 0;
            if (TryTransferMultiPrimeCrtAcrossPrimes(x0, p0, x1, p1, pDst, out transferred))
            {
                crtMatchedCount = x0.Length / Width;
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
                        out int wn, out int wd, out long sc, forbidDenPrime: pDst))
                    {
                        continue;
                    }
                    if ((sc >> 20) > 3 * maxTightEntry)
                        continue;
                    if (bestCand == null || sc < bestCand.Value.Score)
                    {
                        bestCand = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc);
                        bestJ = j;
                    }
                }

                if (bestJ >= 0 && bestCand is { } chosen && WriteCrtProductModPrime(chosen, pDst, tmpProd))
                {
                    used1[bestJ] = true;
                    crtMatchedCount++;
                    if (!tmpProd.SequenceEqual(baseXfer.AsSpan(Width * i, Width)))
                    {
                        tmpProd.CopyTo(baseXfer.AsSpan(Width * i, Width));
                        diffProducts++;
                    }
                }
            }

            if (crtMatchedCount == 0 || diffProducts == 0)
                return false;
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
        // across 2 or 3 distinct odd primes (e.g. {7, 11, 13} => M = 1,001), invariant under independent
        // per-product (F_p^*)^2 2-torus gauge scramblings and S_R product permutations on each prime.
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

            int rank = len / Width;
            const long Inf = 1L << 56;
            long[,] cost01 = new long[rank, rank];
            ReadOnlySpan<int> p01 = primes[..2];
            int[] prod0 = new int[Width], prod1 = new int[Width];
            int[][] pair01 = [prod0, prod1];
            int[] l0 = new int[16], l1 = new int[16], l2 = new int[16];
            var table2 = k == 2 ? new CrtProductCandidate?[rank, rank] : null;

            for (int i = 0; i < rank; i++)
            {
                factorsByPrime[0].AsSpan(Width * i, Width).CopyTo(prod0);
                uint m00 = LegSupportMask(prod0, primes[0], 0);
                uint m01 = LegSupportMask(prod0, primes[0], 1);
                uint m02 = LegSupportMask(prod0, primes[0], 2);
                for (int j = 0; j < rank; j++)
                {
                    cost01[i, j] = Inf;
                    var s1 = factorsByPrime[1].AsSpan(Width * j, Width);
                    if ((m00 & LegSupportMask(s1, primes[1], 0)) == 0 ||
                        (m01 & LegSupportMask(s1, primes[1], 1)) == 0 ||
                        (m02 & LegSupportMask(s1, primes[1], 2)) == 0)
                    {
                        continue;
                    }
                    s1.CopyTo(prod1);
                    if (TryReconstructProductMultiPrimeCrt(pair01, p01, l0, l1, l2,
                        out int wn, out int wd, out long sc, requireScaleDivisible: k == 2))
                    {
                        cost01[i, j] = sc;
                        if (table2 != null)
                            table2[i, j] = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc);
                    }
                }
            }

            if (!TrySolveMinCostPerfectMatching(cost01, rank, Inf, out int[] match1))
                return null;

            CrtProductCandidate[] chosen = new CrtProductCandidate[rank];
            if (k == 2)
            {
                for (int i = 0; i < rank; i++)
                {
                    if (table2![i, match1[i]] is not { } c2)
                        return null;
                    chosen[i] = c2;
                }
            }
            else
            {
                long[,] cost012 = new long[rank, rank];
                var table3 = new CrtProductCandidate?[rank, rank];
                int[] prod2 = new int[Width];
                int[][] triple = [prod0, prod1, prod2];

                for (int i = 0; i < rank; i++)
                {
                    factorsByPrime[0].AsSpan(Width * i, Width).CopyTo(prod0);
                    factorsByPrime[1].AsSpan(Width * match1[i], Width).CopyTo(prod1);
                    uint m0 = LegSupportMask(prod0, primes[0], 0) & LegSupportMask(prod1, primes[1], 0);
                    uint m1 = LegSupportMask(prod0, primes[0], 1) & LegSupportMask(prod1, primes[1], 1);
                    uint m2 = LegSupportMask(prod0, primes[0], 2) & LegSupportMask(prod1, primes[1], 2);

                    for (int u = 0; u < rank; u++)
                    {
                        cost012[i, u] = Inf;
                        var s2 = factorsByPrime[2].AsSpan(Width * u, Width);
                        if ((m0 & LegSupportMask(s2, primes[2], 0)) == 0 ||
                            (m1 & LegSupportMask(s2, primes[2], 1)) == 0 ||
                            (m2 & LegSupportMask(s2, primes[2], 2)) == 0)
                        {
                            continue;
                        }
                        s2.CopyTo(prod2);
                        if (TryReconstructProductMultiPrimeCrt(triple, primes, l0, l1, l2,
                            out int wn, out int wd, out long sc3, requireScaleDivisible: true))
                        {
                            cost012[i, u] = sc3;
                            table3[i, u] = new(l0.ToArray(), l1.ToArray(), l2.ToArray(), wn, wd, sc3);
                        }
                    }
                }

                if (!TrySolveMinCostPerfectMatching(cost012, rank, Inf, out int[] match2))
                    return null;
                for (int i = 0; i < rank; i++)
                {
                    if (table3[i, match2[i]] is not { } c3)
                        return null;
                    chosen[i] = c3;
                }
            }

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

        internal int[]? RememberAndTryMultiPrimeCrtLift(int[] endpoint, int p)
        {
            if (p <= 2 || p == 4 || endpoint.Length == 0 || endpoint.Length % Width != 0)
                return null;
            int rank = endpoint.Length / Width;
            int[][] peers;
            int[] peerPrimes;
            lock (recentModularEndpoints)
            {
                recentModularEndpoints[(rank, p)] = endpoint.ToArray();
                var listF = new List<int[]>(3) { endpoint };
                var listP = new List<int>(3) { p };
                foreach (var ((r, q), fx) in recentModularEndpoints)
                {
                    if (r == rank && q != p && IntGcd(q, p) == 1 && listP.All(prev => IntGcd(prev, q) == 1))
                    {
                        listF.Add(fx);
                        listP.Add(q);
                        if (listP.Count == 3)
                            break;
                    }
                }
                peers = [.. listF];
                peerPrimes = [.. listP];
            }

            if (peerPrimes.Length == 3 && TryReconstructRationalMultiPrimeCrt(peers, peerPrimes) is { } hit3)
            {
                MultiPrimeCrtLifts++;
                return hit3;
            }
            for (int i = 1; i < peerPrimes.Length; i++)
            {
                ReadOnlySpan<int> pairP = [p, peerPrimes[i]];
                if (TryReconstructRationalMultiPrimeCrt([endpoint, peers[i]], pairP) is { } hit2)
                {
                    MultiPrimeCrtLifts++;
                    return hit2;
                }
            }
            return null;
        }
    }
}
