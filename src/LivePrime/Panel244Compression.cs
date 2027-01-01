using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Exact 26-product {-1, 0, +1} integer <2, 4, 4> decomposition (Fawzi et al. 2022, 2x4x4_m26_ZT.json),
        // embedded directly so cold starts and CI builds without the upstream/schemes submodule remain self-contained.
        private static ReadOnlySpan<sbyte> Panel244U =>
        [
            0, 0, 1, 0, 0, 0, 0, 0,
            0, 1, -1, 0, 0, 0, 0, 0,
            0, 0, 1, 0, 0, -1, 0, 0,
            0, 0, 1, 0, 0, 0, -1, 0,
            0, 0, 1, 0, 0, 0, -1, -1,
            0, 0, 0, 0, 0, 0, 1, 1,
            0, 0, 0, 0, 0, 1, -1, 0,
            0, 0, 0, 0, 1, 0, 1, 1,
            1, 0, 0, 0, 0, 0, 1, 1,
            0, 0, 0, 0, 0, 1, 0, 0,
            1, 0, 0, 0, 0, -1, 0, 0,
            0, 1, 0, 0, 0, -1, 0, 0,
            0, 1, 0, -1, 0, -1, 0, 0,
            0, 1, 0, -1, 0, -1, 0, 1,
            0, 1, 0, -1, 0, 0, 0, 0,
            1, -1, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 1, -1, 0, 0,
            0, 0, 1, 1, 0, 0, -1, -1,
            1, 0, 0, 0, 0, 0, 0, 0,
            1, 0, 1, 1, 0, 0, 0, 0,
            1, 0, 0, 0, -1, 0, 0, 0,
            1, 0, 0, 0, -1, 0, 0, 1,
            0, 0, 0, 0, 1, 0, 0, -1,
            1, 0, 0, -1, -1, 0, 0, 1,
            0, 0, 0, 0, 0, 0, 0, 1,
            0, 0, 0, 1, 0, 0, 0, 0,
        ];

        private static ReadOnlySpan<sbyte> Panel244V =>
        [
            0, 0, 0, 0, 0, 0, 0, 1, -1, 0, 0, 1, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 0, 1,
            0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, -1,
            0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
            0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0,
            0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 1, 1, -1, 0, 0, 0, 0, 0, 1, 0, 0,
            0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0,
            0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
            1, 0, -1, -1, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0,
            0, 1, 1, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 1, 0,
            1, 0, 0, -1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 1, 0,
            1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, -1, 0,
            1, 0, 0, -1, 0, 0, 0, 0, -1, 0, 0, 0, 1, 1, 0, 0,
            0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, -1, -1,
        ];

        private static ReadOnlySpan<sbyte> Panel244W =>
        [
            0, 0, 0, 0, 0, 0, 1, 1,
            0, 0, 1, 0, 0, 0, 1, 0,
            0, 0, 1, 0, 0, 0, 0, -1,
            0, 0, 0, 0, 0, 0, 0, 1,
            1, 0, 0, 0, 0, 0, 1, 1,
            -1, -1, 0, 0, 0, 0, -1, -1,
            0, 0, 0, -1, 0, 0, 0, -1,
            0, 1, 0, 0, 0, -1, 0, 1,
            1, 0, 0, 0, 0, 1, 1, 0,
            0, 0, 1, 1, 0, 0, 0, 0,
            0, 0, 1, 0, 0, 1, 0, 0,
            0, 0, 1, 0, 0, 0, 0, 0,
            0, -1, 1, 1, 0, 0, 0, 0,
            0, -1, 0, 1, 0, 0, 0, 0,
            1, 1, -1, -1, 0, 0, 0, 0,
            0, 0, 1, 0, -1, 0, 0, 0,
            0, 0, 0, 1, 0, -1, 0, 0,
            1, 0, 0, 0, 0, 0, 1, 0,
            0, 0, 0, 0, -1, -1, 0, 0,
            -1, 0, 0, 0, 1, 0, -1, 0,
            0, 0, 0, 0, 0, -1, 0, 0,
            1, 0, 0, 0, 1, 1, 0, 0,
            1, 1, 0, 0, 1, 1, 0, 0,
            1, 0, 0, 0, 1, 0, 0, 0,
            0, 1, 0, 0, 0, 0, 0, 0,
            1, 0, 0, 0, 0, 0, 0, 0,
        ];

        // Builds the exact 52-product <2, 4, 4> (+) <2, 4, 4> decomposition of T_4 = tr(XYZ) modulo p,
        // where products t and 26 + t (0 <= t < 26) share the identical middle leg V_t.
        internal static int[] BuildBaseExact52Panel244(int p)
        {
            if (p < 2)
                throw new ArgumentOutOfRangeException(nameof(p));
            int[] f = new int[52 * Width];
            var uSpan = Panel244U;
            var vSpan = Panel244V;
            var wSpan = Panel244W;

            for (int half = 0; half < 2; half++)
            {
                int rowOffset = half * 2;
                int prodBase = half * 26;
                for (int t = 0; t < 26; t++)
                {
                    int bt = (prodBase + t) * Width;
                    for (int c = 0; c < 8; c++)
                        f[bt + 4 * rowOffset + c] = Mod(uSpan[8 * t + c], p);
                    for (int c = 0; c < 16; c++)
                        f[bt + 16 + c] = Mod(vSpan[16 * t + c], p);
                    for (int k = 0; k < 4; k++)
                    {
                        f[bt + 32 + 4 * k + rowOffset] = Mod(wSpan[8 * t + 2 * k], p);
                        f[bt + 32 + 4 * k + rowOffset + 1] = Mod(wSpan[8 * t + 2 * k + 1], p);
                    }
                }
            }
            return f;
        }

        // Applies non-uniform per-pair SL_2(F_p)^{26} transformations across shared-V_t pairs (t, 26 + t)
        // (preserving U_t (x) V_t (x) W_t + U'_t (x) V_t (x) W'_t identically while moving outside the global
        // GL_4^3 orbit of the uncoupled direct sum), followed by cross-panel SL_4(F_p)^3 shears mixing {0, 1} and {2, 3}.
        internal static int[] BuildMixedExact52Panel244(int p, int seed)
        {
            int[] f = BuildBaseExact52Panel244(p);
            var rng = new Random(seed);
            Span<int> u0 = stackalloc int[16], u1 = stackalloc int[16];
            Span<int> w0 = stackalloc int[16], w1 = stackalloc int[16];

            for (int t = 0; t < 26; t++)
            {
                int alpha = rng.Next(p);
                int beta = rng.Next(p);
                if (alpha == 0 && beta == 0)
                    alpha = 1 + (t % (p - 1));

                // G_t = [[a, b], [c, d]] = [[1 + alpha * beta, alpha], [beta, 1]] in SL_2(F_p), det(G_t) == 1 (mod p).
                long a = (1L + (long)alpha * beta) % p;
                long b = alpha;
                long c = beta;
                const long d = 1;
                long negB = (p - b) % p;
                long negC = (p - c) % p;

                int bTop = t * Width;
                int bBot = (26 + t) * Width;
                f.AsSpan(bTop, 16).CopyTo(u0);
                f.AsSpan(bBot, 16).CopyTo(u1);
                f.AsSpan(bTop + 32, 16).CopyTo(w0);
                f.AsSpan(bBot + 32, 16).CopyTo(w1);

                for (int k = 0; k < 16; k++)
                {
                    f[bTop + k] = (int)((a * u0[k] + c * u1[k]) % p);
                    f[bBot + k] = (int)((b * u0[k] + d * u1[k]) % p);
                    f[bTop + 32 + k] = (int)((d * w0[k] + negB * w1[k]) % p);
                    f[bBot + 32 + k] = (int)((negC * w0[k] + a * w1[k]) % p);
                }
            }

            // Apply three cross-panel elementary basis shears so middle legs V_t also couple {0, 1} and {2, 3}.
            int[] tmp = new int[f.Length];
            int s1 = (rng.Next(2) == 0 ? 1 : p - 1);
            int s2 = (rng.Next(2) == 0 ? 1 : p - 1);
            int s3 = (rng.Next(2) == 0 ? 1 : p - 1);
            ApplyElementaryShear(f, tmp, p, axis: 1, i: rng.Next(2), j: 2 + rng.Next(2), s1);
            ApplyElementaryShear(tmp, f, p, axis: 2, i: 2 + rng.Next(2), j: rng.Next(2), s2);
            ApplyElementaryShear(f, tmp, p, axis: 0, i: rng.Next(2), j: 2 + rng.Next(2), s3);
            return tmp;
        }

        // Compresses an exact 52-product mixed <2, 4, 4> (+) <2, 4, 4> identity modulo p down to targetRank (40..46)
        // via greedy minimum-L0-damage single-leg partner absorptions, paired-rank/span restoration (AbsorbAndRefill),
        // FullFeasible-guarded coordinate cleanup, and an optional four-law (0/0/0/0) clean rescue probe.
        internal static bool CompressPanel244ToRank(
            int targetRank, int p, int seed,
            out int[] feasibleX, out int feasibleErrors,
            out int[]? cleanX, out int cleanErrors)
        {
            feasibleX = [];
            feasibleErrors = 4097;
            cleanX = null;
            cleanErrors = 4097;
            if (targetRank is < 40 or > 47 || p <= 2)
                return false;

            var rng = new Random(seed);
            int[] curX = BuildMixedExact52Panel244(p, seed);
            int curRank = 52;
            int[] curRes = FieldResidual(curX, p);
            int curErr = curRes.Length - curRes.AsSpan().Count(0);

            int[] inv = new int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            uint[] masks = new uint[52 * 3];
            Span<int> nz0 = stackalloc int[16], nz1 = stackalloc int[16], nz2 = stackalloc int[16];
            Span<int> s1Idx = stackalloc int[16], s2Idx = stackalloc int[16];

            while (curRank > targetRank)
            {
                for (int t = 0; t < curRank; t++)
                {
                    var prod = curX.AsSpan(Width * t, Width);
                    masks[3 * t + 0] = LegSupportMask(prod, p, 0);
                    masks[3 * t + 1] = LegSupportMask(prod, p, 1);
                    masks[3 * t + 2] = LegSupportMask(prod, p, 2);
                }

                int bestDrop = 0, bestPartner = -1, bestLeg = 0, bestLambda = 0;
                int bestAfterErr = int.MaxValue, bestTie = int.MaxValue;

                for (int d = 0; d < curRank; d++)
                {
                    int bd = Width * d;
                    int n0 = 0, n1 = 0, n2 = 0;
                    for (int c = 0; c < 16; c++)
                    {
                        if (curX[bd + c] != 0)
                            nz0[n0++] = c;
                        if (curX[bd + 16 + c] != 0)
                            nz1[n1++] = c;
                        if (curX[bd + 32 + c] != 0)
                            nz2[n2++] = c;
                    }

                    // Temporarily remove product d from P (adding U_d (x) V_d (x) W_d to curRes = T_4 - P).
                    int errAfterDrop = curErr;
                    for (int i0 = 0; i0 < n0; i0++)
                    {
                        int c0 = nz0[i0];
                        long v0 = curX[bd + c0];
                        for (int i1 = 0; i1 < n1; i1++)
                        {
                            int c1 = nz1[i1];
                            long v01 = v0 * curX[bd + 16 + c1] % p;
                            int baseH = (c0 << 8) | (c1 << 4);
                            for (int i2 = 0; i2 < n2; i2++)
                            {
                                int c2 = nz2[i2];
                                int h = baseH | c2;
                                int oldR = curRes[h];
                                int newR = (int)((oldR + v01 * curX[bd + 32 + c2]) % p);
                                curRes[h] = newR;
                                if (oldR == 0 && newR != 0)
                                    errAfterDrop++;
                                else if (oldR != 0 && newR == 0)
                                    errAfterDrop--;
                            }
                        }
                    }

                    int tieStandalone = rng.Next(64);
                    if (errAfterDrop < bestAfterErr || (errAfterDrop == bestAfterErr && tieStandalone < bestTie))
                    {
                        bestAfterErr = errAfterDrop;
                        bestTie = tieStandalone;
                        bestDrop = d;
                        bestPartner = -1;
                    }

                    // Test absorbing leg a of product d onto partner product s != d whenever the other two legs overlap.
                    for (int a = 0; a < 3; a++)
                    {
                        int b = (a + 1) % 3, c = (a + 2) % 3;
                        uint mdB = masks[3 * d + b], mdC = masks[3 * d + c];
                        int na = a == 0 ? n0 : (a == 1 ? n1 : n2);
                        var nza = a == 0 ? nz0 : (a == 1 ? nz1 : nz2);

                        for (int s = 0; s < curRank; s++)
                        {
                            if (s == d)
                                continue;
                            uint overlapB = mdB & masks[3 * s + b];
                            uint overlapC = mdC & masks[3 * s + c];
                            if (overlapB == 0 || overlapC == 0)
                                continue;

                            int bs = Width * s;
                            int cb = BitOperations.TrailingZeroCount(overlapB);
                            int cc = BitOperations.TrailingZeroCount(overlapC);
                            long dBC = (long)curX[bd + 16 * b + cb] * curX[bd + 16 * c + cc] % p;
                            long sBC = (long)curX[bs + 16 * b + cb] * curX[bs + 16 * c + cc] % p;
                            int lambda = (int)(dBC * inv[(int)sBC] % p);
                            if (lambda == 0)
                                continue;

                            bool nonZeroLeg = false;
                            for (int k = 0; k < 16; k++)
                            {
                                if ((curX[bs + 16 * a + k] + (long)lambda * curX[bd + 16 * a + k]) % p != 0)
                                {
                                    nonZeroLeg = true;
                                    break;
                                }
                            }
                            if (!nonZeroLeg)
                                continue;

                            int sbLen = 0, scLen = 0;
                            for (int k = 0; k < 16; k++)
                            {
                                if (curX[bs + 16 * b + k] != 0)
                                    s1Idx[sbLen++] = k;
                                if (curX[bs + 16 * c + k] != 0)
                                    s2Idx[scLen++] = k;
                            }

                            int errAbs = errAfterDrop;
                            for (int ia = 0; ia < na; ia++)
                            {
                                int ca = nza[ia];
                                long va = (long)lambda * curX[bd + 16 * a + ca] % p;
                                for (int ib = 0; ib < sbLen; ib++)
                                {
                                    int cB = s1Idx[ib];
                                    long vab = va * curX[bs + 16 * b + cB] % p;
                                    for (int ic = 0; ic < scLen; ic++)
                                    {
                                        int cC = s2Idx[ic];
                                        int h = a == 0
                                            ? (ca << 8) | (cB << 4) | cC
                                            : a == 1
                                                ? (cC << 8) | (ca << 4) | cB
                                                : (cB << 8) | (cC << 4) | ca;
                                        int r0 = curRes[h];
                                        int r1 = r0 - (int)(vab * curX[bs + 16 * c + cC] % p);
                                        if (r1 < 0)
                                            r1 += p;
                                        if (r0 == 0 && r1 != 0)
                                            errAbs++;
                                        else if (r0 != 0 && r1 == 0)
                                            errAbs--;
                                    }
                                }
                            }

                            int tieAbs = rng.Next(64);
                            if (errAbs < bestAfterErr || (errAbs == bestAfterErr && tieAbs < bestTie))
                            {
                                bestAfterErr = errAbs;
                                bestTie = tieAbs;
                                bestDrop = d;
                                bestPartner = s;
                                bestLeg = a;
                                bestLambda = lambda;
                            }
                        }
                    }

                    // Restore curRes by subtracting U_d (x) V_d (x) W_d.
                    for (int i0 = 0; i0 < n0; i0++)
                    {
                        int c0 = nz0[i0];
                        long v0 = curX[bd + c0];
                        for (int i1 = 0; i1 < n1; i1++)
                        {
                            int c1 = nz1[i1];
                            long v01 = v0 * curX[bd + 16 + c1] % p;
                            int baseH = (c0 << 8) | (c1 << 4);
                            for (int i2 = 0; i2 < n2; i2++)
                            {
                                int c2 = nz2[i2];
                                int h = baseH | c2;
                                int r = curRes[h] - (int)(v01 * curX[bd + 32 + c2] % p);
                                curRes[h] = r < 0 ? r + p : r;
                            }
                        }
                    }
                }

                if (bestPartner >= 0)
                {
                    int bSrc = Width * bestDrop + 16 * bestLeg;
                    int bDst = Width * bestPartner + 16 * bestLeg;
                    for (int k = 0; k < 16; k++)
                        curX[bDst + k] = (int)((curX[bDst + k] + (long)bestLambda * curX[bSrc + k]) % p);
                }

                int nextRank = curRank - 1;
                if (bestDrop != nextRank)
                    curX.AsSpan(Width * nextRank, Width).CopyTo(curX.AsSpan(Width * bestDrop, Width));
                curRank = nextRank;
                curX = curX[..(curRank * Width)];
                curRes = FieldResidual(curX, p);
                curErr = curRes.Length - curRes.AsSpan().Count(0);
            }

            if (curErr == 0 && HasProducts(curX))
            {
                feasibleX = curX;
                feasibleErrors = 0;
                return true;
            }

            var (fx, ferr, _) = AbsorbAndRefill(curX, p);
            if (ferr == 0 && HasProducts(fx))
            {
                feasibleX = fx;
                feasibleErrors = 0;
                return true;
            }
            if (!FullFeasible(fx, p))
                return false;

            // Single fast FullFeasible-guarded coordinate-descent sweep to trim immediate absorption spill.
            int[] fRes = FieldResidual(fx, p);
            ferr = fRes.Length - fRes.AsSpan().Count(0);
            InlineBuf16<int> deltasBuf = default;
            Span<int> deltas = p <= 16 ? ((Span<int>)deltasBuf)[..p] : new int[p];
            int startP = rng.Next(targetRank);
            for (int pk = 0; pk < targetRank; pk++)
            {
                int t = (startP + pk) % targetRank;
                int bt = Width * t;
                for (int c = 0; c < Width; c++)
                {
                    int pos = bt + c;
                    int old = fx[pos];
                    ScoreCoordinateValues(fx, p, fRes, pos, inv, deltas);
                    int bestNv = old, bestDe = 0;
                    for (int nv = 0; nv < p; nv++)
                    {
                        if (nv != old && deltas[nv] < bestDe)
                        {
                            bestDe = deltas[nv];
                            bestNv = nv;
                        }
                    }
                    if (bestNv != old)
                    {
                        ApplySingleCoordResidualDelta(fx, p, fRes, pos, old, bestNv);
                        fx[pos] = bestNv;
                        if (FullFeasible(fx, p))
                        {
                            ferr += bestDe;
                        }
                        else
                        {
                            ApplySingleCoordResidualDelta(fx, p, fRes, pos, bestNv, old);
                            fx[pos] = old;
                        }
                    }
                }
            }
            CanonicalizeProductGaugeHeight(fx, p);
            int[] fxCanonRes = FieldResidual(fx, p);
            feasibleX = fx;
            feasibleErrors = fxCanonRes.Length - fxCanonRes.AsSpan().Count(0);

            if (feasibleErrors <= CleanErrorCeiling(targetRank))
            {
                var fxSub = Evaluate216(fx, p, null, fxCanonRes);
                if (fxSub.DeficientBlocks == 0 && fxSub.SpanDeficientBlocks == 0 &&
                    fxSub.PairedDeficientBlocks == 0 && fxSub.LocalRankSumDeficientBlocks == 0)
                {
                    cleanX = fx;
                    cleanErrors = feasibleErrors;
                }
            }

            if (TrySimultaneousFourLawGrowAndSwap(
                fx, p, null, maxGrowSteps: 20, maxSwapSteps: 12, rng, out int[] candClean, out _) &&
                FullFeasible(candClean, p))
            {
                int[] cRes = FieldResidual(candClean, p);
                int cErr = cRes.Length - cRes.AsSpan().Count(0);
                if (cErr == 0)
                {
                    feasibleX = candClean;
                    feasibleErrors = 0;
                    return true;
                }
                if (cErr <= CleanErrorCeiling(targetRank) && cErr < cleanErrors)
                {
                    var sub = Evaluate216(candClean, p, null, cRes);
                    if (sub.DeficientBlocks == 0 && sub.SpanDeficientBlocks == 0 &&
                        sub.PairedDeficientBlocks == 0 && sub.LocalRankSumDeficientBlocks == 0)
                    {
                        CanonicalizeProductGaugeHeight(candClean, p);
                        cleanX = candClean;
                        cleanErrors = cErr;
                    }
                }
            }

            return true;
        }

        // Seeds independent "panel244/cross" lower-rank lanes (R42, R44, R45, R46 across F_7, F_11, F_13) on --skip-47
        // cold starts from the mixed exact-52 <2, 4, 4> (+) <2, 4, 4> ancestor outside the 48-product DPS orbit family.
        private void SeedPanel244LowerLanes()
        {
            if (!Skip47 || PrimeLanes.Any(l => l.Origin == "panel244/cross"))
                return;

            int[] ranks = [42, 44, 45, 46];
            int[] primes = [7, 11, 13];
            var jobs = new (int Rank, int P)[ranks.Length * primes.Length];
            int idx = 0;
            for (int ri = 0; ri < ranks.Length; ri++)
                for (int pi = 0; pi < primes.Length; pi++)
                    jobs[idx++] = (ranks[ri], primes[pi]);

            var results = new (bool Ok, int[] FeasX, int FeasErr, int[]? CleanX, int CleanErr)[jobs.Length];
            Parallel.For(0, jobs.Length, j =>
            {
                var (r, p) = jobs[j];
                int baseSeed = unchecked(20270244 + r * 131 + p * 37);
                int[] bestFx = [];
                int bestFe = 4097;
                int[]? bestCx = null;
                int bestCe = 4097;
                for (int trial = 0; trial < 2; trial++)
                {
                    if (!CompressPanel244ToRank(r, p, baseSeed + trial * 997,
                        out int[] fx, out int fe, out int[]? cx, out int ce))
                    {
                        continue;
                    }
                    if (fe < bestFe)
                    {
                        bestFe = fe;
                        bestFx = fx;
                    }
                    if (cx != null && ce < bestCe)
                    {
                        bestCe = ce;
                        bestCx = cx;
                    }
                }
                results[j] = (bestFx.Length == r * Width, bestFx, bestFe, bestCx, bestCe);
            });

            for (int j = 0; j < jobs.Length; j++)
            {
                var (r, p) = jobs[j];
                var (ok, fx, fe, cx, ce) = results[j];
                if (!ok)
                    continue;
                if (fe == 0)
                {
                    QueueWorkerHit(fx, p);
                    continue;
                }
                AddPrime(p, "panel244/cross", fx, fe);
                if (cx != null && ce > 0)
                {
                    var lane = PrimeLanes.Find(l => l.P == p && l.Rank == r && l.Origin == "panel244/cross");
                    if (lane != null)
                    {
                        int[] cRes = FieldResidual(cx, p);
                        var cSub = Evaluate216(cx, p, null, cRes);
                        UpdateProtectedCleanArchive(lane, cx, ce, cRes, in cSub, isRefresh: true, out bool seeded, allowCrossPrimeTransfer: false);
                        if (seeded && lane.CleanExploreBudget == 0)
                            lane.CleanExploreBudget = 16;
                        if (ce <= BlockErrorCeiling(r))
                        {
                            UpdateFeasibleChampions(lane, cx, ce, out _, residual: cRes,
                                precheckedFeasible: true, precomputedSub216: cSub, isRefresh: true,
                                allowCrossPrimeTransfer: false);
                        }
                    }
                }
            }
        }
    }
}
