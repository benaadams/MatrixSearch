using System.Numerics;
using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private const int PrimeTopKeep = 32;

        private sealed class PrimeTopBuffers
        {
            public int[] Primes = new int[16];
            public int[] Rows = new int[16];
            public int[] Cols = new int[16];
            public int[] Sides = new int[16];
            public int[] Trials = new int[16];
            public int[] Passes = new int[16];
            public int[] Keep = new int[16];
            public uint[] Seeds = new uint[16];
            public int[] AllOff = new int[16 * 48];
            public int[] AllTerms = new int[16 * 47 * 64];
            public byte[] AllRhs = new byte[16 * 4096];
            public int[] TopCounts = new int[16 * 16];
            public int[] TopScores = new int[16 * 16 * PrimeTopKeep];
            public byte[] TopDelta = new byte[16 * 16 * PrimeTopKeep * 48];
            public int[] DeltaStarts = new int[16];
            public int[][] Residuals = new int[16][];

            // Each parallel slot owns its residual until serial champion selection
            // finishes. The archive retains factors and scores only.
            public int[] ComputeResidual(int slot, int[] factors, int p)
            {
                int[] residual = Residuals[slot] ??= GC.AllocateUninitializedArray<int>(4096);
                FieldResidual(factors, p, residual);
                return residual;
            }

            public static void Ensure<T>(ref T[] array, int needed)
            {
                if (array.Length >= needed)
                    return;
                int next = Math.Max(needed, array.Length + (array.Length >> 1));
                array = new T[next];
            }
        }

        [ThreadStatic]
        private static PrimeTopBuffers? tlsPrimeBuffers;

        internal sealed record ModePrepared(int P, int Rank, int Axis, int Trials, int Keep, uint Seed,
            int[] X, int[] Offsets, int[] Terms, byte[] Rhs, int[] OrigFibreScore, bool InputKnownFeasible,
            bool CleanGuard = false, int[]? EvalBasis = null, int MinCrossRankGuard = 0);

        [SkipLocalsInit]
        internal static ModePrepared PrepareModeSystem(int[] x, int p, int axis, int seed, int trials,
            bool inputKnownFeasible = false, bool cleanGuard = false, int[]? evalBasis = null, int minCrossRankGuard = 0)
        {
            int rank = x.Length / Width;
            int keep = Math.Min(trials, PrimeTopKeep);
            var offsets = GC.AllocateUninitializedArray<int>(rank + 1);
            offsets[0] = 0;
            int b = 16 * ((axis + 1) % 3), c = 16 * ((axis + 2) % 3);

            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                bool canonical = PrimeFieldSimd.AllInCanonicalRange(x, p);
                ReadOnlySpan<int> src = canonical ? x : ReducedCoordinates(x, p);

                InlineBuf64<ushort> masksBBuf = default, masksCBuf = default;
                Span<ushort> masksB = rank <= 64 ? masksBBuf : new ushort[rank];
                Span<ushort> masksC = rank <= 64 ? masksCBuf : new ushort[rank];
                int totalNz = 0;
                for (int t = 0; t < rank; t++)
                {
                    int row = t * Width;
                    uint mb = PrimeFieldSimd.NonZeroMask16(src.Slice(row + b, 16));
                    uint mc = PrimeFieldSimd.NonZeroMask16(src.Slice(row + c, 16));
                    masksB[t] = (ushort)mb;
                    masksC[t] = (ushort)mc;
                    totalNz += BitOperations.PopCount(mb) * BitOperations.PopCount(mc);
                }

                var terms = totalNz == 0 ? [] : GC.AllocateUninitializedArray<int>(totalNz);
                ushort[] mulInv = tbl.MulAndInvPacked;
                int k = 0;
                for (int t = 0; t < rank; t++)
                {
                    int bOff = t * Width + b, cOff = t * Width + c;
                    uint mcBase = masksC[t];
                    if (mcBase != 0)
                    {
                        for (uint mb = masksB[t]; mb != 0; mb &= mb - 1)
                        {
                            int u = BitOperations.TrailingZeroCount(mb);
                            int xbRow = src[bOff + u] << 4;
                            int uShift = u << 12;
                            for (uint mc = mcBase; mc != 0; mc &= mc - 1)
                            {
                                int w = BitOperations.TrailingZeroCount(mc);
                                int packedVI = mulInv[xbRow | src[cOff + w]];
                                if (packedVI != 0)
                                    terms[k++] = uShift | (w << 8) | packedVI;
                            }
                        }
                    }
                    offsets[t + 1] = k;
                }
                if (k < terms.Length)
                    Array.Resize(ref terms, k);

                var rhs = GC.AllocateUninitializedArray<byte>(4096);
                var origFibreScore = GC.AllocateUninitializedArray<int>(16);
                FieldResidualBytesForAxis(src, p, axis, rhs, origFibreScore);
                return new(p, rank, axis, trials, keep, (uint)seed, x, offsets, terms, rhs, origFibreScore,
                    inputKnownFeasible, cleanGuard, evalBasis, minCrossRankGuard);
            }

            return PrepareModeSystemGeneral(x, p, axis, seed, trials, rank, keep, b, c, offsets,
                inputKnownFeasible, cleanGuard, evalBasis, minCrossRankGuard);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static ModePrepared PrepareModeSystemGeneral(int[] x, int p, int axis, int seed, int trials,
            int rank, int keep, int b, int c, int[] offsets, bool inputKnownFeasible, bool cleanGuard,
            int[]? evalBasis, int minCrossRankGuard)
        {
            int[]? cachedInv = PrimeFieldSimd.TryGetInverseTable(p);
            int[]? invArr = cachedInv is null ? new int[p] : null;
            if (invArr is not null)
                for (int v = 1; v < p; v++)
                    invArr[v] = Reciprocal(v, p);
            ReadOnlySpan<int> inv = cachedInv ?? invArr!;

            int totalNzL = 0;
            for (int t = 0; t < rank; t++)
            {
                int nzB = 0, nzC = 0;
                for (int u = 0; u < 16; u++)
                {
                    if (x[t * Width + b + u] != 0)
                        nzB++;
                    if (x[t * Width + c + u] != 0)
                        nzC++;
                }
                totalNzL += nzB * nzC;
            }
            var termsL = new int[totalNzL];
            int kL = 0;
            for (int t = 0; t < rank; t++)
            {
                int bOff = t * Width + b, cOff = t * Width + c;
                for (int u = 0; u < 16; u++)
                {
                    int xb = x[bOff + u];
                    if (xb == 0)
                        continue;
                    int hBase = u << 4;
                    for (int w = 0; w < 16; w++)
                    {
                        int xc = x[cOff + w];
                        if (xc == 0)
                            continue;
                        int v = xb * xc % p;
                        if (v != 0)
                            termsL[kL++] = ((hBase | w) << 8) | (v << 4) | inv[v];
                    }
                }
                offsets[t + 1] = kL;
            }
            if (kL < termsL.Length)
                Array.Resize(ref termsL, kL);
            var rhsL = GC.AllocateUninitializedArray<byte>(4096);
            var origFibreScoreL = GC.AllocateUninitializedArray<int>(16);
            // Packed entries reserve four bits for each coefficient and inverse.
            // Compute the RHS independently when a larger field is inspected.
            FieldResidualBytesForAxis(x, p, axis, rhsL, origFibreScoreL);
            return new(p, rank, axis, trials, keep, (uint)seed, x, offsets, termsL, rhsL, origFibreScoreL,
                inputKnownFeasible, cleanGuard, evalBasis, minCrossRankGuard);
        }

        // Insertion sort preserves fibre order for equal scores in both directions.
        private static void OrderFibres(ReadOnlySpan<int> scores, Span<int> order, bool descending)
        {
            for (int i = 0; i < 16; i++)
            {
                int j = i;
                while (j > 0 && (descending ? scores[order[j - 1]] < scores[i] : scores[order[j - 1]] > scores[i]))
                {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = i;
            }
        }

        internal static (int[] X, int Errors, int Absorbed, bool PrecheckedFeasible) PostProcessModeSystemTop(
            ModePrepared prep, ReadOnlySpan<byte> topDelta, ReadOnlySpan<int> topScores, ReadOnlySpan<int> topCounts, bool absorb)
        {
            int p = prep.P, rank = prep.Rank, axis = prep.Axis, keep = prep.Keep;
            int[] x = prep.X, origFibreScore = prep.OrigFibreScore;

            // Unconstrained check: allow exact zero-error collapses through untouched.
            int unconstrainedTotal = 0;
            for (int i = 0; i < 16; i++)
                unconstrainedTotal += topScores[i * keep];
            if (unconstrainedTotal == 0)
            {
                int[] yExact = x.ToArray();
                for (int i = 0; i < 16; i++)
                {
                    int off = i * keep * rank;
                    for (int t = 0; t < rank; t++)
                    {
                        int j = Width * t + 16 * axis + i;
                        yExact[j] = (x[j] + topDelta[off + t]) % p;
                    }
                }
                if (CountFieldErrors(yExact, p) != 0)
                    throw new InvalidDataException("Field mode exact replay");
                return (yExact, 0, 0, false);
            }

            // Four-law (0/0/0/0) manifold-preserving fibre descent when optimizing Protected Clean Archive records:
            // checks cheap global axis invariants first, evaluates only the 54 incident working-frame blocks via IsBlockClean4Law,
            // maintains restored-frame origClean incrementally on sheared (!idBasis) lanes without UnapplyBasisFrame/FieldResidual
            // allocations, and skips the unchanged axis mode in paired-column RREF.
            if (prep.CleanGuard && absorb && (prep.InputKnownFeasible || FullFeasible(x, p)))
            {
                bool idBasis = prep.EvalBasis is not { Length: 48 } || IsIdentityFrame48(prep.EvalBasis);
                int[]? cachedInvC = PrimeFieldSimd.TryGetInverseTable(p);
                Span<int> invBufC = cachedInvC is null ? (p <= 512 ? stackalloc int[p] : new int[p]) : default;
                if (cachedInvC is null)
                {
                    invBufC[0] = 0;
                    for (int v = 1; v < p; v++)
                        invBufC[v] = Reciprocal(v, p);
                }
                ReadOnlySpan<int> inv = cachedInvC is not null ? cachedInvC : invBufC;
                bool initClean4 = true;
                for (int b = 0; b < 216; b++)
                    if (!IsBlockClean4Law(x, p, b, inv))
                    {
                        initClean4 = false;
                        break;
                    }
                int[]? origClean = null;
                if (initClean4 && !idBasis)
                {
                    origClean = UnapplyBasisFrame(x, prep.EvalBasis!, p);
                    for (int b = 0; b < 216; b++)
                        if (!IsBlockClean4Law(origClean, p, b, inv))
                        {
                            initClean4 = false;
                            break;
                        }
                }
                if (initClean4)
                {
                    int[] yClean = x.ToArray();
                    int curTotalErr = 0;
                    for (int i = 0; i < 16; i++)
                        curTotalErr += origFibreScore[i];
                    Span<int> fOrder = stackalloc int[16];
                    OrderFibres(origFibreScore, fOrder, descending: true);
                    Span<int> savedCol = stackalloc int[rank];
                    Span<int> hRightAxis = stackalloc int[16];
                    if (!idBasis)
                        Invert4x4Mod(prep.EvalBasis!.AsSpan(16 * ((axis + 1) % 3), 16), hRightAxis, p);
                    Span<int> origTouchCoord = stackalloc int[16];
                    Span<int> origTouchWeight = stackalloc int[16];
                    Span<int> origAffBlocks = stackalloc int[216];
                    Span<ulong> origBlockSeen = stackalloc ulong[4];
                    Span<int> savedOrigCols = idBasis ? [] : stackalloc int[16 * rank];
                    int strictAccepted = 0, plateauAccepted = 0, plateauTries = 0;

                    foreach (int i in fOrder)
                    {
                        int kept = topCounts[i];
                        if (kept <= 0)
                            continue;
                        int origSc = origFibreScore[i];
                        int sBase = i * keep;
                        if (topScores[sBase] > origSc)
                            continue;
                        if (topScores[sBase] == origSc && (strictAccepted > 0 || plateauAccepted >= 1 || plateauTries >= 3))
                            continue;

                        int dBase = sBase * rank;
                        for (int t = 0; t < rank; t++)
                            savedCol[t] = yClean[Width * t + 16 * axis + i];
                        var affBlocks = CoordToBlocks216[16 * axis + i];
                        int origTouchCount = 0, origAffCount = 0;
                        if (!idBasis)
                        {
                            origBlockSeen.Clear();
                            var hLeftAxis = prep.EvalBasis!.AsSpan(16 * axis, 16);
                            int r0 = i >> 2, c0 = i & 3;
                            for (int r = 0; r < 4; r++)
                            {
                                int hl = Mod(hLeftAxis[4 * r + r0], p);
                                if (hl == 0)
                                    continue;
                                for (int c = 0; c < 4; c++)
                                {
                                    int w = hl * hRightAxis[4 * c0 + c] % p;
                                    if (w == 0)
                                        continue;
                                    int oc = 4 * r + c;
                                    int ti = origTouchCount++;
                                    origTouchCoord[ti] = oc;
                                    origTouchWeight[ti] = w;
                                    int baseSave = ti * rank, baseAxis = 16 * axis + oc;
                                    for (int t = 0; t < rank; t++)
                                        savedOrigCols[baseSave + t] = origClean![Width * t + baseAxis];
                                    var ob = CoordToBlocks216[baseAxis];
                                    for (int bi = 0; bi < ob.Length; bi++)
                                    {
                                        int blk = ob[bi];
                                        ulong bit = 1UL << (blk & 63);
                                        int word = blk >> 6;
                                        if ((origBlockSeen[word] & bit) == 0)
                                        {
                                            origBlockSeen[word] |= bit;
                                            origAffBlocks[origAffCount++] = blk;
                                        }
                                    }
                                }
                            }
                        }

                        int strictTriedOnFibre = 0;
                        for (int q = 0; q < kept; q++)
                        {
                            int sc = topScores[sBase + q];
                            bool isPlateau = sc == origSc;
                            if (sc > origSc)
                                break;
                            if (isPlateau)
                            {
                                if (strictAccepted > 0 || plateauAccepted >= 1 || plateauTries >= 3)
                                    break;
                            }
                            else if (strictTriedOnFibre >= 6)
                            {
                                break;
                            }

                            int off = dBase + q * rank;
                            bool anyDiff = false;
                            for (int t = 0; t < rank; t++)
                            {
                                byte dv = topDelta[off + t];
                                if (dv != 0)
                                    anyDiff = true;
                                yClean[Width * t + 16 * axis + i] = (savedCol[t] + dv) % p;
                            }
                            if (!anyDiff)
                                continue;
                            if (isPlateau)
                                plateauTries++;
                            else
                                strictTriedOnFibre++;

                            bool localOk = HasProductsOnAxis(yClean, axis, p) &&
                                AxisMatrixRankSum(yClean, axis, p) >= 64 &&
                                LegRank(yClean, axis, p) == 16;
                            for (int bi = 0; localOk && bi < affBlocks.Length; bi++)
                                if (!IsBlockClean4Law(yClean, p, affBlocks[bi], inv))
                                    localOk = false;

                            bool origDirty = false;
                            if (localOk && !idBasis && origTouchCount > 0)
                            {
                                origDirty = true;
                                for (int ti = 0; ti < origTouchCount; ti++)
                                {
                                    int oc = origTouchCoord[ti];
                                    int w = origTouchWeight[ti];
                                    int baseSave = ti * rank, baseAxis = 16 * axis + oc;
                                    for (int t = 0; t < rank; t++)
                                    {
                                        int dMod = topDelta[off + t] % p;
                                        origClean![Width * t + baseAxis] = dMod == 0
                                            ? savedOrigCols[baseSave + t]
                                            : (savedOrigCols[baseSave + t] + w * dMod) % p;
                                    }
                                }
                                for (int bi = 0; bi < origAffCount; bi++)
                                    if (!IsBlockClean4Law(origClean!, p, origAffBlocks[bi], inv))
                                    {
                                        localOk = false;
                                        break;
                                    }
                            }

                            if (localOk && FullPairedRanksSkippingMode(yClean, axis, p))
                            {
                                curTotalErr += sc - origSc;
                                if (isPlateau)
                                    plateauAccepted++;
                                else
                                    strictAccepted++;
                                for (int t = 0; t < rank; t++)
                                    savedCol[t] = yClean[Width * t + 16 * axis + i];
                                break;
                            }

                            for (int t = 0; t < rank; t++)
                                yClean[Width * t + 16 * axis + i] = savedCol[t];
                            if (origDirty)
                            {
                                for (int ti = 0; ti < origTouchCount; ti++)
                                {
                                    int baseSave = ti * rank, baseAxis = 16 * axis + origTouchCoord[ti];
                                    for (int t = 0; t < rank; t++)
                                        origClean![Width * t + baseAxis] = savedOrigCols[baseSave + t];
                                }
                            }
                        }
                    }
                    return (yClean, curTotalErr, 0, true);
                }
            }

            // Cross-flattening-rank-preserving fibre descent when optimizing FloorBest stepping stones or
            // newly floor-lifted anchors: prevents greedy single-leg L_0 updates from collapsing min_a rk(Psi_a)
            // back to the trapped partial-monomial-identity floor while scanning top-k runner-up fibre updates.
            if (prep.MinCrossRankGuard > 0 && absorb && (prep.InputKnownFeasible || FullFeasible(x, p)) &&
                MinCrossFlatteningRank(x, p) >= prep.MinCrossRankGuard)
            {
                int[] yFloor = x.ToArray();
                int curFloorErr = 0;
                for (int i = 0; i < 16; i++)
                    curFloorErr += origFibreScore[i];
                Span<int> fOrder = stackalloc int[16];
                OrderFibres(origFibreScore, fOrder, descending: true);
                Span<int> savedCol = stackalloc int[rank];
                int strictAccepted = 0, plateauAccepted = 0, plateauTries = 0;

                foreach (int i in fOrder)
                {
                    int kept = topCounts[i];
                    if (kept <= 0)
                        continue;
                    int origSc = origFibreScore[i];
                    int sBase = i * keep;
                    if (topScores[sBase] > origSc)
                        continue;
                    if (topScores[sBase] == origSc && (strictAccepted > 0 || plateauAccepted >= 1 || plateauTries >= 2))
                        continue;

                    int dBase = sBase * rank;
                    for (int t = 0; t < rank; t++)
                        savedCol[t] = yFloor[Width * t + 16 * axis + i];

                    int strictTriedOnFibre = 0;
                    for (int q = 0; q < kept; q++)
                    {
                        int sc = topScores[sBase + q];
                        bool isPlateau = sc == origSc;
                        if (sc > origSc)
                            break;
                        if (isPlateau)
                        {
                            if (strictAccepted > 0 || plateauAccepted >= 1 || plateauTries >= 2)
                                break;
                        }
                        else if (strictTriedOnFibre >= 4)
                        {
                            break;
                        }

                        int off = dBase + q * rank;
                        bool anyDiff = false;
                        for (int t = 0; t < rank; t++)
                        {
                            byte dv = topDelta[off + t];
                            if (dv != 0)
                                anyDiff = true;
                            yFloor[Width * t + 16 * axis + i] = (savedCol[t] + dv) % p;
                        }
                        if (!anyDiff)
                            continue;
                        if (isPlateau)
                            plateauTries++;
                        else
                            strictTriedOnFibre++;

                        if (HasProductsOnAxis(yFloor, axis, p) &&
                            AxisMatrixRankSum(yFloor, axis, p) >= 64 &&
                            LegRank(yFloor, axis, p) == 16 &&
                            FullPairedRanksSkippingMode(yFloor, axis, p) &&
                            MinCrossFlatteningRank(yFloor, p) >= prep.MinCrossRankGuard)
                        {
                            curFloorErr += sc - origSc;
                            if (isPlateau)
                                plateauAccepted++;
                            else
                                strictAccepted++;
                            for (int t = 0; t < rank; t++)
                                savedCol[t] = yFloor[Width * t + 16 * axis + i];
                            break;
                        }

                        for (int t = 0; t < rank; t++)
                            yFloor[Width * t + 16 * axis + i] = savedCol[t];
                    }
                }
                return (yFloor, curFloorErr, 0, true);
            }

            static bool NonZeroOrig(int[] src, int r, int ax, int fibre)
            {
                for (int t = 0; t < r; t++)
                    if (src[Width * t + 16 * ax + fibre] != 0)
                        return true;
                return false;
            }

            static void WriteColumnTop(int[] src, ReadOnlySpan<byte> dBuf, int keepSlots, int r, int ax, int mod, int fibre, int q, Span<int> dest)
            {
                if (q < 0)
                {
                    for (int t = 0; t < r; t++)
                        dest[t] = src[Width * t + 16 * ax + fibre];
                    return;
                }
                int off = (fibre * keepSlots + q) * r;
                for (int t = 0; t < r; t++)
                    dest[t] = (src[Width * t + 16 * ax + fibre] + dBuf[off + t]) % mod;
            }

            static bool TryInsert(ReadOnlySpan<int> vec, Span<int> row, Span<int> basis, Span<int> pivCol, ref int basisCount, int r, int mod)
            {
                vec.CopyTo(row);
                for (int q = 0; q < basisCount; q++)
                {
                    int pc = pivCol[q], f = row[pc];
                    if (f == 0)
                        continue;
                    int bOff = q * r;
                    for (int j = pc; j < r; j++)
                        row[j] = Mod(row[j] - f * basis[bOff + j], mod);
                }
                int np = -1;
                for (int j = 0; j < r; j++)
                    if (row[j] != 0)
                    {
                        np = j;
                        break;
                    }
                if (np < 0)
                    return false;
                int inv = Reciprocal(row[np], mod);
                int dst = basisCount * r;
                // Elimination reads each row only from its pivot onward.
                for (int j = np; j < r; j++)
                    basis[dst + j] = row[j] * inv % mod;
                pivCol[basisCount++] = np;
                return true;
            }

            static int ScoreTopBalancedHeight(int[] src, ReadOnlySpan<byte> dBuf, int off, int r, int ax, int mod, int fibre, out bool anyNonZero)
            {
                anyNonZero = false;
                int h = 0;
                int axisFibre = 16 * ax + fibre;
                if (mod >= 2 && mod <= PrimeFieldSimd.MaxSmallModulus)
                {
                    byte[] modP = PrimeFieldSimd.GetSmallTable(mod).ModP;
                    for (int t = 0; t < r; t++)
                    {
                        int sum = src[Width * t + axisFibre] + dBuf[off + t];
                        int v = (uint)sum < 256u ? modP[sum] : Mod(sum, mod);
                        if (v != 0)
                        {
                            anyNonZero = true;
                            h += Math.Min(v, mod - v);
                        }
                    }
                    return h;
                }
                for (int t = 0; t < r; t++)
                {
                    int v = Mod(src[Width * t + axisFibre] + dBuf[off + t], mod);
                    if (v != 0)
                    {
                        anyNonZero = true;
                        h += Math.Min(v, mod - v);
                    }
                }
                return h;
            }

            // Fast path: topScores[i * keep .. + kept] are pre-sorted ascending on GPU.
            // Among GPU proposals tied at the minimum strictly-improving score, prefer lower balanced residue height.
            int[]? changed = null;
            Span<int> firstScores = stackalloc int[16];
            int chosenScoreSum = 0;
            for (int i = 0; i < 16; i++)
            {
                int kept = topCounts[i];
                bool origNz = NonZeroOrig(x, rank, axis, i);
                int bestQ = origNz ? -1 : -2;
                int bestSc = origNz ? origFibreScore[i] : int.MaxValue;
                int bestHeight = int.MaxValue;
                int sBase = i * keep;
                int dBase = sBase * rank;
                for (int q = 0; q < kept; q++)
                {
                    int sc = topScores[sBase + q];
                    if (sc > bestSc || (bestQ < 0 && sc >= bestSc))
                        break;
                    int h = ScoreTopBalancedHeight(x, topDelta, dBase + q * rank, rank, axis, p, i, out bool nz);
                    if (!nz)
                        continue;
                    if (sc < bestSc || h < bestHeight)
                    {
                        bestSc = sc;
                        bestQ = q;
                        bestHeight = h;
                    }
                }
                if (bestQ >= 0)
                {
                    int off = dBase + bestQ * rank;
                    for (int t = 0; t < rank; t++)
                    {
                        int pos = Width * t + 16 * axis + i;
                        int oldV = x[pos];
                        int newV = (oldV + topDelta[off + t]) % p;
                        if (newV == oldV)
                            continue;
                        changed ??= x.ToArray();
                        changed[pos] = newV;
                    }
                }
                firstScores[i] = bestSc;
                chosenScoreSum += bestSc < int.MaxValue ? bestSc : origFibreScore[i];
            }

            bool dependent = LegRank(changed ?? x, axis, p) < 16;
            if (changed is null && absorb && prep.InputKnownFeasible && !dependent && HasProducts(x))
                return (x, chosenScoreSum, 0, true);
            int[] y = changed ?? x.ToArray();

            // If any fibre dependencies occurred, select a 16-dimensional column transversal.
            if (dependent)
            {
                chosenScoreSum = -1;
                Span<int> fibreOrder = stackalloc int[16];
                OrderFibres(firstScores, fibreOrder, descending: false);
                Span<int> basis = stackalloc int[16 * rank];
                Span<int> pivCol = stackalloc int[16];
                int basisCount = 0;
                Span<int> colVec = stackalloc int[rank];
                Span<int> work = stackalloc int[rank];

                foreach (int i in fibreOrder)
                {
                    // Merge the original column into the sorted GPU choices on
                    // demand. It wins ties. TryInsert rejects zero columns too.
                    bool placed = false;
                    int q = 0, kept = topCounts[i];
                    bool pendingOriginal = true;
                    while (pendingOriginal || q < kept)
                    {
                        bool original = pendingOriginal && (q == kept || origFibreScore[i] <= topScores[i * keep + q]);
                        if (original)
                            pendingOriginal = false;
                        WriteColumnTop(x, topDelta, keep, rank, axis, p, i, original ? -1 : q++, colVec);
                        if (TryInsert(colVec, work, basis, pivCol, ref basisCount, rank, p))
                        {
                            for (int t = 0; t < rank; t++)
                                y[Width * t + 16 * axis + i] = colVec[t];
                            placed = true;
                            break;
                        }
                    }
                    if (!placed)
                    {
                        // The fast path already placed the cheapest nonzero
                        // column in y, or kept a zero column if none existed.
                        for (int t = 0; t < rank; t++)
                            colVec[t] = y[t * Width + 16 * axis + i];
                        for (int t = 0; t < rank; t++)
                        {
                            int old = colVec[t];
                            colVec[t] = (old + 1) % p;
                            if (TryInsert(colVec, work, basis, pivCol, ref basisCount, rank, p))
                            {
                                for (int r = 0; r < rank; r++)
                                    y[Width * r + 16 * axis + i] = colVec[r];
                                break;
                            }
                            colVec[t] = old;
                        }
                    }
                }
            }

            // Changing an all-zero row of a rank-16 R x 16 matrix preserves rank 16.
            if (!HasProducts(y))
            {
                chosenScoreSum = -1;
                for (int t = 0; t < rank; t++)
                {
                    int off = Width * t + 16 * axis;
                    if (!y.AsSpan(off, 16).ContainsAnyExcept(0))
                    {
                        if (x.AsSpan(off, 16).ContainsAnyExcept(0))
                            x.AsSpan(off, 16).CopyTo(y.AsSpan(off, 16));
                        else
                            y[off + (t % 16)] = 1;
                    }
                }
            }

            if (!absorb)
            {
                int err = chosenScoreSum >= 0 ? chosenScoreSum : CountFieldErrors(y, p);
                return (y, err, 0, false);
            }
            return AbsorbAndRefillCore(y, p, chosenScoreSum, ownsFactors: true);
        }

        internal static (int[] X, int Errors, float Ms) ModeStep(int[] x, int p, int axis, int seed, int trials)
        {
            var (y, errors, ms, _) = ModeStep(x, p, axis, seed, trials, absorb: true);
            return (y, errors, ms);
        }

        // Solve one mode against all sixteen fibres. Allow unconstrained
        // zero-error hits to collapse rank directly; otherwise select a
        // 16-dimensional column transversal on axis, absorb paired column
        // dependencies, and maintain matrix-rank sums >= 64.
        internal static unsafe (int[] X, int Errors, float Ms, int Absorbed) ModeStep(int[] x, int p, int axis, int seed, int trials, bool absorb)
        {
            var prep = PrepareModeSystem(x, p, axis, seed, trials);
            int keep = prep.Keep;
            var buf = tlsPrimeBuffers ??= new PrimeTopBuffers();
            PrimeTopBuffers.Ensure(ref buf.TopCounts, 16);
            PrimeTopBuffers.Ensure(ref buf.TopScores, 16 * keep);
            PrimeTopBuffers.Ensure(ref buf.TopDelta, 16 * keep * prep.Rank);
            int pVal = p, rowsVal = 256, colsVal = prep.Rank, sidesVal = 16, trialsVal = trials, passesVal = 2;
            uint seedVal = prep.Seed;
            float ms;
            fixed (int* start = prep.Offsets, nz = prep.Terms, costs = buf.TopScores, counts = buf.TopCounts)
            fixed (byte* target = prep.Rhs, d = buf.TopDelta)
            {
                int rc = MatrixMath.FieldKernels.FieldModesTop(1, &pVal, &rowsVal, &colsVal, &sidesVal, &trialsVal, &passesVal,
                    &keep, &seedVal, start, nz, target, d, costs, counts, out ms);
                if (rc != 0)
                    throw new InvalidOperationException($"CUDA field mode failed ({rc})");
            }
            var (clean, actual, absorbed, _) = PostProcessModeSystemTop(prep,
                buf.TopDelta.AsSpan(0, 16 * keep * prep.Rank),
                buf.TopScores.AsSpan(0, 16 * keep),
                buf.TopCounts.AsSpan(0, 16),
                absorb);
            return (clean, actual, ms, absorbed);
        }
    }
}
