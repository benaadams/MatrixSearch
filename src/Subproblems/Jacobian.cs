using System.Buffers;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Full 4096 x (48*R) factor-Jacobian first-order solvability check and sparse left-null witness w:
        // when rk([J | T_4 - P]) = rk(J) + 1 over F_p, returns w != 0 satisfying w^T J = 0 and w^T (T_4 - P) = 1 (mod p),
        // certifying that no single-leg-per-product update (even across all R products with no locks) can close P in one pass.
        internal sealed record JacobianWitnessProfile(
            ulong ContentHash,
            int P,
            int RankJ,
            bool Obstructed,
            (int Cell, int Weight)[] Witness,
            int NormalWeight = 0);

        // Multi-witness normal-bundle basis W^T in F_p^{m x 4096} extracted from non-pivot coordinates B^c = {0..4095} \ B
        // of RREF(J(x)^T): satisfies W^T J(x) = 0, W^T (T_4 - P(x)) = (1, ..., 1)^T (mod p), with m <= NormalWeight <= dim coker J(x)
        // linearly independent rows ordered by ascending support weight. Here NormalWeight = h_elim(P) is the Hamming weight of the
        // pivot-reduced elimination remainder (satisfying |I_1(P)| <= d_N(P) <= min(||R_0||_0, h_elim(P)), with h_elim(P) = 0 <=> d_N(P) = 0).
        internal sealed record MultiWitnessProfile(
            ulong ContentHash,
            int P,
            int RankJ,
            int NormalWeight,
            int InvisibleWitnessCount,
            (int Cell, int Weight)[][] Witnesses,
            (int Cell, int Weight)[][]? HomogeneousGuards = null)
        {
            // Truncated profiles share the same slot. A witness-only request leaves the target empty.
            internal WeakReference<HomogeneousQuotient?>? Reduction { get; } = NormalWeight == 0 ? null : new(null);
        }

        private sealed class JacobianCounters
        {
            internal long WitnessHits, WitnessBuilds, ReductionHits, ReductionRebuilds, CopiedBytes, DeferredBytes;
        }

        private static readonly ConcurrentDictionary<string, JacobianCounters> JacobianByCaller = new();
        private static JacobianCounters CountersForJacobian(string caller) =>
            JacobianByCaller.GetOrAdd(caller, static _ => new());

        // Process-local. Byte counts cover the payload of the pivot arrays and parent remainder.
        internal readonly record struct JacobianActivity(long WitnessHits, long WitnessBuilds,
            long ReductionHits, long ReductionRebuilds, long CopiedBytes, long DeferredBytes);

        internal static Dictionary<string, JacobianActivity> JacobianStats => JacobianByCaller.ToDictionary(
            pair => pair.Key, pair => new JacobianActivity(
                Volatile.Read(ref pair.Value.WitnessHits), Volatile.Read(ref pair.Value.WitnessBuilds),
                Volatile.Read(ref pair.Value.ReductionHits), Volatile.Read(ref pair.Value.ReductionRebuilds),
                Volatile.Read(ref pair.Value.CopiedBytes), Volatile.Read(ref pair.Value.DeferredBytes)));

        private static readonly ConditionalWeakTable<int[], JacobianWitnessProfile> ArrayWitnessCache = new();
        private static readonly ConditionalWeakTable<int[], MultiWitnessProfile> ArrayMultiWitnessCache = new();
        private static readonly object WitnessDictLock = new();
        private static readonly Dictionary<ulong, JacobianWitnessProfile> HashWitnessCache = new(256);
        private static readonly Dictionary<ulong, MultiWitnessProfile> HashMultiWitnessCache = new(256);

        internal static JacobianWitnessProfile GetJacobianObstructionWitness(int[] x, int p, int[]? precomputedResidual = null,
            [CallerMemberName] string caller = "")
        {
            if (!PrimeFieldSimd.IsSmallPrime(p) || x.Length == 0 || x.Length % Width != 0)
                return new(0, p, 0, false, [], 0);
            if (ArrayWitnessCache.TryGetValue(x, out var cached) && cached.P == p)
            {
                Interlocked.Increment(ref CountersForJacobian(caller).WitnessHits);
                return cached;
            }

            ulong hash = 14695981039346656037UL ^ ((ulong)p << 32) ^ (ulong)x.Length;
            for (int i = 0; i < x.Length; i++)
                hash = unchecked((hash ^ (ulong)(uint)Mod(x[i], p)) * 1099511628211UL);

            lock (WitnessDictLock)
            {
                if (HashWitnessCache.TryGetValue(hash, out var byHash) && byHash.P == p)
                {
                    Interlocked.Increment(ref CountersForJacobian(caller).WitnessHits);
                    ArrayWitnessCache.AddOrUpdate(x, byHash);
                    return byHash;
                }
            }

            var builtMulti = ComputeMultiWitnessObstructionCore(x, p, hash, maxWitnesses: 24, precomputedResidual,
                retainReduction: false, caller);
            var single = builtMulti.NormalWeight == 0 || builtMulti.Witnesses.Length == 0
                ? new JacobianWitnessProfile(hash, p, builtMulti.RankJ, false, [], 0)
                : new JacobianWitnessProfile(hash, p, builtMulti.RankJ, true, builtMulti.Witnesses[0], builtMulti.NormalWeight);

            ArrayWitnessCache.AddOrUpdate(x, single);
            ArrayMultiWitnessCache.AddOrUpdate(x, builtMulti);
            lock (WitnessDictLock)
            {
                if (HashWitnessCache.Count >= 512)
                    HashWitnessCache.Clear();
                if (HashMultiWitnessCache.Count >= 512)
                    HashMultiWitnessCache.Clear();
                HashWitnessCache[hash] = single;
                HashMultiWitnessCache[hash] = builtMulti;
            }
            return single;
        }

        internal static MultiWitnessProfile GetMultiWitnessObstructionBasis(int[] x, int p, int maxWitnesses = 24,
            int[]? precomputedResidual = null, bool retainReduction = false, [CallerMemberName] string caller = "") =>
            retainReduction
                ? GetMultiWitnessObstructionBasis(x, p, maxWitnesses, precomputedResidual, out _, caller)
                : GetMultiWitnessObstructionBasisCore(x, p, maxWitnesses, precomputedResidual, retainReduction: false, out _, caller);

        internal static MultiWitnessProfile GetMultiWitnessObstructionBasis(int[] x, int p, int maxWitnesses,
            int[]? precomputedResidual, out HomogeneousQuotient? retainedReduction, [CallerMemberName] string caller = "") =>
            GetMultiWitnessObstructionBasisCore(x, p, maxWitnesses, precomputedResidual, retainReduction: true, out retainedReduction, caller);

        private static MultiWitnessProfile GetMultiWitnessObstructionBasisCore(int[] x, int p, int maxWitnesses,
            int[]? precomputedResidual, bool retainReduction, out HomogeneousQuotient? retainedReduction, string caller)
        {
            retainedReduction = null;
            if (!PrimeFieldSimd.IsSmallPrime(p) || x.Length == 0 || x.Length % Width != 0)
                return new(0, p, 0, 0, 0, []);
            int capW = Math.Max(1, maxWitnesses);
            if (ArrayMultiWitnessCache.TryGetValue(x, out var cached) && cached.P == p &&
                (cached.Witnesses.Length >= capW || cached.Witnesses.Length == cached.NormalWeight))
            {
                Interlocked.Increment(ref CountersForJacobian(caller).WitnessHits);
                if (retainReduction)
                    cached.Reduction?.TryGetTarget(out retainedReduction);
                return cached.Witnesses.Length > capW ? cached with { Witnesses = cached.Witnesses[..capW] } : cached;
            }

            ulong hash = 14695981039346656037UL ^ ((ulong)p << 32) ^ (ulong)x.Length;
            for (int i = 0; i < x.Length; i++)
                hash = unchecked((hash ^ (ulong)(uint)Mod(x[i], p)) * 1099511628211UL);

            lock (WitnessDictLock)
            {
                if (HashMultiWitnessCache.TryGetValue(hash, out var byHash) && byHash.P == p &&
                    (byHash.Witnesses.Length >= capW || byHash.Witnesses.Length == byHash.NormalWeight))
                {
                    Interlocked.Increment(ref CountersForJacobian(caller).WitnessHits);
                    ArrayMultiWitnessCache.AddOrUpdate(x, byHash);
                    if (retainReduction)
                        byHash.Reduction?.TryGetTarget(out retainedReduction);
                    return byHash.Witnesses.Length > capW ? byHash with { Witnesses = byHash.Witnesses[..capW] } : byHash;
                }
            }

            var built = ComputeMultiWitnessObstructionCore(x, p, hash, Math.Max(24, capW), precomputedResidual,
                retainReduction, out retainedReduction, caller);
            ArrayMultiWitnessCache.AddOrUpdate(x, built);
            if (built.Witnesses.Length > 0 || built.NormalWeight == 0)
            {
                var single = built.NormalWeight == 0
                    ? new JacobianWitnessProfile(hash, p, built.RankJ, false, [], 0)
                    : new JacobianWitnessProfile(hash, p, built.RankJ, true, built.Witnesses[0], built.NormalWeight);
                ArrayWitnessCache.AddOrUpdate(x, single);
                lock (WitnessDictLock)
                {
                    if (HashWitnessCache.Count >= 512)
                        HashWitnessCache.Clear();
                    if (HashMultiWitnessCache.Count >= 512)
                        HashMultiWitnessCache.Clear();
                    HashWitnessCache[hash] = single;
                    HashMultiWitnessCache[hash] = built;
                }
            }
            return built.Witnesses.Length > capW ? built with { Witnesses = built.Witnesses[..capW] } : built;
        }

        // Inserts a reduced Jacobian row at pivot column `cur` into the hybrid sparse/dense arenas.
        // Very sparse rows stay packed as ascending (cell << 4 | val) ushorts; denser fill-in rows
        // store a 64-byte-aligned scaled byte slice [cur & ~63 .. (maxCell + 64) & ~63) for zero-tail
        // 2x-unrolled AVX-512 / AVX2 / Neon SIMD elimination.
        private static void StoreHybridJacobianPivot(
            ReadOnlySpan<byte> work, int cur, int maxCell, int scale, PrimeFieldSimd.SmallModTable table,
            Span<int> pivOff, Span<int> pivLen,
            ref ushort[] sparseArena, ref int sPos,
            ref byte[] denseArena, ref int dPos)
        {
            var slice = work.Slice(cur, maxCell - cur + 1);
            int spanLen = slice.Length;
            int nnz = spanLen - slice.Count((byte)0);
            if (nnz < 48 && nnz * 24 < spanLen)
            {
                if (sPos + nnz > sparseArena.Length)
                {
                    int newCap = Math.Max(sparseArena.Length * 2, sPos + nnz);
                    var grown = ArrayPool<ushort>.Shared.Rent(newCap);
                    sparseArena.AsSpan(0, sPos).CopyTo(grown);
                    ArrayPool<ushort>.Shared.Return(sparseArena);
                    sparseArena = grown;
                }
                int startPos = sPos;
                byte[] mulMod = table.MulMod;
                int mulOff = scale << 4;
                for (int offset = 0; offset < spanLen;)
                {
                    int next = slice[offset..].IndexOfAnyExcept((byte)0);
                    if (next < 0)
                        break;
                    offset += next;
                    sparseArena[sPos++] = (ushort)(((cur + offset) << 4) | mulMod[mulOff | slice[offset]]);
                    offset++;
                }
                pivOff[cur] = startPos;
                pivLen[cur] = -(sPos - startPos);
            }
            else
            {
                int vecStart = cur & ~63;
                int vecEnd = (maxCell + 64) & ~63;
                int alignedLen = vecEnd - vecStart;
                if (dPos + alignedLen > denseArena.Length)
                {
                    int newCap = Math.Max(denseArena.Length * 2, dPos + alignedLen);
                    var grown = ArrayPool<byte>.Shared.Rent(newCap);
                    denseArena.AsSpan(0, dPos).CopyTo(grown);
                    ArrayPool<byte>.Shared.Return(denseArena);
                    denseArena = grown;
                }
                // Leading bytes [vecStart..cur-1] and trailing bytes [maxCell+1..vecEnd-1] are already 0 in work.
                PrimeFieldSimd.RowCopyScaleModSmall(
                    denseArena.AsSpan(dPos, alignedLen), work.Slice(vecStart, alignedLen), scale, table);
                pivOff[cur] = dPos;
                pivLen[cur] = alignedLen;
                dPos += alignedLen;
            }
        }

        // Eliminates the sparse Jacobian basis across all n * 3 * 16 rows using precomputed outer-product
        // templates and hybrid sparse/dense SIMD elimination.
        private static int BuildHybridJacobianBasis(
            ReadOnlySpan<byte> xMod, int n, int p, PrimeFieldSimd.SmallModTable table,
            ReadOnlySpan<ushort> pivotMasks,
            Span<int> pivOff, Span<int> pivLen, Span<byte> rowTouched, Span<byte> work,
            ref ushort[] sparseArena, ref int sPos,
            ref byte[] denseArena, ref int dPos)
        {
            byte[] inv = table.Inv;
            byte[] modP = table.ModP;
            byte[] mulMod = table.MulMod;
            pivOff.Clear();
            pivLen.Clear();
            rowTouched.Clear();
            work.Clear();

            InlineBuf16<int> nzBOffBuf = default, nzCOffBuf = default;
            InlineBuf16<byte> nzBValBuf = default, nzCValBuf = default;
            InlineBuf256<ushort> bcOffBuf = default;
            InlineBuf256<byte> bcValBuf = default;
            Span<int> nzBOff = nzBOffBuf, nzCOff = nzCOffBuf;
            Span<byte> nzBVal = nzBValBuf, nzCVal = nzCValBuf;
            Span<ushort> bcOff = bcOffBuf;
            Span<byte> bcVal = bcValBuf;

            int rkJ = 0;
            for (int t = 0; t < n; t++)
            {
                int baseT = Width * t;
                for (int a = 0; a < 3; a++)
                {
                    int b = a == 2 ? 0 : a + 1;
                    int c = b == 2 ? 0 : b + 1;
                    int offB = baseT + (b << 4), offC = baseT + (c << 4);
                    int shA = 8 - (a << 2), shB = 8 - (b << 2), shC = 8 - (c << 2);
                    ushort pMaskA = pivotMasks.IsEmpty ? (ushort)0 : pivotMasks[a];

                    int cntB = 0, cntC = 0;
                    for (int j = 0; j < 16; j++)
                    {
                        byte bv = xMod[offB + j];
                        if (bv != 0)
                        {
                            nzBOff[cntB] = j << shB;
                            nzBVal[cntB] = bv;
                            cntB++;
                        }
                        byte cv = xMod[offC + j];
                        if (cv != 0)
                        {
                            nzCOff[cntC] = j << shC;
                            nzCVal[cntC] = cv;
                            cntC++;
                        }
                    }
                    if (cntB == 0 || cntC == 0)
                        continue;

                    int cntBC = 0;
                    int minBC = 4096, maxBC = -1;
                    for (int bi = 0; bi < cntB; bi++)
                    {
                        int bPart = nzBOff[bi];
                        int mulOff = nzBVal[bi] << 4;
                        for (int ci = 0; ci < cntC; ci++)
                        {
                            int cellBC = bPart | nzCOff[ci];
                            bcOff[cntBC] = (ushort)cellBC;
                            bcVal[cntBC] = mulMod[mulOff | nzCVal[ci]];
                            if (cellBC < minBC)
                                minBC = cellBC;
                            if (cellBC > maxBC)
                                maxBC = cellBC;
                            cntBC++;
                        }
                    }

                    for (int i = 0; i < 16; i++)
                    {
                        if (((pMaskA >> i) & 1) != 0)
                            continue;
                        int cellA = i << shA;
                        for (int u = 0; u < cntBC; u++)
                        {
                            int cell = cellA | bcOff[u];
                            rowTouched[cell] = 1;
                            work[cell] = bcVal[u];
                        }
                        int minCell = cellA | minBC;
                        int maxCell = cellA | maxBC;
                        int clearFrom = minCell;

                        for (int cur = minCell; cur <= maxCell;)
                        {
                            int next = work.Slice(cur, maxCell - cur + 1).IndexOfAnyExcept((byte)0);
                            if (next < 0)
                            {
                                clearFrom = maxCell + 1;
                                break;
                            }
                            cur += next;
                            clearFrom = cur;
                            byte f = work[cur];
                            int plen = pivLen[cur];
                            if (plen == 0)
                            {
                                StoreHybridJacobianPivot(
                                    work, cur, maxCell, inv[f], table,
                                    pivOff, pivLen, ref sparseArena, ref sPos, ref denseArena, ref dPos);
                                rkJ++;
                                break;
                            }
                            int mult = p - f;
                            int off = pivOff[cur];
                            if (plen > 0)
                            {
                                int vecStart = cur & ~63;
                                PrimeFieldSimd.RowAddMulModSmall64(
                                    work.Slice(vecStart, plen), denseArena.AsSpan(off, plen), mult, table);
                                int lastCol = vecStart + plen - 1;
                                if (lastCol > maxCell)
                                    maxCell = lastCol;
                            }
                            else
                            {
                                int count = -plen;
                                work[cur] = 0;
                                for (int rIdx = 1; rIdx < count; rIdx++)
                                {
                                    ushort pk = sparseArena[off + rIdx];
                                    int colCell = pk >> 4;
                                    work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                                }
                                int lastCol = sparseArena[off + count - 1] >> 4;
                                if (lastCol > maxCell)
                                    maxCell = lastCol;
                            }
                            cur++;
                            clearFrom = cur;
                        }
                        if (clearFrom <= maxCell)
                            work.Slice(clearFrom, maxCell - clearFrom + 1).Clear();
                    }
                }
            }
            return rkJ;
        }

        // Back-substitutes unit basis vector e_{uCell} * uScale through the hybrid sparse/dense basis.
        private static (int Cell, int Weight)[] BackSubstituteHybridWitness(
            int uCell, byte uScale, int p, PrimeFieldSimd.SmallModTable table,
            ReadOnlySpan<int> pivOff, ReadOnlySpan<int> pivLen,
            ReadOnlySpan<ushort> sparseArena, ReadOnlySpan<byte> denseArena, Span<byte> wVec)
        {
            wVec[..(uCell + 1)].Clear();
            wVec[uCell] = uScale;
            int wCount = 1;
            for (int k = uCell - 1; k >= 0; k--)
            {
                int plen = pivLen[k];
                if (plen == 0)
                    continue;
                int off = pivOff[k];
                int dot = 0;
                if (plen > 0)
                {
                    int vecStart = k & ~63;
                    int skip = (k - vecStart) + 1;
                    int lim = Math.Min(plen - skip, uCell - k);
                    if (lim > 0)
                        dot = PrimeFieldSimd.DotBytesSmall(denseArena.Slice(off + skip, lim), wVec.Slice(k + 1, lim));
                }
                else
                {
                    int count = -plen;
                    for (int rIdx = 1; rIdx < count; rIdx++)
                    {
                        ushort pk = sparseArena[off + rIdx];
                        int colCell = pk >> 4;
                        if (colCell > uCell)
                            break;
                        byte wc = wVec[colCell];
                        if (wc != 0)
                            dot += (pk & 15) * wc;
                    }
                }
                int wk = PrimeFieldSimd.ModSmallPositive(dot, table);
                if (wk != 0)
                {
                    wVec[k] = (byte)(p - wk);
                    wCount++;
                }
            }
            var witness = new (int Cell, int Weight)[wCount];
            int wPos = 0;
            for (int k = 0; k <= uCell; k++)
                if (wVec[k] != 0)
                    witness[wPos++] = (k, wVec[k]);
            return witness;
        }

        internal static MultiWitnessProfile ComputeMultiWitnessObstructionCore(int[] x, int p, ulong hash, int maxWitnesses,
            int[]? precomputedResidual, bool retainReduction, [CallerMemberName] string caller = "") =>
            ComputeMultiWitnessObstructionCore(x, p, hash, maxWitnesses, precomputedResidual, retainReduction, out _, caller);

        internal static MultiWitnessProfile ComputeMultiWitnessObstructionCore(int[] x, int p, ulong hash, int maxWitnesses,
            int[]? precomputedResidual, bool retainReduction, out HomogeneousQuotient? retainedReduction,
            [CallerMemberName] string caller = "")
        {
            var counters = CountersForJacobian(caller);
            Interlocked.Increment(ref counters.WitnessBuilds);
            return BuildJacobianProfile(x, p, hash, maxWitnesses, precomputedResidual, retainReduction, counters, null, out retainedReduction);
        }

        private static MultiWitnessProfile BuildJacobianProfile(int[] x, int p, ulong hash, int maxWitnesses,
            int[]? precomputedResidual, bool retainReduction, JacobianCounters counters, MultiWitnessProfile? existing,
            out HomogeneousQuotient? quotient)
        {
            quotient = null;
            int n = x.Length / Width;
            var table = PrimeFieldSimd.GetSmallTable(p);
            byte[] modP = table.ModP;

            byte[] xModArr = ArrayPool<byte>.Shared.Rent(x.Length);
            Span<byte> xMod = xModArr.AsSpan(0, x.Length);
            for (int i = 0; i < x.Length; i++)
                xMod[i] = (byte)Mod(x[i], p);

            int[] pivOffArr = ArrayPool<int>.Shared.Rent(4096);
            int[] pivLenArr = ArrayPool<int>.Shared.Rent(4096);
            byte[] rowTouchedArr = ArrayPool<byte>.Shared.Rent(4096);
            byte[] workArr = ArrayPool<byte>.Shared.Rent(4096);
            ushort[] sparseArena = ArrayPool<ushort>.Shared.Rent(65536);
            byte[] denseArena = ArrayPool<byte>.Shared.Rent(1 << 20);
            int sPos = 0, dPos = 0;

            Span<int> pivOff = pivOffArr.AsSpan(0, 4096);
            Span<int> pivLen = pivLenArr.AsSpan(0, 4096);
            Span<byte> rowTouched = rowTouchedArr.AsSpan(0, 4096);
            Span<byte> work = workArr.AsSpan(0, 4096);

            int rkJ = BuildHybridJacobianBasis(
                xMod, n, p, table, default, pivOff, pivLen, rowTouched, work,
                ref sparseArena, ref sPos, ref denseArena, ref dPos);

            ArrayPool<byte>.Shared.Return(xModArr);

            int[] res = precomputedResidual ?? FieldResidual(x, p);
            int rMin = 4096, rMax = -1;
            for (int u = 0; u < 4096; u++)
            {
                int rv = Mod(res[u], p);
                if (rv != 0)
                {
                    work[u] = (byte)rv;
                    if (u < rMin)
                        rMin = u;
                    rMax = u;
                }
            }
            if (rMin > rMax)
            {
                ArrayPool<byte>.Shared.Return(denseArena);
                ArrayPool<ushort>.Shared.Return(sparseArena);
                ArrayPool<byte>.Shared.Return(workArr);
                ArrayPool<byte>.Shared.Return(rowTouchedArr);
                ArrayPool<int>.Shared.Return(pivLenArr);
                ArrayPool<int>.Shared.Return(pivOffArr);
                return new(hash, p, rkJ, 0, 0, []);
            }

            // Reduce T_4 - P(x) across ALL pivot rows of J(x) to extract the complete normal-bundle
            // obstruction vector R_perp in F_p^{4096} / im(J(x)) without halting at the first pivot gap.
            var normalPivots = new List<(int Cell, byte Val, bool IsZeroRow)>(32);
            for (int cur = rMin; cur <= rMax; cur++)
            {
                byte f = work[cur];
                if (f == 0)
                    continue;
                int plen = pivLen[cur];
                if (plen == 0)
                {
                    normalPivots.Add((cur, f, rowTouched[cur] == 0));
                    continue;
                }
                int mult = p - f;
                int off = pivOff[cur];
                if (plen > 0)
                {
                    int vecStart = cur & ~63;
                    PrimeFieldSimd.RowAddMulModSmall64(work.Slice(vecStart, plen), denseArena.AsSpan(off, plen), mult, table);
                    int lastCol = vecStart + plen - 1;
                    if (lastCol > rMax)
                        rMax = lastCol;
                }
                else
                {
                    int count = -plen;
                    work[cur] = 0;
                    for (int rIdx = 1; rIdx < count; rIdx++)
                    {
                        ushort pk = sparseArena[off + rIdx];
                        int colCell = pk >> 4;
                        work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                    }
                    int lastCol = sparseArena[off + count - 1] >> 4;
                    if (lastCol > rMax)
                        rMax = lastCol;
                }
            }

            int normalWeight = normalPivots.Count;
            if (normalWeight == 0)
            {
                ArrayPool<byte>.Shared.Return(denseArena);
                ArrayPool<ushort>.Shared.Return(sparseArena);
                ArrayPool<byte>.Shared.Return(workArr);
                ArrayPool<byte>.Shared.Return(rowTouchedArr);
                ArrayPool<int>.Shared.Return(pivLenArr);
                ArrayPool<int>.Shared.Return(pivOffArr);
                return new(hash, p, rkJ, 0, 0, []);
            }

            var sparseSpan = sparseArena.AsSpan(0, sPos);
            var denseSpan = denseArena.AsSpan(0, dPos);
            // Rebuilding an evicted or deferred reduction only needs elimination, not back-substitution.
            var profile = existing ?? ExtractJacobianWitnesses(hash, p, rkJ, maxWitnesses, table, normalPivots,
                pivOff, pivLen, rowTouched, sparseSpan, denseSpan);
            int bytes = (pivOff.Length + pivLen.Length) * sizeof(int) + sPos * sizeof(ushort) + dPos + work.Length;
            if (retainReduction)
            {
                var rows = new JacobianPivotRows(
                    pivOff.ToArray(), pivLen.ToArray(), sparseSpan.ToArray(), denseSpan.ToArray());
                quotient = new HomogeneousQuotient(p, rows, work.ToArray());
                profile.Reduction!.SetTarget(quotient);
                Interlocked.Add(ref counters.CopiedBytes, bytes);
            }
            else
            {
                Interlocked.Add(ref counters.DeferredBytes, bytes);
            }

            ArrayPool<byte>.Shared.Return(denseArena);
            ArrayPool<ushort>.Shared.Return(sparseArena);
            ArrayPool<byte>.Shared.Return(workArr);
            ArrayPool<byte>.Shared.Return(rowTouchedArr);
            ArrayPool<int>.Shared.Return(pivLenArr);
            ArrayPool<int>.Shared.Return(pivOffArr);
            return profile;
        }

        private static MultiWitnessProfile ExtractJacobianWitnesses(ulong hash, int p, int rkJ, int maxWitnesses,
            PrimeFieldSimd.SmallModTable table, List<(int Cell, byte Val, bool IsZeroRow)> normalPivots,
            ReadOnlySpan<int> pivOff, ReadOnlySpan<int> pivLen, ReadOnlySpan<byte> rowTouched,
            ReadOnlySpan<ushort> sparseSpan, ReadOnlySpan<byte> denseSpan)
        {
            byte[] inv = table.Inv;
            int normalWeight = normalPivots.Count;
            // Order normal pivots so weight-1 zero-Jacobian-row (invisible) obstructions come first,
            // followed by low-index normal pivots (which have the fewest preceding pivot rows and sparsest back-substitutions).
            normalPivots.Sort((a, b) =>
            {
                int cmp = b.IsZeroRow.CompareTo(a.IsZeroRow);
                return cmp != 0 ? cmp : a.Cell.CompareTo(b.Cell);
            });

            int invCount = 0;
            for (int i = 0; i < normalPivots.Count; i++)
                if (normalPivots[i].IsZeroRow)
                    invCount++;

            int extractCap = Math.Min(normalWeight, Math.Max(maxWitnesses, Math.Min(normalWeight, invCount + 16)));
            int backSubPool = Math.Min(normalWeight, Math.Max(extractCap, Math.Min(40, extractCap + 12)));
            var builtList = new List<(int WeightLen, int Order, (int Cell, int Weight)[] Vec)>(backSubPool);
            byte[] wVecArr = ArrayPool<byte>.Shared.Rent(4096);
            Span<byte> wVec = wVecArr.AsSpan(0, 4096);
            for (int idx = 0; idx < backSubPool; idx++)
            {
                var (uCell, uVal, isZeroRow) = normalPivots[idx];
                if (isZeroRow)
                {
                    builtList.Add((1, idx, [(uCell, (int)inv[uVal])]));
                    continue;
                }
                var witness = BackSubstituteHybridWitness(uCell, inv[uVal], p, table, pivOff, pivLen, sparseSpan, denseSpan, wVec);
                builtList.Add((witness.Length, idx, witness));
            }

            builtList.Sort((a, b) =>
            {
                int cmp = a.WeightLen.CompareTo(b.WeightLen);
                return cmp != 0 ? cmp : a.Order.CompareTo(b.Order);
            });

            int take = Math.Min(maxWitnesses, builtList.Count);
            var outWitnesses = new (int Cell, int Weight)[take][];
            for (int i = 0; i < take; i++)
                outWitnesses[i] = builtList[i].Vec;

            // Also extract up to 24 sparse homogeneous cokernel guards u in ker(J(x)^T) \cap R_0^\perp
            // (non-pivot cells u in B^c \ supp(r_elim)), prioritizing target monomials and zero-Jacobian-row
            // cells so multi-product quadratic updates avoid exciting new cokernel obstructions in K_0.
            byte[] isInhomArr = ArrayPool<byte>.Shared.Rent(4096);
            Span<byte> isInhomNormal = isInhomArr.AsSpan(0, 4096);
            isInhomNormal.Clear();
            for (int i = 0; i < normalPivots.Count; i++)
                isInhomNormal[normalPivots[i].Cell] = 1;

            var homCandidates = new List<(int Tier, int Cell)>(36);
            int tier0Cnt = 0, tier1Cnt = 0, tier2Cnt = 0;
            for (int u = 0; u < 4096; u++)
            {
                if (pivLen[u] != 0 || isInhomNormal[u] != 0)
                    continue;
                int u0 = u >> 8, u1 = (u >> 4) & 15, u2 = u & 15;
                bool isTgt = (u0 & 3) == ((u1 >> 2) & 3) && (u1 & 3) == ((u2 >> 2) & 3) && (u2 & 3) == ((u0 >> 2) & 3);
                if (isTgt && tier0Cnt < 12)
                {
                    homCandidates.Add((0, u));
                    tier0Cnt++;
                }
                else if (rowTouched[u] == 0 && tier1Cnt < 10)
                {
                    homCandidates.Add((1, u));
                    tier1Cnt++;
                }
                else if (rowTouched[u] != 0 && tier2Cnt < 18)
                {
                    homCandidates.Add((2, u));
                    tier2Cnt++;
                }
                if (tier0Cnt >= 12 && tier1Cnt >= 10 && tier2Cnt >= 18)
                    break;
            }
            ArrayPool<byte>.Shared.Return(isInhomArr);

            var homList = new List<(int Tier, int WeightLen, int Order, (int Cell, int Weight)[] Vec)>(homCandidates.Count);
            for (int idx = 0; idx < homCandidates.Count; idx++)
            {
                var (tier, uCell) = homCandidates[idx];
                if (rowTouched[uCell] == 0)
                {
                    homList.Add((tier, 1, idx, [(uCell, 1)]));
                    continue;
                }
                var guard = BackSubstituteHybridWitness(uCell, 1, p, table, pivOff, pivLen, sparseSpan, denseSpan, wVec);
                homList.Add((tier, guard.Length, idx, guard));
            }
            ArrayPool<byte>.Shared.Return(wVecArr);

            homList.Sort((a, b) =>
            {
                int cmp = a.WeightLen.CompareTo(b.WeightLen);
                if (cmp != 0)
                    return cmp;
                cmp = a.Tier.CompareTo(b.Tier);
                return cmp != 0 ? cmp : a.Order.CompareTo(b.Order);
            });
            int takeHom = Math.Min(24, homList.Count);
            var outHomogeneous = new (int Cell, int Weight)[takeHom][];
            for (int i = 0; i < takeHom; i++)
                outHomogeneous[i] = homList[i].Vec;

            return new(hash, p, rkJ, normalWeight, invCount, outWitnesses, outHomogeneous);
        }
    }
}
