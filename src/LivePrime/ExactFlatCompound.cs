using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Deterministic drop-set and repair-window rank lower bounds computed directly on the
        // concise Tucker core C_S in F_p^{d_0 x d_1 x d_2} whenever Kruskal's spectral pencil
        // cannot decide G_S (fewer than two mode spans reach k*, k* < k up to k <= 27, or an
        // uncertified singular pencil without a shrunk subspace):
        //   1. Rank-one slice substitution peeling (Alexeev-Forbes-Tsimerman / Blaser): a rank-one
        //      mode-a slice S_{i_0} = v_0 (x) w_0 != 0 reduces rank(C_S) <= k to rank <= k - 1 on
        //      both the mode-b quotient by span{v_0} and the mode-c quotient by span{w_0}.
        //   2. Polarized compound-2 Cauchy-Binet flattening Phi^{(a)} : Sym^2((F_p^{d_a})^*) ->
        //      Lambda^2(F_p^{d_b}) (x) Lambda^2(F_p^{d_c}), where compound_2(v_r w_r^T) == 0 kills
        //      all diagonal terms r == s so rank(Phi^{(a)}(C_S)) <= C(rank(C_S), 2) <= C(k, 2).
        //      Effective whenever C(d_a + 1, 2) > C(k, 2) (including every single-k* set d_a == k).
        //   3. Multi-order Koszul / Landsberg-Ottaviani exterior flattenings on the Tucker core:
        //      K_q^{(a)} : Lambda^q(F_p^{2q+1}) (x) (F_p^{d_b})^* -> Lambda^{q+1}(F_p^{2q+1}) (x) F_p^{d_c}
        //      for (q, 2q+1) in {(1, 3), (2, 5), (3, 7)} with per-term rank C(2q, q) in {2, 6, 20},
        //      certifying rank(C_S) > k up to ceil(35 * 16 / 20) - 1 = 27.

        internal static long FlatExactCompound, FlatExactCompound2, FlatExactKoszul3, FlatExactKoszul5, FlatExactKoszul7, FlatExactSubstituted;

        private readonly record struct ExteriorBlock(int RowIdx, int SliceIdx, int ColIdx, bool Neg);

        private static readonly ExteriorBlock[] CoreExterior3Blocks = BuildCoreExteriorBlocks(3, 1);
        private static readonly ExteriorBlock[] CoreExterior5Blocks = BuildCoreExteriorBlocks(5, 2);
        private static readonly ExteriorBlock[] CoreExterior7Blocks = BuildCoreExteriorBlocks(7, 3);

        private static ExteriorBlock[] BuildCoreExteriorBlocks(int m, int q)
        {
            int[] dom = Enumerable.Range(0, 1 << m).Where(mask => BitOperations.PopCount((uint)mask) == q).ToArray();
            int[] cod = Enumerable.Range(0, 1 << m).Where(mask => BitOperations.PopCount((uint)mask) == q + 1).ToArray();
            var list = new List<ExteriorBlock>(dom.Length * (m - q));
            for (int col = 0; col < dom.Length; col++)
            {
                int mask = dom[col];
                for (int s = 0; s < m; s++)
                {
                    if ((mask & (1 << s)) != 0)
                        continue;
                    int row = Array.IndexOf(cod, mask | (1 << s));
                    bool neg = (BitOperations.PopCount((uint)(mask & ((1 << s) - 1))) & 1) != 0;
                    list.Add(new(row, s, col, neg));
                }
            }
            return [.. list];
        }

        internal static bool FlatCertifyCoreCompoundDead(int[] core, int d0, int d1, int d2, int p, int k, int seed)
        {
            if (k <= 0)
                return core.AsSpan().ContainsAnyExcept(0);
            if (d0 > k || d1 > k || d2 > k)
                return true;
            if (d0 == 0 || d1 == 0 || d2 == 0)
                return false;

            var rng = new Random(seed ^ 0x6a09e667);
            if (FlatCertifyCoreCompoundDeadRec(core, d0, d1, d2, p, k, rng, peelsRemaining: 3, out int method))
            {
                Interlocked.Increment(ref FlatExactCompound);
                switch (method)
                {
                    case 1:
                        Interlocked.Increment(ref FlatExactSubstituted);
                        break;
                    case 2:
                        Interlocked.Increment(ref FlatExactCompound2);
                        break;
                    case 3:
                        Interlocked.Increment(ref FlatExactKoszul3);
                        break;
                    case 5:
                        Interlocked.Increment(ref FlatExactKoszul5);
                        break;
                    case 7:
                        Interlocked.Increment(ref FlatExactKoszul7);
                        break;
                }
                return true;
            }
            return false;
        }

        private static bool FlatCertifyCoreCompoundDeadRec(int[] core, int d0, int d1, int d2, int p, int k,
            Random rng, int peelsRemaining, out int method)
        {
            method = 0;
            if (k <= 0)
            {
                if (core.AsSpan().ContainsAnyExcept(0))
                {
                    method = 1;
                    return true;
                }
                return false;
            }
            if (d0 > k || d1 > k || d2 > k)
            {
                method = 1;
                return true;
            }
            if (d0 == 0 || d1 == 0 || d2 == 0)
                return false;

            if (FlatTryPolarizedCompound2Cut(core, d0, d1, d2, p, k))
            {
                method = 2;
                return true;
            }
            if (FlatTryExteriorCoreCut(core, d0, d1, d2, p, k, 3, 2, CoreExterior3Blocks, 3, trials: 3, rng))
            {
                method = 3;
                return true;
            }
            if (FlatTryExteriorCoreCut(core, d0, d1, d2, p, k, 5, 6, CoreExterior5Blocks, 10, trials: 2, rng))
            {
                method = 5;
                return true;
            }
            if (FlatTryExteriorCoreCut(core, d0, d1, d2, p, k, 7, 20, CoreExterior7Blocks, 35, trials: 2, rng))
            {
                method = 7;
                return true;
            }
            if (peelsRemaining > 0 && FlatTryPeelCoreRankOneSlice(core, d0, d1, d2, p, k, rng, peelsRemaining))
            {
                method = 1;
                return true;
            }
            return false;
        }

        private static int CoreAt(int[] core, int d1, int d2, int axis, int i, int j, int l) => axis switch
        {
            0 => core[(i * d1 + j) * d2 + l],
            1 => core[(l * d1 + i) * d2 + j],
            _ => core[(j * d1 + l) * d2 + i],
        };

        // Substitution lemma on the Tucker core: if mode-a slice i0 is a nonzero rank-one matrix
        // S_{i0} = v0 (x) w0, quotienting mode b by span{v0} or mode c by span{w0} must leave rank <= k - 1.
        private static bool FlatTryPeelCoreRankOneSlice(int[] core, int d0, int d1, int d2, int p, int k,
            Random rng, int peelsRemaining)
        {
            if (k < 2)
                return false;
            int[] dims = [d0, d1, d2];
            Span<int> v0 = stackalloc int[16];
            Span<int> w0 = stackalloc int[16];

            for (int a = 0; a < 3; a++)
            {
                int da = dims[a], db = dims[(a + 1) % 3], dc = dims[(a + 2) % 3];
                if (db < 2 || dc < 2)
                    continue;
                for (int i0 = 0; i0 < da; i0++)
                {
                    int pivJ = -1, pivL = -1, pivVal = 0;
                    for (int j = 0; j < db && pivJ < 0; j++)
                        for (int l = 0; l < dc; l++)
                        {
                            int val = CoreAt(core, d1, d2, a, i0, j, l);
                            if (val != 0)
                            {
                                pivJ = j;
                                pivL = l;
                                pivVal = val;
                                break;
                            }
                        }
                    if (pivJ < 0)
                        continue;

                    int invPiv = Reciprocal(pivVal, p);
                    for (int j = 0; j < db; j++)
                        v0[j] = CoreAt(core, d1, d2, a, i0, j, pivL);
                    for (int l = 0; l < dc; l++)
                        w0[l] = (int)((long)CoreAt(core, d1, d2, a, i0, pivJ, l) * invPiv % p);

                    bool rankOne = true;
                    for (int j = 0; j < db && rankOne; j++)
                        for (int l = 0; l < dc; l++)
                            if ((int)((long)v0[j] * w0[l] % p) != CoreAt(core, d1, d2, a, i0, j, l))
                            {
                                rankOne = false;
                                break;
                            }
                    if (!rankOne)
                        continue;

                    int bMode = (a + 1) % 3, cMode = (a + 2) % 3;
                    if (FlatQuotientCoreAndTest(core, d0, d1, d2, p, k - 1, bMode, v0[..db], pivJ, rng, peelsRemaining - 1) ||
                        FlatQuotientCoreAndTest(core, d0, d1, d2, p, k - 1, cMode, w0[..dc], pivL, rng, peelsRemaining - 1))
                    {
                        return true;
                    }
                    return false;
                }
            }
            return false;
        }

        private static bool FlatQuotientCoreAndTest(int[] core, int d0, int d1, int d2, int p, int kNext,
            int qMode, ReadOnlySpan<int> vec, int pivCoord, Random rng, int peelsRemaining)
        {
            int[] dims = [d0, d1, d2];
            int dq = dims[qMode];
            if (dq <= 1)
                return false;
            int invPiv = Reciprocal(vec[pivCoord], p);
            Span<int> lambda = stackalloc int[16];
            for (int c = 0; c < dq; c++)
                lambda[c] = (int)((long)vec[c] * invPiv % p);

            int[] qDims = [d0, d1, d2];
            qDims[qMode] = dq - 1;
            int n0 = qDims[0], n1 = qDims[1], n2 = qDims[2];
            int[] quot = new int[n0 * n1 * n2];

            for (int i0 = 0, o0 = 0; i0 < d0; i0++)
            {
                if (qMode == 0 && i0 == pivCoord)
                    continue;
                for (int i1 = 0, o1 = 0; i1 < d1; i1++)
                {
                    if (qMode == 1 && i1 == pivCoord)
                        continue;
                    for (int i2 = 0, o2 = 0; i2 < d2; i2++)
                    {
                        if (qMode == 2 && i2 == pivCoord)
                            continue;
                        int baseVal = core[(i0 * d1 + i1) * d2 + i2];
                        int pivVal = qMode switch
                        {
                            0 => core[(pivCoord * d1 + i1) * d2 + i2],
                            1 => core[(i0 * d1 + pivCoord) * d2 + i2],
                            _ => core[(i0 * d1 + i1) * d2 + pivCoord],
                        };
                        int coord = qMode == 0 ? i0 : (qMode == 1 ? i1 : i2);
                        int diff = (int)(((long)baseVal - (long)lambda[coord] * pivVal) % p);
                        quot[(o0 * n1 + o1) * n2 + o2] = diff < 0 ? diff + p : diff;
                        o2++;
                    }
                    o1++;
                }
                o0++;
            }

            // Re-compress quot to its concise Tucker core before recursing (direct F_p RREF without O(p^2) field tables)
            int[][] pivCols = new int[3][];
            int[] cDims = new int[3];
            Span<int> pivots = stackalloc int[16];
            int[] curDims = [n0, n1, n2];
            for (int a = 0; a < 3; a++)
            {
                int da = curDims[a], db = curDims[(a + 1) % 3], dc = curDims[(a + 2) % 3];
                int rows = db * dc;
                int[] span = new int[rows * da];
                for (int jb = 0; jb < db; jb++)
                    for (int lc = 0; lc < dc; lc++)
                        for (int ia = 0; ia < da; ia++)
                            span[(jb * dc + lc) * da + ia] = CoreAt(quot, n1, n2, a, ia, jb, lc);
                cDims[a] = FlatPrimeRref(span, rows, da, p, pivots);
                if (cDims[a] > kNext)
                    return true;
                if (cDims[a] == 0)
                    return false;
                pivCols[a] = pivots[..cDims[a]].ToArray();
            }

            int[] nextCore = new int[cDims[0] * cDims[1] * cDims[2]];
            for (int i = 0; i < cDims[0]; i++)
                for (int j = 0; j < cDims[1]; j++)
                    for (int l = 0; l < cDims[2]; l++)
                        nextCore[(i * cDims[1] + j) * cDims[2] + l] = quot[(pivCols[0][i] * n1 + pivCols[1][j]) * n2 + pivCols[2][l]];

            return FlatCertifyCoreCompoundDeadRec(nextCore, cDims[0], cDims[1], cDims[2], p, kNext, rng, peelsRemaining, out _);
        }

        // Polarized Compound-2 Cauchy-Binet flattening:
        // Phi^{(a)}_{i <= i'}[(j1 < j2), (l1 < l2)] maps Sym^2((F_p^{d_a})^*) -> Lambda^2(F_p^{d_b}) (x) Lambda^2(F_p^{d_c}).
        // Because compound_2(v_r w_r^T) == 0 identically, every term r == s vanishes, bounding the rank by C(k, 2).
        internal static bool FlatTryPolarizedCompound2Cut(int[] core, int d0, int d1, int d2, int p, int k)
        {
            if (k < 2)
                return false;
            int rankLimit = k * (k - 1) / 2;
            int[]? inv = PrimeFieldSimd.TryGetInverseTable(p);

            for (int a = 0; a < 3; a++)
            {
                int da = a == 0 ? d0 : (a == 1 ? d1 : d2);
                int dbFull = a == 0 ? d1 : (a == 1 ? d2 : d0);
                int dcFull = a == 0 ? d2 : (a == 1 ? d0 : d1);
                int symRows = da * (da + 1) / 2;
                if (symRows <= rankLimit || dbFull < 2 || dcFull < 2)
                    continue;
                int db = Math.Min(dbFull, 9), dc = Math.Min(dcFull, 9);
                int nb = db * (db - 1) / 2, nc = dc * (dc - 1) / 2;
                int cols = nb * nc;
                if (cols <= rankLimit)
                    continue;

                // Materialize the truncated da x db x dc axis view once to eliminate CoreAt switch in the 5-deep inner loop.
                int viewLen = da * db * dc;
                int[] viewArr = ArrayPool<int>.Shared.Rent(viewLen);
                var view = viewArr.AsSpan(0, viewLen);
                for (int i = 0; i < da; i++)
                    for (int j = 0; j < db; j++)
                    {
                        int dstBase = (i * db + j) * dc;
                        for (int l = 0; l < dc; l++)
                        {
                            int v = CoreAt(core, d1, d2, a, i, j, l);
                            view[dstBase + l] = (uint)v < (uint)p ? v : Mod(v, p);
                        }
                    }

                bool exceeded;
                if (PrimeFieldSimd.IsSmallPrime(p))
                {
                    int stride = (cols + 31) & ~31;
                    if (stride - cols < 8)
                        stride += 32;
                    ushort[] mat = ArrayPool<ushort>.Shared.Rent(symRows * stride);
                    var tbl = PrimeFieldSimd.GetSmallTable(p);
                    var span = mat.AsSpan(0, symRows * stride);
                    if (Vector128.IsHardwareAccelerated)
                    {
                        // Padded da x db x 16 ushort view lets Vector128<ushort> evaluate all l2 = l1+1..dc-1 in one op.
                        int vLen = da * db * 16;
                        ushort[] vArr = ArrayPool<ushort>.Shared.Rent(vLen);
                        var vSpan = vArr.AsSpan(0, vLen);
                        vSpan.Clear();
                        for (int i = 0; i < da; i++)
                            for (int j = 0; j < db; j++)
                            {
                                int srcBase = (i * db + j) * dc;
                                int dstBase = (i * db + j) << 4;
                                for (int l = 0; l < dc; l++)
                                    vSpan[dstBase + l] = (ushort)view[srcBase + l];
                            }
                        var vP = tbl.ModUShort128;
                        var vMe = tbl.MagicExact128;
                        var vPSq = Vector128.Create((ushort)(p * p));
                        var vPSq2 = Vector128.Create((ushort)(2 * p * p));
                        int row = 0;
                        for (int i = 0; i < da; i++)
                        {
                            int iBase = (i * db) << 4;
                            for (int ip = i; ip < da; ip++)
                            {
                                int rowOff = row * stride;
                                int colB = 0;
                                if (i == ip)
                                {
                                    for (int j1 = 0; j1 < db; j1++)
                                    {
                                        int r1 = iBase + (j1 << 4);
                                        for (int j2 = j1 + 1; j2 < db; j2++)
                                        {
                                            int r2 = iBase + (j2 << 4);
                                            int colBase = rowOff + colB * nc;
                                            int colC = 0;
                                            for (int l1 = 0; l1 < dc - 1; l1++)
                                            {
                                                var vA11 = Vector128.Create(vSpan[r1 + l1]);
                                                var vA21 = Vector128.Create(vSpan[r2 + l1]);
                                                var vR2 = Vector128.Create<ushort>(vSpan.Slice(r2 + l1 + 1, 8));
                                                var vR1 = Vector128.Create<ushort>(vSpan.Slice(r1 + l1 + 1, 8));
                                                var raw = vA11 * vR2 + vPSq - vA21 * vR1;
                                                (raw - PrimeFieldSimd.MultiplyHighUInt16(raw, vMe) * vP).CopyTo(span.Slice(colBase + colC, 8));
                                                colC += dc - 1 - l1;
                                            }
                                            colB++;
                                        }
                                    }
                                }
                                else
                                {
                                    int ipBase = (ip * db) << 4;
                                    for (int j1 = 0; j1 < db; j1++)
                                    {
                                        int r1 = iBase + (j1 << 4), q1 = ipBase + (j1 << 4);
                                        for (int j2 = j1 + 1; j2 < db; j2++)
                                        {
                                            int r2 = iBase + (j2 << 4), q2 = ipBase + (j2 << 4);
                                            int colBase = rowOff + colB * nc;
                                            int colC = 0;
                                            for (int l1 = 0; l1 < dc - 1; l1++)
                                            {
                                                var vA11 = Vector128.Create(vSpan[r1 + l1]);
                                                var vA21 = Vector128.Create(vSpan[r2 + l1]);
                                                var vB11 = Vector128.Create(vSpan[q1 + l1]);
                                                var vB21 = Vector128.Create(vSpan[q2 + l1]);
                                                var vQ2 = Vector128.Create<ushort>(vSpan.Slice(q2 + l1 + 1, 8));
                                                var vR2 = Vector128.Create<ushort>(vSpan.Slice(r2 + l1 + 1, 8));
                                                var vR1 = Vector128.Create<ushort>(vSpan.Slice(r1 + l1 + 1, 8));
                                                var vQ1 = Vector128.Create<ushort>(vSpan.Slice(q1 + l1 + 1, 8));
                                                var raw = vA11 * vQ2 + vB11 * vR2 + vPSq2 - vB21 * vR1 - vA21 * vQ1;
                                                (raw - PrimeFieldSimd.MultiplyHighUInt16(raw, vMe) * vP).CopyTo(span.Slice(colBase + colC, 8));
                                                colC += dc - 1 - l1;
                                            }
                                            colB++;
                                        }
                                    }
                                }
                                row++;
                            }
                        }
                        ArrayPool<ushort>.Shared.Return(vArr);
                    }
                    else
                    {
                        byte[] mulMod = tbl.MulMod;
                        byte[] modP = tbl.ModP;
                        int p2 = p << 1;
                        int row = 0;
                        for (int i = 0; i < da; i++)
                        {
                            int iBase = i * db * dc;
                            for (int ip = i; ip < da; ip++)
                            {
                                int rowOff = row * stride;
                                int colB = 0;
                                if (i == ip)
                                {
                                    for (int j1 = 0; j1 < db; j1++)
                                    {
                                        int r1 = iBase + j1 * dc;
                                        for (int j2 = j1 + 1; j2 < db; j2++)
                                        {
                                            int r2 = iBase + j2 * dc;
                                            int colBase = rowOff + colB * nc;
                                            int colC = 0;
                                            for (int l1 = 0; l1 < dc; l1++)
                                            {
                                                int a11 = view[r1 + l1] << 4;
                                                int a21 = view[r2 + l1] << 4;
                                                for (int l2 = l1 + 1; l2 < dc; l2++)
                                                {
                                                    int det = mulMod[a11 | view[r2 + l2]] + p - mulMod[a21 | view[r1 + l2]];
                                                    span[colBase + colC++] = modP[det];
                                                }
                                            }
                                            colB++;
                                        }
                                    }
                                }
                                else
                                {
                                    int ipBase = ip * db * dc;
                                    for (int j1 = 0; j1 < db; j1++)
                                    {
                                        int r1 = iBase + j1 * dc, q1 = ipBase + j1 * dc;
                                        for (int j2 = j1 + 1; j2 < db; j2++)
                                        {
                                            int r2 = iBase + j2 * dc, q2 = ipBase + j2 * dc;
                                            int colBase = rowOff + colB * nc;
                                            int colC = 0;
                                            for (int l1 = 0; l1 < dc; l1++)
                                            {
                                                int a11 = view[r1 + l1] << 4;
                                                int a21 = view[r2 + l1] << 4;
                                                int b11 = view[q1 + l1] << 4;
                                                int b21 = view[q2 + l1] << 4;
                                                for (int l2 = l1 + 1; l2 < dc; l2++)
                                                {
                                                    int det = mulMod[a11 | view[q2 + l2]] + mulMod[b11 | view[r2 + l2]] + p2
                                                        - mulMod[b21 | view[r1 + l2]] - mulMod[a21 | view[q1 + l2]];
                                                    span[colBase + colC++] = modP[det];
                                                }
                                            }
                                            colB++;
                                        }
                                    }
                                }
                                row++;
                            }
                        }
                    }
                    exceeded = PrimeFieldSimd.ExceedsRankUShort(span, symRows, cols, stride, p, rankLimit);
                    ArrayPool<ushort>.Shared.Return(mat);
                }
                else if (p <= PrimeFieldSimd.MaxCachedInverseModulus && inv is not null)
                {
                    int stride = (cols + 15) & ~15;
                    uint[] mat = ArrayPool<uint>.Shared.Rent(symRows * stride);
                    uint up = (uint)p;
                    ulong um = (1UL << 32) / up;
                    uint pSq = up * up;
                    uint pSq2 = pSq << 1;
                    var span = mat.AsSpan(0, symRows * stride);
                    int row = 0;
                    for (int i = 0; i < da; i++)
                    {
                        int iBase = i * db * dc;
                        for (int ip = i; ip < da; ip++)
                        {
                            int rowOff = row * stride;
                            int colB = 0;
                            if (i == ip)
                            {
                                for (int j1 = 0; j1 < db; j1++)
                                {
                                    int r1 = iBase + j1 * dc;
                                    for (int j2 = j1 + 1; j2 < db; j2++)
                                    {
                                        int r2 = iBase + j2 * dc;
                                        int colBase = rowOff + colB * nc;
                                        int colC = 0;
                                        for (int l1 = 0; l1 < dc; l1++)
                                        {
                                            uint a11 = (uint)view[r1 + l1];
                                            uint a21 = (uint)view[r2 + l1];
                                            for (int l2 = l1 + 1; l2 < dc; l2++)
                                            {
                                                uint raw = a11 * (uint)view[r2 + l2] + pSq - (uint)view[r1 + l2] * a21;
                                                uint rem = raw - (uint)(((ulong)raw * um) >> 32) * up;
                                                span[colBase + colC++] = rem >= up ? rem - up : rem;
                                            }
                                        }
                                        colB++;
                                    }
                                }
                            }
                            else
                            {
                                int ipBase = ip * db * dc;
                                for (int j1 = 0; j1 < db; j1++)
                                {
                                    int r1 = iBase + j1 * dc, q1 = ipBase + j1 * dc;
                                    for (int j2 = j1 + 1; j2 < db; j2++)
                                    {
                                        int r2 = iBase + j2 * dc, q2 = ipBase + j2 * dc;
                                        int colBase = rowOff + colB * nc;
                                        int colC = 0;
                                        for (int l1 = 0; l1 < dc; l1++)
                                        {
                                            uint a11 = (uint)view[r1 + l1];
                                            uint a21 = (uint)view[r2 + l1];
                                            uint b11 = (uint)view[q1 + l1];
                                            uint b21 = (uint)view[q2 + l1];
                                            for (int l2 = l1 + 1; l2 < dc; l2++)
                                            {
                                                uint raw = a11 * (uint)view[q2 + l2] + b11 * (uint)view[r2 + l2] + pSq2
                                                    - (uint)view[r1 + l2] * b21 - (uint)view[q1 + l2] * a21;
                                                uint rem = raw - (uint)(((ulong)raw * um) >> 32) * up;
                                                span[colBase + colC++] = rem >= up ? rem - up : rem;
                                            }
                                        }
                                        colB++;
                                    }
                                }
                            }
                            row++;
                        }
                    }
                    exceeded = PrimeFieldSimd.ExceedsRankUInt32(span, symRows, cols, stride, p, rankLimit, inv);
                    ArrayPool<uint>.Shared.Return(mat);
                }
                else
                {
                    ulong[] mat = ArrayPool<ulong>.Shared.Rent(symRows * cols);
                    var span = mat.AsSpan(0, symRows * cols);
                    int row = 0;
                    for (int i = 0; i < da; i++)
                    {
                        int iBase = i * db * dc;
                        for (int ip = i; ip < da; ip++)
                        {
                            int ipBase = ip * db * dc;
                            int rowOff = row * cols;
                            int colB = 0;
                            for (int j1 = 0; j1 < db; j1++)
                            {
                                int r1 = iBase + j1 * dc, q1 = ipBase + j1 * dc;
                                for (int j2 = j1 + 1; j2 < db; j2++)
                                {
                                    int r2 = iBase + j2 * dc, q2 = ipBase + j2 * dc;
                                    int colBase = rowOff + colB * nc;
                                    int colC = 0;
                                    for (int l1 = 0; l1 < dc; l1++)
                                    {
                                        long a11 = view[r1 + l1];
                                        long a21 = view[r2 + l1];
                                        if (i == ip)
                                        {
                                            for (int l2 = l1 + 1; l2 < dc; l2++)
                                            {
                                                long det = (a11 * view[r2 + l2] - (long)view[r1 + l2] * a21) % p;
                                                span[colBase + colC++] = (ulong)(det < 0 ? det + p : det);
                                            }
                                        }
                                        else
                                        {
                                            long b11 = view[q1 + l1];
                                            long b21 = view[q2 + l1];
                                            for (int l2 = l1 + 1; l2 < dc; l2++)
                                            {
                                                long det = (a11 * view[q2 + l2] - (long)view[r1 + l2] * b21
                                                    + b11 * view[r2 + l2] - (long)view[q1 + l2] * a21) % p;
                                                span[colBase + colC++] = (ulong)(det < 0 ? det + p : det);
                                            }
                                        }
                                    }
                                    colB++;
                                }
                            }
                            row++;
                        }
                    }
                    exceeded = ExceedsUlongMatrixRank(span, symRows, cols, p, rankLimit, inv);
                    ArrayPool<ulong>.Shared.Return(mat);
                }

                ArrayPool<int>.Shared.Return(viewArr);
                if (exceeded)
                    return true;
            }
            return false;
        }

        [SkipLocalsInit]
        private static bool FlatTryExteriorCoreCut(int[] core, int d0, int d1, int d2, int p, int k,
            int m, int perTermRank, ExteriorBlock[] blocks, int nBlocks, int trials, Random rng)
        {
            if (k <= 0)
                return false;
            int rankLimit = perTermRank * k;
            int s0 = Math.Min(d1, d2), s1 = Math.Min(d2, d0), s2 = Math.Min(d0, d1);
            int m0 = 0, m1 = 1, m2 = 2;
            if (s1 > s0)
            {
                (s0, s1) = (s1, s0);
                (m0, m1) = (m1, m0);
            }
            if (s2 > s1)
            {
                (s1, s2) = (s2, s1);
                (m1, m2) = (m2, m1);
            }
            if (s1 > s0)
            {
                (s0, s1) = (s1, s0);
                (m0, m1) = (m1, m0);
            }

            InlineBuf4<int> modeOrder = default;
            modeOrder[0] = m0;
            modeOrder[1] = m1;
            modeOrder[2] = m2;
            InlineBuf4<int> dims = default;
            dims[0] = d0;
            dims[1] = d1;
            dims[2] = d2;

            bool anyEligible = false;
            for (int mi = 0; mi < 3; mi++)
            {
                int a = modeOrder[mi];
                if (dims[a] >= m && nBlocks * Math.Min(dims[(a + 1) % 3], dims[(a + 2) % 3]) > rankLimit)
                {
                    anyEligible = true;
                    break;
                }
            }
            if (!anyEligible)
                return false;

            int[]? inv = PrimeFieldSimd.TryGetInverseTable(p);
            int maxDim = nBlocks * 16;
            InlineBuf16<int> permBuf = default;
            Span<int> perm = permBuf;
            InlineBuf256<int> projBuf = default;
            Span<int> proj = projBuf;
            long[] slices = ArrayPool<long>.Shared.Rent(m * 256);

            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                int maxStride = (maxDim + 31) & ~31;
                ushort[] buf = ArrayPool<ushort>.Shared.Rent(maxDim * maxStride);
                ushort[] signed = ArrayPool<ushort>.Shared.Rent(2 * m * 256);
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                bool result = false;

                for (int mi = 0; mi < 3 && !result; mi++)
                {
                    int a = modeOrder[mi];
                    int da = dims[a], db = dims[(a + 1) % 3], dc = dims[(a + 2) % 3];
                    if (da < m)
                        continue;
                    int rows = nBlocks * db, cols = nBlocks * dc;
                    if (Math.Min(rows, cols) <= rankLimit)
                        continue;
                    int stride = (cols + 31) & ~31;
                    int actualTrials = da == m ? 1 : trials;
                    int slArea = db * dc;
                    int slLen = m * slArea;

                    for (int tr = 0; tr < actualTrials; tr++)
                    {
                        FillExteriorProjection(proj, perm, m, da, p, tr, rng);
                        ProjectCoreSlices(core, d0, d1, d2, a, da, dc, m, slArea, proj, slices);

                        for (int h = 0; h < slLen; h++)
                        {
                            long s = slices[h];
                            int v = (ulong)s <= (ulong)int.MaxValue
                                ? PrimeFieldSimd.ModSmallPositive((int)s, tbl)
                                : Mod(s, p);
                            signed[h] = (ushort)v;
                            signed[slLen + h] = (ushort)(v == 0 ? 0 : p - v);
                        }

                        var mat = buf.AsSpan(0, rows * stride);
                        mat.Clear();
                        for (int bi = 0; bi < blocks.Length; bi++)
                        {
                            var blk = blocks[bi];
                            int srcBase = (blk.Neg ? slLen : 0) + blk.SliceIdx * slArea;
                            int rBase = blk.RowIdx * db, cBase = blk.ColIdx * dc;
                            for (int jb = 0; jb < db; jb++)
                                signed.AsSpan(srcBase + jb * dc, dc).CopyTo(mat.Slice((rBase + jb) * stride + cBase, dc));
                        }

                        if (PrimeFieldSimd.ExceedsRankUShort(mat, rows, cols, stride, p, rankLimit))
                        {
                            result = true;
                            break;
                        }
                    }
                }
                ArrayPool<ushort>.Shared.Return(signed);
                ArrayPool<ushort>.Shared.Return(buf);
                ArrayPool<long>.Shared.Return(slices);
                return result;
            }

            if (p <= PrimeFieldSimd.MaxCachedInverseModulus && inv is not null)
            {
                int maxStride = (maxDim + 15) & ~15;
                uint[] buf = ArrayPool<uint>.Shared.Rent(maxDim * maxStride);
                uint[] signed = ArrayPool<uint>.Shared.Rent(2 * m * 256);
                uint up = (uint)p;
                ulong um = (1UL << 32) / up;
                bool result = false;

                for (int mi = 0; mi < 3 && !result; mi++)
                {
                    int a = modeOrder[mi];
                    int da = dims[a], db = dims[(a + 1) % 3], dc = dims[(a + 2) % 3];
                    if (da < m)
                        continue;
                    int rows = nBlocks * db, cols = nBlocks * dc;
                    if (Math.Min(rows, cols) <= rankLimit)
                        continue;
                    int stride = (cols + 15) & ~15;
                    int actualTrials = da == m ? 1 : trials;
                    int slArea = db * dc;
                    int slLen = m * slArea;

                    for (int tr = 0; tr < actualTrials; tr++)
                    {
                        FillExteriorProjection(proj, perm, m, da, p, tr, rng);
                        ProjectCoreSlices(core, d0, d1, d2, a, da, dc, m, slArea, proj, slices);

                        for (int h = 0; h < slLen; h++)
                        {
                            long s = slices[h];
                            uint v;
                            if ((ulong)s <= uint.MaxValue)
                            {
                                uint raw = (uint)s;
                                v = raw - (uint)(((ulong)raw * um) >> 32) * up;
                                if (v >= up)
                                    v -= up;
                            }
                            else
                            {
                                v = (uint)Mod(s, p);
                            }
                            signed[h] = v;
                            signed[slLen + h] = v == 0 ? 0u : up - v;
                        }

                        var mat = buf.AsSpan(0, rows * stride);
                        mat.Clear();
                        for (int bi = 0; bi < blocks.Length; bi++)
                        {
                            var blk = blocks[bi];
                            int srcBase = (blk.Neg ? slLen : 0) + blk.SliceIdx * slArea;
                            int rBase = blk.RowIdx * db, cBase = blk.ColIdx * dc;
                            for (int jb = 0; jb < db; jb++)
                                signed.AsSpan(srcBase + jb * dc, dc).CopyTo(mat.Slice((rBase + jb) * stride + cBase, dc));
                        }

                        if (PrimeFieldSimd.ExceedsRankUInt32(mat, rows, cols, stride, p, rankLimit, inv))
                        {
                            result = true;
                            break;
                        }
                    }
                }
                ArrayPool<uint>.Shared.Return(signed);
                ArrayPool<uint>.Shared.Return(buf);
                ArrayPool<long>.Shared.Return(slices);
                return result;
            }

            ulong[] bufU64 = ArrayPool<ulong>.Shared.Rent(maxDim * maxDim);
            ulong[] signedU64 = ArrayPool<ulong>.Shared.Rent(2 * m * 256);
            bool resU64 = false;
            for (int mi = 0; mi < 3 && !resU64; mi++)
            {
                int a = modeOrder[mi];
                int da = dims[a], db = dims[(a + 1) % 3], dc = dims[(a + 2) % 3];
                if (da < m)
                    continue;
                int rows = nBlocks * db, cols = nBlocks * dc;
                if (Math.Min(rows, cols) <= rankLimit)
                    continue;
                int actualTrials = da == m ? 1 : trials;
                int slArea = db * dc;
                int slLen = m * slArea;

                for (int tr = 0; tr < actualTrials; tr++)
                {
                    FillExteriorProjection(proj, perm, m, da, p, tr, rng);
                    ProjectCoreSlices(core, d0, d1, d2, a, da, dc, m, slArea, proj, slices);

                    for (int h = 0; h < slLen; h++)
                    {
                        int v = (int)(slices[h] % p);
                        if (v < 0)
                            v += p;
                        signedU64[h] = (ulong)v;
                        signedU64[slLen + h] = (ulong)(v == 0 ? 0 : p - v);
                    }

                    var mat = bufU64.AsSpan(0, rows * cols);
                    mat.Clear();
                    for (int bi = 0; bi < blocks.Length; bi++)
                    {
                        var blk = blocks[bi];
                        int srcBase = (blk.Neg ? slLen : 0) + blk.SliceIdx * slArea;
                        int rBase = blk.RowIdx * db, cBase = blk.ColIdx * dc;
                        for (int jb = 0; jb < db; jb++)
                            signedU64.AsSpan(srcBase + jb * dc, dc).CopyTo(mat.Slice((rBase + jb) * cols + cBase, dc));
                    }

                    if (ExceedsUlongMatrixRank(mat, rows, cols, p, rankLimit, inv))
                    {
                        resU64 = true;
                        break;
                    }
                }
            }
            ArrayPool<ulong>.Shared.Return(signedU64);
            ArrayPool<ulong>.Shared.Return(bufU64);
            ArrayPool<long>.Shared.Return(slices);
            return resU64;
        }

        private static void FillExteriorProjection(Span<int> proj, Span<int> perm, int m, int da, int p, int tr, Random rng)
        {
            proj[..(m * da)].Clear();
            if (da == m)
            {
                for (int s = 0; s < m; s++)
                    proj[s * da + s] = 1;
                return;
            }
            for (int i = 0; i < da; i++)
                perm[i] = i;
            if (tr > 0)
                rng.Shuffle(perm[..da]);
            for (int s = 0; s < m; s++)
            {
                proj[s * da + perm[s]] = 1;
                for (int rem = m; rem < da; rem++)
                    proj[s * da + perm[rem]] = rng.Next(p);
            }
        }

        private static void ProjectCoreSlices(int[] core, int d0, int d1, int d2, int a, int da, int dc,
            int m, int slArea, ReadOnlySpan<int> proj, long[] slices)
        {
            Array.Clear(slices, 0, m * slArea);
            for (int i0 = 0; i0 < d0; i0++)
            {
                for (int i1 = 0; i1 < d1; i1++)
                {
                    int base01 = (i0 * d1 + i1) * d2;
                    for (int i2 = 0; i2 < d2; i2++)
                    {
                        int val = core[base01 + i2];
                        if (val == 0)
                            continue;
                        int ca = a == 0 ? i0 : (a == 1 ? i1 : i2);
                        int cb = a == 0 ? i1 : (a == 1 ? i2 : i0);
                        int cc = a == 0 ? i2 : (a == 1 ? i0 : i1);
                        int bc = cb * dc + cc;
                        for (int s = 0; s < m; s++)
                        {
                            int w = proj[s * da + ca];
                            if (w != 0)
                                slices[s * slArea + bc] += (long)w * val;
                        }
                    }
                }
            }
        }

        private static int FlatPrimeRref(int[] m, int rows, int cols, int p, Span<int> pivots)
        {
            int rank = 0;
            for (int col = 0; col < cols && rank < rows; col++)
            {
                int piv = rank;
                while (piv < rows && m[piv * cols + col] == 0)
                    piv++;
                if (piv == rows)
                    continue;
                if (piv != rank)
                {
                    for (int j = col; j < cols; j++)
                        (m[rank * cols + j], m[piv * cols + j]) = (m[piv * cols + j], m[rank * cols + j]);
                }
                long inv = Reciprocal(m[rank * cols + col], p);
                for (int j = col; j < cols; j++)
                    m[rank * cols + j] = (int)(m[rank * cols + j] * inv % p);
                for (int i = 0; i < rows; i++)
                {
                    if (i == rank)
                        continue;
                    long factor = m[i * cols + col];
                    if (factor == 0)
                        continue;
                    for (int j = col; j < cols; j++)
                    {
                        int v = (int)((m[i * cols + j] - factor * m[rank * cols + j]) % p);
                        m[i * cols + j] = v < 0 ? v + p : v;
                    }
                }
                pivots[rank++] = col;
            }
            return rank;
        }

        // Lazy-modulo ulong row reduction over F_p (64-bit accumulators hold >= 4.29e9 row operations
        // at p = 65521 without overflow, with early rank-bound exit).
        private static bool ExceedsUlongMatrixRank(Span<ulong> mat, int rows, int cols, int p, int limit, int[]? inv)
        {
            if (Math.Min(rows, cols) <= limit)
                return false;
            int rank = 0;
            ulong up = (ulong)p;
            const int flushMask = 255;
            for (int col = 0; col < cols; col++)
            {
                if (rank + (cols - col) <= limit)
                    return false;
                if ((rank & flushMask) == flushMask)
                {
                    for (int r = rank; r < rows; r++)
                    {
                        var rSpan = mat.Slice(r * cols + col, cols - col);
                        for (int k = 0; k < rSpan.Length; k++)
                            rSpan[k] %= up;
                    }
                }
                int piv = -1;
                for (int r = rank; r < rows; r++)
                {
                    ulong v = mat[r * cols + col] % up;
                    mat[r * cols + col] = v;
                    if (v != 0 && piv < 0)
                        piv = r;
                }
                if (piv < 0)
                    continue;
                if (rank >= limit)
                    return true;
                var pivRow = mat.Slice(rank * cols, cols);
                if (piv != rank)
                {
                    var srcRow = mat.Slice(piv * cols, cols);
                    for (int k = col; k < cols; k++)
                        (srcRow[k], pivRow[k]) = (pivRow[k], srcRow[k]);
                }
                int pivResidue = (int)pivRow[col];
                ulong invPiv = inv != null ? (ulong)inv[pivResidue] : (ulong)Reciprocal(pivResidue, p);
                for (int k = col + 1; k < cols; k++)
                    pivRow[k] = (pivRow[k] % up) * invPiv % up;
                pivRow[col] = 1;

                int tailStart = col + 1;
                int tailLen = cols - tailStart;
                if (tailLen > 0)
                    PrimeFieldSimd.EliminateUInt64Rows4Blocked(mat, rank, rows, col, tailStart, tailLen, cols, up);
                rank++;
            }
            return false;
        }
    }
}
