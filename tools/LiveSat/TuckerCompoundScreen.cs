using System.Buffers;
using System.Numerics;

internal static partial class LiveRepair
{
    // Self-contained deterministic drop-set / repair-window rank lower bounds on the concise Tucker core
    // C_S in F_p^{d_0 x d_1 x d_2} of G_S = R + sum_{t in S} P_t (up to k <= 27 products):
    //   1. Mode-unfolding span bound: max_a d_a > k => rank(G_S) > k.
    //   2. Polarized compound-2 Cauchy-Binet flattening Phi^{(a)} : Sym^2((F_p^{d_a})^*) ->
    //      Lambda^2(F_p^{d_b}) (x) Lambda^2(F_p^{d_c}), rank(Phi^{(a)}(C_S)) <= C(k, 2).
    //   3. Multi-order Koszul / Landsberg-Ottaviani exterior flattenings K_q^{(a)} for
    //      (q, 2q + 1) in {(1, 3), (2, 5), (3, 7)} with per-term rank C(2q, q) in {2, 6, 20}.
    //   4. One-step rank-one slice substitution peeling (rank-1 slice reduces target rank to k - 1).

    internal const int CompoundMaxProducts = 27;

    internal static (Patch Patch, bool WindowCompoundDead, int ScreenCalls) ScreenAndEscalateOddWindow(
        int[] current, int[] residual, int p, int score, int focus, int[] errors,
        Patch patch, bool useQuotient, long remaining, System.Diagnostics.Stopwatch watch, long deadline,
        Random rng, Func<Patch, bool>? screenOverride = null)
    {
        int maxW = Math.Min(24, current.Length / 48);
        int screenCalls = 0;
        bool EvalDead(Patch candidate)
        {
            if (candidate.Terms.Length > CompoundMaxProducts)
                return false;
            screenCalls++;
            return screenOverride != null
                ? screenOverride(candidate)
                : IsWindowCompoundDead(current, residual, p, candidate.Terms, rng.Next());
        }

        long remToDeadline = deadline - watch.ElapsedMilliseconds;
        bool canWiden = score <= 24 && useQuotient && remaining >= 450 && patch.Terms.Length < maxW;
        bool canTucker = score <= 24 && patch.Terms.Length <= 13 && remToDeadline >= 250;
        bool windowCompoundDead = (canWiden || canTucker) && EvalDead(patch);
        if (windowCompoundDead && canWiden)
        {
            int curW = patch.Terms.Length;
            while (curW < maxW && windowCompoundDead)
            {
                int tryW = Math.Min(maxW, Math.Max(curW + 4, 20));
                var altPatch = Window(current, residual, p, focus, errors, tryW, rng, -1,
                    useQuotient: true, escalateToCover: true);
                bool canWidenFurther = tryW < maxW && altPatch.Terms.Length < maxW;
                bool canAltTucker = altPatch.Terms.Length <= 13 && deadline - watch.ElapsedMilliseconds >= 250;
                bool altDead = (canWidenFurther || canAltTucker) && EvalDead(altPatch);
                if (!altDead || !canWidenFurther)
                {
                    patch = altPatch;
                    windowCompoundDead = altDead;
                    break;
                }
                curW = Math.Max(tryW, altPatch.Terms.Length);
            }
        }
        return (patch, windowCompoundDead, screenCalls);
    }

    private readonly record struct CoreExtBlock(int RowIdx, int SliceIdx, int ColIdx, bool Neg);

    private static readonly CoreExtBlock[] Ext3Blocks = BuildExtBlocks(3, 1);
    private static readonly CoreExtBlock[] Ext5Blocks = BuildExtBlocks(5, 2);
    private static readonly CoreExtBlock[] Ext7Blocks = BuildExtBlocks(7, 3);

    private static CoreExtBlock[] BuildExtBlocks(int m, int q)
    {
        int[] dom = Enumerable.Range(0, 1 << m).Where(mask => BitOperations.PopCount((uint)mask) == q).ToArray();
        int[] cod = Enumerable.Range(0, 1 << m).Where(mask => BitOperations.PopCount((uint)mask) == q + 1).ToArray();
        var list = new List<CoreExtBlock>(dom.Length * (m - q));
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

    internal static bool IsWindowCompoundDead(int[] x, int[] residual, int p, ReadOnlySpan<int> termOffsets, int seed)
    {
        int k = termOffsets.Length;
        if (k <= 0 || k > CompoundMaxProducts || p < 2)
            return false;

        long[] goalLong = new long[4096];
        for (int u = 0; u < 4096; u++)
            goalLong[u] = residual[u];
        for (int s = 0; s < k; s++)
        {
            int t = termOffsets[s];
            for (int i = 0; i < 16; i++)
            {
                long xi = x[t + i];
                if (xi == 0)
                    continue;
                for (int j = 0; j < 16; j++)
                {
                    long xj = x[t + 16 + j];
                    if (xj == 0)
                        continue;
                    long ab = xi * xj % p;
                    int rowBase = 256 * i + 16 * j;
                    for (int l = 0; l < 16; l++)
                        goalLong[rowBase + l] += ab * x[t + 32 + l];
                }
            }
        }

        int[] goal = new int[4096];
        bool anyNz = false;
        for (int u = 0; u < 4096; u++)
        {
            int v = ModP(goalLong[u], p);
            goal[u] = v;
            if (v != 0)
                anyNz = true;
        }
        if (!anyNz)
            return false;

        int[][] pivots = new int[3][];
        int[] dims = new int[3];
        int[] work = new int[256 * 16];
        Span<int> pivBuf = stackalloc int[16];
        for (int a = 0; a < 3; a++)
        {
            Array.Clear(work);
            for (int h = 0; h < 256; h++)
                for (int i = 0; i < 16; i++)
                    work[h * 16 + i] = goal[IndexMode(a, i, h)];
            int rk = RrefModSmall(work, 256, 16, p, pivBuf);
            if (rk > k)
                return true;
            if (rk == 0)
                return false;
            dims[a] = rk;
            pivots[a] = pivBuf[..rk].ToArray();
        }

        int d0 = dims[0], d1 = dims[1], d2 = dims[2];
        int[] core = new int[d0 * d1 * d2];
        for (int i = 0; i < d0; i++)
            for (int j = 0; j < d1; j++)
                for (int l = 0; l < d2; l++)
                    core[(i * d1 + j) * d2 + l] = goal[(pivots[0][i] << 8) | (pivots[1][j] << 4) | pivots[2][l]];

        return IsCoreCompoundDead(core, d0, d1, d2, p, k, seed, allowPeel: true);
    }

    internal static bool IsCoreCompoundDead(int[] core, int d0, int d1, int d2, int p, int k, int seed, bool allowPeel = true)
    {
        if (k <= 0)
            return core.AsSpan().ContainsAnyExcept(0);
        if (d0 > k || d1 > k || d2 > k)
            return true;
        if (d0 == 0 || d1 == 0 || d2 == 0)
            return false;

        int[]? inv = null;
        if (p <= 257)
        {
            inv = new int[p];
            for (int v = 1; v < p; v++)
                inv[v] = InvP(v, p);
        }

        if (TryCompound2CoreCut(core, d0, d1, d2, p, k, inv))
            return true;

        var rng = new Random(seed ^ 0x517cc1b7);
        if (TryExteriorCoreCut(core, d0, d1, d2, p, k, 3, 2, Ext3Blocks, 3, 2, inv, rng))
            return true;
        if (TryExteriorCoreCut(core, d0, d1, d2, p, k, 5, 6, Ext5Blocks, 10, 2, inv, rng))
            return true;
        if (TryExteriorCoreCut(core, d0, d1, d2, p, k, 7, 20, Ext7Blocks, 35, 2, inv, rng))
            return true;

        return allowPeel && k >= 2 && TryPeelRankOneCoreSlice(core, d0, d1, d2, p, k, seed, inv);
    }

    private static int CoreEntry(int[] core, int d1, int d2, int axis, int i, int j, int l) => axis switch
    {
        0 => core[(i * d1 + j) * d2 + l],
        1 => core[(l * d1 + i) * d2 + j],
        _ => core[(j * d1 + l) * d2 + i],
    };

    private static bool TryCompound2CoreCut(int[] core, int d0, int d1, int d2, int p, int k, int[]? inv)
    {
        if (k < 2)
            return false;
        int limit = k * (k - 1) / 2;
        int[] dims = [d0, d1, d2];

        for (int a = 0; a < 3; a++)
        {
            int da = dims[a], dbFull = dims[(a + 1) % 3], dcFull = dims[(a + 2) % 3];
            int symRows = da * (da + 1) / 2;
            if (symRows <= limit || dbFull < 2 || dcFull < 2)
                continue;
            int db = Math.Min(dbFull, 9), dc = Math.Min(dcFull, 9);
            int nb = db * (db - 1) / 2, nc = dc * (dc - 1) / 2;
            int cols = nb * nc;
            if (cols <= limit)
                continue;

            ulong[] mat = ArrayPool<ulong>.Shared.Rent(symRows * cols);
            try
            {
                var span = mat.AsSpan(0, symRows * cols);
                int row = 0;
                for (int i = 0; i < da; i++)
                {
                    for (int ip = i; ip < da; ip++)
                    {
                        int rowOff = row * cols;
                        int colB = 0;
                        for (int j1 = 0; j1 < db; j1++)
                        {
                            for (int j2 = j1 + 1; j2 < db; j2++)
                            {
                                int colBase = rowOff + colB * nc;
                                int colC = 0;
                                for (int l1 = 0; l1 < dc; l1++)
                                {
                                    long a11 = CoreEntry(core, d1, d2, a, i, j1, l1);
                                    long a21 = CoreEntry(core, d1, d2, a, i, j2, l1);
                                    if (i == ip)
                                    {
                                        for (int l2 = l1 + 1; l2 < dc; l2++)
                                        {
                                            long a12 = CoreEntry(core, d1, d2, a, i, j1, l2);
                                            long a22 = CoreEntry(core, d1, d2, a, i, j2, l2);
                                            span[colBase + colC++] = (ulong)ModP(a11 * a22 - a12 * a21, p);
                                        }
                                    }
                                    else
                                    {
                                        long b11 = CoreEntry(core, d1, d2, a, ip, j1, l1);
                                        long b21 = CoreEntry(core, d1, d2, a, ip, j2, l1);
                                        for (int l2 = l1 + 1; l2 < dc; l2++)
                                        {
                                            long a12 = CoreEntry(core, d1, d2, a, i, j1, l2);
                                            long a22 = CoreEntry(core, d1, d2, a, i, j2, l2);
                                            long b12 = CoreEntry(core, d1, d2, a, ip, j1, l2);
                                            long b22 = CoreEntry(core, d1, d2, a, ip, j2, l2);
                                            span[colBase + colC++] = (ulong)ModP(a11 * b22 - a12 * b21 + b11 * a22 - b12 * a21, p);
                                        }
                                    }
                                }
                                colB++;
                            }
                        }
                        row++;
                    }
                }
                if (ExceedsUlongRank(span, symRows, cols, p, limit, inv))
                    return true;
            }
            finally
            {
                ArrayPool<ulong>.Shared.Return(mat);
            }
        }
        return false;
    }

    private static bool TryExteriorCoreCut(int[] core, int d0, int d1, int d2, int p, int k,
        int m, int perTermRank, CoreExtBlock[] blocks, int nBlocks, int trials, int[]? inv, Random rng)
    {
        int[] dims = [d0, d1, d2];
        int limit = perTermRank * k;
        bool any = false;
        for (int a = 0; a < 3; a++)
            if (dims[a] >= m && nBlocks * Math.Min(dims[(a + 1) % 3], dims[(a + 2) % 3]) > limit)
                any = true;
        if (!any)
            return false;

        int maxDim = nBlocks * 16;
        ulong[] buf = ArrayPool<ulong>.Shared.Rent(maxDim * maxDim);
        int[] perm = new int[16];
        int[] proj = new int[m * 16];
        long[] slices = new long[m * 256];
        ulong[] signed = new ulong[2 * m * 256];
        try
        {
            for (int a = 0; a < 3; a++)
            {
                int da = dims[a], db = dims[(a + 1) % 3], dc = dims[(a + 2) % 3];
                if (da < m)
                    continue;
                int rows = nBlocks * db, cols = nBlocks * dc;
                if (Math.Min(rows, cols) <= limit)
                    continue;

                int actualTrials = da == m ? 1 : trials;
                int slArea = db * dc, slLen = m * slArea;
                for (int tr = 0; tr < actualTrials; tr++)
                {
                    Array.Clear(proj, 0, m * da);
                    if (da == m)
                    {
                        for (int s = 0; s < m; s++)
                            proj[s * da + s] = 1;
                    }
                    else
                    {
                        for (int i = 0; i < da; i++)
                            perm[i] = i;
                        if (tr > 0)
                            rng.Shuffle(perm.AsSpan(0, da));
                        for (int s = 0; s < m; s++)
                        {
                            proj[s * da + perm[s]] = 1;
                            for (int rem = m; rem < da; rem++)
                                proj[s * da + perm[rem]] = rng.Next(p);
                        }
                    }

                    Array.Clear(slices, 0, slLen);
                    for (int i0 = 0; i0 < d0; i0++)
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

                    for (int h = 0; h < slLen; h++)
                    {
                        int v = ModP(slices[h], p);
                        signed[h] = (ulong)v;
                        signed[slLen + h] = (ulong)(v == 0 ? 0 : p - v);
                    }

                    var mat = buf.AsSpan(0, rows * cols);
                    mat.Clear();
                    for (int bi = 0; bi < blocks.Length; bi++)
                    {
                        var blk = blocks[bi];
                        int srcBase = (blk.Neg ? slLen : 0) + blk.SliceIdx * slArea;
                        int rBase = blk.RowIdx * db, cBase = blk.ColIdx * dc;
                        for (int jb = 0; jb < db; jb++)
                            signed.AsSpan(srcBase + jb * dc, dc).CopyTo(mat.Slice((rBase + jb) * cols + cBase, dc));
                    }
                    if (ExceedsUlongRank(mat, rows, cols, p, limit, inv))
                        return true;
                }
            }
            return false;
        }
        finally
        {
            ArrayPool<ulong>.Shared.Return(buf);
        }
    }

    private static bool TryPeelRankOneCoreSlice(int[] core, int d0, int d1, int d2, int p, int k, int seed, int[]? inv)
    {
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
                        int val = CoreEntry(core, d1, d2, a, i0, j, l);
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
                int invPiv = inv != null ? inv[pivVal] : InvP(pivVal, p);
                for (int j = 0; j < db; j++)
                    v0[j] = CoreEntry(core, d1, d2, a, i0, j, pivL);
                for (int l = 0; l < dc; l++)
                    w0[l] = (int)((long)CoreEntry(core, d1, d2, a, i0, pivJ, l) * invPiv % p);
                bool rk1 = true;
                for (int j = 0; j < db && rk1; j++)
                    for (int l = 0; l < dc; l++)
                        if ((int)((long)v0[j] * w0[l] % p) != CoreEntry(core, d1, d2, a, i0, j, l))
                        {
                            rk1 = false;
                            break;
                        }
                if (!rk1)
                    continue;
                int bMode = (a + 1) % 3;
                return QuotientCoreAndTest(core, d0, d1, d2, p, k - 1, bMode, v0[..db], pivJ, seed, inv);
            }
        }
        return false;
    }

    private static bool QuotientCoreAndTest(int[] core, int d0, int d1, int d2, int p, int kNext,
        int qMode, ReadOnlySpan<int> vec, int pivCoord, int seed, int[]? inv)
    {
        int[] dims = [d0, d1, d2];
        int dq = dims[qMode];
        if (dq <= 1)
            return false;
        int invPiv = inv != null ? inv[vec[pivCoord]] : InvP(vec[pivCoord], p);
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
                    quot[(o0 * n1 + o1) * n2 + o2] = ModP((long)baseVal - (long)lambda[coord] * pivVal, p);
                    o2++;
                }
                o1++;
            }
            o0++;
        }

        int[][] pivCols = new int[3][];
        int[] cDims = new int[3];
        Span<int> pivBuf = stackalloc int[16];
        int[] curDims = [n0, n1, n2];
        for (int a = 0; a < 3; a++)
        {
            int da = curDims[a], db = curDims[(a + 1) % 3], dc = curDims[(a + 2) % 3];
            int[] span = new int[db * dc * da];
            for (int jb = 0; jb < db; jb++)
                for (int lc = 0; lc < dc; lc++)
                    for (int ia = 0; ia < da; ia++)
                        span[(jb * dc + lc) * da + ia] = CoreEntry(quot, n1, n2, a, ia, jb, lc);
            int rk = RrefModSmall(span, db * dc, da, p, pivBuf);
            if (rk > kNext)
                return true;
            if (rk == 0)
                return false;
            cDims[a] = rk;
            pivCols[a] = pivBuf[..rk].ToArray();
        }

        int[] nextCore = new int[cDims[0] * cDims[1] * cDims[2]];
        for (int i = 0; i < cDims[0]; i++)
            for (int j = 0; j < cDims[1]; j++)
                for (int l = 0; l < cDims[2]; l++)
                    nextCore[(i * cDims[1] + j) * cDims[2] + l] = quot[(pivCols[0][i] * n1 + pivCols[1][j]) * n2 + pivCols[2][l]];
        return IsCoreCompoundDead(nextCore, cDims[0], cDims[1], cDims[2], p, kNext, seed, allowPeel: false);
    }

    private static int RrefModSmall(int[] mat, int rows, int cols, int p, Span<int> pivots)
    {
        int rk = 0;
        for (int col = 0; col < cols && rk < rows; col++)
        {
            int piv = rk;
            while (piv < rows && mat[piv * cols + col] == 0)
                piv++;
            if (piv == rows)
                continue;
            if (piv != rk)
                for (int j = col; j < cols; j++)
                    (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
            long inv = InvP(mat[rk * cols + col], p);
            for (int j = col; j < cols; j++)
                mat[rk * cols + j] = (int)(mat[rk * cols + j] * inv % p);
            for (int r = 0; r < rows; r++)
            {
                if (r == rk || mat[r * cols + col] == 0)
                    continue;
                long f = mat[r * cols + col];
                for (int j = col; j < cols; j++)
                    mat[r * cols + j] = ModP(mat[r * cols + j] - f * mat[rk * cols + j], p);
            }
            pivots[rk++] = col;
        }
        return rk;
    }

    private static bool ExceedsUlongRank(Span<ulong> mat, int rows, int cols, int p, int limit, int[]? inv)
    {
        if (Math.Min(rows, cols) <= limit)
            return false;
        int rank = 0;
        ulong up = (ulong)p;
        for (int col = 0; col < cols; col++)
        {
            if (rank + (cols - col) <= limit)
                return false;
            if ((rank & 255) == 255)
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
            int pivRes = (int)pivRow[col];
            ulong invPiv = inv != null ? (ulong)inv[pivRes] : (ulong)InvP(pivRes, p);
            for (int k = col + 1; k < cols; k++)
                pivRow[k] = (pivRow[k] % up) * invPiv % up;
            pivRow[col] = 1;

            var pivTail = pivRow[(col + 1)..];
            for (int r = rank + 1; r < rows; r++)
            {
                int rOff = r * cols;
                ulong rc = mat[rOff + col];
                if (rc == 0)
                    continue;
                ulong scale = up - rc;
                var rowTail = mat.Slice(rOff + col + 1, cols - col - 1);
                for (int k = 0; k < rowTail.Length; k++)
                    rowTail[k] += scale * pivTail[k];
            }
            rank++;
        }
        return false;
    }
}
