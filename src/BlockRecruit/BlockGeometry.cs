using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Canonical 7-term Strassen decomposition of <2, 2, 2> in tr(U V W) convention:
        // '6' denotes -1 (mod p). Valid over Z and every prime field F_p.
        internal static readonly int[][] Strassen2x2Base =
        [
            [1, 0, 0, 1,  1, 0, 0, 1,  1, 0, 0, 1],
            [0, 0, 1, 1,  1, 0, 0, 0,  0, 1, 0, -1],
            [1, 0, 0, 0,  0, 1, 0, -1, 0, 0, 1, 1],
            [0, 0, 0, 1, -1, 0, 1, 0,  1, 1, 0, 0],
            [1, 1, 0, 0,  0, 0, 0, 1, -1, 0, 1, 0],
            [-1, 0, 1, 0, 1, 1, 0, 0,  0, 0, 0, 1],
            [0, 1, 0, -1, 0, 0, 1, 1,  1, 0, 0, 0],
        ];

        // Forward basis shear M_a = H_a^{-1}: L_a^{sheared} = M_a * L_a^{orig} * M_{(a+1)%3}^{-1}.
        internal static int[] ApplyBasisFrame(ReadOnlySpan<int> orig, int[] basisInv48, int p)
        {
            if (IsIdentityFrame48(basisInv48))
                return orig.ToArray();
            Span<int> mLeftAll = stackalloc int[48];
            Span<int> aug = stackalloc int[32];
            for (int a = 0; a < 3; a++)
            {
                // Invert H_a to obtain M_a.
                aug.Clear();
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < 4; j++)
                        aug[8 * i + j] = Mod(basisInv48[16 * a + 4 * i + j], p);
                    aug[8 * i + 4 + i] = 1;
                }
                for (int col = 0; col < 4; col++)
                {
                    int piv = col;
                    while (piv < 4 && aug[8 * piv + col] == 0)
                        piv++;
                    if (piv == 4)
                        return orig.ToArray();
                    if (piv != col)
                        for (int j = col; j < 8; j++)
                            (aug[8 * col + j], aug[8 * piv + j]) = (aug[8 * piv + j], aug[8 * col + j]);
                    int inv = Reciprocal(aug[8 * col + col], p);
                    for (int j = col; j < 8; j++)
                        aug[8 * col + j] = aug[8 * col + j] * inv % p;
                    for (int i = 0; i < 4; i++)
                    {
                        if (i == col || aug[8 * i + col] == 0)
                            continue;
                        int f = aug[8 * i + col];
                        for (int j = col; j < 8; j++)
                            aug[8 * i + j] = Mod(aug[8 * i + j] - f * aug[8 * col + j], p);
                    }
                }
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        mLeftAll[16 * a + 4 * i + j] = aug[8 * i + 4 + j];
            }

            int[] res = new int[orig.Length];
            Span<int> tmp = stackalloc int[16];
            for (int t = 0; t < orig.Length; t += Width)
            {
                for (int a = 0; a < 3; a++)
                {
                    var mLeft = mLeftAll.Slice(16 * a, 16);
                    var hRight = basisInv48.AsSpan(16 * ((a + 1) % 3), 16);
                    var mat = orig.Slice(t + 16 * a, 16);
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++)
                                s += mLeft[4 * i + k] * mat[4 * k + j];
                            tmp[4 * i + j] = s % p;
                        }
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                        {
                            int s = 0;
                            for (int k = 0; k < 4; k++)
                                s += tmp[4 * i + k] * hRight[4 * k + j];
                            res[t + 16 * a + 4 * i + j] = s % p;
                        }
                }
            }
            return res;
        }

        internal static int[]?[] BuildLockedBlockMask48(int blockId)
        {
            var coords = BlockCoords216[blockId];
            var map = new int[]?[Width];
            for (int a = 0; a < 3; a++)
                foreach (int c in coords[a])
                    map[16 * a + c] = [];
            return map;
        }

        internal static int[]?[] BuildLockedMultiBlockMask48(ReadOnlySpan<int> blockIds)
        {
            var map = new int[]?[Width];
            foreach (int bid in blockIds)
            {
                if ((uint)bid >= 216)
                    continue;
                var coords = BlockCoords216[bid];
                for (int a = 0; a < 3; a++)
                    foreach (int c in coords[a])
                        map[16 * a + c] = [];
            }
            return map;
        }

        internal static bool BlockHasFullLocalSpan(ReadOnlySpan<int> x, int p, int blockId)
        {
            var coords = BlockCoords216[blockId];
            int n = x.Length / Width;
            Span<int> actProds = stackalloc int[64];
            int ac = 0;
            for (int t = 0; t < n; t++)
            {
                bool ok = true;
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a;
                    var ca = coords[a];
                    if (x[off + ca[0]] == 0 && x[off + ca[1]] == 0 && x[off + ca[2]] == 0 && x[off + ca[3]] == 0)
                    {
                        ok = false;
                        break;
                    }
                }
                if (ok)
                    actProds[ac++] = t;
            }
            if (ac < 7)
                return false;
            Span<int> inv = stackalloc int[p];
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);
            Span<int> mat = stackalloc int[4 * 64];
            for (int a = 0; a < 3; a++)
            {
                var ca = coords[a];
                for (int idx = 0; idx < ac; idx++)
                {
                    int off = Width * actProds[idx] + 16 * a;
                    mat[idx] = Mod(x[off + ca[0]], p);
                    mat[ac + idx] = Mod(x[off + ca[1]], p);
                    mat[2 * ac + idx] = Mod(x[off + ca[2]], p);
                    mat[3 * ac + idx] = Mod(x[off + ca[3]], p);
                }
                int rk = 0;
                for (int col = 0; col < ac && rk < 4; col++)
                {
                    int piv = rk;
                    while (piv < 4 && mat[piv * ac + col] == 0)
                        piv++;
                    if (piv == 4)
                        continue;
                    if (piv != rk)
                        for (int j = col; j < ac; j++)
                            (mat[rk * ac + j], mat[piv * ac + j]) = (mat[piv * ac + j], mat[rk * ac + j]);
                    int scale = inv[mat[rk * ac + col]];
                    for (int j = col + 1; j < ac; j++)
                        mat[rk * ac + j] = mat[rk * ac + j] * scale % p;
                    for (int i = rk + 1; i < 4; i++)
                    {
                        int f = mat[i * ac + col];
                        if (f == 0)
                            continue;
                        int mult = p - f;
                        for (int j = col + 1; j < ac; j++)
                            mat[i * ac + j] = (mat[i * ac + j] + mult * mat[rk * ac + j]) % p;
                    }
                    rk++;
                }
                if (rk < 4)
                    return false;
            }
            return true;
        }

        // Find missing standard basis coordinates in F_p^4 outside span{u_{b,r}^{(a)} : r in active}.
        private static int MissingLocalBasisCoords(ReadOnlySpan<int> y, int p, int blockId, int axis, ulong activeMask, Span<int> missingCoordsOut)
        {
            var ca = BlockCoords216[blockId][axis];
            int ac = BitOperations.PopCount(activeMask);
            if (ac == 0)
            {
                for (int h = 0; h < 4; h++)
                    missingCoordsOut[h] = ca[h];
                return 4;
            }
            Span<int> rref = stackalloc int[4 * 4];
            rref.Clear();
            Span<bool> hasPiv = stackalloc bool[4];
            int rk = 0;
            for (ulong bits = activeMask; bits != 0 && rk < 4; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                int off = Width * t + 16 * axis;
                Span<int> v = [Mod(y[off + ca[0]], p), Mod(y[off + ca[1]], p), Mod(y[off + ca[2]], p), Mod(y[off + ca[3]], p)];
                for (int c = 0; c < 4; c++)
                {
                    if (!hasPiv[c] || v[c] == 0)
                        continue;
                    int f = v[c];
                    for (int j = c; j < 4; j++)
                        v[j] = Mod(v[j] - f * rref[4 * c + j], p);
                }
                for (int c = 0; c < 4; c++)
                {
                    if (v[c] == 0)
                        continue;
                    int inv = Reciprocal(v[c], p);
                    for (int j = c; j < 4; j++)
                        rref[4 * c + j] = v[j] * inv % p;
                    hasPiv[c] = true;
                    rk++;
                    break;
                }
            }
            int miss = 0;
            for (int h = 0; h < 4; h++)
                if (!hasPiv[h])
                    missingCoordsOut[miss++] = ca[h];
            return miss;
        }

        internal static int ActiveProductsOnBlock(ReadOnlySpan<int> x, int blockId)
        {
            var coords = BlockCoords216[blockId];
            int n = x.Length / Width;
            int active = 0;
            for (int t = 0; t < n; t++)
            {
                bool ok = true;
                for (int a = 0; a < 3; a++)
                {
                    int off = Width * t + 16 * a;
                    var ca = coords[a];
                    if (x[off + ca[0]] == 0 && x[off + ca[1]] == 0 && x[off + ca[2]] == 0 && x[off + ca[3]] == 0)
                    {
                        ok = false;
                        break;
                    }
                }
                if (ok)
                    active++;
            }
            return active;
        }

        private static void RandomGl2Pair(Random rng, int p, Span<int> g, Span<int> gInv)
        {
            while (true)
            {
                // Favor sparse monomial / triangular 2x2 gauges 3/4 of the time to keep spillover low.
                if (rng.Next(4) != 0)
                {
                    bool swap = rng.Next(2) == 1;
                    int s0 = rng.Next(2) == 0 ? 1 : p - 1;
                    int s1 = rng.Next(2) == 0 ? 1 : p - 1;
                    int shear = rng.Next(3) == 0 ? rng.Next(1, p) : 0;
                    if (!swap)
                    {
                        g[0] = s0;
                        g[1] = shear;
                        g[2] = 0;
                        g[3] = s1;
                    }
                    else
                    {
                        g[0] = shear;
                        g[1] = s0;
                        g[2] = s1;
                        g[3] = 0;
                    }
                }
                else
                {
                    for (int i = 0; i < 4; i++)
                        g[i] = rng.Next(p);
                }
                int det = Mod(g[0] * g[3] - g[1] * g[2], p);
                if (det == 0)
                    continue;
                int invDet = Reciprocal(det, p);
                gInv[0] = g[3] * invDet % p;
                gInv[1] = Mod(-g[1], p) * invDet % p;
                gInv[2] = Mod(-g[2], p) * invDet % p;
                gInv[3] = g[0] * invDet % p;
                return;
            }
        }

        private static int[][] BuildGaugedStrassen2x2(int blockId, int p, Random rng)
        {
            var coords = BlockCoords216[blockId];
            Span<int> g = stackalloc int[12];
            Span<int> gInv = stackalloc int[12];
            bool useIdentity = rng.Next(4) == 0;
            for (int a = 0; a < 3; a++)
            {
                if (useIdentity)
                {
                    g[4 * a] = 1;
                    g[4 * a + 1] = 0;
                    g[4 * a + 2] = 0;
                    g[4 * a + 3] = 1;
                    gInv[4 * a] = 1;
                    gInv[4 * a + 1] = 0;
                    gInv[4 * a + 2] = 0;
                    gInv[4 * a + 3] = 1;
                }
                else
                {
                    RandomGl2Pair(rng, p, g.Slice(4 * a, 4), gInv.Slice(4 * a, 4));
                }
            }

            var terms = new int[7][];
            Span<int> m = stackalloc int[4];
            Span<int> tmp = stackalloc int[4];
            for (int j = 0; j < 7; j++)
            {
                int[] term = new int[Width];
                for (int a = 0; a < 3; a++)
                {
                    for (int h = 0; h < 4; h++)
                        m[h] = Mod(Strassen2x2Base[j][4 * a + h], p);
                    var gl = g.Slice(4 * a, 4);
                    var gr = gInv.Slice(4 * ((a + 1) % 3), 4);
                    tmp[0] = (gl[0] * m[0] + gl[1] * m[2]) % p;
                    tmp[1] = (gl[0] * m[1] + gl[1] * m[3]) % p;
                    tmp[2] = (gl[2] * m[0] + gl[3] * m[2]) % p;
                    tmp[3] = (gl[2] * m[1] + gl[3] * m[3]) % p;
                    int c0 = (tmp[0] * gr[0] + tmp[1] * gr[2]) % p;
                    int c1 = (tmp[0] * gr[1] + tmp[1] * gr[3]) % p;
                    int c2 = (tmp[2] * gr[0] + tmp[3] * gr[2]) % p;
                    int c3 = (tmp[2] * gr[1] + tmp[3] * gr[3]) % p;
                    term[16 * a + coords[a][0]] = c0;
                    term[16 * a + coords[a][1]] = c1;
                    term[16 * a + coords[a][2]] = c2;
                    term[16 * a + coords[a][3]] = c3;
                }
                terms[j] = term;
            }
            return terms;
        }

        // Restore FullFeasible (>=64 matrix-rank sums, (16,16,16) spans) without zeroing the recruited 2x2x2 block(s)
        // or disturbing any protected exact <2, 2, 2> block coordinates.
        private static void RestoreRankSumsOutsideBlock(int[] y, int p, int blockId, ulong protectedProducts,
            Random rng, ReadOnlySpan<int> softProtectedBlocks = default) =>
            RestoreRankSumsOutsideBlocks(y, p, [blockId], [], protectedProducts, rng, softProtectedBlocks);

        private static void RestoreRankSumsOutsideBlocks(int[] y, int p, ReadOnlySpan<int> targetBlocks,
            ReadOnlySpan<int> protectedExactBlocks, ulong protectedProducts, Random rng,
            ReadOnlySpan<int> softProtectedBlocks = default)
        {
            int n = y.Length / Width;
            Span<bool> inTarget = stackalloc bool[16];
            Span<bool> inExact = stackalloc bool[16];
            Span<bool> hasCol = stackalloc bool[16];
            int[] activeSoft = [];
            if (!softProtectedBlocks.IsEmpty)
            {
                int[] curRes = FieldResidual(y, p);
                var stillExact = new List<int>(softProtectedBlocks.Length);
                for (int i = 0; i < softProtectedBlocks.Length; i++)
                {
                    int sb = softProtectedBlocks[i];
                    if (BlocksAreExact(y, p, [sb], curRes))
                        stillExact.Add(sb);
                }
                activeSoft = [.. stillExact];
            }

            for (int a = 0; a < 3; a++)
            {
                inTarget.Clear();
                inExact.Clear();
                for (int ti = 0; ti < targetBlocks.Length; ti++)
                {
                    int tb = targetBlocks[ti];
                    if ((uint)tb >= 216)
                        continue;
                    var ca = BlockCoords216[tb][a];
                    for (int h = 0; h < 4; h++)
                        inTarget[ca[h]] = true;
                }
                for (int ei = 0; ei < protectedExactBlocks.Length; ei++)
                {
                    int eb = protectedExactBlocks[ei];
                    if ((uint)eb >= 216)
                        continue;
                    var ca = BlockCoords216[eb][a];
                    for (int h = 0; h < 4; h++)
                        inExact[ca[h]] = true;
                }

                // First ensure global 16D leg span = 16 using unlocked coordinates outside protected exact blocks.
                hasCol.Clear();
                int legRk = LegColumnPivots(y, a, p, hasCol);
                if (legRk < 16)
                {
                    for (int col = 0; col < 16; col++)
                    {
                        if (hasCol[col] || inExact[col])
                            continue;
                        bool liftedCol = false;
                        for (int softPass = 0; softPass < (activeSoft.Length > 0 ? 2 : 1) && !liftedCol; softPass++)
                        {
                            for (int t = n - 1; t >= 0; t--)
                            {
                                if (inTarget[col] && (softPass == 0 || ((protectedProducts >> t) & 1UL) != 0))
                                    continue;
                                int pos = Width * t + 16 * a + col;
                                int oldV = y[pos];
                                y[pos] = (oldV + 1) % p;
                                if (y[pos] == 0)
                                    y[pos] = 1;
                                if (LegRank(y, a, p) > legRk &&
                                    (softPass > 0 || activeSoft.Length == 0 || BlocksAreExact(y, p, activeSoft)))
                                {
                                    legRk++;
                                    liftedCol = true;
                                    break;
                                }
                                y[pos] = oldV;
                            }
                        }
                    }
                }

                int sum = AxisMatrixRankSum(y, a, p);
                if (sum >= 64)
                    continue;

                int[] order = Enumerable.Range(0, n).ToArray();
                rng.Shuffle(order);
                for (int softPass = 0; softPass < (activeSoft.Length > 0 ? 2 : 1) && sum < 64; softPass++)
                {
                    foreach (int t in order)
                    {
                        if (sum >= 64)
                            break;
                        int off = Width * t + 16 * a;
                        int rkBefore = MatrixRank4x4(y.AsSpan(off, 16), p);
                        if (rkBefore >= 2)
                            continue;
                        // Prefer off-target coordinates that preserve all soft-protected exact blocks first.
                        for (int c = 0; c < 16; c++)
                        {
                            if (inExact[c])
                                continue;
                            if (inTarget[c] && (softPass == 0 || ((protectedProducts >> t) & 1UL) != 0))
                                continue;
                            if (y[off + c] != 0)
                                continue;
                            int val = rng.Next(1, p);
                            y[off + c] = val;
                            int rkAfter = MatrixRank4x4(y.AsSpan(off, 16), p);
                            if (rkAfter > rkBefore &&
                                (softPass > 0 || activeSoft.Length == 0 || BlocksAreExact(y, p, activeSoft)))
                            {
                                sum += rkAfter - rkBefore;
                                break;
                            }
                            y[off + c] = 0;
                        }
                    }
                }
            }
        }
    }
}
