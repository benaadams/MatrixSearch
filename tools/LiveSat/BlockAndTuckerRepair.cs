using System.Diagnostics;
using System.Numerics;
using Google.OrTools.Sat;

internal static partial class LiveRepair
{
    private static readonly int[][] SubPairs2x2 =
    [
        [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
    ];

    private static readonly ushort[] SubMasks36 = BuildSubMasks36();
    private static readonly (int M0, int M1, int M2)[] SubTriples216 = BuildSubTriples216();
    private static readonly int[][][] SubCoords216 = BuildSubCoords216();

    private static ushort[] BuildSubMasks36()
    {
        var masks = new ushort[36];
        for (int r = 0; r < 6; r++)
            for (int c = 0; c < 6; c++)
            {
                ushort m = 0;
                foreach (int i in SubPairs2x2[r])
                    foreach (int j in SubPairs2x2[c])
                        m |= (ushort)(1 << (4 * i + j));
                masks[6 * r + c] = m;
            }
        return masks;
    }

    private static (int M0, int M1, int M2)[] BuildSubTriples216()
    {
        var triples = new (int, int, int)[216];
        int idx = 0;
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                for (int k = 0; k < 6; k++)
                    triples[idx++] = (6 * i + j, 6 * j + k, 6 * k + i);
        return triples;
    }

    private static int[][][] BuildSubCoords216()
    {
        var blocks = new int[216][][];
        int idx = 0;
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++)
                for (int k = 0; k < 6; k++)
                {
                    blocks[idx++] =
                    [
                        Rect(SubPairs2x2[i], SubPairs2x2[j]),
                        Rect(SubPairs2x2[j], SubPairs2x2[k]),
                        Rect(SubPairs2x2[k], SubPairs2x2[i]),
                    ];
                }
        return blocks;

        static int[] Rect(int[] rows, int[] cols)
        {
            int[] res = new int[4];
            int pos = 0;
            foreach (int r in rows)
                foreach (int c in cols)
                    res[pos++] = 4 * r + c;
            return res;
        }
    }

    internal readonly record struct BlockScan(
        int MinActive,
        int DeficientCount,
        int TotalDeficit,
        int WorstBlock,
        ulong WorstActive,
        ulong WorstTwoLeg,
        ulong WorstOneLeg,
        ulong[] AllActiveMasks,
        int SpanDeficientCount = 0,
        int WorstSpanBlock = -1,
        ulong WorstSpanActive = 0);

    private static int Rank4ModSmall(Span<int> mat, int cols, int p)
    {
        if (cols < 4 || p < 2)
            return Math.Min(cols, 4);
        int rk = 0;
        for (int c = 0; c < cols && rk < 4; c++)
        {
            int piv = rk;
            while (piv < 4 && mat[piv * cols + c] == 0)
                piv++;
            if (piv == 4)
                continue;
            if (piv != rk)
                for (int j = c; j < cols; j++)
                    (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
            int inv = InvP(mat[rk * cols + c], p);
            for (int j = c + 1; j < cols; j++)
                mat[rk * cols + j] = mat[rk * cols + j] * inv % p;
            for (int i = rk + 1; i < 4; i++)
            {
                int f = mat[i * cols + c];
                if (f == 0)
                    continue;
                for (int j = c + 1; j < cols; j++)
                    mat[i * cols + j] = ModP(mat[i * cols + j] - f * mat[rk * cols + j], p);
            }
            rk++;
        }
        return rk;
    }

    internal static BlockScan Scan216Blocks(ReadOnlySpan<int> x, ReadOnlySpan<int> residual, int p = 0)
    {
        int n = x.Length / 48;
        Span<ulong> legSub = stackalloc ulong[3 * 36];
        legSub.Clear();
        for (int t = 0; t < n; t++)
        {
            ulong bit = 1UL << t;
            for (int a = 0; a < 3; a++)
            {
                ushort nz = 0;
                int baseOff = 48 * t + 16 * a;
                for (int c = 0; c < 16; c++)
                    if (x[baseOff + c] != 0)
                        nz |= (ushort)(1 << c);
                if (nz == 0)
                    continue;
                int legBase = 36 * a;
                for (int m = 0; m < 36; m++)
                    if ((nz & SubMasks36[m]) != 0)
                        legSub[legBase + m] |= bit;
            }
        }

        int minActive = n + 1, defCount = 0, totalDeficit = 0, worstBlock = 0, worstResHits = -1;
        int spanDefCount = 0, worstSpanBlock = -1, worstSpanSc = int.MaxValue;
        ulong worstActive = 0, worstTwo = 0, worstOne = 0, worstSpanActive = 0;
        var allMasks = new ulong[216];
        Span<int> actProds = stackalloc int[64];
        Span<int> legMat = stackalloc int[4 * 64];
        for (int b = 0; b < 216; b++)
        {
            var (m0, m1, m2) = SubTriples216[b];
            ulong l0 = legSub[m0], l1 = legSub[36 + m1], l2 = legSub[72 + m2];
            ulong active = l0 & l1 & l2;
            allMasks[b] = active;
            int cnt = BitOperations.PopCount(active);
            if (cnt < 7)
            {
                defCount++;
                totalDeficit += 7 - cnt;
            }
            int resHits = 0;
            if (!residual.IsEmpty && (cnt <= minActive || p >= 2))
            {
                var bc = SubCoords216[b];
                foreach (int u0 in bc[0])
                    foreach (int u1 in bc[1])
                        foreach (int u2 in bc[2])
                            if (residual[(u0 << 8) | (u1 << 4) | u2] != 0)
                                resHits++;
            }
            if (p >= 2)
            {
                int minS = 4;
                if (cnt < 4)
                {
                    minS = cnt;
                }
                else
                {
                    int ac = 0;
                    for (ulong bits = active; bits != 0; bits &= bits - 1)
                        actProds[ac++] = BitOperations.TrailingZeroCount(bits);
                    var bc = SubCoords216[b];
                    for (int a = 0; a < 3; a++)
                    {
                        var ca = bc[a];
                        for (int idx = 0; idx < ac; idx++)
                        {
                            int off = 48 * actProds[idx] + 16 * a;
                            legMat[idx] = ModP(x[off + ca[0]], p);
                            legMat[ac + idx] = ModP(x[off + ca[1]], p);
                            legMat[2 * ac + idx] = ModP(x[off + ca[2]], p);
                            legMat[3 * ac + idx] = ModP(x[off + ca[3]], p);
                        }
                        int sr = Rank4ModSmall(legMat.Slice(0, 4 * ac), ac, p);
                        if (sr < minS)
                            minS = sr;
                    }
                }
                if (minS < 4)
                {
                    spanDefCount++;
                    int sc = 64 * minS + cnt - resHits;
                    if (sc < worstSpanSc)
                    {
                        worstSpanSc = sc;
                        worstSpanBlock = b;
                        worstSpanActive = active;
                    }
                }
            }
            if (cnt < minActive || (cnt == minActive && resHits > worstResHits))
            {
                minActive = cnt;
                worstResHits = resHits;
                worstBlock = b;
                worstActive = active;
                worstTwo = ((l0 & l1) | (l0 & l2) | (l1 & l2)) & ~active;
                worstOne = (l0 ^ l1 ^ l2) & ~active;
            }
        }
        return new(minActive, defCount, totalDeficit, worstBlock, worstActive, worstTwo, worstOne, allMasks,
            spanDefCount, worstSpanBlock, worstSpanActive);
    }

    // Verify global FullFeasible invariants (16D leg spans, R paired-column ranks, >=64 matrix-rank sums)
    // and all four local <2, 2, 2> laws across all 216 restricted subproblems so clean-guarded CP-SAT
    // repairs never discard structural admissibility in exchange for unusable off-manifold score drops.
    internal static bool PreservesFourLawAndFeasible(ReadOnlySpan<int> x, int p)
    {
        int n = x.Length / 48;
        if (n < 7 || x.Length != 48 * n || p < 2)
            return false;
        Span<int> inv = stackalloc int[p];
        for (int v = 1; v < p; v++)
            inv[v] = InvP(v, p);

        // 1. Check all 216 restricted <2, 2, 2> subproblems for activity>=7, 4D span, >=8 local 2x2 rank sum, and >=7 16D paired rank.
        Span<int> act = stackalloc int[64];
        Span<int> spanBasis = stackalloc int[16];
        Span<int> spanPiv = stackalloc int[4];
        Span<int> pairBasis = stackalloc int[7 * 16];
        Span<int> pairPiv = stackalloc int[7];
        Span<int> vec16 = stackalloc int[16];
        Span<int> vec4 = stackalloc int[4];

        for (int b = 0; b < 216; b++)
        {
            var bc = SubCoords216[b];
            var c0 = bc[0];
            var c1 = bc[1];
            var c2 = bc[2];
            int ac = 0, rkSum0 = 0, rkSum1 = 0, rkSum2 = 0;
            for (int t = 0; t < n; t++)
            {
                int bt = 48 * t;
                int a00 = ModP(x[bt + c0[0]], p), a01 = ModP(x[bt + c0[1]], p), a10 = ModP(x[bt + c0[2]], p), a11 = ModP(x[bt + c0[3]], p);
                if ((a00 | a01 | a10 | a11) == 0)
                    continue;
                int b00 = ModP(x[bt + 16 + c1[0]], p), b01 = ModP(x[bt + 16 + c1[1]], p), b10 = ModP(x[bt + 16 + c1[2]], p), b11 = ModP(x[bt + 16 + c1[3]], p);
                if ((b00 | b01 | b10 | b11) == 0)
                    continue;
                int w00 = ModP(x[bt + 32 + c2[0]], p), w01 = ModP(x[bt + 32 + c2[1]], p), w10 = ModP(x[bt + 32 + c2[2]], p), w11 = ModP(x[bt + 32 + c2[3]], p);
                if ((w00 | w01 | w10 | w11) == 0)
                    continue;
                act[ac++] = t;
                rkSum0 += (a00 * a11 - a01 * a10) % p != 0 ? 2 : 1;
                rkSum1 += (b00 * b11 - b01 * b10) % p != 0 ? 2 : 1;
                rkSum2 += (w00 * w11 - w01 * w10) % p != 0 ? 2 : 1;
            }
            if (ac < 7 || rkSum0 < 8 || rkSum1 < 8 || rkSum2 < 8)
                return false;

            for (int a = 0; a < 3; a++)
            {
                var ca = bc[a];
                int sDim = 0;
                for (int idx = 0; idx < ac && sDim < 4; idx++)
                {
                    int off = 48 * act[idx] + 16 * a;
                    vec4[0] = ModP(x[off + ca[0]], p);
                    vec4[1] = ModP(x[off + ca[1]], p);
                    vec4[2] = ModP(x[off + ca[2]], p);
                    vec4[3] = ModP(x[off + ca[3]], p);
                    for (int r = 0; r < sDim; r++)
                    {
                        int f = vec4[spanPiv[r]];
                        if (f == 0)
                            continue;
                        for (int j = 0; j < 4; j++)
                            vec4[j] = ModP(vec4[j] - f * spanBasis[4 * r + j], p);
                    }
                    for (int j = 0; j < 4; j++)
                    {
                        if (vec4[j] == 0)
                            continue;
                        int sc = inv[vec4[j]];
                        for (int k = 0; k < 4; k++)
                            spanBasis[4 * sDim + k] = vec4[k] * sc % p;
                        spanPiv[sDim++] = j;
                        break;
                    }
                }
                if (sDim < 4)
                    return false;

                var cb = bc[(a + 1) % 3];
                var cc = bc[(a + 2) % 3];
                int pDim = 0;
                for (int idx = 0; idx < ac && pDim < 7; idx++)
                {
                    int offB = 48 * act[idx] + 16 * ((a + 1) % 3);
                    int offC = 48 * act[idx] + 16 * ((a + 2) % 3);
                    for (int u = 0; u < 4; u++)
                    {
                        int bv = ModP(x[offB + cb[u]], p);
                        for (int v = 0; v < 4; v++)
                            vec16[4 * u + v] = bv == 0 ? 0 : bv * ModP(x[offC + cc[v]], p) % p;
                    }
                    for (int r = 0; r < pDim; r++)
                    {
                        int f = vec16[pairPiv[r]];
                        if (f == 0)
                            continue;
                        for (int j = 0; j < 16; j++)
                            vec16[j] = ModP(vec16[j] - f * pairBasis[16 * r + j], p);
                    }
                    for (int j = 0; j < 16; j++)
                    {
                        if (vec16[j] == 0)
                            continue;
                        int sc = inv[vec16[j]];
                        for (int k = 0; k < 16; k++)
                            pairBasis[16 * pDim + k] = vec16[k] * sc % p;
                        pairPiv[pDim++] = j;
                        break;
                    }
                }
                if (pDim < 7)
                    return false;
            }
        }

        // 2. Check global matrix-rank sums >= 64, 16D leg spans, and full paired-column independence.
        int[] globalPairBasis = new int[n * 256];
        int[] globalPairPiv = new int[n];
        Span<int> row256 = stackalloc int[256];
        Span<int> legBasis = stackalloc int[256];
        Span<int> legPiv = stackalloc int[16];
        Span<int> m4 = stackalloc int[16];

        for (int a = 0; a < 3; a++)
        {
            int matRankSum = 0, legDim = 0, gpDim = 0;
            int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
            for (int t = 0; t < n; t++)
            {
                int offA = 48 * t + 16 * a;
                bool anyA = false;
                for (int c = 0; c < 16; c++)
                {
                    int av = ModP(x[offA + c], p);
                    m4[c] = av;
                    vec16[c] = av;
                    if (av != 0)
                        anyA = true;
                }
                if (!anyA)
                    return false;
                matRankSum += Rank4ModSmall(m4, 4, p);

                if (legDim < 16)
                {
                    for (int r = 0; r < legDim; r++)
                    {
                        int f = vec16[legPiv[r]];
                        if (f == 0)
                            continue;
                        for (int j = 0; j < 16; j++)
                            vec16[j] = ModP(vec16[j] - f * legBasis[16 * r + j], p);
                    }
                    for (int j = 0; j < 16; j++)
                    {
                        if (vec16[j] == 0)
                            continue;
                        int sc = inv[vec16[j]];
                        for (int k = 0; k < 16; k++)
                            legBasis[16 * legDim + k] = vec16[k] * sc % p;
                        legPiv[legDim++] = j;
                        break;
                    }
                }

                int offB = 48 * t + 16 * bAx, offC = 48 * t + 16 * cAx;
                for (int u = 0; u < 16; u++)
                {
                    int bv = ModP(x[offB + u], p);
                    if (bv == 0)
                    {
                        row256.Slice(16 * u, 16).Clear();
                        continue;
                    }
                    for (int v = 0; v < 16; v++)
                        row256[16 * u + v] = bv * ModP(x[offC + v], p) % p;
                }
                for (int r = 0; r < gpDim; r++)
                {
                    int f = row256[globalPairPiv[r]];
                    if (f == 0)
                        continue;
                    int bOff = 256 * r;
                    for (int j = 0; j < 256; j++)
                        row256[j] = ModP(row256[j] - f * globalPairBasis[bOff + j], p);
                }
                bool inserted = false;
                for (int j = 0; j < 256; j++)
                {
                    if (row256[j] == 0)
                        continue;
                    int sc = inv[row256[j]];
                    int dst = 256 * gpDim;
                    for (int k = 0; k < 256; k++)
                        globalPairBasis[dst + k] = row256[k] * sc % p;
                    globalPairPiv[gpDim++] = j;
                    inserted = true;
                    break;
                }
                if (!inserted)
                    return false;
            }
            if (matRankSum < 64 || legDim < 16 || gpDim < n)
                return false;
        }
        return true;
    }

    // Ensure every deficient or span-deficient <2, 2, 2> block has >= 7 potentially active products
    // and editable support open across all 4 coordinates on span-deficient blocks.
    private static void EnsureWindowCovers216Blocks(int[] x, int[] terms, bool[] mask, BlockScan scan, Random rng)
    {
        if (scan.DeficientCount == 0 && scan.SpanDeficientCount == 0)
            return;
        ulong windowMask = 0;
        for (int i = 0; i < terms.Length; i++)
            windowMask |= 1UL << (terms[i] / 48);

        if (scan.SpanDeficientCount > 0 && scan.WorstSpanBlock >= 0)
        {
            var sbc = SubCoords216[scan.WorstSpanBlock];
            int openLimit = Math.Min(4, terms.Length);
            for (int i = 0; i < openLimit; i++)
                for (int leg = 0; leg < 3; leg++)
                {
                    var ca = sbc[leg];
                    int off = 48 * i + 16 * leg;
                    for (int h = 0; h < 4; h++)
                        mask[off + ca[h]] = true;
                }
        }
        if (scan.DeficientCount == 0)
            return;

        Span<int> candidatesToOpen = stackalloc int[terms.Length];
        int coveredBlocks = 0;
        for (int b = 0; b < 216 && coveredBlocks < 8; b++)
        {
            ulong aMask = scan.AllActiveMasks[b];
            if (BitOperations.PopCount(aMask) >= 7)
                continue;
            coveredBlocks++;
            int unchangedActive = BitOperations.PopCount(aMask & ~windowMask);
            var bc = SubCoords216[b];
            int eligibleInWindow = 0;
            int candCount = 0;
            for (int i = 0; i < terms.Length; i++)
            {
                bool allThreeOpen = true;
                for (int leg = 0; leg < 3; leg++)
                {
                    var ca = bc[leg];
                    int off = 48 * i + 16 * leg;
                    if (!mask[off + ca[0]] && !mask[off + ca[1]] && !mask[off + ca[2]] && !mask[off + ca[3]])
                    {
                        allThreeOpen = false;
                        break;
                    }
                }
                if (allThreeOpen)
                    eligibleInWindow++;
                else
                    candidatesToOpen[candCount++] = i;
            }
            int deficit = 7 - (unchangedActive + eligibleInWindow);
            for (int k = 0; k < deficit && k < candCount; k++)
            {
                int pick = k + rng.Next(candCount - k);
                (candidatesToOpen[k], candidatesToOpen[pick]) = (candidatesToOpen[pick], candidatesToOpen[k]);
                int wi = candidatesToOpen[k];
                for (int leg = 0; leg < 3; leg++)
                {
                    var ca = bc[leg];
                    int off = 48 * wi + 16 * leg;
                    if (!mask[off + ca[0]] && !mask[off + ca[1]] && !mask[off + ca[2]] && !mask[off + ca[3]])
                    {
                        int c1 = rng.Next(4);
                        mask[off + ca[c1]] = true;
                        mask[off + ca[c1 ^ 3]] = true;
                    }
                }
            }
        }
    }

    private static int MatrixRank4Mod(ReadOnlySpan<int> m16, int p)
    {
        Span<int> m = stackalloc int[16];
        m16.CopyTo(m);
        int rk = 0;
        for (int c = 0; c < 4 && rk < 4; c++)
        {
            int piv = rk;
            while (piv < 4 && m[4 * piv + c] == 0)
                piv++;
            if (piv == 4)
                continue;
            if (piv != rk)
                for (int j = c; j < 4; j++)
                    (m[4 * rk + j], m[4 * piv + j]) = (m[4 * piv + j], m[4 * rk + j]);
            int pv = m[4 * rk + c];
            for (int i = rk + 1; i < 4; i++)
            {
                int v = m[4 * i + c];
                if (v == 0)
                    continue;
                for (int j = c + 1; j < 4; j++)
                    m[4 * i + j] = ModP(m[4 * i + j] * pv - v * m[4 * rk + j], p);
                m[4 * i + c] = 0;
            }
            rk++;
        }
        return rk;
    }

    private static int MinMatrixRankSumAllLegs(ReadOnlySpan<int> x, int p)
    {
        int minSum = int.MaxValue;
        for (int a = 0; a < 3; a++)
        {
            int s = 0;
            for (int off = 16 * a; off < x.Length; off += 48)
                s += MatrixRank4Mod(x.Slice(off, 16), p);
            if (s < minSum)
                minSum = s;
        }
        return minSum;
    }

    private static ReadOnlySpan<byte> CertifiedF11Split46CoreSha256 =>
    [
        0x6e, 0x69, 0x8b, 0x8f, 0x1e, 0x70, 0x82, 0xfb,
        0x17, 0xe1, 0x8a, 0x44, 0xe5, 0x72, 0x1e, 0x11,
        0x09, 0xe7, 0xfb, 0x19, 0x60, 0xf7, 0xa7, 0x90,
        0x58, 0x99, 0xb9, 0xca, 0x5c, 0xdb, 0x0e, 0x41,
    ];

    internal static bool IsCertifiedF11Split46Core(ReadOnlySpan<int> x, int p, ulong corePool, int worstBlock)
    {
        if (p != 11 || x.Length != 46 * 48 || worstBlock != 169 || BitOperations.PopCount(corePool) != 42)
            return false;
        byte[][] rows = new byte[42][];
        int idx = 0;
        for (ulong bits = corePool; bits != 0; bits &= bits - 1)
        {
            int t = BitOperations.TrailingZeroCount(bits);
            int baseOff = 48 * t;
            int leadA = 0, leadB = 0;
            for (int i = 0; i < 16; i++)
            {
                int v = ModP(x[baseOff + i], 11);
                if (v != 0)
                {
                    leadA = v;
                    break;
                }
            }
            for (int i = 0; i < 16; i++)
            {
                int v = ModP(x[baseOff + 16 + i], 11);
                if (v != 0)
                {
                    leadB = v;
                    break;
                }
            }
            if (leadA == 0 || leadB == 0)
                return false;
            int invA = InvP(leadA, 11);
            int invB = InvP(leadB, 11);
            int scaleC = leadA * leadB % 11;
            byte[] row = new byte[48];
            for (int i = 0; i < 16; i++)
            {
                row[i] = (byte)(ModP(x[baseOff + i], 11) * invA % 11);
                row[16 + i] = (byte)(ModP(x[baseOff + 16 + i], 11) * invB % 11);
                row[32 + i] = (byte)(ModP(x[baseOff + 32 + i], 11) * scaleC % 11);
            }
            rows[idx++] = row;
        }
        Array.Sort(rows, static (a, b) => a.AsSpan().SequenceCompareTo(b));
        Span<byte> packed = stackalloc byte[42 * 48];
        for (int r = 0; r < 42; r++)
            rows[r].CopyTo(packed.Slice(r * 48, 48));
        Span<byte> digest = stackalloc byte[32];
        System.Security.Cryptography.SHA256.HashData(packed, digest);
        return digest.SequenceEqual(CertifiedF11Split46CoreSha256);
    }

    internal static bool HasTwoLegProjectedOffBlockDrop(int[] x, int[] residual, int p, ReadOnlySpan<int> termOffsets)
    {
        int n = x.Length / 48;
        if (n is < 13 or > 64 || x.Length != 48 * n)
            return false;
        var scan = Scan216Blocks(x, residual, p);
        var coords = SubCoords216[scan.WorstBlock];
        int[,] offLegs = new int[n, 48];
        for (int t = 0; t < n; t++)
        {
            for (int i = 0; i < 48; i++)
                offLegs[t, i] = ModP(x[48 * t + i], p);
            for (int a = 0; a < 3; a++)
                foreach (int c in coords[a])
                    offLegs[t, 16 * a + c] = 0;
        }
        ulong donors = 0;
        foreach (int off in termOffsets)
        {
            int t = off / 48;
            if (((scan.WorstActive >> t) & 1UL) == 0)
                donors |= 1UL << t;
        }
        int ProjRank(int axis, int omit)
        {
            Span<int> basis = stackalloc int[16 * 16];
            Span<int> piv = stackalloc int[16];
            Span<int> row = stackalloc int[16];
            int rk = 0;
            for (ulong bits = donors; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                if (t == omit)
                    continue;
                for (int c = 0; c < 16; c++)
                    row[c] = offLegs[t, 16 * axis + c];
                for (int r = 0; r < rk; r++)
                {
                    int f = row[piv[r]];
                    if (f == 0)
                        continue;
                    int bOff = 16 * r;
                    for (int c = 0; c < 16; c++)
                        row[c] = ModP(row[c] - f * basis[bOff + c], p);
                }
                for (int c = 0; c < 16; c++)
                {
                    if (row[c] == 0)
                        continue;
                    int inv = InvP(row[c], p);
                    for (int j = 0; j < 16; j++)
                        basis[16 * rk + j] = row[j] * inv % p;
                    piv[rk++] = c;
                    break;
                }
            }
            return rk;
        }
        Span<int> baseRk = [ProjRank(0, -1), ProjRank(1, -1), ProjRank(2, -1)];
        for (ulong bits = donors; bits != 0; bits &= bits - 1)
        {
            int t = BitOperations.TrailingZeroCount(bits);
            int drops = 0;
            for (int a = 0; a < 3; a++)
                if (ProjRank(a, t) < baseRk[a])
                    drops++;
            if (drops >= 2)
                return true;
        }
        return false;
    }

    // Select a compound/Koszul-screened grouped window (active local products + projected-rank-screened
    // donors, enforcing the 9-donor single-leg drop screen at width 13 and, on the certified 46-product
    // F11 Split core, also at width 14 before escalating to 10..12 donors with projected off-block ranks <= 6)
    // when all residual errors sit inside one deficient <2, 2, 2> block with zero two-leg donors.
    internal static bool TrySelectIsolatedGroupedTerms(int[] x, int[] residual, int p, int seed, out int[] termOffsets)
    {
        termOffsets = [];
        int n = x.Length / 48;
        if (n is < 13 or > 64 || x.Length != 48 * n || p is < 3 or > 13)
            return false;
        var scan = Scan216Blocks(x, residual, p);
        if (scan.MinActive is < 4 or > 6 || scan.WorstTwoLeg != 0)
            return false;
        var coords = SubCoords216[scan.WorstBlock];
        int blockErrors = 0;
        foreach (int u0 in coords[0])
            foreach (int u1 in coords[1])
                foreach (int u2 in coords[2])
                    if (residual[(u0 << 8) | (u1 << 4) | u2] != 0)
                        blockErrors++;
        if (blockErrors == 0 || blockErrors != residual.Count(v => v != 0))
            return false;

        int[,] offLegs = new int[n, 48];
        ulong pool = 0;
        for (int t = 0; t < n; t++)
        {
            for (int i = 0; i < 48; i++)
                offLegs[t, i] = ModP(x[48 * t + i], p);
            for (int a = 0; a < 3; a++)
                foreach (int c in coords[a])
                    offLegs[t, 16 * a + c] = 0;
            bool isActive = ((scan.WorstActive >> t) & 1UL) != 0;
            if (isActive)
            {
                for (int i = 0; i < 48; i++)
                    if (offLegs[t, i] != 0)
                        return false;
            }
            else
            {
                pool |= 1UL << t;
            }
        }
        if (pool == 0)
            return false;

        var pickRng = new Random(seed ^ 0x6c8e9cf5);
        int PickBit(ulong mask)
        {
            int cnt = BitOperations.PopCount(mask);
            int skip = cnt <= 1 ? 0 : pickRng.Next(cnt);
            while (skip-- > 0)
                mask &= mask - 1;
            return BitOperations.TrailingZeroCount(mask);
        }

        static int ExtractBits(ulong mask, Span<int> dest)
        {
            int count = 0;
            for (ulong bits = mask; bits != 0; bits &= bits - 1)
                dest[count++] = BitOperations.TrailingZeroCount(bits);
            return count;
        }

        int ProjectedRank(ulong group, int axis, int omit = -1)
        {
            Span<int> basis = stackalloc int[16 * 16];
            Span<int> piv = stackalloc int[16];
            Span<int> row = stackalloc int[16];
            int rk = 0;
            for (ulong bits = group; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                if (t == omit)
                    continue;
                for (int c = 0; c < 16; c++)
                    row[c] = offLegs[t, 16 * axis + c];
                for (int r = 0; r < rk; r++)
                {
                    int f = row[piv[r]];
                    if (f == 0)
                        continue;
                    int bOff = 16 * r;
                    for (int c = 0; c < 16; c++)
                        row[c] = ModP(row[c] - f * basis[bOff + c], p);
                }
                for (int c = 0; c < 16; c++)
                {
                    if (row[c] == 0)
                        continue;
                    int inv = InvP(row[c], p);
                    for (int j = 0; j < 16; j++)
                        basis[16 * rk + j] = row[j] * inv % p;
                    piv[rk++] = c;
                    break;
                }
            }
            return rk;
        }

        bool PassesNine(ulong group)
        {
            Span<int> baseRk = [ProjectedRank(group, 0), ProjectedRank(group, 1), ProjectedRank(group, 2)];
            if (baseRk[0] > 6 || baseRk[1] > 6 || baseRk[2] > 6)
                return false;
            for (ulong bits = group; bits != 0; bits &= bits - 1)
            {
                int t = BitOperations.TrailingZeroCount(bits);
                int drops = 0;
                for (int a = 0; a < 3; a++)
                    if (ProjectedRank(group, a, omit: t) < baseRk[a])
                        drops++;
                if (drops >= 2)
                    return false;
            }
            return true;
        }

        const int MaxProjRank = 6;
        int[] bases = new int[3 * MaxProjRank * 16];
        int[] pivots = new int[3 * MaxProjRank];
        int PushAxis(int t, int axis, int rank, int cap)
        {
            Span<int> row = stackalloc int[16];
            for (int c = 0; c < 16; c++)
                row[c] = offLegs[t, 16 * axis + c];
            int axisBase = axis * MaxProjRank;
            for (int r = 0; r < rank; r++)
            {
                int f = row[pivots[axisBase + r]];
                if (f == 0)
                    continue;
                int bOff = (axisBase + r) * 16;
                for (int c = 0; c < 16; c++)
                    row[c] = ModP(row[c] - f * bases[bOff + c], p);
            }
            for (int c = 0; c < 16; c++)
            {
                if (row[c] == 0)
                    continue;
                if (rank < cap)
                {
                    int inv = InvP(row[c], p);
                    int dst = (axisBase + rank) * 16;
                    for (int j = 0; j < 16; j++)
                        bases[dst + j] = row[j] * inv % p;
                    pivots[axisBase + rank] = c;
                }
                return rank + 1;
            }
            return rank;
        }

        int visitsLeft = 32_768;
        ulong ExtendGroup(int t, ulong avail, int needed, int cap, int rx, int ry, int rz)
        {
            if (--visitsLeft < 0 ||
                (rx = PushAxis(t, 0, rx, cap)) > cap ||
                (ry = PushAxis(t, 1, ry, cap)) > cap ||
                (rz = PushAxis(t, 2, rz, cap)) > cap)
                return 0;
            if (needed == 1)
                return 1UL << t;
            while (visitsLeft > 0 && BitOperations.PopCount(avail) >= needed - 1)
            {
                int next = BitOperations.TrailingZeroCount(avail);
                avail &= avail - 1;
                ulong rest = ExtendGroup(next, avail, needed - 1, cap, rx, ry, rz);
                if (rest != 0)
                    return rest | (1UL << t);
            }
            return 0;
        }

        int secondSeed = unchecked(seed ^ (int)0x9e3779b9);
        bool TryAcceptDonors(ulong donors, int maxTotal, out int[] acceptedOffsets)
        {
            acceptedOffsets = [];
            if (donors == 0)
                return false;
            ulong window = scan.WorstActive | donors;
            int total = BitOperations.PopCount(window);
            if (total > maxTotal)
                return false;
            int[] candidate = new int[total];
            int idx = 0;
            for (ulong bits = window; bits != 0; bits &= bits - 1)
                candidate[idx++] = 48 * BitOperations.TrailingZeroCount(bits);
            // Screen against both the shared solver seed and an independent second projection seed
            // so marginal dead windows do not pass selection only to fail inside the solver.
            if (IsWindowCompoundDead(x, residual, p, candidate, seed) ||
                IsWindowCompoundDead(x, residual, p, candidate, secondSeed))
                return false;
            acceptedOffsets = candidate;
            return true;
        }

        ulong GrowGroup(ulong group, int targetDonors, int maxProjRank)
        {
            while (BitOperations.PopCount(group) < targetDonors)
            {
                ulong best = 0;
                int bestSum = int.MaxValue;
                for (ulong bits = pool & ~group; bits != 0; bits &= bits - 1)
                {
                    int t = BitOperations.TrailingZeroCount(bits);
                    ulong cand = group | (1UL << t);
                    int r0 = ProjectedRank(cand, 0);
                    if (r0 > maxProjRank)
                        continue;
                    int r1 = ProjectedRank(cand, 1);
                    if (r1 > maxProjRank)
                        continue;
                    int r2 = ProjectedRank(cand, 2);
                    if (r2 > maxProjRank)
                        continue;
                    int sum = r0 + r1 + r2;
                    if (sum < bestSum)
                    {
                        bestSum = sum;
                        best = 0;
                    }
                    if (sum == bestSum)
                        best |= 1UL << t;
                }
                if (best == 0)
                    return 0;
                group |= 1UL << PickBit(best);
            }
            return group;
        }

        Span<int> poolItems = stackalloc int[BitOperations.PopCount(pool)];
        Span<int> rem2Items = stackalloc int[64];
        Span<int> t1Members = stackalloc int[6];
        Span<int> t2Members = stackalloc int[6];
        Span<ulong> cands54 = stackalloc ulong[90];
        Span<int> g1Bits = stackalloc int[6];
        int poolLen = ExtractBits(pool, poolItems);
        pickRng.Shuffle(poolItems[..poolLen]);
        int first = poolItems[0];
        ulong remPool = pool ^ (1UL << first);
        bool needNine = scan.MinActive == 4 && n == 46;
        bool certifiedSplit46 = needNine && IsCertifiedF11Split46Core(x, p, pool, scan.WorstBlock);
        ulong team1 = 0, team2 = 0;
        for (int cap = needNine ? 3 : 1; cap <= 3; cap++)
        {
            int d = 7 - scan.MinActive + cap;
            if (scan.MinActive + d > 13)
                break;
            visitsLeft = 32_768;
            ulong g1 = ExtendGroup(first, remPool, d, cap, 0, 0, 0);
            if (g1 == 0)
                continue;
            if (!needNine && TryAcceptDonors(g1, 13, out termOffsets))
                return true;
            if (d == 6)
            {
                team1 = g1;
                ulong rem2Mask = pool & ~g1;
                if (BitOperations.PopCount(rem2Mask) >= 6)
                {
                    int rem2Len = ExtractBits(rem2Mask, rem2Items);
                    pickRng.Shuffle(rem2Items[..rem2Len]);
                    for (int ai = 0; ai < rem2Len && team2 == 0; ai++)
                    {
                        int anchor2 = rem2Items[ai];
                        visitsLeft = 32_768;
                        team2 = ExtendGroup(anchor2, rem2Mask ^ (1UL << anchor2), 6, 3, 0, 0, 0);
                    }
                    if (team2 != 0)
                    {
                        int t1Len = ExtractBits(g1, t1Members);
                        int t2Len = ExtractBits(team2, t2Members);
                        int c54Len = 0;
                        for (int i1 = 0; i1 < t1Len; i1++)
                        {
                            ulong f5 = g1 ^ (1UL << t1Members[i1]);
                            for (int j1 = 0; j1 < t2Len; j1++)
                                for (int j2 = j1 + 1; j2 < t2Len; j2++)
                                    cands54[c54Len++] = f5 | (team2 ^ (1UL << t2Members[j1]) ^ (1UL << t2Members[j2]));
                        }
                        pickRng.Shuffle(cands54[..c54Len]);
                        int tested54 = 0;
                        for (int ci = 0; ci < c54Len && tested54 < 8; ci++)
                        {
                            if (!PassesNine(cands54[ci]))
                                continue;
                            tested54++;
                            if (TryAcceptDonors(cands54[ci], 13, out termOffsets))
                                return true;
                        }
                    }
                }
                // Probe non-(5+4) nine-donor families without replacement over anchor omissions.
                int g1Count = ExtractBits(g1 ^ (1UL << first), g1Bits);
                pickRng.Shuffle(g1Bits[..g1Count]);
                for (int alt = 0; alt < Math.Min(2, g1Count); alt++)
                {
                    ulong seedBase = g1 ^ (1UL << g1Bits[alt]);
                    if (alt == 1 && g1Count > 2)
                        seedBase ^= 1UL << g1Bits[2];
                    ulong grown9 = GrowGroup(seedBase, 9, 6);
                    if (grown9 != 0 && PassesNine(grown9) && TryAcceptDonors(grown9, 13, out termOffsets))
                        return true;
                }
            }
        }

        // When every <= 13-product grouped window is excluded by the compound/Koszul rank cuts
        // (for instance on the certified 46-product F11 Split parent, where <= 9 donors are
        // unconditionally dead), sample distinct width-14 (5+5 and 6+4) two-team windows strictly
        // without replacement before falling back to width-15 (6+5) and width-16 (6+6).
        if (team1 != 0 && team2 != 0)
        {
            Span<int> t1 = stackalloc int[6];
            Span<int> t2 = stackalloc int[6];
            int len1 = ExtractBits(team1, t1);
            int len2 = ExtractBits(team2, t2);

            // All 36 distinct (5 + 5) and 30 distinct (6 + 4 / 4 + 6) width-14 candidates for (team1, team2).
            Span<ulong> width14 = stackalloc ulong[66];
            int w14Len = 0;
            for (int i = 0; i < len1; i++)
                for (int j = 0; j < len2; j++)
                    width14[w14Len++] = (team1 ^ (1UL << t1[i])) | (team2 ^ (1UL << t2[j]));
            for (int j1 = 0; j1 < len2; j1++)
                for (int j2 = j1 + 1; j2 < len2; j2++)
                    width14[w14Len++] = team1 | (team2 ^ (1UL << t2[j1]) ^ (1UL << t2[j2]));
            for (int i1 = 0; i1 < len1; i1++)
                for (int i2 = i1 + 1; i2 < len1; i2++)
                    width14[w14Len++] = (team1 ^ (1UL << t1[i1]) ^ (1UL << t1[i2])) | team2;
            pickRng.Shuffle(width14[..w14Len]);
            for (int ci = 0; ci < w14Len; ci++)
            {
                if (certifiedSplit46 && !PassesNine(width14[ci]))
                    continue;
                if (TryAcceptDonors(width14[ci], 14, out termOffsets))
                    return true;
            }

            // Width-15 (6 + 5 / 5 + 6) without replacement.
            Span<ulong> width15 = stackalloc ulong[12];
            int w15Len = 0;
            for (int j = 0; j < len2; j++)
                width15[w15Len++] = team1 | (team2 ^ (1UL << t2[j]));
            for (int i = 0; i < len1; i++)
                width15[w15Len++] = (team1 ^ (1UL << t1[i])) | team2;
            pickRng.Shuffle(width15[..w15Len]);
            for (int ci = 0; ci < w15Len; ci++)
                if (TryAcceptDonors(width15[ci], 15, out termOffsets))
                    return true;

            if (TryAcceptDonors(team1 | team2, 16, out termOffsets))
                return true;
        }
        if (team1 != 0)
        {
            for (int targetDonors = 10; targetDonors <= 12; targetDonors++)
            {
                ulong grownWide = GrowGroup(team1, targetDonors, 6);
                if (grownWide == 0 || (certifiedSplit46 && targetDonors == 10 && !PassesNine(grownWide)))
                    continue;
                if (TryAcceptDonors(grownWide, 4 + targetDonors, out termOffsets))
                    return true;
            }
        }
        return false;
    }

    internal readonly record struct TuckerSolveStats(
        bool EnteredSolver,
        bool TunedPresolve,
        int Terms,
        int CoreCells,
        CpSolverStatus Status,
        double BuildAndScreenMs,
        double SolverWallMs,
        double DeterministicTime,
        long Branches,
        long Conflicts);

    internal static long TuckerSolvesRun => Volatile.Read(ref tuckerSolvesRun);
    internal static long TuckerWidePresolveTuned => Volatile.Read(ref tuckerWidePresolveTuned);
    internal static long TuckerEnteredBranching => Volatile.Read(ref tuckerEnteredBranching);
    internal static long TuckerTotalBranches => Volatile.Read(ref tuckerTotalBranches);
    internal static long TuckerTotalConflicts => Volatile.Read(ref tuckerTotalConflicts);
    internal static long TuckerTotalSolverWallMicros => Volatile.Read(ref tuckerTotalSolverWallMicros);

    private static long tuckerSolvesRun;
    private static long tuckerWidePresolveTuned;
    private static long tuckerEnteredBranching;
    private static long tuckerTotalBranches;
    private static long tuckerTotalConflicts;
    private static long tuckerTotalSolverWallMicros;

    // Exact Tucker subspace compression (16x16x16 -> d0 x d1 x d2, d_a <= k):
    // every rank-<=k decomposition of G_S = R + sum_{t in S} P_t projects without loss of
    // generality into U_0 x U_1 x U_2 (U_a = im((G_S)_{(a)})), reducing 4,096 cubic equations
    // to d0*d1*d2 <= k^3 completely unlocked equations with monic + order symmetry breaking.
    internal static int[]? SolveTuckerCompressed(int[] x, int[] residual, int p, int[] termOffsets,
        int seed, Stopwatch watch, long deadline, int workers) =>
        SolveTuckerCompressed(x, residual, p, termOffsets, seed, watch, deadline, workers, out _, skipCompoundScreen: false);

    internal static int[]? SolveTuckerCompressed(int[] x, int[] residual, int p, int[] termOffsets,
        int seed, Stopwatch watch, long deadline, int workers, out TuckerSolveStats stats, bool skipCompoundScreen = false)
    {
        stats = default;
        long startStamp = Stopwatch.GetTimestamp();
        int k = termOffsets.Length;
        if (k is < 2 or > 16 || watch.ElapsedMilliseconds + 25 >= deadline)
            return null;

        int[] goal = (int[])residual.Clone();
        foreach (int t in termOffsets)
            for (int i = 0; i < 16; i++)
                if (x[t + i] != 0)
                    for (int j = 0; j < 16; j++)
                        if (x[t + 16 + j] != 0)
                        {
                            int ab = x[t + i] * x[t + 16 + j];
                            for (int l = 0; l < 16; l++)
                                goal[256 * i + 16 * j + l] += ab * x[t + 32 + l];
                        }
        for (int u = 0; u < 4096; u++)
            goal[u] %= p;

        // Compute RREF row basis B_a (d_a x 16) and pivot columns P_a[0..d_a-1] on each mode a.
        var bases = new int[3][];
        var pivots = new int[3][];
        var dims = new int[3];
        int[] work = new int[256 * 16];
        for (int a = 0; a < 3; a++)
        {
            Array.Clear(work);
            for (int h = 0; h < 256; h++)
                for (int i = 0; i < 16; i++)
                    work[h * 16 + i] = goal[IndexMode(a, i, h)];

            int rk = 0;
            var pivList = new List<int>(16);
            for (int col = 0; col < 16 && rk < 256; col++)
            {
                int piv = rk;
                while (piv < 256 && work[piv * 16 + col] == 0)
                    piv++;
                if (piv == 256)
                    continue;
                if (piv != rk)
                    for (int j = col; j < 16; j++)
                        (work[rk * 16 + j], work[piv * 16 + j]) = (work[piv * 16 + j], work[rk * 16 + j]);
                int inv = InvP(work[rk * 16 + col], p);
                for (int j = col; j < 16; j++)
                    work[rk * 16 + j] = work[rk * 16 + j] * inv % p;
                for (int r = 0; r < 256; r++)
                {
                    if (r == rk || work[r * 16 + col] == 0)
                        continue;
                    int f = work[r * 16 + col];
                    for (int j = col; j < 16; j++)
                        work[r * 16 + j] = ModP(work[r * 16 + j] - f * work[rk * 16 + j], p);
                }
                pivList.Add(col);
                rk++;
                if (rk > k)
                    return null; // Flattening rank > k proves no exact k-product repair exists!
            }
            if (rk == 0)
                return null;
            dims[a] = rk;
            pivots[a] = [.. pivList];
            bases[a] = new int[rk * 16];
            Array.Copy(work, bases[a], rk * 16);
        }

        int d0 = dims[0], d1 = dims[1], d2 = dims[2];
        int coreCells = d0 * d1 * d2;
        int maxCoreCells = k <= 13 ? 1800 : 1200;
        if (coreCells > maxCoreCells)
            return null;

        if (!skipCompoundScreen)
        {
            int[] core = new int[coreCells];
            for (int i = 0; i < d0; i++)
                for (int j = 0; j < d1; j++)
                    for (int l = 0; l < d2; l++)
                        core[(i * d1 + j) * d2 + l] = goal[(pivots[0][i] << 8) | (pivots[1][j] << 4) | pivots[2][l]];
            if (IsCoreCompoundDead(core, d0, d1, d2, p, k, seed))
                return null;
        }

        int radius = p / 2;
        int Signed(int v) => v > radius ? v - p : v;
        var model = new CpModel();

        var uVars = new IntVar[k, d0];
        var vVars = new IntVar[k, d1];
        var wVars = new IntVar[k, d2];
        var leadIndices = new IntVar[k];

        for (int s = 0; s < k; s++)
        {
            int t = termOffsets[s];
            // Mode 0 variables with monic leading +1 gauge fixing and leading-index tracking.
            var uPres = new BoolVar[d0];
            var uFirst = new BoolVar[d0];
            for (int i = 0; i < d0; i++)
            {
                uVars[s, i] = model.NewIntVar(-radius, radius, "");
                uPres[i] = model.NewBoolVar("");
                uFirst[i] = model.NewBoolVar("");
                model.Add(uVars[s, i] != 0).OnlyEnforceIf(uPres[i]);
                model.Add(uVars[s, i] == 0).OnlyEnforceIf(uPres[i].Not());
                model.Add(uVars[s, i] == 1).OnlyEnforceIf(uFirst[i]);
                for (int prev = 0; prev < i; prev++)
                    model.AddImplication(uFirst[i], uPres[prev].Not());
                model.AddHint(uVars[s, i], Signed(x[t + pivots[0][i]]));
            }
            model.AddExactlyOne(uFirst);
            leadIndices[s] = model.NewIntVar(0, d0 - 1, "");
            model.Add(leadIndices[s] == LinearExpr.WeightedSum(uFirst, Enumerable.Range(0, d0).Select(i => (long)i).ToArray()));
            if (s > 0)
                model.Add(leadIndices[s - 1] <= leadIndices[s]);

            // Mode 1 variables with monic leading +1 gauge fixing.
            var vPres = new BoolVar[d1];
            var vFirst = new BoolVar[d1];
            for (int j = 0; j < d1; j++)
            {
                vVars[s, j] = model.NewIntVar(-radius, radius, "");
                vPres[j] = model.NewBoolVar("");
                vFirst[j] = model.NewBoolVar("");
                model.Add(vVars[s, j] != 0).OnlyEnforceIf(vPres[j]);
                model.Add(vVars[s, j] == 0).OnlyEnforceIf(vPres[j].Not());
                model.Add(vVars[s, j] == 1).OnlyEnforceIf(vFirst[j]);
                for (int prev = 0; prev < j; prev++)
                    model.AddImplication(vFirst[j], vPres[prev].Not());
                model.AddHint(vVars[s, j], Signed(x[t + 16 + pivots[1][j]]));
            }
            model.AddExactlyOne(vFirst);

            // Mode 2 variables absorb the product scalar.
            var wPres = new BoolVar[d2];
            for (int l = 0; l < d2; l++)
            {
                wVars[s, l] = model.NewIntVar(-radius, radius, "");
                wPres[l] = model.NewBoolVar("");
                model.Add(wVars[s, l] != 0).OnlyEnforceIf(wPres[l]);
                model.Add(wVars[s, l] == 0).OnlyEnforceIf(wPres[l].Not());
                model.AddHint(wVars[s, l], Signed(x[t + 32 + pivots[2][l]]));
            }
            model.AddBoolOr(wPres);
        }

        // Pre-multiply uvPairs[s, i, j] = uVars[s, i] * vVars[s, j] (reduces k*d0*d1*d2 ternary mults to binary mults!).
        int max2 = radius * radius;
        int max3 = max2 * radius;
        var uvPairs = new IntVar[k, d0, d1];
        for (int s = 0; s < k; s++)
            for (int i = 0; i < d0; i++)
                for (int j = 0; j < d1; j++)
                {
                    var uv = model.NewIntVar(-max2, max2, "");
                    model.AddMultiplicationEquality(uv, uVars[s, i], vVars[s, j]);
                    uvPairs[s, i, j] = uv;
                }

        int qBound = (k * max3 + p - 1) / p;
        for (int i = 0; i < d0; i++)
        {
            if (watch.ElapsedMilliseconds >= deadline)
                return null;
            int p0 = pivots[0][i];
            for (int j = 0; j < d1; j++)
            {
                int p1 = pivots[1][j];
                for (int l = 0; l < d2; l++)
                {
                    int rhs = goal[256 * p0 + 16 * p1 + pivots[2][l]];
                    var prods = new LinearExpr[k];
                    for (int s = 0; s < k; s++)
                    {
                        var term = model.NewIntVar(-max3, max3, "");
                        model.AddMultiplicationEquality(term, uvPairs[s, i, j], wVars[s, l]);
                        prods[s] = term;
                    }
                    var q = model.NewIntVar(-qBound, qBound, "");
                    model.Add(LinearExpr.Sum(prods) == rhs + p * q);
                }
            }
        }

        long rem = deadline - watch.ElapsedMilliseconds;
        if (rem <= 15)
            return null;
        double buildMs = Stopwatch.GetElapsedTime(startStamp).TotalMilliseconds;
        // Wide trilinear Tucker models (e.g. k >= 14 on a 10x10x10 core -> >= 14,000 int_prod constraints)
        // already carry explicit monic + leading-index symmetry breaking; disable quadratic domain probing,
        // graph symmetry search, LP linearization, and multi-pass presolve so 650 ms budgets enter CDCL search.
        bool tuneWidePresolve = k >= 14 || k * coreCells >= 8000;
        string extraParams = tuneWidePresolve
            ? " cp_model_probing_level:0 max_presolve_iterations:1 symmetry_level:0 linearization_level:0"
            : "";
        var solver = new CpSolver
        {
            StringParameters = FormattableString.Invariant(
                $"num_search_workers:{workers} random_seed:{seed} max_time_in_seconds:{rem / 1000.0}{extraParams}")
        };
        var status = solver.Solve(model);
        double solverWallMs = solver.WallTime() * 1000.0;
        double detTime = solver.Response?.DeterministicTime ?? 0.0;
        long branches = solver.NumBranches();
        long conflicts = solver.NumConflicts();
        stats = new(
            EnteredSolver: true,
            TunedPresolve: tuneWidePresolve,
            Terms: k,
            CoreCells: coreCells,
            Status: status,
            BuildAndScreenMs: buildMs,
            SolverWallMs: solverWallMs,
            DeterministicTime: detTime,
            Branches: branches,
            Conflicts: conflicts);
        Interlocked.Increment(ref tuckerSolvesRun);
        if (tuneWidePresolve)
            Interlocked.Increment(ref tuckerWidePresolveTuned);
        if (branches > 0)
            Interlocked.Increment(ref tuckerEnteredBranching);
        Interlocked.Add(ref tuckerTotalBranches, branches);
        Interlocked.Add(ref tuckerTotalConflicts, conflicts);
        Interlocked.Add(ref tuckerTotalSolverWallMicros, (long)(solverWallMs * 1000.0));
        if (status is not (CpSolverStatus.Optimal or CpSolverStatus.Feasible))
            return null;

        // Lift compressed factors back to F_p^16 via B_a^T.
        int[] candidate = (int[])x.Clone();
        for (int s = 0; s < k; s++)
        {
            int t = termOffsets[s];
            Array.Clear(candidate, t, 48);
            for (int i = 0; i < d0; i++)
            {
                int val = ModP((int)solver.Value(uVars[s, i]), p);
                if (val == 0)
                    continue;
                for (int c = 0; c < 16; c++)
                    candidate[t + c] = (candidate[t + c] + val * bases[0][i * 16 + c]) % p;
            }
            for (int j = 0; j < d1; j++)
            {
                int val = ModP((int)solver.Value(vVars[s, j]), p);
                if (val == 0)
                    continue;
                for (int c = 0; c < 16; c++)
                    candidate[t + 16 + c] = (candidate[t + 16 + c] + val * bases[1][j * 16 + c]) % p;
            }
            for (int l = 0; l < d2; l++)
            {
                int val = ModP((int)solver.Value(wVars[s, l]), p);
                if (val == 0)
                    continue;
                for (int c = 0; c < 16; c++)
                    candidate[t + 32 + c] = (candidate[t + 32 + c] + val * bases[2][l * 16 + c]) % p;
            }
        }
        return Residual(candidate, p).All(v => v == 0) ? candidate : null;
    }

    private static readonly int[][] Strassen7Base =
    [
        [1, 0, 0, 1,  1, 0, 0, 1,  1, 0, 0, 1],
        [0, 0, 1, 1,  1, 0, 0, 0,  0, 1, 0, -1],
        [1, 0, 0, 0,  0, 1, 0, -1, 0, 0, 1, 1],
        [0, 0, 0, 1, -1, 0, 1, 0,  1, 1, 0, 0],
        [1, 1, 0, 0,  0, 0, 0, 1, -1, 0, 1, 0],
        [-1, 0, 1, 0, 1, 1, 0, 0,  0, 0, 0, 1],
        [0, 1, 0, -1, 0, 0, 1, 1,  1, 0, 0, 0],
    ];

    private static int[,] BuildStrassenBlockHints(int[] current, int[][] coords, List<int> blockTeam, ulong activeMask, int p, Random rng)
    {
        int teamCount = blockTeam.Count;
        var hints = new int[teamCount, 12];
        // Build a sparse monomial/shear GL_2(F_p)^3 gauge of Strassen's 7-product <2, 2, 2> decomposition.
        Span<int> g = stackalloc int[12];
        Span<int> gInv = stackalloc int[12];
        bool idGauge = rng.Next(2) == 0;
        for (int a = 0; a < 3; a++)
        {
            if (idGauge)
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
                bool swap = rng.Next(2) == 1;
                int s0 = rng.Next(2) == 0 ? 1 : p - 1;
                int s1 = rng.Next(2) == 0 ? 1 : p - 1;
                int sh = rng.Next(2) == 0 ? 0 : rng.Next(1, p);
                g[4 * a] = swap ? sh : s0;
                g[4 * a + 1] = swap ? s0 : sh;
                g[4 * a + 2] = swap ? s1 : 0;
                g[4 * a + 3] = swap ? 0 : s1;
                int det = ModP(g[4 * a] * g[4 * a + 3] - g[4 * a + 1] * g[4 * a + 2], p);
                int invD = InvP(det, p);
                gInv[4 * a] = g[4 * a + 3] * invD % p;
                gInv[4 * a + 1] = ModP(-g[4 * a + 1], p) * invD % p;
                gInv[4 * a + 2] = ModP(-g[4 * a + 2], p) * invD % p;
                gInv[4 * a + 3] = g[4 * a] * invD % p;
            }
        }

        var scheme = new int[7, 12];
        Span<int> m = stackalloc int[4];
        Span<int> tmp = stackalloc int[4];
        for (int j = 0; j < 7; j++)
            for (int a = 0; a < 3; a++)
            {
                for (int h = 0; h < 4; h++)
                    m[h] = ModP(Strassen7Base[j][4 * a + h], p);
                var gl = g.Slice(4 * a, 4);
                var gr = gInv.Slice(4 * ((a + 1) % 3), 4);
                tmp[0] = (gl[0] * m[0] + gl[1] * m[2]) % p;
                tmp[1] = (gl[0] * m[1] + gl[1] * m[3]) % p;
                tmp[2] = (gl[2] * m[0] + gl[3] * m[2]) % p;
                tmp[3] = (gl[2] * m[1] + gl[3] * m[3]) % p;
                scheme[j, 4 * a + 0] = (tmp[0] * gr[0] + tmp[1] * gr[2]) % p;
                scheme[j, 4 * a + 1] = (tmp[0] * gr[1] + tmp[1] * gr[3]) % p;
                scheme[j, 4 * a + 2] = (tmp[2] * gr[0] + tmp[3] * gr[2]) % p;
                scheme[j, 4 * a + 3] = (tmp[2] * gr[1] + tmp[3] * gr[3]) % p;
            }

        // Greedily match the 7 Strassen terms to the first 7 blockTeam slots to maximize leg agreement with current!
        bool[] usedSlot = new bool[Math.Min(7, teamCount)];
        int[] order = [0, 1, 2, 3, 4, 5, 6];
        rng.Shuffle(order);
        foreach (int sj in order)
        {
            int bestS = -1, bestMatch = -1, bestAxis = 0, bestScale = 1;
            for (int s = 0; s < usedSlot.Length; s++)
            {
                if (usedSlot[s])
                    continue;
                int tOff = 48 * blockTeam[s];
                bool isDonor = ((activeMask >> blockTeam[s]) & 1UL) == 0;
                for (int a = 0; a < 3; a++)
                {
                    var ca = coords[a];
                    bool anyCur = false;
                    for (int h = 0; h < 4; h++)
                        if (current[tOff + 16 * a + ca[h]] != 0)
                        {
                            anyCur = true;
                            break;
                        }
                    if (!anyCur)
                        continue;
                    for (int sc = 1; sc < p; sc++)
                    {
                        int eq = 0;
                        bool exactLeg = true;
                        for (int h = 0; h < 4; h++)
                        {
                            int curScaled = current[tOff + 16 * a + ca[h]] * sc % p;
                            if (curScaled == scheme[sj, 4 * a + h])
                                eq++;
                            else
                                exactLeg = false;
                        }
                        int score = (exactLeg ? (isDonor ? 40 : 25) : 0) + eq;
                        if (score > bestMatch)
                        {
                            bestMatch = score;
                            bestS = s;
                            bestAxis = a;
                            bestScale = exactLeg ? sc : 1;
                        }
                    }
                }
                if (bestS < 0)
                    bestS = s;
            }
            if (bestS < 0)
                break;
            usedSlot[bestS] = true;
            int invScale = InvP(bestScale, p);
            int bAx = (bestAxis + 1) % 3;
            for (int a = 0; a < 3; a++)
            {
                int mult = a == bestAxis ? invScale : a == bAx ? bestScale : 1;
                for (int h = 0; h < 4; h++)
                    hints[bestS, 4 * a + h] = scheme[sj, 4 * a + h] * mult % p;
            }
        }
        return hints;
    }

    private static void RestoreRankSumsOffBlockMod(int[] y, int p, bool[,] inBlockCoord, ulong protectedMask, Random rng)
    {
        int n = y.Length / 48;
        for (int a = 0; a < 3; a++)
        {
            int sum = 0;
            for (int t = 0; t < n; t++)
                sum += MatrixRank4Mod(y.AsSpan(48 * t + 16 * a, 16), p);
            if (sum >= 64)
                continue;
            int[] res = Residual(y, p);
            int b = (a + 1) % 3, c = (a + 2) % 3;
            int[] order = Enumerable.Range(0, n).ToArray();
            rng.Shuffle(order);
            foreach (int t in order)
            {
                if (sum >= 64)
                    break;
                int off = 48 * t + 16 * a;
                int rkBefore = MatrixRank4Mod(y.AsSpan(off, 16), p);
                if (rkBefore >= 2)
                    continue;
                bool prot = ((protectedMask >> t) & 1UL) != 0;
                int bestCoord = -1, bestVal = 1, bestDelta = int.MaxValue;
                for (int coord = 0; coord < 16; coord++)
                {
                    if (prot && inBlockCoord[a, coord])
                        continue;
                    if (y[off + coord] != 0)
                        continue;
                    y[off + coord] = 1;
                    int rkAfter = MatrixRank4Mod(y.AsSpan(off, 16), p);
                    y[off + coord] = 0;
                    if (rkAfter <= rkBefore)
                        continue;
                    for (int val = 1; val < p; val++)
                    {
                        int delta = 0;
                        for (int j = 0; j < 16; j++)
                        {
                            int bj = y[48 * t + 16 * b + j];
                            if (bj == 0)
                                continue;
                            for (int k = 0; k < 16; k++)
                            {
                                int prod = val * bj * y[48 * t + 16 * c + k] % p;
                                if (prod == 0)
                                    continue;
                                int id = IndexMode(a, coord, 16 * j + k);
                                if (res[id] == 0)
                                    delta++;
                                else if (res[id] == prod)
                                    delta--;
                            }
                        }
                        if (delta < bestDelta)
                        {
                            bestDelta = delta;
                            bestCoord = coord;
                            bestVal = val;
                        }
                    }
                }
                if (bestCoord >= 0)
                {
                    y[off + bestCoord] = bestVal;
                    for (int j = 0; j < 16; j++)
                    {
                        int bj = y[48 * t + 16 * b + j];
                        if (bj == 0)
                            continue;
                        for (int k = 0; k < 16; k++)
                        {
                            int prod = bestVal * bj * y[48 * t + 16 * c + k] % p;
                            if (prod == 0)
                                continue;
                            int id = IndexMode(a, bestCoord, 16 * j + k);
                            res[id] = ModP(res[id] - prod, p);
                        }
                    }
                    sum++;
                }
            }
        }
    }

    // Nonlinear 2x2x2 block-recruitment CP-SAT solver:
    // (1) Synthesizes a donor-matched GL_2(F_p)^3-gauged 7-product Strassen <2, 2, 2> block
    //     on the existing active products + deficit outside donors (simultaneously opening both
    //     missing 2x2 legs so all 64 block equations hold at t = 0 ms!).
    // (2) Runs 3 alternating-leg purely linear modular CP-SAT passes across the 7 block-team
    //     products + up to 17 outside spillover absorbers (zero multiplication constraints,
    //     complete feasible solution hints on every variable/quotient/miss!), hard-enforcing
    //     all 64 <2, 2, 2> block equations and >= 7 active block products while minimizing
    //     off-block spillover errors and restoring >= 64 matrix-rank sums!
    internal static int[]? SolveBlockRecruitment(int[] current, int[] residual, int p, int score,
        int seed, Stopwatch watch, long deadline, int workers, bool allowExploratoryErrorTradeoff)
    {
        if (watch.ElapsedMilliseconds + 60 >= deadline)
            return null;
        var scan = Scan216Blocks(current, residual, p);
        bool spanRepairMode = scan.DeficientCount == 0 || scan.MinActive >= 7;
        if (spanRepairMode && (scan.SpanDeficientCount == 0 || scan.WorstSpanBlock < 0))
            return null;

        var rng = new Random(seed);
        int n = current.Length / 48;
        int blockId = spanRepairMode ? scan.WorstSpanBlock : scan.WorstBlock;
        var coords = SubCoords216[blockId];
        var inBlockCoord = new bool[3, 16];
        for (int a = 0; a < 3; a++)
            foreach (int c in coords[a])
                inBlockCoord[a, c] = true;

        ulong active = spanRepairMode ? scan.WorstSpanActive : scan.WorstActive;
        int activeCnt = BitOperations.PopCount(active);
        int deficit = Math.Max(0, 7 - activeCnt);

        var blockTeam = new List<int>(7);
        for (ulong b = active; b != 0 && blockTeam.Count < 7; b &= b - 1)
            blockTeam.Add(BitOperations.TrailingZeroCount(b));

        int donorGoal = Math.Min(deficit, n - blockTeam.Count);
        var twoLegList = new List<int>();
        for (ulong b = scan.WorstTwoLeg; b != 0; b &= b - 1)
            twoLegList.Add(BitOperations.TrailingZeroCount(b));
        int[] twoArr = [.. twoLegList];
        rng.Shuffle(twoArr);
        var oneLegList = new List<int>();
        for (ulong b = scan.WorstOneLeg; b != 0; b &= b - 1)
            oneLegList.Add(BitOperations.TrailingZeroCount(b));
        int[] oneArr = [.. oneLegList];
        rng.Shuffle(oneArr);

        var recruitedSet = new HashSet<int>();
        foreach (int d in twoArr.Concat(oneArr))
        {
            if (recruitedSet.Count >= donorGoal)
                break;
            if (!blockTeam.Contains(d))
            {
                blockTeam.Add(d);
                recruitedSet.Add(d);
            }
        }
        for (int t = 0; t < n && recruitedSet.Count < donorGoal; t++)
            if (!blockTeam.Contains(t))
            {
                blockTeam.Add(t);
                recruitedSet.Add(t);
            }

        int teamCount = blockTeam.Count;
        if (teamCount < 7)
            return null;

        // Inject the donor-matched GL_2(F_p)^3-gauged 7-term Strassen <2, 2, 2> decomposition onto blockTeam!
        var strassenHints = BuildStrassenBlockHints(current, coords, blockTeam, active, p, rng);
        int[] work = (int[])current.Clone();
        for (int s = 0; s < 7; s++)
        {
            int tOff = 48 * blockTeam[s];
            for (int a = 0; a < 3; a++)
                for (int h = 0; h < 4; h++)
                    work[tOff + 16 * a + coords[a][h]] = strassenHints[s, 4 * a + h];
        }

        var isBlockCell = new bool[4096];
        foreach (int u0 in coords[0])
            foreach (int u1 in coords[1])
                foreach (int u2 in coords[2])
                    isBlockCell[256 * u0 + 16 * u1 + u2] = true;

        ulong teamMask = 0;
        foreach (int t in blockTeam)
            teamMask |= 1UL << t;
        if (MinMatrixRankSumAllLegs(work, p) < 64)
            RestoreRankSumsOffBlockMod(work, p, inBlockCoord, teamMask, rng);

        // Select up to 17 outside absorber products sharing off-block leg support with blockTeam.
        int[] donorNonBlockMask = new int[3];
        foreach (int d in blockTeam)
            for (int a = 0; a < 3; a++)
                for (int c = 0; c < 16; c++)
                    if (work[48 * d + 16 * a + c] != 0 && !inBlockCoord[a, c])
                        donorNonBlockMask[a] |= 1 << c;

        int absorberGoal = Math.Min(17, n - teamCount);
        var absorbers = Enumerable.Range(0, n)
            .Where(t => !blockTeam.Contains(t))
            .OrderByDescending(t =>
            {
                int overlap = 0;
                for (int a = 0; a < 3; a++)
                    for (int c = 0; c < 16; c++)
                        if (work[48 * t + 16 * a + c] != 0 && (donorNonBlockMask[a] & (1 << c)) != 0)
                            overlap += 4;
                return overlap + rng.Next(9);
            })
            .Take(absorberGoal)
            .ToArray();

        int[] windowProds = [.. blockTeam, .. absorbers];
        int winCount = windowProds.Length;
        int[] prodAxes = new int[winCount];
        for (int i = 0; i < winCount; i++)
            prodAxes[i] = (i + rng.Next(3)) % 3;

        int radius = p / 2;
        int Signed(int v) => v > radius ? v - p : v;
        int[] workRes = Residual(work, p);
        int workScore = workRes.Count(v => v != 0);

        for (int pass = 0; pass < 3 && workScore > 0 && watch.ElapsedMilliseconds + 50 < deadline; pass++)
        {
            long remTotal = deadline - watch.ElapsedMilliseconds;
            long passDeadline = pass < 2
                ? watch.ElapsedMilliseconds + Math.Max(150, remTotal / (3 - pass))
                : deadline;

            // Compute target = workRes + contribution of windowProds.
            int[] target = (int[])workRes.Clone();
            for (int u = 0; u < 4096; u++)
            {
                int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
                for (int w = 0; w < winCount; w++)
                {
                    int tOff = 48 * windowProds[w];
                    target[u] += work[tOff + i0] * work[tOff + 16 + i1] * work[tOff + 32 + i2];
                }
                target[u] %= p;
            }

            var model = new CpModel();
            var freeVars = new IntVar[winCount, 16];
            var curSigned = new int[winCount, 16];
            for (int w = 0; w < winCount; w++)
            {
                int tOff = 48 * windowProds[w];
                int ax = prodAxes[w];
                bool isTeam = w < teamCount;
                var legLits = new List<ILiteral>(16);
                for (int c = 0; c < 16; c++)
                {
                    int sv = Signed(work[tOff + 16 * ax + c]);
                    curSigned[w, c] = sv;
                    if (isTeam && inBlockCoord[ax, c])
                    {
                        // Lock the 4 in-block Strassen coordinates so all 64 block equations and >=7 active products hold identically!
                        freeVars[w, c] = model.NewConstant(sv);
                        continue;
                    }
                    var v = model.NewIntVar(-radius, radius, "");
                    var nz = model.NewBoolVar("");
                    model.Add(v != 0).OnlyEnforceIf(nz);
                    model.Add(v == 0).OnlyEnforceIf(nz.Not());
                    model.AddHint(v, sv);
                    model.AddHint(nz, sv != 0 ? 1 : 0);
                    freeVars[w, c] = v;
                    legLits.Add(nz);
                }
                if (!isTeam)
                    model.AddBoolOr(legLits);
            }

            var misses = new List<BoolVar>(1024);
            var exprTerms = new List<LinearExpr>(winCount);
            int fixedErr = 0;
            bool aborted = false;

            for (int u = 0; u < 4096; u++)
            {
                if (u % 256 == 0 && watch.ElapsedMilliseconds >= passDeadline)
                {
                    aborted = true;
                    break;
                }
                int i0 = u >> 8, i1 = (u >> 4) & 15, i2 = u & 15;
                exprTerms.Clear();
                int maxMag = 0;
                int hintLhs = 0;
                for (int w = 0; w < winCount; w++)
                {
                    int tOff = 48 * windowProds[w];
                    int ax = prodAxes[w];
                    int coeff, freeIdx;
                    if (ax == 0)
                    {
                        coeff = Signed(work[tOff + 16 + i1]) * Signed(work[tOff + 32 + i2]);
                        freeIdx = i0;
                    }
                    else if (ax == 1)
                    {
                        coeff = Signed(work[tOff + i0]) * Signed(work[tOff + 32 + i2]);
                        freeIdx = i1;
                    }
                    else
                    {
                        coeff = Signed(work[tOff + i0]) * Signed(work[tOff + 16 + i1]);
                        freeIdx = i2;
                    }
                    if (coeff == 0)
                        continue;
                    exprTerms.Add(coeff * freeVars[w, freeIdx]);
                    maxMag += Math.Abs(coeff) * radius;
                    hintLhs += coeff * curSigned[w, freeIdx];
                }

                int rhs = target[u];
                if (exprTerms.Count == 0)
                {
                    if (rhs != 0)
                    {
                        if (isBlockCell[u])
                        {
                            aborted = true;
                            break;
                        }
                        fixedErr++;
                    }
                    continue;
                }

                int qBound = (maxMag + p - 1) / p;
                var q = model.NewIntVar(-qBound, qBound, "");
                if (isBlockCell[u])
                {
                    int qHint = (hintLhs - rhs) / p;
                    model.AddHint(q, Math.Clamp(qHint, -qBound, qBound));
                    model.Add(LinearExpr.Sum(exprTerms) == rhs + p * q);
                }
                else
                {
                    bool hitNow = ModP(hintLhs - rhs, p) == 0;
                    int qHint = hitNow ? (hintLhs - rhs) / p : 0;
                    model.AddHint(q, Math.Clamp(qHint, -qBound, qBound));
                    var miss = model.NewBoolVar("");
                    model.AddHint(miss, hitNow ? 0 : 1);
                    model.Add(LinearExpr.Sum(exprTerms) == rhs + p * q).OnlyEnforceIf(miss.Not());
                    misses.Add(miss);
                }
            }
            if (aborted)
                break;

            if (misses.Count > 0)
            {
                var errExpr = LinearExpr.Sum(misses);
                model.Add(errExpr <= Math.Max(0, workScore - fixedErr));
                model.Minimize(errExpr);
            }

            long remPass = passDeadline - watch.ElapsedMilliseconds;
            if (remPass <= 15)
                break;
            var solver = new CpSolver
            {
                StringParameters = FormattableString.Invariant(
                    $"num_search_workers:{workers} random_seed:{rng.Next()} max_time_in_seconds:{remPass / 1000.0}")
            };
            var status = solver.Solve(model);
            if (status is CpSolverStatus.Optimal or CpSolverStatus.Feasible)
            {
                int[] cand = (int[])work.Clone();
                for (int w = 0; w < winCount; w++)
                {
                    int tOff = 48 * windowProds[w];
                    int ax = prodAxes[w];
                    for (int c = 0; c < 16; c++)
                        cand[tOff + 16 * ax + c] = ModP((int)solver.Value(freeVars[w, c]), p);
                }
                int[] candRes = Residual(cand, p);
                int candScore = candRes.Count(v => v != 0);
                if (candScore <= workScore)
                {
                    work = cand;
                    workRes = candRes;
                    workScore = candScore;
                }
            }

            for (int w = 0; w < winCount; w++)
                prodAxes[w] = (prodAxes[w] + 1) % 3;
        }

        if (MinMatrixRankSumAllLegs(work, p) < 64)
        {
            RestoreRankSumsOffBlockMod(work, p, inBlockCoord, teamMask, rng);
            workRes = Residual(work, p);
            workScore = workRes.Count(v => v != 0);
        }

        if (workScore == 0)
            return work;
        if (work.Chunk(16).Any(leg => leg.All(v => v == 0)))
            return null;
        int rankCap = 64 + 10 * Math.Max(0, 47 - n);
        int maxErrCap = allowExploratoryErrorTradeoff ? Math.Min(rankCap, Math.Max(64, score + 36)) : score - 1;
        if (!allowExploratoryErrorTradeoff)
            return workScore < score ? work : null;

        int afterBlockActive = 0;
        for (int t = 0; t < n; t++)
        {
            bool ok = true;
            for (int a = 0; a < 3; a++)
            {
                var ca = coords[a];
                int off = 48 * t + 16 * a;
                if (work[off + ca[0]] == 0 && work[off + ca[1]] == 0 &&
                    work[off + ca[2]] == 0 && work[off + ca[3]] == 0)
                {
                    ok = false;
                    break;
                }
            }
            if (ok)
                afterBlockActive++;
        }
        var nextScan = Scan216Blocks(work, workRes, p);
        if (workScore < score ||
            (workScore <= maxErrCap && MinMatrixRankSumAllLegs(work, p) >= 64 &&
             (nextScan.DeficientCount < scan.DeficientCount ||
              nextScan.TotalDeficit < scan.TotalDeficit ||
              (nextScan.DeficientCount <= scan.DeficientCount && nextScan.SpanDeficientCount < scan.SpanDeficientCount) ||
              (afterBlockActive >= 7 && nextScan.MinActive > scan.MinActive))))
        {
            return work;
        }
        return null;
    }
}
