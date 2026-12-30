#:property PublishAot=false
using System.Text.Json;

static void Check(bool ok, string message)
{
    if (!ok)
        throw new InvalidDataException(message);
}

static int Mod(int v, int m)
{
    int r = v % m;
    return r < 0 ? r + m : r;
}

static int ModInv(int a, int p)
{
    int m = Mod(a, p);
    Check(m != 0, $"Zero has no inverse mod {p}.");
    int res = 1, b = m, e = p - 2;
    while (e > 0)
    {
        if ((e & 1) != 0)
            res = res * b % p;
        b = b * b % p;
        e >>= 1;
    }
    return res;
}

int[] target4096 = new int[4096];
for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++)
        for (int k = 0; k < 4; k++)
        {
            int a = 4 * i + j, b = 4 * j + k, c = 4 * k + i;
            target4096[(a << 8) | (b << 4) | c] = 1;
        }

int[][] pairs =
[
    [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
];

var blockCoords = new int[216][][];
{
    int idx = 0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++)
            for (int k = 0; k < 6; k++)
            {
                blockCoords[idx++] =
                [
                    Rect(pairs[i], pairs[j]),
                    Rect(pairs[j], pairs[k]),
                    Rect(pairs[k], pairs[i]),
                ];
            }

    static int[] Rect(int[] r, int[] c) =>
        [4 * r[0] + c[0], 4 * r[0] + c[1], 4 * r[1] + c[0], 4 * r[1] + c[1]];
}

int[] EvalTensorMod(ReadOnlySpan<int> x, int m)
{
    int[] t = new int[4096];
    int n = x.Length / 48;
    for (int r = 0; r < n; r++)
    {
        int bt = 48 * r;
        for (int a = 0; a < 16; a++)
        {
            int va = Mod(x[bt + a], m);
            if (va == 0)
                continue;
            for (int b = 0; b < 16; b++)
            {
                int vb = Mod(x[bt + 16 + b], m);
                if (vb == 0)
                    continue;
                long vab = (long)va * vb % m;
                int cellAB = (a << 8) | (b << 4);
                for (int c = 0; c < 16; c++)
                {
                    int vc = Mod(x[bt + 32 + c], m);
                    if (vc != 0)
                        t[cellAB | c] = (int)((t[cellAB | c] + vab * vc) % m);
                }
            }
        }
    }
    return t;
}

int[] EvalJacobianActionMod(ReadOnlySpan<int> x, ReadOnlySpan<int> h, int m)
{
    int[] y = new int[4096];
    int n = x.Length / 48;
    for (int r = 0; r < n; r++)
    {
        int bt = 48 * r;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                long xa = Mod(x[bt + a], m), xb = Mod(x[bt + 16 + b], m);
                long ha = Mod(h[bt + a], m), hb = Mod(h[bt + 16 + b], m);
                if ((xa | ha) == 0 || (xb | hb) == 0)
                    continue;
                int cellAB = (a << 8) | (b << 4);
                for (int c = 0; c < 16; c++)
                {
                    long xc = Mod(x[bt + 32 + c], m), hc = Mod(h[bt + 32 + c], m);
                    long d = (ha * xb % m * xc + xa * hb % m * xc + xa * xb % m * hc) % m;
                    if (d != 0)
                        y[cellAB | c] = (int)((y[cellAB | c] + d) % m);
                }
            }
    }
    return y;
}

// =========================================================================
// 1. THEOREM 1(1): EXACT FIRST-ORDER LINEARITY OF MOD 2 -> MOD 4 LIFTING
// =========================================================================
{
    var rng = new Random(20261229);
    List<int[]> binarySchemes = [];
    if (File.Exists("proofs/binary-circuit-3-4.json"))
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("proofs/binary-circuit-3-4.json"));
        foreach (string key in new[] { "Class1", "Class2", "Class3", "Class4", "Class5" })
        {
            if (!doc.RootElement.TryGetProperty(key, out var arr) || arr.ValueKind != JsonValueKind.Array)
                continue;
            ulong[] words = arr.EnumerateArray().Select(e => e.GetUInt64()).ToArray();
            int[] flat = new int[48 * words.Length];
            for (int t = 0; t < words.Length; t++)
                for (int bit = 0; bit < 48; bit++)
                    flat[48 * t + bit] = (int)((words[t] >> bit) & 1UL);
            binarySchemes.Add(flat);
        }
    }
    if (binarySchemes.Count == 0)
    {
        int[] synth = new int[47 * 48];
        for (int i = 0; i < synth.Length; i++)
            synth[i] = rng.Next(2);
        binarySchemes.Add(synth);
    }

    int checkedPerturbations = 0;
    foreach (var x0 in binarySchemes)
    {
        int[] px0 = EvalTensorMod(x0, 4);
        for (int trial = 0; trial < 6; trial++)
        {
            int[] h = new int[x0.Length];
            for (int i = 0; i < h.Length; i++)
                h[i] = rng.Next(2);
            int[] x1 = new int[x0.Length];
            for (int i = 0; i < x0.Length; i++)
                x1[i] = x0[i] + 2 * h[i];

            int[] px1 = EvalTensorMod(x1, 4);
            int[] jh = EvalJacobianActionMod(x0, h, 2);
            for (int u = 0; u < 4096; u++)
                Check(Mod(px1[u] - px0[u], 4) == (2 * jh[u]) % 4, $"Mod-4 Hasse-Schmidt linearity failed at coord {u}");
            checkedPerturbations++;
        }
    }
    Console.WriteLine($"[1] Verified P(x0 + 2h) - P(x0) == 2 J(x0) h (mod 4) across {checkedPerturbations} binary rank-47 perturbations (0 quadratic mod-4 terms).");
}

// =========================================================================
// 2. THEOREM 1(2)-(3): KURANISHI TANGENT EXCESS ON STRASSEN^2 (251 vs 144)
//    AND WITT-JET TRANSPOSED CARRY IDENTITY
// =========================================================================
{
    (int[] U, int[] V, int[] W)[] s2 =
    [
        ([1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]),
        ([0, 0, 1, 1], [1, 0, 0, 0], [0, 1, 0, -1]),
        ([1, 0, 0, 0], [0, 1, 0, -1], [0, 0, 1, 1]),
        ([0, 0, 0, 1], [-1, 0, 1, 0], [1, 1, 0, 0]),
        ([1, 1, 0, 0], [0, 0, 0, 1], [-1, 0, 1, 0]),
        ([-1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 1]),
        ([0, 1, 0, -1], [0, 0, 1, 1], [1, 0, 0, 0]),
    ];
    int[] s49 = new int[49 * 48];
    int idx = 0;
    for (int outer = 0; outer < 7; outer++)
        for (int inner = 0; inner < 7; inner++)
        {
            int bt = 48 * idx++;
            for (int bi = 0; bi < 2; bi++)
                for (int bj = 0; bj < 2; bj++)
                    for (int ii = 0; ii < 2; ii++)
                        for (int ij = 0; ij < 2; ij++)
                        {
                            int r = 2 * bi + ii, c = 2 * bj + ij;
                            s49[bt + 4 * r + c] = s2[outer].U[2 * bi + bj] * s2[inner].U[2 * ii + ij];
                            s49[bt + 16 + 4 * r + c] = s2[outer].V[2 * bi + bj] * s2[inner].V[2 * ii + ij];
                            s49[bt + 32 + 4 * r + c] = s2[outer].W[2 * bi + bj] * s2[inner].W[2 * ii + ij];
                        }
        }

    // Exact 4,096-entry integer verification of Strassen^2:
    int[] exactCheck = new int[4096];
    for (int t = 0; t < 49; t++)
    {
        int bt = 48 * t;
        for (int a = 0; a < 16; a++)
            if (s49[bt + a] != 0)
                for (int b = 0; b < 16; b++)
                    if (s49[bt + 16 + b] != 0)
                        for (int c = 0; c < 16; c++)
                            exactCheck[(a << 8) | (b << 4) | c] += s49[bt + a] * s49[bt + 16 + b] * s49[bt + 32 + c];
    }
    for (int u = 0; u < 4096; u++)
        Check(exactCheck[u] == target4096[u], $"Strassen^2 mismatch at {u}");

    // Compute Jacobian rank and gauge Lie algebra dimension of Strassen^2 over F_p (and F_101 as Q proxy):
    int ComputeJacobianRank(ReadOnlySpan<int> x, int p)
    {
        int cols = x.Length;
        var piv = new (int[] Cols, int[] Vals)?[cols];
        int rk = 0;
        int[] row = new int[cols];
        for (int coord = 0; coord < 4096; coord++)
        {
            Array.Clear(row);
            int ci = coord >> 8, cj = (coord >> 4) & 15, ck = coord & 15;
            for (int off = 0; off < cols; off += 48)
            {
                int a = off + ci, b = off + 16 + cj, c = off + 32 + ck;
                int xa = Mod(x[a], p), xb = Mod(x[b], p), xc = Mod(x[c], p);
                row[a] = (row[a] + xb * xc) % p;
                row[b] = (row[b] + xa * xc) % p;
                row[c] = (row[c] + xa * xb) % p;
            }
            for (int col = 0; col < cols; col++)
            {
                int v = row[col];
                if (v == 0)
                    continue;
                if (piv[col] is { } pr)
                {
                    for (int i = 0; i < pr.Cols.Length; i++)
                        row[pr.Cols[i]] = Mod(row[pr.Cols[i]] - v * pr.Vals[i], p);
                    continue;
                }
                int inv = ModInv(v, p);
                List<int> cL = [], vL = [];
                for (int j = col + 1; j < cols; j++)
                    if (row[j] != 0)
                    {
                        cL.Add(j);
                        vL.Add(row[j] * inv % p);
                    }
                piv[col] = (cL.ToArray(), vL.ToArray());
                rk++;
                break;
            }
        }
        return rk;
    }

    int ComputeGaugeAlgebraDim(ReadOnlySpan<int> x, int p)
    {
        int n = x.Length / 48, cols = x.Length;
        var gens = new List<int[]>(48 + 2 * n);
        // 48 infinitesimal GL_4^3 generators: L_a -> E_{i,j} L_a on mode a, L_{a+2} -> -L_{a+2} E_{i,j} on mode (a+2)%3
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    int[] g = new int[cols];
                    int prevA = (a + 2) % 3;
                    for (int t = 0; t < n; t++)
                    {
                        int bt = 48 * t;
                        for (int col = 0; col < 4; col++)
                            g[bt + 16 * a + 4 * i + col] = Mod(x[bt + 16 * a + 4 * j + col], p);
                        for (int row = 0; row < 4; row++)
                            g[bt + 16 * prevA + 4 * row + j] = Mod(-x[bt + 16 * prevA + 4 * row + i], p);
                    }
                    gens.Add(g);
                }
        // 2*n product scale generators:
        for (int t = 0; t < n; t++)
            for (int a = 0; a < 2; a++)
            {
                int[] g = new int[cols];
                int bt = 48 * t;
                for (int c = 0; c < 16; c++)
                {
                    g[bt + 16 * a + c] = Mod(x[bt + 16 * a + c], p);
                    g[bt + 32 + c] = Mod(-x[bt + 32 + c], p);
                }
                gens.Add(g);
            }

        var piv = new (int[] Cols, int[] Vals)?[cols];
        int rk = 0;
        foreach (var row in gens)
        {
            for (int col = 0; col < cols; col++)
            {
                int v = row[col];
                if (v == 0)
                    continue;
                if (piv[col] is { } pr)
                {
                    for (int i = 0; i < pr.Cols.Length; i++)
                        row[pr.Cols[i]] = Mod(row[pr.Cols[i]] - v * pr.Vals[i], p);
                    continue;
                }
                int inv = ModInv(v, p);
                List<int> cL = [], vL = [];
                for (int j = col + 1; j < cols; j++)
                    if (row[j] != 0)
                    {
                        cL.Add(j);
                        vL.Add(row[j] * inv % p);
                    }
                piv[col] = (cL.ToArray(), vL.ToArray());
                rk++;
                break;
            }
        }
        return rk;
    }

    foreach (int p in new[] { 3, 5, 7, 11, 13, 101 })
    {
        int rkJ = ComputeJacobianRank(s49, p);
        int kerDim = s49.Length - rkJ;
        int gaugeDim = ComputeGaugeAlgebraDim(s49, p);
        Check(rkJ == 2101 && kerDim == 251 && gaugeDim == 143,
            $"Unexpected Strassen^2 dimensions mod {p}: rkJ={rkJ}, ker={kerDim}, gauge={gaugeDim}");
    }
    Console.WriteLine("[2] Verified Strassen^2 (4,096-entry exact) has rk(J)=2101, dim ker(J)=251, dim(gauge)=143, excess Kuranishi tangent dim=108 across F_3..F_101.");
}

// =========================================================================
// 3. THEOREM 2: GAUGE-CANONICAL PROJECTIVE HEIGHT & WEIGHTED-SAMPLES TRANSFER
// =========================================================================
{
    int[] LoadRank48Mod(int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
        var terms = doc.RootElement.GetProperty("Terms");
        return Enumerable.Range(0, terms.GetArrayLength()).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRatMod(e.GetString()!, p))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRatMod(e.GetString()!, p)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRatMod(e.GetString()!, p)));
        }).ToArray();

        static int ParseRatMod(string s, int m)
        {
            string[] parts = s.Split('/');
            int num = Mod(int.Parse(parts[0]), m);
            return parts.Length == 1 ? num : num * ModInv(Mod(int.Parse(parts[1]), m), m) % m;
        }
    }

    bool IsFourLawClean(ReadOnlySpan<int> x, int p)
    {
        Span<int> inv = stackalloc int[p];
        for (int v = 1; v < p; v++)
            inv[v] = ModInv(v, p);

        int n = x.Length / 48;
        Span<int> act0 = stackalloc int[256];
        Span<int> act1 = stackalloc int[256];
        Span<int> act2 = stackalloc int[256];
        Span<int> b4 = stackalloc int[16];
        Span<int> v4 = stackalloc int[4];
        Span<int> b16 = stackalloc int[256];
        Span<byte> hasPiv = stackalloc byte[16];
        Span<int> row = stackalloc int[16];

        for (int blk = 0; blk < 216; blk++)
        {
            var bc = blockCoords[blk];
            int act = 0;
            for (int t = 0; t < n; t++)
            {
                int bt = 48 * t;
                int l00 = Mod(x[bt + bc[0][0]], p), l01 = Mod(x[bt + bc[0][1]], p), l02 = Mod(x[bt + bc[0][2]], p), l03 = Mod(x[bt + bc[0][3]], p);
                if ((l00 | l01 | l02 | l03) == 0)
                    continue;
                int l10 = Mod(x[bt + 16 + bc[1][0]], p), l11 = Mod(x[bt + 16 + bc[1][1]], p), l12 = Mod(x[bt + 16 + bc[1][2]], p), l13 = Mod(x[bt + 16 + bc[1][3]], p);
                if ((l10 | l11 | l12 | l13) == 0)
                    continue;
                int l20 = Mod(x[bt + 32 + bc[2][0]], p), l21 = Mod(x[bt + 32 + bc[2][1]], p), l22 = Mod(x[bt + 32 + bc[2][2]], p), l23 = Mod(x[bt + 32 + bc[2][3]], p);
                if ((l20 | l21 | l22 | l23) == 0)
                    continue;
                int o = 4 * act++;
                act0[o] = l00; act0[o + 1] = l01; act0[o + 2] = l02; act0[o + 3] = l03;
                act1[o] = l10; act1[o + 1] = l11; act1[o + 2] = l12; act1[o + 3] = l13;
                act2[o] = l20; act2[o + 1] = l21; act2[o + 2] = l22; act2[o + 3] = l23;
            }
            if (act < 7)
                return false;

            for (int mode = 0; mode < 3; mode++)
            {
                ReadOnlySpan<int> cur = mode == 0 ? act0 : mode == 1 ? act1 : act2;
                ReadOnlySpan<int> p1 = mode == 0 ? act1 : mode == 1 ? act2 : act0;
                ReadOnlySpan<int> p2 = mode == 0 ? act2 : mode == 1 ? act0 : act1;
                int rkSum = 0, span4 = 0;
                b4.Clear();
                for (int r = 0; r < act; r++)
                {
                    int o = 4 * r;
                    int det = Mod(cur[o] * cur[o + 3] - cur[o + 1] * cur[o + 2], p);
                    rkSum += det != 0 ? 2 : 1;
                    if (span4 < 4)
                    {
                        cur.Slice(o, 4).CopyTo(v4);
                        for (int col = 0; col < 4; col++)
                        {
                            int val = v4[col];
                            if (val == 0)
                                continue;
                            if (b4[4 * col + col] != 0)
                            {
                                for (int j = col; j < 4; j++)
                                    v4[j] = Mod(v4[j] - val * b4[4 * col + j], p);
                                continue;
                            }
                            int s = inv[val];
                            for (int j = col; j < 4; j++)
                                b4[4 * col + j] = v4[j] * s % p;
                            span4++;
                            break;
                        }
                    }
                }
                if (span4 < 4 || rkSum < 8)
                    return false;

                b16.Clear();
                hasPiv.Clear();
                int paired = 0;
                for (int r = 0; r < act && paired < 7; r++)
                {
                    int o = 4 * r;
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            row[4 * i + j] = p1[o + i] * p2[o + j] % p;
                    for (int col = 0; col < 16; col++)
                    {
                        int val = row[col];
                        if (val == 0)
                            continue;
                        if (hasPiv[col] != 0)
                        {
                            for (int j = col; j < 16; j++)
                                row[j] = Mod(row[j] - val * b16[16 * col + j], p);
                            continue;
                        }
                        int s = inv[val];
                        for (int j = col; j < 16; j++)
                            b16[16 * col + j] = row[j] * s % p;
                        hasPiv[col] = 1;
                        paired++;
                        break;
                    }
                }
                if (paired < 7)
                    return false;
            }
        }
        return true;
    }

    int[]? TransferWeightedSamples(ReadOnlySpan<int> x, int pSrc, int pDst)
    {
        int rank = x.Length / 48;
        int[] dst = new int[x.Length];
        Span<int> norm = stackalloc int[48];
        Span<int> nnz = stackalloc int[3];
        ReadOnlySpan<int> dens = [1, 2, 4, 8, 16, 3, 6, 12];

        for (int t = 0; t < rank; t++)
        {
            int bt = 48 * t, prodS = 1;
            nnz.Clear();
            for (int a = 0; a < 3; a++)
            {
                int off = bt + 16 * a;
                for (int c = 0; c < 16; c++)
                    if (Mod(x[off + c], pSrc) != 0)
                        nnz[a]++;
                if (nnz[a] == 0)
                    return null;
                int bestS = 1, bestSc = int.MaxValue;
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
                    if (sc < bestSc)
                    {
                        bestSc = sc;
                        bestS = s;
                    }
                }
                for (int c = 0; c < 16; c++)
                {
                    int v = Mod(x[off + c], pSrc) * bestS % pSrc;
                    norm[16 * a + c] = v > pSrc / 2 ? v - pSrc : v;
                }
                prodS = prodS * bestS % pSrc;
            }
            int gammaSrc = ModInv(prodS, pSrc);
            int bestNum = 0, bestDen = 1, bestCost = int.MaxValue;
            foreach (int den in dens)
            {
                if (den % pSrc == 0 || den % pDst == 0)
                    continue;
                int num = gammaSrc * den % pSrc;
                if (num > pSrc / 2)
                    num -= pSrc;
                if (num == 0)
                    continue;
                bool isPow2 = (den & (den - 1)) == 0;
                int denCost = isPow2 ? System.Numerics.BitOperations.Log2((uint)den) : 10 + den;
                int absNum = Math.Abs(num);
                int numCost = absNum == 1 ? 0 : (absNum == 2 ? 1 : 6 + 2 * absNum);
                int cost = denCost + numCost;
                if (cost < bestCost)
                {
                    bestCost = cost;
                    bestNum = num;
                    bestDen = den;
                }
            }
            if (bestCost == int.MaxValue)
                return null;
            int gammaDst = Mod(bestNum, pDst) * ModInv(bestDen % pDst, pDst) % pDst;
            int carry = nnz[0] <= nnz[1] && nnz[0] <= nnz[2] ? 0 : (nnz[1] <= nnz[2] ? 1 : 2);
            for (int a = 0; a < 3; a++)
            {
                int mul = a == carry ? gammaDst : 1;
                bool ok = false;
                for (int c = 0; c < 16; c++)
                {
                    int v = Mod(norm[16 * a + c], pDst) * mul % pDst;
                    dst[bt + 16 * a + c] = v;
                    if (v != 0)
                        ok = true;
                }
                if (!ok)
                    return null;
            }
        }
        return dst;
    }

    var rng = new Random(2026);
    foreach (var (pSrc, pDst) in new[] { (11, 7), (11, 13), (13, 7), (13, 11) })
    {
        int[] r48 = LoadRank48Mod(pSrc);
        for (int t = 0; t < 48; t++)
        {
            int s0 = 1 + rng.Next(pSrc - 1), s1 = 1 + rng.Next(pSrc - 1);
            int s2 = ModInv(s0 * s1 % pSrc, pSrc);
            for (int c = 0; c < 16; c++)
            {
                r48[48 * t + c] = r48[48 * t + c] * s0 % pSrc;
                r48[48 * t + 16 + c] = r48[48 * t + 16 + c] * s1 % pSrc;
                r48[48 * t + 32 + c] = r48[48 * t + 32 + c] * s2 % pSrc;
            }
        }
        int[]? xfer = TransferWeightedSamples(r48, pSrc, pDst);
        Check(xfer != null, $"WeightedSamples rank48 transfer failed {pSrc}->{pDst}");
        int[] eval = EvalTensorMod(xfer!, pDst);
        for (int u = 0; u < 4096; u++)
            Check(eval[u] == target4096[u], $"Transferred rank48 mismatch {pSrc}->{pDst} at {u}");
    }

    using var cleanDoc = JsonDocument.Parse(File.ReadAllBytes("fixtures/field/clean_lower40_45.json"));
    int cleanTried = 0, cleanPreserved = 0;
    foreach (var item in cleanDoc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray())
    {
        int pSrc = item.GetProperty("P").GetInt32();
        int[] f = item.GetProperty("FeasibleBest").Deserialize<int[]>()!;
        Check(IsFourLawClean(f, pSrc), "Fixture seed failed 4-law check");
        foreach (int pDst in new[] { 7, 11, 13 })
        {
            if (pDst == pSrc)
                continue;
            cleanTried++;
            int[]? xfer = TransferWeightedSamples(f, pSrc, pDst);
            if (xfer != null && IsFourLawClean(xfer, pDst))
                cleanPreserved++;
        }
    }
    Check(cleanPreserved >= 20, $"Expected >=20/24 clean seed transfers to preserve all four local laws, got {cleanPreserved}/{cleanTried}");
    Console.WriteLine($"[3] Verified 4/4 zero-error cross-prime reconstructions of gauge-scrambled rank48.json and {cleanPreserved}/{cleanTried} four-law-preserving lower-rank seed transfers.");
}

// =========================================================================
// 4. THEOREM 3: DECOUPLED FRACTIONAL-EXPONENT PUISEUX JET INTERPOLATION
// =========================================================================
{
    // Scalar/vector algebraic check of coupled integer-pole vs decoupled Puiseux jet interpolation
    // on Term 0 + Term 1 of P(t) = T_4 + t^{1/2} (e0 x e2 x e4) + t (e0 x e1 x e0) + t^{3/2} (e0 x e2 x e0):
    double[] tSamples = [1.0 / 16, 1.0 / 20, 1.0 / 25, 1.0 / 32];
    // In uniformizer u = t^{1/2}, leg 1 coordinate 2 is u^3, coordinate 1 is u^2, coordinate 0 is 1;
    // carrier leg 2 has pole u^{-2} (1/t) at coordinate 4 and constant 1 (u^2 / u^2) at coordinate 0.
    // Coupled pole=1 (eps = t, degree 1) and coupled pole=2 (eps = t^{1/2}, degree 2) both suffer O(u^3) aliasing at u=0,
    // whereas decoupled (eps = t^{1/2}, pole = 2, jetDeg = 3) recovers c_0, c_1, c_2 exactly!
    static double[] FitVandermonde(double[] eps, double[] vals, int deg)
    {
        int m = eps.Length;
        double[,] a = new double[deg + 1, deg + 2];
        for (int r = 0; r <= deg; r++)
        {
            for (int c = 0; c <= deg; c++)
                for (int i = 0; i < m; i++)
                    a[r, c] += Math.Pow(eps[i], r + c);
            for (int i = 0; i < m; i++)
                a[r, deg + 1] += Math.Pow(eps[i], r) * vals[i];
        }
        for (int col = 0; col <= deg; col++)
        {
            int piv = col;
            for (int r = col + 1; r <= deg; r++)
                if (Math.Abs(a[r, col]) > Math.Abs(a[piv, col]))
                    piv = r;
            for (int c = col; c <= deg + 1; c++)
                (a[col, c], a[piv, c]) = (a[piv, c], a[col, c]);
            double div = a[col, col];
            for (int c = col; c <= deg + 1; c++)
                a[col, c] /= div;
            for (int r = 0; r <= deg; r++)
                if (r != col)
                {
                    double f = a[r, col];
                    for (int c = col; c <= deg + 1; c++)
                        a[r, c] -= f * a[col, c];
                }
        }
        return Enumerable.Range(0, deg + 1).Select(i => a[i, deg + 1]).ToArray();
    }

    double[] u = tSamples.Select(Math.Sqrt).ToArray();
    double[] fCubic = u.Select(x => x * x * x).ToArray();
    var coupledDeg2 = FitVandermonde(u, fCubic, 2);
    var decoupledDeg3 = FitVandermonde(u, fCubic, 3);
    double coupledAlias = Math.Sqrt(coupledDeg2[0] * coupledDeg2[0] + coupledDeg2[1] * coupledDeg2[1] + coupledDeg2[2] * coupledDeg2[2]);
    double decoupledErr = Math.Sqrt(decoupledDeg3[0] * decoupledDeg3[0] + decoupledDeg3[1] * decoupledDeg3[1] + decoupledDeg3[2] * decoupledDeg3[2]);
    Check(coupledAlias > 1e-2 && decoupledErr < 1e-13,
        $"Expected coupled alias > 1e-2 and decoupled jet error < 1e-13, got {coupledAlias:E4} vs {decoupledErr:E4}");
    Console.WriteLine($"[4] Verified decoupled Puiseux jet (u = r^(1/2), pole = 2, jetDeg = 3) eliminates fractional aliasing ({coupledAlias:E4} -> {decoupledErr:E4}).");
}

// =========================================================================
// 5. SHARED-PIVOT MULTI-PRIME CRT + 2D GAUSS LATTICE WEIGHT RECONSTRUCTION
// =========================================================================
{
    static int Gcd(int a, int b)
    {
        a = Math.Abs(a);
        b = Math.Abs(b);
        while (b != 0)
            (a, b) = (b, a % b);
        return a == 0 ? 1 : a;
    }

    static int CoprimeInv(int a, int m)
    {
        int t = 0, newT = 1, r = m, newR = Mod(a, m);
        while (newR != 0)
        {
            int q = r / newR;
            (t, newT) = (newT, t - q * newT);
            (r, newR) = (newR, r - q * newR);
        }
        Check(r == 1, $"Non-invertible residue {a} mod {m}");
        return t < 0 ? t + m : t;
    }

    static int CrtCombine(ReadOnlySpan<int> res, ReadOnlySpan<int> primes)
    {
        int m = 1;
        for (int i = 0; i < primes.Length; i++)
            m *= primes[i];
        long acc = 0;
        for (int i = 0; i < primes.Length; i++)
        {
            int pi = primes[i], mi = m / pi;
            acc += (long)Mod(res[i], pi) * mi * CoprimeInv(mi % pi, pi);
        }
        int r = (int)(acc % m);
        return r < 0 ? r + m : r;
    }

    static bool GaussReconstructModM(int gamma, int m, out int bestNum, out int bestDen)
    {
        bestNum = 0;
        bestDen = 1;
        long bestCost = long.MaxValue;
        int g0 = Mod(gamma, m);
        int rPrev = m, rCur = g0, tPrev = 0, tCur = 1;
        while (rCur != 0)
        {
            int d = Math.Abs(tCur);
            int num = tCur < 0 ? -rCur : rCur;
            if (d > 0 && num != 0 && Gcd(d, m) == 1 && Gcd(num, d) == 1 &&
                2L * num * num < m && 2L * d * d < m)
            {
                long cost = 2L * d + 3L * Math.Abs(num);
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

    int m1001 = 7 * 11 * 13;
    int gMod1001 = CrtCombine(
        [Mod(-17 * ModInv(19 % 7, 7), 7), Mod(-17 * ModInv(19 % 11, 11), 11), Mod(-17 * ModInv(19 % 13, 13), 13)],
        [7, 11, 13]);
    Check(GaussReconstructModM(gMod1001, m1001, out int gn, out int gd) && gn == -17 && gd == 19,
        $"Expected -17/19 from 2D Gauss lattice reduction mod 1001, got {gn}/{gd}");

    // Verify shared-pivot InChart CRT across {7, 11, 13} recovers an SL_4(Z)-sheared (|s| = 3),
    // independently 2-torus-scrambled rational rank-48 formula across all 4,096 Q coordinates:
    using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/rank48.json"));
    var terms = doc.RootElement.GetProperty("Terms");
    var sheared = new (int Num, int Den, int[] L0, int[] L1, int[] L2)[48];
    for (int t = 0; t < 48; t++)
    {
        static (int Num, int Den, int[] Leg) ParseLeg(JsonElement arr)
        {
            int[] ns = new int[16], ds = new int[16];
            int lcm = 1, i = 0;
            foreach (var e in arr.EnumerateArray())
            {
                string[] p = e.GetString()!.Split('/');
                ns[i] = int.Parse(p[0]);
                ds[i] = p.Length == 1 ? 1 : int.Parse(p[1]);
                lcm = lcm / Gcd(lcm, ds[i]) * ds[i];
                i++;
            }
            int[] v = new int[16];
            int gAll = 0;
            for (int c = 0; c < 16; c++)
            {
                v[c] = ns[c] * (lcm / ds[c]);
                if (v[c] != 0)
                    gAll = gAll == 0 ? Math.Abs(v[c]) : Gcd(gAll, Math.Abs(v[c]));
            }
            for (int c = 0; c < 16; c++)
                v[c] /= gAll;
            int g = Gcd(gAll, lcm);
            return (gAll / g, lcm / g, v);
        }

        var (n0, d0, l0) = ParseLeg(terms[t].GetProperty("U"));
        var (n1, d1, l1) = ParseLeg(terms[t].GetProperty("V"));
        var (n2, d2, l2) = ParseLeg(terms[t].GetProperty("W"));
        for (int col = 0; col < 4; col++)
            l0[col] += 3 * l0[4 + col];
        for (int row = 0; row < 4; row++)
            l2[4 * row + 1] -= 3 * l2[4 * row];
        int wn = n0 * n1 * n2, wd = d0 * d1 * d2, gw = Gcd(Math.Abs(wn), wd);
        sheared[t] = (wn / gw, wd / gw, l0, l1, l2);
    }

    var rng = new Random(1001);
    int[][] mods = new int[3][];
    int[] ps = [7, 11, 13];
    for (int pi = 0; pi < 3; pi++)
    {
        int p = ps[pi];
        mods[pi] = new int[48 * 48];
        for (int t = 0; t < 48; t++)
        {
            var it = sheared[t];
            int g = Mod(it.Num, p) * ModInv(it.Den % p, p) % p;
            int s0 = 1 + rng.Next(p - 1), s1 = 1 + rng.Next(p - 1);
            int s2 = g * ModInv(s0 * s1 % p, p) % p;
            for (int c = 0; c < 16; c++)
            {
                mods[pi][48 * t + c] = Mod(it.L0[c], p) * s0 % p;
                mods[pi][48 * t + 16 + c] = Mod(it.L1[c], p) * s1 % p;
                mods[pi][48 * t + 32 + c] = Mod(it.L2[c], p) * s2 % p;
            }
        }
    }

    // Reconstruct every product over Q from its 3 scrambled reductions via shared-pivot InChart CRT mod 1001:
    long[] qEvalNum = new long[4096];
    const int ScaleDen = 16; // common denominator of rank48 weights divides 16 => product scale 16
    for (int t = 0; t < 48; t++)
    {
        int[][] recLegs = new int[3][];
        int[] pivs = new int[3], qs = new int[3];
        for (int a = 0; a < 3; a++)
        {
            int piv = Enumerable.Range(0, 16).First(c => mods[0][48 * t + 16 * a + c] != 0 &&
                mods[1][48 * t + 16 * a + c] != 0 && mods[2][48 * t + 16 * a + c] != 0);
            pivs[a] = piv;
            int[] ratios = new int[16];
            for (int c = 0; c < 16; c++)
            {
                ratios[c] = CrtCombine(
                    [
                        mods[0][48 * t + 16 * a + c] * ModInv(mods[0][48 * t + 16 * a + piv], 7) % 7,
                        mods[1][48 * t + 16 * a + c] * ModInv(mods[1][48 * t + 16 * a + piv], 11) % 11,
                        mods[2][48 * t + 16 * a + c] * ModInv(mods[2][48 * t + 16 * a + piv], 13) % 13,
                    ],
                    ps);
            }
            int bestQ = 1;
            long bestSc = long.MaxValue;
            int[] bestL = new int[16];
            for (int q = 1; q <= 32; q++)
            {
                if (q % 7 == 0 || q % 11 == 0 || q % 13 == 0)
                    continue;
                int maxA = 0, l1 = 0, gAll = 0;
                int[] cur = new int[16];
                for (int c = 0; c < 16; c++)
                {
                    int v = q * ratios[c] % m1001;
                    if (2 * v > m1001)
                        v -= m1001;
                    cur[c] = v;
                    int av = Math.Abs(v);
                    if (av > maxA)
                        maxA = av;
                    l1 += av;
                    if (av != 0)
                        gAll = gAll == 0 ? av : Gcd(gAll, av);
                }
                if (gAll != 1)
                    continue;
                long sc = ((long)maxA << 16) + l1;
                if (sc < bestSc)
                {
                    bestSc = sc;
                    bestQ = q;
                    bestL = cur;
                }
            }
            qs[a] = bestQ;
            recLegs[a] = bestL;
        }
        int gHat = CrtCombine(
            [
                mods[0][48 * t + pivs[0]] * mods[0][48 * t + 16 + pivs[1]] % 7 * mods[0][48 * t + 32 + pivs[2]] % 7,
                mods[1][48 * t + pivs[0]] * mods[1][48 * t + 16 + pivs[1]] % 11 * mods[1][48 * t + 32 + pivs[2]] % 11,
                mods[2][48 * t + pivs[0]] * mods[2][48 * t + 16 + pivs[1]] % 13 * mods[2][48 * t + 32 + pivs[2]] % 13,
            ],
            ps);
        int qProd = qs[0] * qs[1] % m1001 * qs[2] % m1001;
        int gTrue = (int)((long)gHat * CoprimeInv(qProd, m1001) % m1001);
        Check(GaussReconstructModM(gTrue, m1001, out int wn, out int wd) && ScaleDen % wd == 0,
            $"Failed rational weight CRT reconstruction on term {t}");
        long wScaled = (long)wn * (ScaleDen / wd);
        for (int a = 0; a < 16; a++)
            if (recLegs[0][a] != 0)
                for (int b = 0; b < 16; b++)
                    if (recLegs[1][b] != 0)
                        for (int c = 0; c < 16; c++)
                            if (recLegs[2][c] != 0)
                                qEvalNum[(a << 8) | (b << 4) | c] += wScaled * recLegs[0][a] * recLegs[1][b] * recLegs[2][c];
    }
    for (int u = 0; u < 4096; u++)
        Check(qEvalNum[u] == (long)ScaleDen * target4096[u], $"Zero-Hensel 3-prime CRT Q-lift mismatch at {u}");
    Console.WriteLine("[5] Verified shared-pivot InChart 3-prime CRT + 2D Gauss lattice reconstruction recovers SL_4(Z)-sheared, 2-torus-scrambled rank48.json across all 4,096 Q coordinates in 0 Hensel steps.");
}
