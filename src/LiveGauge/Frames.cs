using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

internal static partial class LiveGauge
{
    // Max per-space capacities: !products adds <= 96 lines and <= 48 duals per space;
    // products caps both at 32. 3 * (96 + 48) = 432 Line structs total in one pooled buffer.
    private const int LineSpaceCap = 96;
    private const int DualSpaceCap = 48;
    private const int FramePoolSize = 3 * (LineSpaceCap + DualSpaceCap);

    // Columns of 4x4 matrices, or projective directions in one of the three spaces.
    // Backed by Vector256<double> (1 YMM register on AVX2/AVX-512, 2 Neon registers on ARM64).
    private readonly struct Vec
    {
        internal readonly Vector256<double> V;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal Vec(Vector256<double> v) => V = v;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public Vec(double a, double b, double c, double d) => V = Vector256.Create(a, b, c, d);

        public double A => V.ToScalar();
        public double B => V.GetElement(1);
        public double C => V.GetElement(2);
        public double D => V.GetElement(3);

        public double this[int i]
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => V.GetElement(i);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public double Dot(Vec x) => Vector256.Dot(V, x.V);

        public double NormSq
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Vector256.Dot(V, V);
        }

        public double Norm
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get => Math.Sqrt(Vector256.Dot(V, V));
        }

        public double MaxAbs
        {
            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            get
            {
                var abs = Vector256.Abs(V);
                var m128 = Vector128.Max(abs.GetLower(), abs.GetUpper());
                return Math.Max(m128.ToScalar(), m128.GetElement(1));
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vec operator +(Vec x, Vec y) => new(x.V + y.V);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vec operator -(Vec x, Vec y) => new(x.V - y.V);

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static Vec operator *(Vec x, double a) => new(x.V * a);
    }

    [InlineArray(4)]
    private struct Mat4
    {
        private Vec _e0;
    }

    [InlineArray(3)]
    private struct Basis3
    {
        private Mat4 _e0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> FmaVec512(Vector512<double> a, Vector512<double> b, Vector512<double> c) =>
        Avx512F.IsSupported ? Avx512F.FusedMultiplyAdd(a, b, c) : a * b + c;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> FmaVec(Vector256<double> a, Vector256<double> b, Vector256<double> c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> BroadcastLane256(Vector256<double> v, [ConstantExpected] byte ctrl) =>
        Avx2.IsSupported ? Avx2.Permute4x64(v.AsUInt64(), ctrl).AsDouble()
        : Vector256.Create(v.GetElement(ctrl & 3));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vec Multiply(in Leg columns, Vec v) => Multiply(columns[0].V, columns[1].V, columns[2].V, columns[3].V, v.V);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vec Multiply(in Mat4 columns, Vec v) => Multiply(columns[0].V, columns[1].V, columns[2].V, columns[3].V, v.V);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vec Multiply(Vector256<double> c0, Vector256<double> c1, Vector256<double> c2, Vector256<double> c3, Vector256<double> v)
    {
        var acc = c0 * BroadcastLane256(v, 0x00);
        acc = FmaVec(c1, BroadcastLane256(v, 0x55), acc);
        acc = FmaVec(c2, BroadcastLane256(v, 0xAA), acc);
        acc = FmaVec(c3, BroadcastLane256(v, 0xFF), acc);
        return new(acc);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vec TransposeMultiply(in Mat4 columns, Vec v) =>
        new(columns[0].Dot(v), columns[1].Dot(v), columns[2].Dot(v), columns[3].Dot(v));

    // Column operations reduce B to I while taking I to B^-1. Zero heap allocations.
    private static bool TryInverse(in Mat4 columns, out Mat4 inverse)
    {
        Mat4 a = columns;
        inverse = default;
        inverse[0] = new(1, 0, 0, 0);
        inverse[1] = new(0, 1, 0, 0);
        inverse[2] = new(0, 0, 1, 0);
        inverse[3] = new(0, 0, 0, 1);

        for (int k = 0; k < 4; k++)
        {
            int p = k;
            double best = Math.Abs(a[k][k]);
            for (int i = k + 1; i < 4; i++)
            {
                double v = Math.Abs(a[i][k]);
                if (v > best)
                {
                    best = v;
                    p = i;
                }
            }
            if (!(best > 1e-14))
                return false;
            if (p != k)
            {
                (a[p], a[k]) = (a[k], a[p]);
                (inverse[p], inverse[k]) = (inverse[k], inverse[p]);
            }
            double scale = 1 / a[k][k];
            a[k] *= scale;
            inverse[k] *= scale;
            var ak = a[k];
            var ik = inverse[k];
            for (int i = 0; i < 4; i++)
            {
                if (i == k)
                    continue;
                double factor = a[i][k];
                inverse[i] -= ik * factor;
                a[i] -= ak * factor;
            }
        }

        double maxCol = 0, maxInv = 0;
        for (int i = 0; i < 4; i++)
        {
            maxCol = Math.Max(maxCol, columns[i].NormSq);
            maxInv = Math.Max(maxInv, inverse[i].NormSq);
        }
        return maxCol * maxInv < 1e14;
    }

    private readonly record struct Line(Vec Direction, double Error);

    private ref struct Frames
    {
        private readonly Span<Line> lineBuf;
        private readonly Span<Line> dualBuf;
        private InlineBuf4<int> lineCount;
        private InlineBuf4<int> dualCount;

        private Frames(Span<Line> pool)
        {
            lineBuf = pool[..(3 * LineSpaceCap)];
            dualBuf = pool.Slice(3 * LineSpaceCap, 3 * DualSpaceCap);
            lineCount = default;
            dualCount = default;
        }

        internal static bool TryBuildCanonical(
            ReadOnlySpan<Leg> legs, ReadOnlySpan<double> peaks, bool products, Span<Line> pool, Span<double> result)
        {
            var frames = new Frames(pool);
            if (!products)
            {
                int i = 0;
                for (int a = 0; a < legs.Length; a++)
                {
                    int j = i == 2 ? 0 : i + 1;
                    frames.AddLeg(in legs[a], i, j);
                    i = j;
                }
            }
            else
            {
                frames.AddAllProducts(legs);
            }
            return frames.TryCanonical(legs, peaks, result);
        }

        // One-sided Jacobi SVD keeps the small singular values of almost rank-one
        // legs accurate without forming a Gram matrix. Input legs have peak 1.
        private void AddLeg(in Leg leg, int i, int j)
        {
            Mat4 u = default;
            u[0] = leg[0];
            u[1] = leg[1];
            u[2] = leg[2];
            u[3] = leg[3];
            Mat4 v = default;
            v[0] = new(1, 0, 0, 0);
            v[1] = new(0, 1, 0, 0);
            v[2] = new(0, 0, 1, 0);
            v[3] = new(0, 0, 0, 1);

            for (int pass = 0; pass < 12; pass++)
            {
                bool changed = false;
                for (int p = 0; p < 3; p++)
                    for (int q = p + 1; q < 4; q++)
                    {
                        var up = u[p].V;
                        var uq = u[q].V;
                        double a = Vector256.Dot(up, up), b = Vector256.Dot(uq, uq), c = Vector256.Dot(up, uq);
                        if (c * c <= 1e-30 * (a * b) || Math.Min(a, b) < 1e-32)
                            continue;
                        double tau = (a - b) / (2 * c);
                        double t = Math.CopySign(1 / (Math.Abs(tau) + Math.Sqrt(1 + tau * tau)), tau);
                        double cos = 1 / Math.Sqrt(1 + t * t), sin = t * cos;
                        var vCos = Vector256.Create(cos);
                        var vSin = Vector256.Create(sin);
                        var vNegSin = Vector256.Create(-sin);
                        u[p] = new(FmaVec(uq, vSin, up * vCos));
                        u[q] = new(FmaVec(up, vNegSin, uq * vCos));
                        var vp = v[p].V;
                        var vq = v[q].V;
                        v[p] = new(FmaVec(vq, vSin, vp * vCos));
                        v[q] = new(FmaVec(vp, vNegSin, vq * vCos));
                        changed = true;
                    }
                if (!changed)
                    break;
            }
            InlineBuf4<double> sigma = default;
            for (int k = 0; k < 4; k++)
                sigma[k] = u[k].Norm;
            for (int p = 0; p < 3; p++)
                for (int q = p + 1; q < 4; q++)
                {
                    if (sigma[p] >= sigma[q])
                        continue;
                    (sigma[p], sigma[q]) = (sigma[q], sigma[p]);
                    (u[p], u[q]) = (u[q], u[p]);
                    (v[p], v[q]) = (v[q], v[p]);
                }
            double error = sigma[1] / sigma[0];
            lineBuf[i * LineSpaceCap + lineCount[i]++] = new(u[0] * (1 / sigma[0]), error);
            dualBuf[j * DualSpaceCap + dualCount[j]++] = new(v[0], error);
            if (sigma[2] > sigma[0] * 1e-5 && sigma[3] < sigma[2] * 1e-5)
                lineBuf[j * LineSpaceCap + lineCount[j]++] = new(v[3], sigma[3] / sigma[2] + 1e-10);
        }

        // Adjacent legs cancel their shared basis. Hoists matrix A across all 46 B matrices
        // and multiplies 2 columns of A * B at once on AVX-512 (or 1-instruction vpermpd on AVX2).
        private void AddAllProducts(ReadOnlySpan<Leg> legs)
        {
            if (Avx512F.IsSupported)
            {
                var idx0 = Vector512.Create(0L, 0, 0, 0, 4, 4, 4, 4);
                var idx1 = Vector512.Create(1L, 1, 1, 1, 5, 5, 5, 5);
                var idx2 = Vector512.Create(2L, 2, 2, 2, 6, 6, 6, 6);
                var idx3 = Vector512.Create(3L, 3, 3, 3, 7, 7, 7, 7);
                int i = 0;
                for (int a = 0; a < legs.Length; a++)
                {
                    int j = i == 2 ? 0 : i + 1;
                    int k = j == 2 ? 0 : j + 1;
                    ref readonly Leg legA = ref legs[a];
                    var a0 = Vector512.Create(legA[0].V, legA[0].V);
                    var a1 = Vector512.Create(legA[1].V, legA[1].V);
                    var a2 = Vector512.Create(legA[2].V, legA[2].V);
                    var a3 = Vector512.Create(legA[3].V, legA[3].V);
                    for (int b = j; b < legs.Length; b += 3)
                    {
                        ref readonly Leg legB = ref legs[b];
                        var b01 = Vector512.Create(legB[0].V, legB[1].V);
                        var b23 = Vector512.Create(legB[2].V, legB[3].V);
                        var ab01 = FmaVec512(a3, Avx512F.PermuteVar8x64(b01, idx3),
                            FmaVec512(a2, Avx512F.PermuteVar8x64(b01, idx2),
                                FmaVec512(a1, Avx512F.PermuteVar8x64(b01, idx1), a0 * Avx512F.PermuteVar8x64(b01, idx0))));
                        var ab23 = FmaVec512(a3, Avx512F.PermuteVar8x64(b23, idx3),
                            FmaVec512(a2, Avx512F.PermuteVar8x64(b23, idx2),
                                FmaVec512(a1, Avx512F.PermuteVar8x64(b23, idx1), a0 * Avx512F.PermuteVar8x64(b23, idx0))));
                        CheckRankOneProduct(ab01.GetLower(), ab01.GetUpper(), ab23.GetLower(), ab23.GetUpper(), i, k);
                    }
                    i = j;
                }
                return;
            }

            {
                int i = 0;
                for (int a = 0; a < legs.Length; a++)
                {
                    int j = i == 2 ? 0 : i + 1;
                    int k = j == 2 ? 0 : j + 1;
                    ref readonly Leg legA = ref legs[a];
                    var a0 = legA[0].V;
                    var a1 = legA[1].V;
                    var a2 = legA[2].V;
                    var a3 = legA[3].V;
                    for (int b = j; b < legs.Length; b += 3)
                    {
                        ref readonly Leg legB = ref legs[b];
                        var ab0 = Multiply(a0, a1, a2, a3, legB[0].V).V;
                        var ab1 = Multiply(a0, a1, a2, a3, legB[1].V).V;
                        var ab2 = Multiply(a0, a1, a2, a3, legB[2].V).V;
                        var ab3 = Multiply(a0, a1, a2, a3, legB[3].V).V;
                        CheckRankOneProduct(ab0, ab1, ab2, ab3, i, k);
                    }
                    i = j;
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void CheckRankOneProduct(
            Vector256<double> ab0, Vector256<double> ab1, Vector256<double> ab2, Vector256<double> ab3, int i, int j)
        {
            double peakSq = Vector256.Dot(ab0, ab0);
            var pivotVec = ab0;
            double n1 = Vector256.Dot(ab1, ab1);
            if (n1 > peakSq)
            {
                peakSq = n1;
                pivotVec = ab1;
            }
            double n2 = Vector256.Dot(ab2, ab2);
            if (n2 > peakSq)
            {
                peakSq = n2;
                pivotVec = ab2;
            }
            double n3 = Vector256.Dot(ab3, ab3);
            if (n3 > peakSq)
            {
                peakSq = n3;
                pivotVec = ab3;
            }
            if (peakSq < 1e-16)
                return;

            double invPeak = 1 / Math.Sqrt(peakSq);
            var left = pivotVec * invPeak;
            double maxErrSq = 0.0001 * peakSq;
            double r0 = Vector256.Dot(left, ab0);
            var d0 = FmaVec(left, Vector256.Create(-r0), ab0);
            double e0 = Vector256.Dot(d0, d0);
            if (e0 > maxErrSq)
                return;
            double r1 = Vector256.Dot(left, ab1);
            var d1 = FmaVec(left, Vector256.Create(-r1), ab1);
            double e1 = Vector256.Dot(d1, d1);
            if (e1 > maxErrSq)
                return;
            double r2 = Vector256.Dot(left, ab2);
            var d2 = FmaVec(left, Vector256.Create(-r2), ab2);
            double e2 = Vector256.Dot(d2, d2);
            if (e2 > maxErrSq)
                return;
            double r3 = Vector256.Dot(left, ab3);
            var d3 = FmaVec(left, Vector256.Create(-r3), ab3);
            double e3 = Vector256.Dot(d3, d3);
            if (e3 > maxErrSq)
                return;

            double errSq = Math.Max(Math.Max(e0, e1), Math.Max(e2, e3));
            double error = Math.Sqrt(errSq) * invPeak;
            if (error > .01)
                return;
            Vec right = new(r0, r1, r2, r3);
            Retain(lineBuf.Slice(i * LineSpaceCap, 32), ref lineCount[i], new(new(left), error));
            Retain(dualBuf.Slice(j * DualSpaceCap, 32), ref dualCount[j], new(right * (1 / right.Norm), error));
        }

        private static void Retain(Span<Line> pool, ref int count, Line line)
        {
            int worst = 0;
            for (int k = 0; k < count; k++)
            {
                if (Math.Abs(pool[k].Direction.Dot(line.Direction)) > 1 - 1e-9)
                {
                    if (line.Error < pool[k].Error)
                        pool[k] = line;
                    return;
                }
                if (pool[k].Error > pool[worst].Error)
                    worst = k;
            }
            if (count < 32)
                pool[count++] = line;
            else if (line.Error < pool[worst].Error)
                pool[worst] = line;
        }

        // Stable insertion sort matching LINQ OrderBy(p => p.Error) with zero allocations (n <= 96).
        private static void SortLinesStable(Span<Line> span)
        {
            for (int i = 1; i < span.Length; i++)
            {
                Line key = span[i];
                double keyErr = key.Error;
                int j = i - 1;
                while (j >= 0 && span[j].Error > keyErr)
                {
                    span[j + 1] = span[j];
                    j--;
                }
                span[j + 1] = key;
            }
        }

        private bool TryBasis(int space, out Mat4 columns)
        {
            columns = default;
            var allLines = lineBuf.Slice(space * LineSpaceCap, lineCount[space]);
            SortLinesStable(allLines);
            int pointCount = 0;
            while (pointCount < allLines.Length && (pointCount < 12 || allLines[pointCount].Error < 1e-7))
                pointCount++;
            var points = allLines[..pointCount];

            Mat4 orthogonal = default;
            for (int i = 0; i < 4; i++)
            {
                double best = 0;
                for (int p = 0; p < points.Length; p++)
                {
                    var (line, error) = points[p];
                    Vec v = line;
                    for (int k = 0; k < i; k++)
                        v -= orthogonal[k] * v.Dot(orthogonal[k]);
                    double length = v.Norm, score = length / (1 + 1000 * error);
                    if (length < 1e-7 || score <= best)
                        continue;
                    best = score;
                    columns[i] = line;
                    orthogonal[i] = v * (1 / length);
                }
                if (best == 0)
                    return false;
            }

            // An extra point fixes ratios of column scales. Dual points supply
            // reciprocal ratios. Join the columns by a maximum spanning tree.
            if (!TryInverse(in columns, out Mat4 inverse))
                return false;
            InlineBuf16<(double Ratio, double Score)> edgesBuf = default;
            Span<(double Ratio, double Score)> edges = edgesBuf;
            static void AddEdge(Span<(double Ratio, double Score)> edges, Vec x, double error, bool isDual)
            {
                double norm = x.MaxAbs;
                double invScale = 1 / (norm * (1 + 1000 * error));
                for (int i = 0; i < 4; i++)
                {
                    double xi = x[i], axi = Math.Abs(xi);
                    int row = i << 2;
                    for (int j = 0; j < 4; j++)
                    {
                        if (i == j)
                            continue;
                        double xj = x[j];
                        double minAbs = Math.Min(axi, Math.Abs(xj));
                        if (minAbs <= 1e-7 * norm)
                            continue;
                        double score = minAbs * invScale;
                        if (score > edges[row + j].Score)
                            edges[row + j] = (isDual ? xi / xj : xj / xi, score);
                    }
                }
            }
            for (int p = 0; p < points.Length; p++)
                AddEdge(edges, Multiply(in inverse, points[p].Direction), points[p].Error, false);
            var duals = dualBuf.Slice(space * DualSpaceCap, dualCount[space]);
            int tightCount = 0;
            for (int p = 0; p < duals.Length; p++)
                if (duals[p].Error < 1e-9)
                    tightCount++;
            double threshold = tightCount >= 4 ? 1e-9 : double.PositiveInfinity;
            for (int p = 0; p < duals.Length; p++)
                if (duals[p].Error <= threshold)
                    AddEdge(edges, TransposeMultiply(in columns, duals[p].Direction), duals[p].Error, true);

            InlineBuf4<double> scaleBuf = default;
            Span<double> scale = scaleBuf;
            scale[0] = 1;
            for (int k = 1; k < 4; k++)
            {
                int to = -1;
                double best = 0, value = 0;
                for (int i = 0; i < 4; i++)
                {
                    if (scale[i] == 0)
                        continue;
                    int row = i << 2;
                    for (int j = 0; j < 4; j++)
                    {
                        if (scale[j] != 0 || edges[row + j].Score <= best)
                            continue;
                        to = j;
                        best = edges[row + j].Score;
                        value = scale[i] * edges[row + j].Ratio;
                    }
                }
                if (to < 0)
                    return false;
                scale[to] = value;
            }
            for (int i = 0; i < 4; i++)
                columns[i] *= scale[i];
            return true;
        }

        private bool TryCanonical(ReadOnlySpan<Leg> legs, ReadOnlySpan<double> peaks, Span<double> result)
        {
            Basis3 basis = default, inverse = default;
            for (int i = 0; i < 3; i++)
            {
                if (!TryBasis(i, out Mat4 b) || !TryInverse(in b, out Mat4 inv))
                    return false;
                basis[i] = b;
                inverse[i] = inv;
            }
            int sp = 0;
            for (int k = 0; k < legs.Length; k++)
            {
                int nextSp = sp == 2 ? 0 : sp + 1;
                double peak = peaks[k];
                int dstBase = k << 4;
                ref readonly Leg leg = ref legs[k];
                ref readonly Mat4 invSp = ref inverse[sp];
                ref readonly Mat4 basNext = ref basis[nextSp];
                for (int c = 0; c < 4; c++)
                {
                    Vec v = Multiply(in invSp, Multiply(in leg, basNext[c])) * peak;
                    result[dstBase + c] = v.A;
                    result[dstBase + 4 + c] = v.B;
                    result[dstBase + 8 + c] = v.C;
                    result[dstBase + 12 + c] = v.D;
                }
                sp = nextSp;
            }
            return true;
        }
    }
}
