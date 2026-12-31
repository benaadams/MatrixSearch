using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

internal static partial class LiveSchedule
{
    private static readonly double[] Target = Array.ConvertAll(Formulas.Target(4), x => (double)x);

    // Each product stores U, V and W consecutively. W uses column * 4 + row.
    internal static double[] Refine(double[] factors, int seed)
    {
        if (factors.Length is not (46 * 48 or 47 * 48))
            throw new ArgumentException("Expected 46 or 47 products of three 16-vectors.", nameof(factors));

        double[] start = [.. factors];
        for (int i = 0; i < start.Length; i++)
            if (!double.IsFinite(start[i]))
                start[i] = 0;

        var search = new Search(start);
        if (search.InitialError > 0)
        {
            // Keep close fits in their original gauge. The tier trials favored
            // direct LM or correction-only continuation on most checkpoints.
            int fold = (int)((uint)seed % 5);
            Path path = Path.Polish;
            if (search.InitialError >= .1)
                new Als(search).Explore(start, fold);
            else if (search.Rank == 46)
                path = (seed & 1) == 0 ? Path.Direct : Path.Ramp;
            else
                path = fold switch { 0 => Path.Predict, 1 or 2 => Path.Direct, _ => Path.Ramp };
            if (!search.Expired)
                new Lm(search).Refine(path);
        }
        return search.Best;
    }

    private sealed class Search
    {
        private readonly long started = Stopwatch.GetTimestamp();
        internal bool Expired => Stopwatch.GetElapsedTime(started).TotalMilliseconds >= 850;
        internal readonly int Rank;
        internal readonly double[] Best;
        private readonly double[] image = new double[4096];
        internal readonly double InitialError;
        private double bestScore;

        internal Search(double[] start)
        {
            Rank = start.Length / 48;
            Best = new double[start.Length];
            var initial = Measure(start);
            // An overflowing input has no usable baseline. Leave the finite
            // zero decomposition in Best and skip the numerical solves.
            if (double.IsFinite(initial.Error + initial.Ratio))
            {
                start.CopyTo(Best, 0);
                InitialError = initial.Error;
                bestScore = Score(initial);
            }
        }

        private double Score((double Error, double Ratio) m) =>
            Rank == 46 ? m.Error * Math.Sqrt(Math.Max(1, m.Ratio / 24)) : m.Error;

        private (double Error, double Ratio) Measure(double[] x)
        {
            Map(x, image);
            double ratio = 0;
            for (int k = 0; k < x.Length; k += 48)
                ratio += Weight(x, k);
            return (Math.Sqrt(Loss(image, Target)) / 8, ratio / 8);
        }

        // Compare all trials against full multiplication, including intermediate
        // LM targets. Rank 46 also pays for cancellation above R = 24.
        internal (double Error, double Ratio) Consider(double[] x)
        {
            var metrics = Measure(x);
            double score = Score(metrics);
            if (metrics.Error <= InitialError && score < bestScore && double.IsFinite(metrics.Ratio))
            {
                bestScore = score;
                x.CopyTo(Best, 0);
            }
            return metrics;
        }

        internal double TrialLoss(double[] x, double[] goal)
        {
            Consider(x);
            return Loss(image, goal);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> Fma512(Vector512<double> a, Vector512<double> b, Vector512<double> c) =>
        Avx512F.IsSupported ? Avx512F.FusedMultiplyAdd(a, b, c) : a * b + c;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Fma256(Vector256<double> a, Vector256<double> b, Vector256<double> c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c) : a * b + c;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<double> Fma128(Vector128<double> a, Vector128<double> b, Vector128<double> c) =>
        Fma.IsSupported ? Fma.MultiplyAdd(a, b, c)
        : (AdvSimd.Arm64.IsSupported ? AdvSimd.Arm64.FusedMultiplyAdd(c, a, b) : a * b + c);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Dot(double[] x, int i, double[] y, int j)
    {
        var xs = x.AsSpan(i, 16);
        var ys = y.AsSpan(j, 16);
        if (Vector256.IsHardwareAccelerated)
        {
            var vx = MemoryMarshal.Cast<double, Vector256<double>>(xs);
            var vy = MemoryMarshal.Cast<double, Vector256<double>>(ys);
            var sum = vx[0] * vy[0];
            sum += vx[1] * vy[1];
            sum += vx[2] * vy[2];
            sum += vx[3] * vy[3];
            return Vector256.Sum(sum);
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var vx = MemoryMarshal.Cast<double, Vector128<double>>(xs);
            var vy = MemoryMarshal.Cast<double, Vector128<double>>(ys);
            var sum = Vector128<double>.Zero;
            for (int k = 0; k < 8; k++)
                sum = Fma128(vx[k], vy[k], sum);
            return Vector128.Sum(sum);
        }
        double total = 0;
        for (int k = 0; k < 16; k++)
            total += xs[k] * ys[k];
        return total;
    }

    private static double Weight(double[] x, int k) =>
        Math.Sqrt(Dot(x, k, x, k) * Dot(x, k + 16, x, k + 16) * Dot(x, k + 32, x, k + 32));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(double[] y, int i, double scale, double[] x, int j)
    {
        var ys = y.AsSpan(i, 16);
        var xs = x.AsSpan(j, 16);
        if (Vector512.IsHardwareAccelerated)
        {
            var vy = MemoryMarshal.Cast<double, Vector512<double>>(ys);
            var vx = MemoryMarshal.Cast<double, Vector512<double>>(xs);
            var w = Vector512.Create(scale);
            vy[0] += w * vx[0];
            vy[1] += w * vx[1];
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var vy = MemoryMarshal.Cast<double, Vector256<double>>(ys);
            var vx = MemoryMarshal.Cast<double, Vector256<double>>(xs);
            var w = Vector256.Create(scale);
            vy[0] += w * vx[0];
            vy[1] += w * vx[1];
            vy[2] += w * vx[2];
            vy[3] += w * vx[3];
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var vy = MemoryMarshal.Cast<double, Vector128<double>>(ys);
            var vx = MemoryMarshal.Cast<double, Vector128<double>>(xs);
            var w = Vector128.Create(scale);
            for (int k = 0; k < 8; k++)
                vy[k] += w * vx[k];
            return;
        }
        for (int k = 0; k < 16; k++)
            ys[k] += scale * xs[k];
    }

    // Register-blocked contraction preserving ascending term order (4 fibres in 8 ZMMs on AVX-512,
    // 2 fibres in 8 YMMs on AVX2), eliminating 47x repeated 32 KB read-modify-write image sweeps.
    private static void Map(double[] x, double[] image)
    {
        ReadOnlySpan<double> xs = x;
        Span<double> img = image;
        if (Vector512.IsHardwareAccelerated)
        {
            var imgVec = MemoryMarshal.Cast<double, Vector512<double>>(img)[..512];
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j += 4)
                {
                    var e00 = Vector512<double>.Zero;
                    var e01 = Vector512<double>.Zero;
                    var e10 = Vector512<double>.Zero;
                    var e11 = Vector512<double>.Zero;
                    var e20 = Vector512<double>.Zero;
                    var e21 = Vector512<double>.Zero;
                    var e30 = Vector512<double>.Zero;
                    var e31 = Vector512<double>.Zero;
                    for (int k = 0; k < xs.Length; k += 48)
                    {
                        var ft = xs.Slice(k, 48);
                        var ct = MemoryMarshal.Cast<double, Vector512<double>>(ft.Slice(32, 16));
                        var c0 = ct[0];
                        var c1 = ct[1];
                        double a = ft[i];
                        var w0 = Vector512.Create(a * ft[16 + j]);
                        var w1 = Vector512.Create(a * ft[17 + j]);
                        var w2 = Vector512.Create(a * ft[18 + j]);
                        var w3 = Vector512.Create(a * ft[19 + j]);
                        e00 += w0 * c0;
                        e01 += w0 * c1;
                        e10 += w1 * c0;
                        e11 += w1 * c1;
                        e20 += w2 * c0;
                        e21 += w2 * c1;
                        e30 += w3 * c0;
                        e31 += w3 * c1;
                    }
                    int dst = (i << 5) + (j << 1);
                    imgVec[dst] = e00;
                    imgVec[dst + 1] = e01;
                    imgVec[dst + 2] = e10;
                    imgVec[dst + 3] = e11;
                    imgVec[dst + 4] = e20;
                    imgVec[dst + 5] = e21;
                    imgVec[dst + 6] = e30;
                    imgVec[dst + 7] = e31;
                }
            return;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var imgVec = MemoryMarshal.Cast<double, Vector256<double>>(img)[..1024];
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j += 2)
                {
                    var e00 = Vector256<double>.Zero;
                    var e01 = Vector256<double>.Zero;
                    var e02 = Vector256<double>.Zero;
                    var e03 = Vector256<double>.Zero;
                    var e10 = Vector256<double>.Zero;
                    var e11 = Vector256<double>.Zero;
                    var e12 = Vector256<double>.Zero;
                    var e13 = Vector256<double>.Zero;
                    for (int k = 0; k < xs.Length; k += 48)
                    {
                        var ft = xs.Slice(k, 48);
                        var ct = MemoryMarshal.Cast<double, Vector256<double>>(ft.Slice(32, 16));
                        var c0 = ct[0];
                        var c1 = ct[1];
                        var c2 = ct[2];
                        var c3 = ct[3];
                        double a = ft[i];
                        var w0 = Vector256.Create(a * ft[16 + j]);
                        var w1 = Vector256.Create(a * ft[17 + j]);
                        e00 += w0 * c0;
                        e01 += w0 * c1;
                        e02 += w0 * c2;
                        e03 += w0 * c3;
                        e10 += w1 * c0;
                        e11 += w1 * c1;
                        e12 += w1 * c2;
                        e13 += w1 * c3;
                    }
                    int dst = (i << 6) + (j << 2);
                    imgVec[dst] = e00;
                    imgVec[dst + 1] = e01;
                    imgVec[dst + 2] = e02;
                    imgVec[dst + 3] = e03;
                    imgVec[dst + 4] = e10;
                    imgVec[dst + 5] = e11;
                    imgVec[dst + 6] = e12;
                    imgVec[dst + 7] = e13;
                }
            return;
        }
        img.Clear();
        for (int k = 0; k < x.Length; k += 48)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    Add(image, 256 * i + 16 * j, x[k + i] * x[k + 16 + j], x, k + 32);
    }

    private static double Loss(double[] image, double[] target)
    {
        ReadOnlySpan<double> img = image;
        ReadOnlySpan<double> tgt = target;
        if (Vector512.IsHardwareAccelerated)
        {
            var vi = MemoryMarshal.Cast<double, Vector512<double>>(img)[..512];
            var vt = MemoryMarshal.Cast<double, Vector512<double>>(tgt)[..512];
            var acc0 = Vector512<double>.Zero;
            var acc1 = Vector512<double>.Zero;
            for (int i = 0; i < 512; i += 2)
            {
                var d0 = vi[i] - vt[i];
                var d1 = vi[i + 1] - vt[i + 1];
                acc0 = Fma512(d0, d0, acc0);
                acc1 = Fma512(d1, d1, acc1);
            }
            return Vector512.Sum(acc0 + acc1);
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var vi = MemoryMarshal.Cast<double, Vector256<double>>(img)[..1024];
            var vt = MemoryMarshal.Cast<double, Vector256<double>>(tgt)[..1024];
            var acc0 = Vector256<double>.Zero;
            var acc1 = Vector256<double>.Zero;
            for (int i = 0; i < 1024; i += 2)
            {
                var d0 = vi[i] - vt[i];
                var d1 = vi[i + 1] - vt[i + 1];
                acc0 = Fma256(d0, d0, acc0);
                acc1 = Fma256(d1, d1, acc1);
            }
            return Vector256.Sum(acc0 + acc1);
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var vi = MemoryMarshal.Cast<double, Vector128<double>>(img)[..2048];
            var vt = MemoryMarshal.Cast<double, Vector128<double>>(tgt)[..2048];
            var acc = Vector128<double>.Zero;
            for (int i = 0; i < 2048; i++)
            {
                var d = vi[i] - vt[i];
                acc = Fma128(d, d, acc);
            }
            return Vector128.Sum(acc);
        }
        double loss = 0;
        for (int i = 0; i < img.Length; i++)
        {
            double d = img[i] - tgt[i];
            loss += d * d;
        }
        return loss;
    }
}
