using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class LiveSchedule
{
    private readonly record struct Step(double Omega, double Prox = 0, double Ridge = 0);

    // Discovery/Learning, five folds in benchmark/{residual,penalty}-training.jsonl.
    // Each digit selects five balanced sweeps from the original menu.
    private static readonly Step[] Menu =
    [
        new(1), new(1.25), new(1.5), new(1.75),
        new(1.6, .02), new(1.85, .1), new(1.4, 0, .003), new(1.7, 0, .03)
    ];
    private static readonly string[] Uct47 = ["653524", "263605", "654335", "313545", "415352"];
    private static readonly string[] Evolution46 = ["643766", "634716", "224476", "425272", "125776"];
    private static readonly string[] RandomSearch46 = ["623575", "016766", "123371", "261376", "402772"];
    private static readonly double[] Constant46 = [1.5, 1.4, 1.35, 1.45, 1.6];

    // Greedy Q actions by phase, then error bin, then R > 32. Unvisited
    // states use action zero, as in Learner.Choose during held-out replay.
    private static readonly string[] Q47 =
    [
        "00000000205160 00641320500000 56554070400000 04445050600000 25346032200000 22322723000000",
        "00000000267061 00233040500000 53665050200000 23624030000000 45562025000000 43654134000000",
        "00000000310010 21546040300000 42321050400000 43144036300000 04425025000000 13040043000000",
        "00000000205462 00205370500000 06326520700000 51531000000000 03333333000000 54533354000000",
        "00000000310110 00752320500000 33422030500000 22222040500000 33346054600000 34524664000000"
    ];

    private sealed class Als(Search search)
    {
        private readonly int rank = search.Rank;
        private readonly double[] x = new double[48 * search.Rank];
        private readonly double[] lower = new double[search.Rank * search.Rank];
        private readonly double[] rhs = new double[16 * search.Rank];

        // Preserve Learning's reduction order for the trained trajectories across all ISAs:
        // ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) where s_k = x[i+k]*y[j+k] + x[i+8+k]*y[j+8+k].
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static double Dot(double[] x, int i, double[] y, int j)
        {
            var xs = x.AsSpan(i, 16);
            var ys = y.AsSpan(j, 16);
            if (Vector512.IsHardwareAccelerated)
            {
                var vx = MemoryMarshal.Cast<double, Vector512<double>>(xs);
                var vy = MemoryMarshal.Cast<double, Vector512<double>>(ys);
                return Vector512.Sum(vx[0] * vy[0] + vx[1] * vy[1]);
            }
            if (Vector256.IsHardwareAccelerated)
            {
                var vx = MemoryMarshal.Cast<double, Vector256<double>>(xs);
                var vy = MemoryMarshal.Cast<double, Vector256<double>>(ys);
                return Vector256.Sum(vx[0] * vy[0] + vx[2] * vy[2])
                    + Vector256.Sum(vx[1] * vy[1] + vx[3] * vy[3]);
            }
            if (Vector128.IsHardwareAccelerated)
            {
                var vx = MemoryMarshal.Cast<double, Vector128<double>>(xs);
                var vy = MemoryMarshal.Cast<double, Vector128<double>>(ys);
                var s01 = vx[0] * vy[0] + vx[4] * vy[4];
                var s23 = vx[1] * vy[1] + vx[5] * vy[5];
                var s45 = vx[2] * vy[2] + vx[6] * vy[6];
                var s67 = vx[3] * vy[3] + vx[7] * vy[7];
                return (Vector128.Sum(s01) + Vector128.Sum(s23))
                    + (Vector128.Sum(s45) + Vector128.Sum(s67));
            }
            double s0 = xs[0] * ys[0] + xs[8] * ys[8];
            double s1 = xs[1] * ys[1] + xs[9] * ys[9];
            double s2 = xs[2] * ys[2] + xs[10] * ys[10];
            double s3 = xs[3] * ys[3] + xs[11] * ys[11];
            double s4 = xs[4] * ys[4] + xs[12] * ys[12];
            double s5 = xs[5] * ys[5] + xs[13] * ys[13];
            double s6 = xs[6] * ys[6] + xs[14] * ys[14];
            double s7 = xs[7] * ys[7] + xs[15] * ys[15];
            return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        }

        internal void Explore(double[] start, int fold)
        {
            if (rank == 47)
            {
                Run(start, Uct47[fold], 10);
                Run(start, Q47[fold], 10);
            }
            else
            {
                Run(start, Evolution46[fold], 1);
                Run(start, RandomSearch46[fold], 10);
                Run(start, null, 10, new Step(Constant46[fold], Ridge: .003));
            }
        }

        private void Run(double[] start, string? policy, int cycles, Step constant = default)
        {
            start.CopyTo(x, 0);
            Balance();
            var metrics = search.Consider(x);
            for (int cycle = 0; cycle < cycles; cycle++)
                for (int phase = 0; phase < 6; phase++)
                {
                    if (search.Expired || !double.IsFinite(metrics.Error + metrics.Ratio))
                        return;
                    Step step = constant;
                    if (policy is { Length: 6 })
                        step = Menu[policy[phase] - '0'];
                    else if (policy != null)
                    {
                        // The Q trial switches to omega 1.5 after the first 30 sweeps.
                        int bin = metrics.Error switch
                        {
                            < .16 => 0,
                            < .21 => 1,
                            < .30 => 2,
                            < .50 => 3,
                            < .9 => 4,
                            < 1.25 => 5,
                            _ => 6
                        };
                        int index = 15 * phase + 2 * bin + (metrics.Ratio > 32 ? 1 : 0);
                        step = cycle == 0 ? Menu[policy[index] - '0'] : Menu[2];
                    }
                    for (int sweep = 0; sweep < 5; sweep++)
                    {
                        for (int m = 0; m < 3; m++)
                            if (!Update(16 * m, 16 * ((m + 1) % 3), 16 * ((m + 2) % 3), step))
                                return;
                        Balance();
                    }
                    metrics = search.Consider(x);
                }
        }

        // Solve the regularized mode equations by Cholesky. For tr(ABC)
        // the right side for A is the transpose of BC, cyclically for B and C.
        private bool Update(int a, int b, int c, Step step)
        {
            for (int i = 0; i < rank; i++)
            {
                int p = i * 48, row = i * rank;
                for (int h = 0; h < 4; h++)
                    for (int k = 0; k < 4; k++)
                    {
                        double v = step.Prox * x[p + a + h * 4 + k];
                        for (int j = 0; j < 4; j++)
                            v += x[p + b + k * 4 + j] * x[p + c + j * 4 + h];
                        rhs[i * 16 + h * 4 + k] = v;
                    }

                for (int j = 0; j <= i; j++)
                {
                    double g = Dot(x, p + b, x, j * 48 + b) * Dot(x, p + c, x, j * 48 + c);
                    if (i == j)
                        g += step.Prox + step.Ridge + 1e-9;
                    for (int k = 0; k < j; k++)
                        g -= lower[row + k] * lower[j * rank + k];
                    if (i == j)
                    {
                        if (!(g > 0) || !double.IsFinite(g))
                            return false;
                        double invDiag = 1 / Math.Sqrt(g);
                        lower[row + i] = invDiag;
                        Scale16(rhs.AsSpan(i * 16, 16), invDiag);
                    }
                    else
                    {
                        lower[row + j] = g * lower[j * rank + j];
                        Add(rhs, i * 16, -lower[row + j], rhs, j * 16);
                    }
                }
            }
            for (int i = rank - 1; i >= 0; i--)
            {
                for (int j = i + 1; j < rank; j++)
                    Add(rhs, i * 16, -lower[j * rank + i], rhs, j * 16);
                double invDiag = lower[i * rank + i];
                var rSpan = rhs.AsSpan(i * 16, 16);
                var xSpan = x.AsSpan(i * 48 + a, 16);
                if (Vector512.IsHardwareAccelerated)
                {
                    var vr = MemoryMarshal.Cast<double, Vector512<double>>(rSpan);
                    var vx = MemoryMarshal.Cast<double, Vector512<double>>(xSpan);
                    var vi = Vector512.Create(invDiag);
                    var vo = Vector512.Create(step.Omega);
                    var r0 = vr[0] * vi;
                    var r1 = vr[1] * vi;
                    vr[0] = r0;
                    vr[1] = r1;
                    vx[0] += vo * (r0 - vx[0]);
                    vx[1] += vo * (r1 - vx[1]);
                }
                else if (Vector256.IsHardwareAccelerated)
                {
                    var vr = MemoryMarshal.Cast<double, Vector256<double>>(rSpan);
                    var vx = MemoryMarshal.Cast<double, Vector256<double>>(xSpan);
                    var vi = Vector256.Create(invDiag);
                    var vo = Vector256.Create(step.Omega);
                    for (int v = 0; v < 4; v++)
                    {
                        var rv = vr[v] * vi;
                        vr[v] = rv;
                        vx[v] += vo * (rv - vx[v]);
                    }
                }
                else if (Vector128.IsHardwareAccelerated)
                {
                    var vr = MemoryMarshal.Cast<double, Vector128<double>>(rSpan);
                    var vx = MemoryMarshal.Cast<double, Vector128<double>>(xSpan);
                    var vi = Vector128.Create(invDiag);
                    var vo = Vector128.Create(step.Omega);
                    for (int v = 0; v < 8; v++)
                    {
                        var rv = vr[v] * vi;
                        vr[v] = rv;
                        vx[v] += vo * (rv - vx[v]);
                    }
                }
                else
                {
                    for (int d = 0; d < 16; d++)
                    {
                        rSpan[d] *= invDiag;
                        xSpan[d] += step.Omega * (rSpan[d] - xSpan[d]);
                    }
                }
            }
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Scale16(Span<double> s, double scale)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                var v = MemoryMarshal.Cast<double, Vector512<double>>(s);
                var vs = Vector512.Create(scale);
                v[0] *= vs;
                v[1] *= vs;
                return;
            }
            if (Vector256.IsHardwareAccelerated)
            {
                var v = MemoryMarshal.Cast<double, Vector256<double>>(s);
                var vs = Vector256.Create(scale);
                v[0] *= vs;
                v[1] *= vs;
                v[2] *= vs;
                v[3] *= vs;
                return;
            }
            if (Vector128.IsHardwareAccelerated)
            {
                var v = MemoryMarshal.Cast<double, Vector128<double>>(s);
                var vs = Vector128.Create(scale);
                for (int k = 0; k < 8; k++)
                    v[k] *= vs;
                return;
            }
            for (int d = 0; d < 16; d++)
                s[d] *= scale;
        }

        private void Balance()
        {
            InlineBuf4<double> lengthsBuf = default;
            Span<double> lengths = lengthsBuf;
            for (int p = 0; p < x.Length; p += 48)
            {
                double product = 1;
                for (int m = 0; m < 3; m++)
                {
                    int i = p + (m << 4);
                    lengths[m] = Math.Sqrt(Dot(x, i, x, i));
                    product *= lengths[m];
                }
                if (product < 1e-30)
                    continue;
                double common = Math.Cbrt(product);
                for (int m = 0; m < 3; m++)
                    Scale16(x.AsSpan(p + (m << 4), 16), common / lengths[m]);
            }
        }

        internal double[] Replay(double[] start, string policy, int phases, int sweepsPerPhase)
        {
            start.CopyTo(x, 0);
            Balance();
            for (int phase = 0; phase < phases; phase++)
            {
                Step step = Menu[policy[phase] - '0'];
                for (int sweep = 0; sweep < sweepsPerPhase; sweep++)
                {
                    for (int m = 0; m < 3; m++)
                        if (!Update(16 * m, 16 * ((m + 1) % 3), 16 * ((m + 2) % 3), step))
                            return [.. x];
                    Balance();
                }
            }
            return [.. x];
        }
    }

    internal static double[] ReplayAls(double[] start, string policy, int phases, int sweepsPerPhase) =>
        new Als(new Search(start)).Replay(start, policy, phases, sweepsPerPhase);
}
