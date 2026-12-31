using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class LiveSchedule
{
    private enum Path { Polish, Direct, Ramp, Predict }

    // Matrix-free Levenberg-Marquardt from Discovery/Continuation. Keep
    // scratch buffers local to the call and reuse them across all solves.
    private sealed class Lm(Search search)
    {
        private readonly double[] unit = new double[search.Best.Length];
        private readonly double[] scale = new double[3 * search.Rank];
        private readonly Coefficients[] gram = new Coefficients[search.Rank * search.Rank];
        private readonly double[] gradient = new double[search.Best.Length];
        private readonly double[] step = new double[search.Best.Length];
        private readonly double[] r = new double[search.Best.Length];
        private readonly double[] direction = new double[search.Best.Length];
        private readonly double[] product = new double[search.Best.Length];
        private readonly double[] trial = new double[search.Best.Length];
        private readonly double[] residual = new double[4096];
        private readonly double[] cyclic = new double[4096];
        private readonly double[] reverse = new double[4096];
        private double damping = .001;

        internal void Refine(Path path)
        {
            double[] x = [.. search.Best];
            if (path is Path.Polish or Path.Direct)
            {
                int steps = path == Path.Polish ? 64 : 192;
                int cg = path == Path.Polish ? 32 : 64;
                for (int i = 0; i < steps && !search.Expired; i++)
                    if (!Advance(x, Target, null, cg))
                        break;
                return;
            }

            // Eight moving stages, then four more at the full target.
            // The predictor uses the first solve of each moving stage.
            double[] start = new double[4096], delta = new double[4096], goal = new double[4096];
            Map(x, start);
            for (int i = 0; i < delta.Length; i++)
                delta[i] = (Target[i] - start[i]) / 8;
            for (int stage = 1; stage <= 12; stage++)
            {
                if (stage < 8)
                    for (int i = 0; i < goal.Length; i++)
                        goal[i] = start[i] + stage * delta[i];
                for (int j = 0; j < 16; j++)
                {
                    bool predict = path == Path.Predict && stage <= 8 && j == 0;
                    if (search.Expired || !Advance(x, stage < 8 ? goal : Target, predict ? delta : null, 64))
                        return;
                }
            }
        }

        // Scale each leg's step by the inverse product of the other two
        // lengths. Freeze degenerate products to avoid division by zero.
        private void Prepare(double[] x)
        {
            for (int k = 0; k < x.Length; k += 48)
            {
                double w = Weight(x, k);
                if (w < 1e-30)
                {
                    Array.Clear(unit, k, 48);
                    Array.Clear(scale, k / 16, 3);
                    continue;
                }
                for (int a = k; a < k + 48; a += 16)
                {
                    double length = Math.Sqrt(Dot(x, a, x, a));
                    scale[a / 16] = length / w;
                    double invLen = 1 / length;
                    var src = x.AsSpan(a, 16);
                    var dst = unit.AsSpan(a, 16);
                    if (Vector512.IsHardwareAccelerated)
                    {
                        var vs = MemoryMarshal.Cast<double, Vector512<double>>(src);
                        var vd = MemoryMarshal.Cast<double, Vector512<double>>(dst);
                        var vl = Vector512.Create(invLen);
                        vd[0] = vs[0] * vl;
                        vd[1] = vs[1] * vl;
                    }
                    else if (Vector256.IsHardwareAccelerated)
                    {
                        var vs = MemoryMarshal.Cast<double, Vector256<double>>(src);
                        var vd = MemoryMarshal.Cast<double, Vector256<double>>(dst);
                        var vl = Vector256.Create(invLen);
                        vd[0] = vs[0] * vl;
                        vd[1] = vs[1] * vl;
                        vd[2] = vs[2] * vl;
                        vd[3] = vs[3] * vl;
                    }
                    else
                    {
                        for (int i = 0; i < 16; i++)
                            dst[i] = src[i] * invLen;
                    }
                }
            }

            // Gram matrix is symmetric: compute only upper triangle (i <= j) for 2x fewer dot products.
            var terms = MemoryMarshal.Cast<double, Term>(unit.AsSpan());
            int n = terms.Length;
            for (int i = 0; i < n; i++)
            {
                ref readonly Term left = ref terms[i];
                int rowI = i * n;
                gram[rowI + i] = new(left.A.Dot(left.A), left.B.Dot(left.B), left.C.Dot(left.C));
                for (int j = i + 1; j < n; j++)
                {
                    ref readonly Term right = ref terms[j];
                    var c = new Coefficients(left.A.Dot(right.A), left.B.Dot(right.B), left.C.Dot(right.C));
                    gram[rowI + j] = c;
                    gram[j * n + i] = c;
                }
            }
        }

        private void Adjoint(double[] tensor, double[] result)
        {
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                    for (int k = 0; k < 16; k++)
                        cyclic[256 * j + 16 * k + i] = reverse[256 * k + 16 * i + j] = tensor[256 * i + 16 * j + k];
            var units = MemoryMarshal.Cast<double, Leg>(unit.AsSpan());
            for (int k = 0; k < unit.Length; k += 48)
                for (int m = 0; m < 3; m++)
                {
                    double[] t = m == 0 ? tensor : m == 1 ? cyclic : reverse;
                    int b = k + 16 * ((m + 1) % 3);
                    var rows = MemoryMarshal.Cast<double, Leg>(t.AsSpan());
                    ref readonly Leg leg = ref units[k / 16 + (m + 2) % 3];
                    for (int i = 0; i < 16; i++)
                    {
                        double y = 0;
                        int rowOff = i << 4;
                        for (int j = 0; j < 16; j++)
                            y += unit[b + j] * rows[rowOff + j].Dot(leg);
                        result[k + 16 * m + i] = y;
                    }
                }
        }

        // J'J p by pairwise contractions. Same-mode blocks are scalar
        // identities and cross-mode blocks are outer products.
        // On AVX-512, keeps both left term and running sum in 12 ZMM registers (zero stack spills).
        private void Normal(double[] p, double[] y)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                int n = search.Rank;
                var uVec = MemoryMarshal.Cast<double, Vector512<double>>(unit.AsSpan())[..(n * 6)];
                var dVec = MemoryMarshal.Cast<double, Vector512<double>>(p.AsSpan())[..(n * 6)];
                var yVec = MemoryMarshal.Cast<double, Vector512<double>>(y.AsSpan())[..(n * 6)];
                int q = 0;
                for (int i = 0; i < n; i++)
                {
                    int i6 = i * 6;
                    var lA0 = uVec[i6];
                    var lA1 = uVec[i6 + 1];
                    var lB0 = uVec[i6 + 2];
                    var lB1 = uVec[i6 + 3];
                    var lC0 = uVec[i6 + 4];
                    var lC1 = uVec[i6 + 5];
                    var sA0 = Vector512<double>.Zero;
                    var sA1 = Vector512<double>.Zero;
                    var sB0 = Vector512<double>.Zero;
                    var sB1 = Vector512<double>.Zero;
                    var sC0 = Vector512<double>.Zero;
                    var sC1 = Vector512<double>.Zero;
                    for (int j = 0, j6 = 0; j < n; j++, j6 += 6)
                    {
                        var (a, b, c) = gram[q++];
                        var dA0 = dVec[j6];
                        var dA1 = dVec[j6 + 1];
                        var dB0 = dVec[j6 + 2];
                        var dB1 = dVec[j6 + 3];
                        var dC0 = dVec[j6 + 4];
                        var dC1 = dVec[j6 + 5];
                        double u = Vector512.Sum(Fma512(lA0, dA0, lA1 * dA1));
                        double v = Vector512.Sum(Fma512(lB0, dB0, lB1 * dB1));
                        double w = Vector512.Sum(Fma512(lC0, dC0, lC1 * dC1));

                        var bc = Vector512.Create(b * c);
                        var kA = Vector512.Create(v * c + w * b);
                        sA0 = Fma512(uVec[j6], kA, Fma512(dA0, bc, sA0));
                        sA1 = Fma512(uVec[j6 + 1], kA, Fma512(dA1, bc, sA1));

                        var ca = Vector512.Create(c * a);
                        var kB = Vector512.Create(u * c + w * a);
                        sB0 = Fma512(uVec[j6 + 2], kB, Fma512(dB0, ca, sB0));
                        sB1 = Fma512(uVec[j6 + 3], kB, Fma512(dB1, ca, sB1));

                        var ab = Vector512.Create(a * b);
                        var kC = Vector512.Create(u * b + v * a);
                        sC0 = Fma512(uVec[j6 + 4], kC, Fma512(dC0, ab, sC0));
                        sC1 = Fma512(uVec[j6 + 5], kC, Fma512(dC1, ab, sC1));
                    }
                    yVec[i6] = sA0;
                    yVec[i6 + 1] = sA1;
                    yVec[i6 + 2] = sB0;
                    yVec[i6 + 3] = sB1;
                    yVec[i6 + 4] = sC0;
                    yVec[i6 + 5] = sC1;
                }
                return;
            }

            var units = MemoryMarshal.Cast<double, Term>(unit.AsSpan());
            var directions = MemoryMarshal.Cast<double, Term>(p.AsSpan());
            var result = MemoryMarshal.Cast<double, Term>(y.AsSpan());
            int qi = 0;
            for (int i = 0; i < units.Length; i++)
            {
                ref readonly Term left = ref units[i];
                Term sum = default;
                for (int j = 0; j < units.Length; j++)
                {
                    ref readonly Term d = ref directions[j];
                    ref readonly Term right = ref units[j];
                    var (a, b, c) = gram[qi++];
                    double u = left.A.Dot(d.A);
                    double v = left.B.Dot(d.B);
                    double w = left.C.Dot(d.C);
                    // Keep the two additions per leg in order across all terms.
                    sum.A.Add(d.A, b * c);
                    sum.A.Add(right.A, v * c + w * b);
                    sum.B.Add(d.B, c * a);
                    sum.B.Add(right.B, u * c + w * a);
                    sum.C.Add(d.C, a * b);
                    sum.C.Add(right.C, u * b + v * a);
                }
                result[i] = sum;
            }
        }

        private readonly record struct Coefficients(double A, double B, double C);

        // A term overlays 48 consecutive doubles. Each leg occupies four
        // vectors so its dot product has the same reduction order as LiveSchedule.Dot.
        private struct Term
        {
            internal Leg A, B, C;
        }

        private struct Leg
        {
            private Vector256<double> v0, v1, v2, v3;

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal readonly double Dot(in Leg other)
            {
                var sum = v0 * other.v0;
                sum += v1 * other.v1;
                sum += v2 * other.v2;
                sum += v3 * other.v3;
                return Vector256.Sum(sum);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            internal void Add(in Leg x, double factor)
            {
                var vf = Vector256.Create(factor);
                v0 = Fma256(x.v0, vf, v0);
                v1 = Fma256(x.v1, vf, v1);
                v2 = Fma256(x.v2, vf, v2);
                v3 = Fma256(x.v3, vf, v3);
            }
        }

        private static double Inner(double[] a, double[] b)
        {
            var left = MemoryMarshal.Cast<double, Leg>(a.AsSpan());
            var right = MemoryMarshal.Cast<double, Leg>(b.AsSpan());
            double s = 0;
            for (int i = 0; i < left.Length; i++)
                s += left[i].Dot(right[i]);
            return s;
        }

        private bool Solve(int cg)
        {
            Array.Clear(step);
            r.CopyTo(direction, 0);
            double rr = Inner(r, r), stop = rr * 1e-14;
            if (!(rr > 0) || !double.IsFinite(rr))
                return false;
            int len = r.Length;
            for (int it = 0; it < cg && rr > stop; it++)
            {
                if (search.Expired)
                    return false;
                Normal(direction, product);
                double alpha = rr / (Inner(direction, product) + damping * Inner(direction, direction));
                UpdateStepAndResidual(alpha, damping, len);
                double next = Inner(r, r);
                double beta = next / rr;
                UpdateDirection(beta, len);
                rr = next;
            }
            return true;
        }

        private void UpdateStepAndResidual(double alpha, double damp, int len)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                int vLen = len >> 3;
                var vr = MemoryMarshal.Cast<double, Vector512<double>>(r.AsSpan())[..vLen];
                var vd = MemoryMarshal.Cast<double, Vector512<double>>(direction.AsSpan())[..vLen];
                var vp = MemoryMarshal.Cast<double, Vector512<double>>(product.AsSpan())[..vLen];
                var vs = MemoryMarshal.Cast<double, Vector512<double>>(step.AsSpan())[..vLen];
                var va = Vector512.Create(alpha);
                var vna = Vector512.Create(-alpha);
                var vdm = Vector512.Create(damp);
                for (int i = 0; i < vLen; i++)
                {
                    var d = vd[i];
                    vs[i] = Fma512(va, d, vs[i]);
                    vr[i] = Fma512(vna, Fma512(vdm, d, vp[i]), vr[i]);
                }
                return;
            }
            if (Vector256.IsHardwareAccelerated)
            {
                int vLen = len >> 2;
                var vr = MemoryMarshal.Cast<double, Vector256<double>>(r.AsSpan())[..vLen];
                var vd = MemoryMarshal.Cast<double, Vector256<double>>(direction.AsSpan())[..vLen];
                var vp = MemoryMarshal.Cast<double, Vector256<double>>(product.AsSpan())[..vLen];
                var vs = MemoryMarshal.Cast<double, Vector256<double>>(step.AsSpan())[..vLen];
                var va = Vector256.Create(alpha);
                var vna = Vector256.Create(-alpha);
                var vdm = Vector256.Create(damp);
                for (int i = 0; i < vLen; i++)
                {
                    var d = vd[i];
                    vs[i] = Fma256(va, d, vs[i]);
                    vr[i] = Fma256(vna, Fma256(vdm, d, vp[i]), vr[i]);
                }
                return;
            }
            for (int i = 0; i < len; i++)
            {
                double d = direction[i];
                step[i] += alpha * d;
                r[i] -= alpha * (product[i] + damp * d);
            }
        }

        private void UpdateDirection(double beta, int len)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                int vLen = len >> 3;
                var vr = MemoryMarshal.Cast<double, Vector512<double>>(r.AsSpan())[..vLen];
                var vd = MemoryMarshal.Cast<double, Vector512<double>>(direction.AsSpan())[..vLen];
                var vb = Vector512.Create(beta);
                for (int i = 0; i < vLen; i++)
                    vd[i] = Fma512(vb, vd[i], vr[i]);
                return;
            }
            if (Vector256.IsHardwareAccelerated)
            {
                int vLen = len >> 2;
                var vr = MemoryMarshal.Cast<double, Vector256<double>>(r.AsSpan())[..vLen];
                var vd = MemoryMarshal.Cast<double, Vector256<double>>(direction.AsSpan())[..vLen];
                var vb = Vector256.Create(beta);
                for (int i = 0; i < vLen; i++)
                    vd[i] = Fma256(vb, vd[i], vr[i]);
                return;
            }
            for (int i = 0; i < len; i++)
                direction[i] = r[i] + beta * direction[i];
        }

        private bool Advance(double[] x, double[] goal, double[]? increment, int cg)
        {
            Prepare(x);
            Map(x, residual);
            if (Vector512.IsHardwareAccelerated)
            {
                var vg = MemoryMarshal.Cast<double, Vector512<double>>(goal.AsSpan())[..512];
                var vr = MemoryMarshal.Cast<double, Vector512<double>>(residual.AsSpan())[..512];
                for (int i = 0; i < 512; i++)
                    vr[i] = vg[i] - vr[i];
            }
            else if (Vector256.IsHardwareAccelerated)
            {
                var vg = MemoryMarshal.Cast<double, Vector256<double>>(goal.AsSpan())[..1024];
                var vr = MemoryMarshal.Cast<double, Vector256<double>>(residual.AsSpan())[..1024];
                for (int i = 0; i < 1024; i++)
                    vr[i] = vg[i] - vr[i];
            }
            else
            {
                for (int i = 0; i < residual.Length; i++)
                    residual[i] = goal[i] - residual[i];
            }
            Adjoint(residual, gradient);
            if (increment == null)
                gradient.CopyTo(r, 0);
            else
                Adjoint(increment, r);
            if (!Solve(cg))
                return false;
            double loss = Inner(residual, residual);
            Normal(step, product);
            double slope = 2 * Inner(gradient, step), curvature = Inner(step, product);
            for (double f = 1; f >= .03125; f *= .5)
            {
                double expected = f * (slope - f * curvature);
                if (!(expected > 0))
                    continue;
                int legCount = scale.Length;
                if (Vector512.IsHardwareAccelerated)
                {
                    var vx = MemoryMarshal.Cast<double, Vector512<double>>(x.AsSpan())[..(legCount * 2)];
                    var vs = MemoryMarshal.Cast<double, Vector512<double>>(step.AsSpan())[..(legCount * 2)];
                    var vt = MemoryMarshal.Cast<double, Vector512<double>>(trial.AsSpan())[..(legCount * 2)];
                    for (int leg = 0; leg < legCount; leg++)
                    {
                        var fs = Vector512.Create(f * scale[leg]);
                        int idx = leg << 1;
                        vt[idx] = Fma512(fs, vs[idx], vx[idx]);
                        vt[idx + 1] = Fma512(fs, vs[idx + 1], vx[idx + 1]);
                    }
                }
                else
                {
                    for (int i = 0; i < x.Length; i++)
                        trial[i] = x[i] + f * scale[i >> 4] * step[i];
                }
                double gain = (loss - search.TrialLoss(trial, goal)) / expected;
                if (gain > .01)
                {
                    trial.CopyTo(x, 0);
                    damping = Math.Clamp(damping * (f < 1 || gain < .25 ? 2 : gain > .75 ? .5 : 1), 1e-8, 1);
                    return true;
                }
            }
            damping = Math.Min(1, damping * 4);
            return true;
        }
    }
}
