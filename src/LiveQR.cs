using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

// Householder variable projection and L-BFGS adapted from tools/Discovery/Complex.
// Each term stores A_ij, B_jk, C_ki in three row-major blocks of 16.
internal static class LiveQR
{
    // Unit basis vectors for in-register target tensor T_4 subtraction without stack spills.
    private static readonly Vector512<double>[] UnitVecLo512 =
    [
        Vector512.Create(1.0, 0, 0, 0, 0, 0, 0, 0),
        Vector512.Create(0, 1.0, 0, 0, 0, 0, 0, 0),
        Vector512.Create(0, 0, 1.0, 0, 0, 0, 0, 0),
        Vector512.Create(0, 0, 0, 1.0, 0, 0, 0, 0),
    ];

    private static readonly Vector512<double>[] UnitVecHi512 =
    [
        Vector512.Create(0, 0, 0, 0, 1.0, 0, 0, 0),
        Vector512.Create(0, 0, 0, 0, 0, 1.0, 0, 0),
        Vector512.Create(0, 0, 0, 0, 0, 0, 1.0, 0),
        Vector512.Create(0, 0, 0, 0, 0, 0, 0, 1.0),
    ];

    private static readonly Vector512<double>[] UnitComplex512 =
    [
        Vector512.Create(1.0, 0, 0, 0, 0, 0, 0, 0),
        Vector512.Create(0, 0, 1.0, 0, 0, 0, 0, 0),
        Vector512.Create(0, 0, 0, 0, 1.0, 0, 0, 0),
        Vector512.Create(0, 0, 0, 0, 0, 0, 1.0, 0),
    ];

    private static readonly Vector256<double>[] UnitVec256 =
    [
        Vector256.Create(1.0, 0, 0, 0),
        Vector256.Create(0, 1.0, 0, 0),
        Vector256.Create(0, 0, 1.0, 0),
        Vector256.Create(0, 0, 0, 1.0),
    ];

    // A zero step budget still solves for C. The returned error excludes the ridge penalty.
    internal static (double[] Real, double[] Imaginary, double Relative) Refine(
        double[] real, double[]? imaginary, int steps, double ridge)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(steps);
        return Session.RefinePooled(real, imaginary, steps, ridge);
    }

    // Keep one session per uninterrupted trajectory to reuse the 16 L-BFGS pairs.
    // Advance a session on one thread at a time. A new seed or ridge starts a new session.
    internal sealed class Session
    {
        private const int Memory = 16;
        private readonly bool realOnly;
        private readonly bool pooled;
        private readonly int length;
        private readonly double ridge;
        private readonly double[] rho = new double[Memory], alpha = new double[Memory];
        private int count;
        private double value, gamma = 1, bestRelative, bestCost;
        private bool gradientReady;
        private bool returned;

        // Real-only state (double[] -> half memory, 4x fewer FLOPs).
        private readonly RealProjection? realQr;
        private readonly double[]? rx, rBest;
        private double[]? rg, rp, rTrial, rh;
        private readonly double[]?[]? rs, ry;

        // Complex state (Complex[]).
        private readonly ComplexProjection? complexQr;
        private readonly Complex[]? cx, cBest;
        private Complex[]? cg, cp, cTrial, ch;
        private readonly Complex[]?[]? cs, cy;

        internal static (double[] Real, double[] Imaginary, double Relative) RefinePooled(
            double[] real, double[]? imaginary, int steps, double ridge)
        {
            var session = new Session(real, imaginary, ridge, pooled: true, needGradient: steps > 0);
            var result = session.Advance(steps);
            session.ReturnPooled();
            return result;
        }

        internal Session(double[] real, double[]? imaginary, double ridge)
            : this(real, imaginary, ridge, pooled: false, needGradient: false)
        {
        }

        private Session(double[] real, double[]? imaginary, double ridge, bool pooled, bool needGradient)
        {
            ArgumentNullException.ThrowIfNull(real);
            if (real.Length is 0 or > 48 * 48 || real.Length % 48 != 0)
                throw new ArgumentException("Expected 1 to 48 terms of 48 coefficients each.", nameof(real));
            if (imaginary != null && imaginary.Length != real.Length)
                throw new ArgumentException("Factor lengths differ.", nameof(imaginary));
            if (!double.IsFinite(ridge) || ridge < 0)
                throw new ArgumentOutOfRangeException(nameof(ridge));

            realOnly = imaginary == null;
            this.pooled = pooled;
            this.ridge = ridge;
            length = real.Length;
            int rank = length / 48;

            if (realOnly)
            {
                rBest = RentOrAllocDouble(length, pooled);
                for (int i = 0; i < length; i++)
                {
                    double v = real[i];
                    if (!double.IsFinite(v))
                        throw new ArgumentException("Non-finite input coefficient.");
                    rBest[i] = v;
                }

                realQr = new RealProjection(rank, ridge, pooled);
                rx = RentOrAllocDouble(length, pooled);
                rBest.AsSpan(0, length).CopyTo(rx);
                for (int a = 0; a < length; a += 48)
                {
                    for (int b = a; b < a + 32; b += 16)
                    {
                        double scale = 1 / NormReal(rx.AsSpan(b, 16));
                        if (!(scale > 0) || !double.IsFinite(scale))
                            throw new ArithmeticException("Invalid A or B norm.");
                        for (int i = b; i < b + 16; i++)
                            rx[i] *= scale;
                    }
                    Array.Clear(rx, a + 32, 16);
                }

                bestRelative = ReplayReal(rBest.AsSpan(0, length));
                bestCost = ObjectiveReal(rBest.AsSpan(0, length), bestRelative, ridge);
                if (needGradient)
                {
                    rg = RentOrAllocDouble(length, pooled);
                    value = realQr.Evaluate(rx.AsSpan(0, length), rg.AsSpan(0, length), computeGradient: true);
                    gradientReady = true;
                }
                else
                {
                    value = realQr.Evaluate(rx.AsSpan(0, length), default, computeGradient: false);
                    gradientReady = false;
                }
                if (!double.IsFinite(value))
                    throw new ArithmeticException("Initial QR failed. Check the A and B columns for linear dependence.");

                rs = new double[Memory][];
                ry = new double[Memory][];
            }
            else
            {
                cBest = RentOrAllocComplex(length, pooled);
                for (int i = 0; i < length; i++)
                {
                    Complex z = new(real[i], imaginary![i]);
                    if (!Complex.IsFinite(z))
                        throw new ArgumentException("Non-finite input coefficient.");
                    cBest[i] = z;
                }

                complexQr = new ComplexProjection(rank, ridge, pooled);
                cx = RentOrAllocComplex(length, pooled);
                cBest.AsSpan(0, length).CopyTo(cx);
                for (int a = 0; a < length; a += 48)
                {
                    for (int b = a; b < a + 32; b += 16)
                    {
                        double scale = 1 / NormComplex(cx.AsSpan(b, 16));
                        if (!(scale > 0) || !double.IsFinite(scale))
                            throw new ArithmeticException("Invalid A or B norm.");
                        for (int i = b; i < b + 16; i++)
                            cx[i] *= scale;
                    }
                    Array.Clear(cx, a + 32, 16);
                }

                bestRelative = Replay(cBest.AsSpan(0, length));
                bestCost = ObjectiveComplex(cBest.AsSpan(0, length), bestRelative, ridge);
                if (needGradient)
                {
                    cg = RentOrAllocComplex(length, pooled);
                    value = complexQr.Evaluate(cx.AsSpan(0, length), cg.AsSpan(0, length), computeGradient: true);
                    gradientReady = true;
                }
                else
                {
                    value = complexQr.Evaluate(cx.AsSpan(0, length), default, computeGradient: false);
                    gradientReady = false;
                }
                if (!double.IsFinite(value))
                    throw new ArithmeticException("Initial QR failed. Check the A and B columns for linear dependence.");

                cs = new Complex[Memory][];
                cy = new Complex[Memory][];
            }
        }

        internal (double[] Real, double[] Imaginary, double Relative) Advance(int steps)
        {
            ArgumentOutOfRangeException.ThrowIfNegative(steps);
            if (realOnly)
                return AdvanceReal(steps);
            return AdvanceComplex(steps);
        }

        private (double[] Real, double[] Imaginary, double Relative) AdvanceReal(int steps)
        {
            if (steps > 0)
            {
                if (!gradientReady)
                {
                    rg ??= RentOrAllocDouble(length, pooled);
                    value = realQr!.Evaluate(rx.AsSpan(0, length), rg.AsSpan(0, length), computeGradient: true);
                    if (!double.IsFinite(value))
                        throw new ArithmeticException("Initial QR failed. Check the A and B columns for linear dependence.");
                    gradientReady = true;
                }
                MinimizeReal(steps);
            }

            ReadOnlySpan<double> result = realQr!.Factors.AsSpan(0, length);
            double relative = ReplayReal(result);
            if (Math.Abs(relative - realQr.Relative) > 1e-9 * Math.Max(1, relative))
                throw new ArithmeticException("QR residual disagrees with independent replay.");

            double cost = ObjectiveReal(result, relative, ridge);
            if (cost <= bestCost)
            {
                bestCost = cost;
                bestRelative = relative;
                result.CopyTo(rBest.AsSpan(0, length));
            }

            var re = GC.AllocateUninitializedArray<double>(length);
            var im = new double[length];
            var bestSpan = rBest.AsSpan(0, length);
            for (int i = 0; i < length; i++)
            {
                double v = bestSpan[i];
                if (!double.IsFinite(v))
                    throw new ArithmeticException("Invalid QR coefficient.");
                re[i] = v;
            }
            return (re, im, bestRelative);
        }

        private (double[] Real, double[] Imaginary, double Relative) AdvanceComplex(int steps)
        {
            if (steps > 0)
            {
                if (!gradientReady)
                {
                    cg ??= RentOrAllocComplex(length, pooled);
                    value = complexQr!.Evaluate(cx.AsSpan(0, length), cg.AsSpan(0, length), computeGradient: true);
                    if (!double.IsFinite(value))
                        throw new ArithmeticException("Initial QR failed. Check the A and B columns for linear dependence.");
                    gradientReady = true;
                }
                MinimizeComplex(steps);
            }

            ReadOnlySpan<Complex> result = complexQr!.Factors.AsSpan(0, length);
            double relative = Replay(result);
            if (Math.Abs(relative - complexQr.Relative) > 1e-9 * Math.Max(1, relative))
                throw new ArithmeticException("QR residual disagrees with independent replay.");

            double cost = ObjectiveComplex(result, relative, ridge);
            if (cost <= bestCost)
            {
                bestCost = cost;
                bestRelative = relative;
                result.CopyTo(cBest.AsSpan(0, length));
            }

            var re = GC.AllocateUninitializedArray<double>(length);
            var im = GC.AllocateUninitializedArray<double>(length);
            var bestSpan = cBest.AsSpan(0, length);
            for (int i = 0; i < length; i++)
            {
                Complex z = bestSpan[i];
                if (!Complex.IsFinite(z))
                    throw new ArithmeticException("Invalid QR coefficient.");
                re[i] = z.Real;
                im[i] = z.Imaginary;
            }
            return (re, im, bestRelative);
        }

        private void MinimizeReal(int steps)
        {
            int n = length;
            rp ??= RentOrAllocDouble(n, pooled);
            rTrial ??= RentOrAllocDouble(n, pooled);
            rh ??= RentOrAllocDouble(n, pooled);
            var xSpan = rx.AsSpan(0, n);
            var pSpan = rp.AsSpan(0, n);
            var trialSpan = rTrial.AsSpan(0, n);

            long remaining = steps + steps / 2L + 60;
            for (int step = 0; step < steps && value > 1e-26; step++)
            {
                var gSpan = rg.AsSpan(0, n);
                gSpan.CopyTo(pSpan);
                int begin = Math.Max(count - Memory, 0);
                for (int i = count - 1; i >= begin; i--)
                {
                    int j = i % Memory;
                    alpha[j] = rho[j] * DotReal(pSpan, rs![j].AsSpan(0, n));
                    AddScaledReal(pSpan, ry![j].AsSpan(0, n), -alpha[j]);
                }
                ScaleReal(pSpan, gamma);
                for (int i = begin; i < count; i++)
                {
                    int j = i % Memory;
                    AddScaledReal(pSpan, rs![j].AsSpan(0, n), alpha[j] - rho[j] * DotReal(ry![j].AsSpan(0, n), pSpan));
                }
                double slope = DotReal(pSpan, gSpan);
                if (!(slope > 0) || !double.IsFinite(slope))
                    break;
                double scale = Math.Min(1, 1 / Math.Sqrt(DotReal(pSpan, pSpan)));
                bool accepted = false;
                for (int line = 0; line < 60 && remaining-- > 0; line++, scale *= 0.5)
                {
                    SubScaledReal(xSpan, pSpan, scale, trialSpan);
                    var hSpan = rh.AsSpan(0, n);
                    double next = realQr!.Evaluate(trialSpan, hSpan, computeGradient: true);
                    if (!(next < value && next <= value - 1e-4 * scale * slope))
                        continue;
                    int j = count % Memory;
                    double sy = 0, yy = 0;
                    for (int i = 0; i < n; i++)
                    {
                        double u = trialSpan[i] - xSpan[i], v = hSpan[i] - gSpan[i];
                        sy += u * v;
                        yy += v * v;
                    }
                    if (sy > 1e-30 && yy > 0 && double.IsFinite(sy / yy) && double.IsFinite(yy))
                    {
                        double[] deltaX = rs![j] ??= RentOrAllocDouble(n, pooled);
                        double[] deltaG = ry![j] ??= RentOrAllocDouble(n, pooled);
                        for (int i = 0; i < n; i++)
                        {
                            deltaX[i] = trialSpan[i] - xSpan[i];
                            deltaG[i] = hSpan[i] - gSpan[i];
                        }
                        gamma = sy / yy;
                        rho[j] = 1 / sy;
                        count++;
                    }
                    value = next;
                    trialSpan.CopyTo(xSpan);
                    (rg, rh) = (rh, rg);
                    accepted = true;
                    break;
                }
                if (!accepted)
                {
                    if (!double.IsFinite(realQr!.Evaluate(xSpan, rg.AsSpan(0, n), computeGradient: true)))
                        throw new ArithmeticException("Final QR failed.");
                    break;
                }
            }
        }

        private void MinimizeComplex(int steps)
        {
            int n = length;
            cp ??= RentOrAllocComplex(n, pooled);
            cTrial ??= RentOrAllocComplex(n, pooled);
            ch ??= RentOrAllocComplex(n, pooled);
            var xSpan = cx.AsSpan(0, n);
            var pSpan = cp.AsSpan(0, n);
            var trialSpan = cTrial.AsSpan(0, n);

            long remaining = steps + steps / 2L + 60;
            for (int step = 0; step < steps && value > 1e-26; step++)
            {
                var gSpan = cg.AsSpan(0, n);
                gSpan.CopyTo(pSpan);
                int begin = Math.Max(count - Memory, 0);
                for (int i = count - 1; i >= begin; i--)
                {
                    int j = i % Memory;
                    alpha[j] = rho[j] * DotComplex(pSpan, cs![j].AsSpan(0, n));
                    AddScaledComplexReal(pSpan, cy![j].AsSpan(0, n), -alpha[j]);
                }
                ScaleComplexReal(pSpan, gamma);
                for (int i = begin; i < count; i++)
                {
                    int j = i % Memory;
                    AddScaledComplexReal(pSpan, cs![j].AsSpan(0, n), alpha[j] - rho[j] * DotComplex(cy![j].AsSpan(0, n), pSpan));
                }
                double slope = DotComplex(pSpan, gSpan);
                if (!(slope > 0) || !double.IsFinite(slope))
                    break;
                double scale = Math.Min(1, 1 / Math.Sqrt(DotComplex(pSpan, pSpan)));
                bool accepted = false;
                for (int line = 0; line < 60 && remaining-- > 0; line++, scale *= 0.5)
                {
                    SubScaledComplexReal(xSpan, pSpan, scale, trialSpan);
                    var hSpan = ch.AsSpan(0, n);
                    double next = complexQr!.Evaluate(trialSpan, hSpan, computeGradient: true);
                    if (!(next < value && next <= value - 1e-4 * scale * slope))
                        continue;
                    int j = count % Memory;
                    double sy = 0, yy = 0;
                    for (int i = 0; i < n; i++)
                    {
                        Complex u = trialSpan[i] - xSpan[i], v = hSpan[i] - gSpan[i];
                        sy += u.Real * v.Real + u.Imaginary * v.Imaginary;
                        yy += Sq(v);
                    }
                    if (sy > 1e-30 && yy > 0 && double.IsFinite(sy / yy) && double.IsFinite(yy))
                    {
                        Complex[] deltaX = cs![j] ??= RentOrAllocComplex(n, pooled);
                        Complex[] deltaG = cy![j] ??= RentOrAllocComplex(n, pooled);
                        for (int i = 0; i < n; i++)
                        {
                            deltaX[i] = trialSpan[i] - xSpan[i];
                            deltaG[i] = hSpan[i] - gSpan[i];
                        }
                        gamma = sy / yy;
                        rho[j] = 1 / sy;
                        count++;
                    }
                    value = next;
                    trialSpan.CopyTo(xSpan);
                    (cg, ch) = (ch, cg);
                    accepted = true;
                    break;
                }
                if (!accepted)
                {
                    if (!double.IsFinite(complexQr!.Evaluate(xSpan, cg.AsSpan(0, n), computeGradient: true)))
                        throw new ArithmeticException("Final QR failed.");
                    break;
                }
            }
        }

        private void ReturnPooled()
        {
            if (!pooled || returned)
                return;
            returned = true;
            if (realOnly)
            {
                realQr?.ReturnPooled();
                ReturnDouble(rBest);
                ReturnDouble(rx);
                ReturnDouble(rg);
                ReturnDouble(rp);
                ReturnDouble(rTrial);
                ReturnDouble(rh);
                if (rs != null)
                    for (int i = 0; i < rs.Length; i++)
                        ReturnDouble(rs[i]);
                if (ry != null)
                    for (int i = 0; i < ry.Length; i++)
                        ReturnDouble(ry[i]);
            }
            else
            {
                complexQr?.ReturnPooled();
                ReturnComplex(cBest);
                ReturnComplex(cx);
                ReturnComplex(cg);
                ReturnComplex(cp);
                ReturnComplex(cTrial);
                ReturnComplex(ch);
                if (cs != null)
                    for (int i = 0; i < cs.Length; i++)
                        ReturnComplex(cs[i]);
                if (cy != null)
                    for (int i = 0; i < cy.Length; i++)
                        ReturnComplex(cy[i]);
            }
        }

        private static double[] RentOrAllocDouble(int n, bool usePool) =>
            usePool ? ArrayPool<double>.Shared.Rent(n) : GC.AllocateUninitializedArray<double>(n);

        private static Complex[] RentOrAllocComplex(int n, bool usePool) =>
            usePool ? ArrayPool<Complex>.Shared.Rent(n) : GC.AllocateUninitializedArray<Complex>(n);

        private static void ReturnDouble(double[]? arr)
        {
            if (arr != null)
                ArrayPool<double>.Shared.Return(arr);
        }

        private static void ReturnComplex(Complex[]? arr)
        {
            if (arr != null)
                ArrayPool<Complex>.Shared.Return(arr);
        }
    }

    // With unit A and B, the squared product norm is the squared norm of C.
    private static double ObjectiveReal(ReadOnlySpan<double> x, double relative, double ridge)
    {
        double cost = 64 * relative * relative;
        if (ridge > 0)
            for (int a = 0; a < x.Length; a += 48)
            {
                double term = NormReal(x.Slice(a, 16)) * NormReal(x.Slice(a + 16, 16)) * NormReal(x.Slice(a + 32, 16));
                cost += ridge * term * term;
            }
        if (!double.IsFinite(cost))
            throw new ArithmeticException("Non-finite QR objective.");
        return cost;
    }

    private static double ObjectiveComplex(ReadOnlySpan<Complex> x, double relative, double ridge)
    {
        double cost = 64 * relative * relative;
        if (ridge > 0)
            for (int a = 0; a < x.Length; a += 48)
            {
                double term = NormComplex(x.Slice(a, 16)) * NormComplex(x.Slice(a + 16, 16)) * NormComplex(x.Slice(a + 32, 16));
                cost += ridge * term * term;
            }
        if (!double.IsFinite(cost))
            throw new ArithmeticException("Non-finite QR objective.");
        return cost;
    }

    // Reassociate the products and reverse term order to check all 4,096 entries.
    internal static double Replay(ReadOnlySpan<double> re, ReadOnlySpan<double> im)
    {
        if (re.Length != im.Length || re.IsEmpty || re.Length % 48 != 0)
            throw new ArgumentException("Expected complex triples");
        if (!im.ContainsAnyExcept(0.0))
            return ReplayReal(re);
        Complex[] rented = ArrayPool<Complex>.Shared.Rent(re.Length);
        Span<Complex> x = rented.AsSpan(0, re.Length);
        for (int i = 0; i < x.Length; i++)
            x[i] = new(re[i], im[i]);
        double result = Replay(x);
        ArrayPool<Complex>.Shared.Return(rented);
        return result;
    }

    // Exact bit-for-bit real contraction preserving reverse term order and a * (b * c) grouping (no FMA).
    private static double ReplayReal(ReadOnlySpan<double> x)
    {
        InlineBuf16<double> rowBuf = default;
        Span<double> row = rowBuf;
        double total = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            var rVec = MemoryMarshal.Cast<double, Vector512<double>>(row);
            int lastTerm = x.Length - 48;
            for (int i = 0; i < 16; i++)
            {
                int iLo = i & 3, iHi = i >> 2;
                for (int j = 0; j < 16; j += 4)
                {
                    var r00 = Vector512<double>.Zero;
                    var r01 = Vector512<double>.Zero;
                    var r10 = Vector512<double>.Zero;
                    var r11 = Vector512<double>.Zero;
                    var r20 = Vector512<double>.Zero;
                    var r21 = Vector512<double>.Zero;
                    var r30 = Vector512<double>.Zero;
                    var r31 = Vector512<double>.Zero;
                    for (int t = lastTerm; t >= 0; t -= 48)
                    {
                        var ft = x.Slice(t, 48);
                        var ct = MemoryMarshal.Cast<double, Vector512<double>>(ft.Slice(32, 16));
                        var c0 = ct[0];
                        var c1 = ct[1];
                        var va = Vector512.Create(ft[i]);
                        var vb0 = Vector512.Create(ft[16 + j]);
                        var vb1 = Vector512.Create(ft[17 + j]);
                        var vb2 = Vector512.Create(ft[18 + j]);
                        var vb3 = Vector512.Create(ft[19 + j]);
                        r00 += va * (vb0 * c0);
                        r01 += va * (vb0 * c1);
                        r10 += va * (vb1 * c0);
                        r11 += va * (vb1 * c1);
                        r20 += va * (vb2 * c0);
                        r21 += va * (vb2 * c1);
                        r30 += va * (vb3 * c0);
                        r31 += va * (vb3 * c1);
                    }
                    if (iLo == (j >> 2))
                    {
                        var uLo = UnitVecLo512[iHi];
                        var uHi = UnitVecHi512[iHi];
                        r00 -= uLo;
                        r10 -= uHi;
                        r21 -= uLo;
                        r31 -= uHi;
                    }
                    rVec[0] = r00;
                    rVec[1] = r01;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                    rVec[0] = r10;
                    rVec[1] = r11;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                    rVec[0] = r20;
                    rVec[1] = r21;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                    rVec[0] = r30;
                    rVec[1] = r31;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                }
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            var rVec = MemoryMarshal.Cast<double, Vector256<double>>(row);
            int lastTerm = x.Length - 48;
            for (int i = 0; i < 16; i++)
            {
                int iLo = i & 3, iHi = i >> 2;
                for (int j = 0; j < 16; j += 2)
                {
                    var r00 = Vector256<double>.Zero;
                    var r01 = Vector256<double>.Zero;
                    var r02 = Vector256<double>.Zero;
                    var r03 = Vector256<double>.Zero;
                    var r10 = Vector256<double>.Zero;
                    var r11 = Vector256<double>.Zero;
                    var r12 = Vector256<double>.Zero;
                    var r13 = Vector256<double>.Zero;
                    for (int t = lastTerm; t >= 0; t -= 48)
                    {
                        var ft = x.Slice(t, 48);
                        var ct = MemoryMarshal.Cast<double, Vector256<double>>(ft.Slice(32, 16));
                        var c0 = ct[0];
                        var c1 = ct[1];
                        var c2 = ct[2];
                        var c3 = ct[3];
                        var va = Vector256.Create(ft[i]);
                        var vb0 = Vector256.Create(ft[16 + j]);
                        var vb1 = Vector256.Create(ft[17 + j]);
                        r00 += va * (vb0 * c0);
                        r01 += va * (vb0 * c1);
                        r02 += va * (vb0 * c2);
                        r03 += va * (vb0 * c3);
                        r10 += va * (vb1 * c0);
                        r11 += va * (vb1 * c1);
                        r12 += va * (vb1 * c2);
                        r13 += va * (vb1 * c3);
                    }
                    if (iLo == (j >> 2))
                    {
                        var u = UnitVec256[iHi];
                        if ((j & 2) == 0)
                        {
                            r00 -= u;
                            r11 -= u;
                        }
                        else
                        {
                            r02 -= u;
                            r13 -= u;
                        }
                    }
                    rVec[0] = r00;
                    rVec[1] = r01;
                    rVec[2] = r02;
                    rVec[3] = r03;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                    rVec[0] = r10;
                    rVec[1] = r11;
                    rVec[2] = r12;
                    rVec[3] = r13;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                }
            }
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            var xVec = MemoryMarshal.Cast<double, Vector128<double>>(x);
            var rVec = MemoryMarshal.Cast<double, Vector128<double>>(row);
            int lastTerm = x.Length - 48;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    row.Clear();
                    for (int t = lastTerm, tv = lastTerm >> 1; t >= 0; t -= 48, tv -= 24)
                    {
                        var va = Vector128.Create(x[t + i]);
                        var vb = Vector128.Create(x[t + 16 + j]);
                        for (int k = 0; k < 8; k++)
                            rVec[k] += va * (vb * xVec[tv + 16 + k]);
                    }
                    if ((i & 3) == (j >> 2))
                        row[((j & 3) << 2) | (i >> 2)] -= 1.0;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                }
        }
        else
        {
            int lastTerm = x.Length - 48;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    row.Clear();
                    for (int t = lastTerm; t >= 0; t -= 48)
                    {
                        double a = x[t + i], b = x[t + 16 + j];
                        int cOff = t + 32;
                        for (int k = 0; k < 16; k++)
                            row[k] += a * (b * x[cOff + k]);
                    }
                    if ((i & 3) == (j >> 2))
                        row[((j & 3) << 2) | (i >> 2)] -= 1.0;
                    for (int k = 0; k < 16; k++)
                        total += row[k] * row[k];
                }
        }

        if (!double.IsFinite(total))
            throw new ArithmeticException("Non-finite tensor residual.");
        return Math.Sqrt(total) / 8;
    }

    // Process 4 (AVX-512) or 2 (AVX2) k coordinates together across 2 j fibres, retaining exact scalar
    // addition order (no FMA) both within each coordinate and for the final sum of squares.
    private static double Replay(ReadOnlySpan<Complex> x)
    {
        InlineBuf16<Complex> rowBuf = default;
        Span<Complex> row = rowBuf;
        double total = 0;

        if (Vector512.IsHardwareAccelerated)
        {
            var rVec = MemoryMarshal.Cast<Complex, Vector512<double>>(row);
            var signFlip = SignFlipEven512;
            int lastTerm = x.Length - 48;
            for (int i = 0; i < 16; i++)
            {
                int iLo = i & 3, iHi = i >> 2;
                for (int j = 0; j < 16; j += 2)
                {
                    var r00 = Vector512<double>.Zero;
                    var r01 = Vector512<double>.Zero;
                    var r02 = Vector512<double>.Zero;
                    var r03 = Vector512<double>.Zero;
                    var r10 = Vector512<double>.Zero;
                    var r11 = Vector512<double>.Zero;
                    var r12 = Vector512<double>.Zero;
                    var r13 = Vector512<double>.Zero;
                    for (int t = lastTerm; t >= 0; t -= 48)
                    {
                        var ft = x.Slice(t, 48);
                        var ct = MemoryMarshal.Cast<Complex, Vector512<double>>(ft.Slice(32, 16));
                        Complex za = ft[i], zb0 = ft[16 + j], zb1 = ft[17 + j];
                        var ar = Vector512.Create(za.Real);
                        var ai = Vector512.Create(za.Imaginary) ^ signFlip;
                        var b0r = Vector512.Create(zb0.Real);
                        var b0i = Vector512.Create(zb0.Imaginary) ^ signFlip;
                        var b1r = Vector512.Create(zb1.Real);
                        var b1i = Vector512.Create(zb1.Imaginary) ^ signFlip;

                        var c0 = ct[0];
                        var cs0 = SwapComplex512(c0);
                        var bc00 = b0r * c0 + b0i * cs0;
                        var bc10 = b1r * c0 + b1i * cs0;
                        r00 += ar * bc00 + ai * SwapComplex512(bc00);
                        r10 += ar * bc10 + ai * SwapComplex512(bc10);

                        var c1 = ct[1];
                        var cs1 = SwapComplex512(c1);
                        var bc01 = b0r * c1 + b0i * cs1;
                        var bc11 = b1r * c1 + b1i * cs1;
                        r01 += ar * bc01 + ai * SwapComplex512(bc01);
                        r11 += ar * bc11 + ai * SwapComplex512(bc11);

                        var c2 = ct[2];
                        var cs2 = SwapComplex512(c2);
                        var bc02 = b0r * c2 + b0i * cs2;
                        var bc12 = b1r * c2 + b1i * cs2;
                        r02 += ar * bc02 + ai * SwapComplex512(bc02);
                        r12 += ar * bc12 + ai * SwapComplex512(bc12);

                        var c3 = ct[3];
                        var cs3 = SwapComplex512(c3);
                        var bc03 = b0r * c3 + b0i * cs3;
                        var bc13 = b1r * c3 + b1i * cs3;
                        r03 += ar * bc03 + ai * SwapComplex512(bc03);
                        r13 += ar * bc13 + ai * SwapComplex512(bc13);
                    }
                    if (iLo == (j >> 2))
                    {
                        var u = UnitComplex512[iHi];
                        if ((j & 2) == 0)
                        {
                            r00 -= u;
                            r11 -= u;
                        }
                        else
                        {
                            r02 -= u;
                            r13 -= u;
                        }
                    }
                    rVec[0] = r00;
                    rVec[1] = r01;
                    rVec[2] = r02;
                    rVec[3] = r03;
                    for (int k = 0; k < 16; k++)
                        total += Sq(row[k]);
                    rVec[0] = r10;
                    rVec[1] = r11;
                    rVec[2] = r12;
                    rVec[3] = r13;
                    for (int k = 0; k < 16; k++)
                        total += Sq(row[k]);
                }
            }
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            var rVec = MemoryMarshal.Cast<Complex, Vector256<double>>(row);
            var signFlip = SignFlipEven256;
            int lastTerm = x.Length - 48;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    row.Clear();
                    for (int t = lastTerm; t >= 0; t -= 48)
                    {
                        var ft = x.Slice(t, 48);
                        var ct = MemoryMarshal.Cast<Complex, Vector256<double>>(ft.Slice(32, 16));
                        Complex za = ft[i], zb = ft[16 + j];
                        var ar = Vector256.Create(za.Real);
                        var ai = Vector256.Create(za.Imaginary) ^ signFlip;
                        var br = Vector256.Create(zb.Real);
                        var bi = Vector256.Create(zb.Imaginary) ^ signFlip;
                        for (int k = 0; k < 8; k++)
                        {
                            var ck = ct[k];
                            var bc = br * ck + bi * SwapComplex256(ck);
                            rVec[k] += ar * bc + ai * SwapComplex256(bc);
                        }
                    }
                    if ((i & 3) == (j >> 2))
                        row[((j & 3) << 2) | (i >> 2)] -= Complex.One;
                    for (int k = 0; k < 16; k++)
                        total += Sq(row[k]);
                }
        }
        else
        {
            int lastTerm = x.Length - 48;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    row.Clear();
                    for (int t = lastTerm; t >= 0; t -= 48)
                    {
                        Complex za = x[t + i], zb = x[t + 16 + j];
                        int cOff = t + 32;
                        for (int k = 0; k < 16; k++)
                            row[k] += Product(za, Product(zb, x[cOff + k]));
                    }
                    if ((i & 3) == (j >> 2))
                        row[((j & 3) << 2) | (i >> 2)] -= Complex.One;
                    for (int k = 0; k < 16; k++)
                        total += Sq(row[k]);
                }
        }

        if (!double.IsFinite(total))
            throw new ArithmeticException("Non-finite tensor residual.");
        return Math.Sqrt(total) / 8;
    }

    private static Vector512<double> SignFlipEven512
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector512.Create(-0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0);
    }

    private static Vector256<double> SignFlipEven256
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector256.Create(-0.0, 0.0, -0.0, 0.0);
    }

    private static Vector128<double> SignFlipEven128
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => Vector128.Create(-0.0, 0.0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> SwapComplex512(Vector512<double> v) =>
        Avx512F.IsSupported ? Avx512F.Shuffle(v, v, 0x55) : Vector512.Shuffle(v, Vector512.Create(1L, 0, 3, 2, 5, 4, 7, 6));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> SwapComplex256(Vector256<double> v) =>
        Avx.IsSupported ? Avx.Permute(v, 0x5) : Vector256.Shuffle(v, Vector256.Create(1L, 0, 3, 2));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<double> SwapComplex128(Vector128<double> v) =>
        Sse2.IsSupported ? Sse2.Shuffle(v, v, 0x1)
        : (AdvSimd.IsSupported ? AdvSimd.ExtractVector128(v.AsByte(), v.AsByte(), 8).AsDouble()
        : Vector128.Shuffle(v, Vector128.Create(1L, 0)));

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

    // =========================================================================
    // Real vector primitives (AVX-512 / AVX2 / Neon-SSE / scalar, zero Unsafe).
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotReal(ReadOnlySpan<double> x, ReadOnlySpan<double> y)
    {
        int len = x.Length, i = 0;
        double sum = 0;
        if (Vector512.IsHardwareAccelerated && len >= 8)
        {
            int vecLen = len >> 3;
            var vx = MemoryMarshal.Cast<double, Vector512<double>>(x)[..vecLen];
            var vy = MemoryMarshal.Cast<double, Vector512<double>>(y)[..vecLen];
            var acc0 = Vector512<double>.Zero;
            var acc1 = Vector512<double>.Zero;
            int v = 0;
            for (; v + 1 < vecLen; v += 2)
            {
                acc0 = Fma512(vx[v], vy[v], acc0);
                acc1 = Fma512(vx[v + 1], vy[v + 1], acc1);
            }
            if (v < vecLen)
                acc0 = Fma512(vx[v], vy[v], acc0);
            sum = Vector512.Sum(acc0 + acc1);
            i = vecLen << 3;
        }
        else if (Vector256.IsHardwareAccelerated && len >= 4)
        {
            int vecLen = len >> 2;
            var vx = MemoryMarshal.Cast<double, Vector256<double>>(x)[..vecLen];
            var vy = MemoryMarshal.Cast<double, Vector256<double>>(y)[..vecLen];
            var acc0 = Vector256<double>.Zero;
            var acc1 = Vector256<double>.Zero;
            int v = 0;
            for (; v + 1 < vecLen; v += 2)
            {
                acc0 = Fma256(vx[v], vy[v], acc0);
                acc1 = Fma256(vx[v + 1], vy[v + 1], acc1);
            }
            if (v < vecLen)
                acc0 = Fma256(vx[v], vy[v], acc0);
            sum = Vector256.Sum(acc0 + acc1);
            i = vecLen << 2;
        }
        else if (Vector128.IsHardwareAccelerated && len >= 2)
        {
            int vecLen = len >> 1;
            var vx = MemoryMarshal.Cast<double, Vector128<double>>(x)[..vecLen];
            var vy = MemoryMarshal.Cast<double, Vector128<double>>(y)[..vecLen];
            var acc = Vector128<double>.Zero;
            for (int v = 0; v < vecLen; v++)
                acc = Fma128(vx[v], vy[v], acc);
            sum = Vector128.Sum(acc);
            i = vecLen << 1;
        }
        for (; i < len; i++)
            sum += x[i] * y[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double NormReal(ReadOnlySpan<double> x) => Math.Sqrt(DotReal(x, x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddScaledReal(Span<double> y, ReadOnlySpan<double> x, double s)
    {
        int len = y.Length, i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 8)
        {
            int vecLen = len >> 3;
            var vy = MemoryMarshal.Cast<double, Vector512<double>>(y)[..vecLen];
            var vx = MemoryMarshal.Cast<double, Vector512<double>>(x)[..vecLen];
            var vs = Vector512.Create(s);
            for (int v = 0; v < vecLen; v++)
                vy[v] = Fma512(vx[v], vs, vy[v]);
            i = vecLen << 3;
        }
        else if (Vector256.IsHardwareAccelerated && len >= 4)
        {
            int vecLen = len >> 2;
            var vy = MemoryMarshal.Cast<double, Vector256<double>>(y)[..vecLen];
            var vx = MemoryMarshal.Cast<double, Vector256<double>>(x)[..vecLen];
            var vs = Vector256.Create(s);
            for (int v = 0; v < vecLen; v++)
                vy[v] = Fma256(vx[v], vs, vy[v]);
            i = vecLen << 2;
        }
        else if (Vector128.IsHardwareAccelerated && len >= 2)
        {
            int vecLen = len >> 1;
            var vy = MemoryMarshal.Cast<double, Vector128<double>>(y)[..vecLen];
            var vx = MemoryMarshal.Cast<double, Vector128<double>>(x)[..vecLen];
            var vs = Vector128.Create(s);
            for (int v = 0; v < vecLen; v++)
                vy[v] = Fma128(vx[v], vs, vy[v]);
            i = vecLen << 1;
        }
        for (; i < len; i++)
            y[i] += x[i] * s;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleReal(Span<double> y, double s)
    {
        int len = y.Length, i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 8)
        {
            int vecLen = len >> 3;
            var vy = MemoryMarshal.Cast<double, Vector512<double>>(y)[..vecLen];
            var vs = Vector512.Create(s);
            for (int v = 0; v < vecLen; v++)
                vy[v] *= vs;
            i = vecLen << 3;
        }
        else if (Vector256.IsHardwareAccelerated && len >= 4)
        {
            int vecLen = len >> 2;
            var vy = MemoryMarshal.Cast<double, Vector256<double>>(y)[..vecLen];
            var vs = Vector256.Create(s);
            for (int v = 0; v < vecLen; v++)
                vy[v] *= vs;
            i = vecLen << 2;
        }
        for (; i < len; i++)
            y[i] *= s;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SubScaledReal(ReadOnlySpan<double> x, ReadOnlySpan<double> p, double s, Span<double> dst)
    {
        int len = x.Length, i = 0;
        double negS = -s;
        if (Vector512.IsHardwareAccelerated && len >= 8)
        {
            int vecLen = len >> 3;
            var vx = MemoryMarshal.Cast<double, Vector512<double>>(x)[..vecLen];
            var vp = MemoryMarshal.Cast<double, Vector512<double>>(p)[..vecLen];
            var vd = MemoryMarshal.Cast<double, Vector512<double>>(dst)[..vecLen];
            var vns = Vector512.Create(negS);
            for (int v = 0; v < vecLen; v++)
                vd[v] = Fma512(vp[v], vns, vx[v]);
            i = vecLen << 3;
        }
        else if (Vector256.IsHardwareAccelerated && len >= 4)
        {
            int vecLen = len >> 2;
            var vx = MemoryMarshal.Cast<double, Vector256<double>>(x)[..vecLen];
            var vp = MemoryMarshal.Cast<double, Vector256<double>>(p)[..vecLen];
            var vd = MemoryMarshal.Cast<double, Vector256<double>>(dst)[..vecLen];
            var vns = Vector256.Create(negS);
            for (int v = 0; v < vecLen; v++)
                vd[v] = Fma256(vp[v], vns, vx[v]);
            i = vecLen << 2;
        }
        for (; i < len; i++)
            dst[i] = x[i] - s * p[i];
    }

    // =========================================================================
    // Complex vector primitives (AVX-512 / AVX2 / Neon-SSE / scalar, zero Unsafe).
    // =========================================================================

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Complex Product(Complex x, Complex y) =>
        new(x.Real * y.Real - x.Imaginary * y.Imaginary, x.Real * y.Imaginary + x.Imaginary * y.Real);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Sq(Complex z) => z.Real * z.Real + z.Imaginary * z.Imaginary;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotComplex(ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y) =>
        DotReal(MemoryMarshal.Cast<Complex, double>(x), MemoryMarshal.Cast<Complex, double>(y));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double NormComplex(ReadOnlySpan<Complex> x) =>
        Math.Sqrt(DotReal(MemoryMarshal.Cast<Complex, double>(x), MemoryMarshal.Cast<Complex, double>(x)));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddScaledComplexReal(Span<Complex> y, ReadOnlySpan<Complex> x, double s) =>
        AddScaledReal(MemoryMarshal.Cast<Complex, double>(y), MemoryMarshal.Cast<Complex, double>(x), s);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleComplexReal(Span<Complex> y, double s) =>
        ScaleReal(MemoryMarshal.Cast<Complex, double>(y), s);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SubScaledComplexReal(ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> p, double s, Span<Complex> dst) =>
        SubScaledReal(MemoryMarshal.Cast<Complex, double>(x), MemoryMarshal.Cast<Complex, double>(p), s, MemoryMarshal.Cast<Complex, double>(dst));

    // x^H y for arbitrary-length spans.
    private static Complex InnerComplex(ReadOnlySpan<Complex> x, ReadOnlySpan<Complex> y)
    {
        int len = x.Length, i = 0;
        double reSum = 0, imSum = 0;
        if (Vector512.IsHardwareAccelerated && len >= 4)
        {
            int vecLen = len >> 2;
            var vx = MemoryMarshal.Cast<Complex, Vector512<double>>(x)[..vecLen];
            var vy = MemoryMarshal.Cast<Complex, Vector512<double>>(y)[..vecLen];
            var signFlip = SignFlipEven512;
            var re = Vector512<double>.Zero;
            var im = Vector512<double>.Zero;
            for (int v = 0; v < vecLen; v++)
            {
                var lx = vx[v];
                var ry = vy[v];
                re = Fma512(lx, ry, re);
                im = Fma512(SwapComplex512(lx) ^ signFlip, ry, im);
            }
            reSum = Vector512.Sum(re);
            imSum = Vector512.Sum(im);
            i = vecLen << 2;
        }
        else if (Vector256.IsHardwareAccelerated && len >= 2)
        {
            int vecLen = len >> 1;
            var vx = MemoryMarshal.Cast<Complex, Vector256<double>>(x)[..vecLen];
            var vy = MemoryMarshal.Cast<Complex, Vector256<double>>(y)[..vecLen];
            var signFlip = SignFlipEven256;
            var re = Vector256<double>.Zero;
            var im = Vector256<double>.Zero;
            for (int v = 0; v < vecLen; v++)
            {
                var lx = vx[v];
                var ry = vy[v];
                re = Fma256(lx, ry, re);
                im = Fma256(SwapComplex256(lx) ^ signFlip, ry, im);
            }
            reSum = Vector256.Sum(re);
            imSum = Vector256.Sum(im);
            i = vecLen << 1;
        }
        else if (Vector128.IsHardwareAccelerated && len >= 1)
        {
            var vx = MemoryMarshal.Cast<Complex, Vector128<double>>(x)[..len];
            var vy = MemoryMarshal.Cast<Complex, Vector128<double>>(y)[..len];
            var signFlip = SignFlipEven128;
            var re = Vector128<double>.Zero;
            var im = Vector128<double>.Zero;
            for (int v = 0; v < len; v++)
            {
                var lx = vx[v];
                var ry = vy[v];
                re = Fma128(lx, ry, re);
                im = Fma128(SwapComplex128(lx) ^ signFlip, ry, im);
            }
            return new(Vector128.Sum(re), Vector128.Sum(im));
        }
        for (; i < len; i++)
        {
            Complex a = x[i], b = y[i];
            reSum += a.Real * b.Real + a.Imaginary * b.Imaginary;
            imSum += a.Real * b.Imaginary - a.Imaginary * b.Real;
        }
        return new(reSum, imSum);
    }

    private static void AddScaledComplex(Span<Complex> y, ReadOnlySpan<Complex> x, Complex s)
    {
        int len = y.Length, i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 4)
        {
            int vecLen = len >> 2;
            var vy = MemoryMarshal.Cast<Complex, Vector512<double>>(y)[..vecLen];
            var vx = MemoryMarshal.Cast<Complex, Vector512<double>>(x)[..vecLen];
            var signFlip = SignFlipEven512;
            var vRe = Vector512.Create(s.Real);
            var vIm = Vector512.Create(s.Imaginary);
            for (int v = 0; v < vecLen; v++)
            {
                var lx = vx[v];
                var acc = Fma512(lx, vRe, vy[v]);
                vy[v] = Fma512(SwapComplex512(lx) ^ signFlip, vIm, acc);
            }
            i = vecLen << 2;
        }
        else if (Vector256.IsHardwareAccelerated && len >= 2)
        {
            int vecLen = len >> 1;
            var vy = MemoryMarshal.Cast<Complex, Vector256<double>>(y)[..vecLen];
            var vx = MemoryMarshal.Cast<Complex, Vector256<double>>(x)[..vecLen];
            var signFlip = SignFlipEven256;
            var vRe = Vector256.Create(s.Real);
            var vIm = Vector256.Create(s.Imaginary);
            for (int v = 0; v < vecLen; v++)
            {
                var lx = vx[v];
                var acc = Fma256(lx, vRe, vy[v]);
                vy[v] = Fma256(SwapComplex256(lx) ^ signFlip, vIm, acc);
            }
            i = vecLen << 1;
        }
        else if (Vector128.IsHardwareAccelerated && len >= 1)
        {
            var vy = MemoryMarshal.Cast<Complex, Vector128<double>>(y)[..len];
            var vx = MemoryMarshal.Cast<Complex, Vector128<double>>(x)[..len];
            var signFlip = SignFlipEven128;
            var vRe = Vector128.Create(s.Real);
            var vIm = Vector128.Create(s.Imaginary);
            for (int v = 0; v < len; v++)
            {
                var lx = vx[v];
                var acc = Fma128(lx, vRe, vy[v]);
                vy[v] = Fma128(SwapComplex128(lx) ^ signFlip, vIm, acc);
            }
            return;
        }
        for (; i < len; i++)
            y[i] += Product(x[i], s);
    }

    // =========================================================================
    // Real-only Householder variable projection (double[], 4-col blocked + fused register ResidualAndAdjoint).
    // =========================================================================

    private sealed class RealProjection
    {
        private readonly int rank;
        private readonly int rows;
        private readonly double ridge;
        private readonly bool pooled;
        public readonly double[] Factors;
        public double Relative { get; private set; }

        internal RealProjection(int rank, double ridge, bool pooled)
        {
            this.rank = rank;
            this.ridge = ridge;
            this.pooled = pooled;
            // Round rows to a multiple of 8 so AVX-512 / AVX2 / Neon reflector ops have zero scalar tail.
            rows = ridge == 0 ? 256 : 256 + ((rank + 7) & ~7);
            Factors = pooled ? ArrayPool<double>.Shared.Rent(48 * rank) : GC.AllocateUninitializedArray<double>(48 * rank);
        }

        internal void ReturnPooled()
        {
            if (pooled)
                ArrayPool<double>.Shared.Return(Factors);
        }

        private bool Solve(Span<double> f, Span<double> h, Span<double> vBuf)
        {
            double sqrtRidge = ridge != 0 ? Math.Sqrt(ridge) : 0;
            for (int t = 0; t < rank; t++)
            {
                int colBase = t * rows;
                var ft = f.Slice(48 * t, 48);
                var bSpan = ft.Slice(16, 16);
                for (int i = 0; i < 16; i++)
                {
                    double ai = ft[i];
                    var dst = h.Slice(colBase + (i << 4), 16);
                    if (Vector512.IsHardwareAccelerated)
                    {
                        var vb = MemoryMarshal.Cast<double, Vector512<double>>(bSpan);
                        var vd = MemoryMarshal.Cast<double, Vector512<double>>(dst);
                        var va = Vector512.Create(ai);
                        vd[0] = va * vb[0];
                        vd[1] = va * vb[1];
                    }
                    else if (Vector256.IsHardwareAccelerated)
                    {
                        var vb = MemoryMarshal.Cast<double, Vector256<double>>(bSpan);
                        var vd = MemoryMarshal.Cast<double, Vector256<double>>(dst);
                        var va = Vector256.Create(ai);
                        vd[0] = va * vb[0];
                        vd[1] = va * vb[1];
                        vd[2] = va * vb[2];
                        vd[3] = va * vb[3];
                    }
                    else
                    {
                        for (int j = 0; j < 16; j++)
                            dst[j] = ai * bSpan[j];
                    }
                }
                if (rows > 256)
                {
                    h.Slice(colBase + 256, rows - 256).Clear();
                    if (ridge != 0)
                        h[colBase + 256 + t] = sqrtRidge;
                }
            }
            h.Slice(rank * rows, 16 * rows).Clear();
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        h[(rank + 4 * k + i) * rows + 16 * (4 * i + j) + 4 * j + k] = 1.0;

            // Compact-WY blocked Householder QR (nb = 8): factors 8-column panels in L1D
            // and applies (I + V * M * V^T) to trailing columns in a single cache pass.
            int totalCols = rank + 16;
            InlineBuf64<double> mBuf = default;
            Span<double> m = mBuf;
            InlineBuf8<double> zBuf = default;
            Span<double> z = zBuf;
            for (int t0 = 0; t0 < rank; t0 += 8)
            {
                int bs = Math.Min(8, rank - t0);
                int start = t0 & ~7;
                int end = ridge == 0 ? 256 : (256 + t0 + bs + 7) & ~7;
                int n = end - start;
                for (int k = 0; k < bs; k++)
                {
                    int t = t0 + k;
                    int lead = t - start;
                    var vk = vBuf.Slice(k * n, n);
                    vk[..lead].Clear();
                    h.Slice(t * rows + t, end - t).CopyTo(vk[lead..]);
                    double norm = NormReal(vk);
                    if (!(norm > 1e-14) || !double.IsFinite(norm))
                        return false;
                    double pivot = vk[lead];
                    double mag = Math.Abs(pivot);
                    double diag = pivot >= 0 ? -norm : norm;
                    vk[lead] = pivot - diag;
                    double beta = -1 / (norm * (norm + mag));
                    h[t * rows + t] = diag;

                    for (int col = t + 1; col < t0 + bs; col++)
                    {
                        var dst = h.Slice(col * rows + start, n);
                        AddScaledReal(dst, vk, beta * DotReal(vk, dst));
                    }

                    int mRow = k << 3;
                    m[mRow + k] = beta;
                    for (int j = 0; j < k; j++)
                        z[j] = beta * DotReal(vk, vBuf.Slice(j * n, n));
                    for (int c = 0; c < k; c++)
                    {
                        double sum = 0;
                        for (int j = c; j < k; j++)
                            sum += z[j] * m[(j << 3) + c];
                        m[mRow + c] = sum;
                    }
                }

                ApplyBlockReal(h, vBuf, m, t0 + bs, totalCols, start, n, bs);
            }

            // Vectorized back-substitution across all 16 k coordinates at once.
            InlineBuf16<double> rhsBuf = default;
            Span<double> rhs = rhsBuf;
            for (int t = rank - 1; t >= 0; t--)
            {
                for (int k = 0; k < 16; k++)
                    rhs[k] = h[(rank + k) * rows + t];
                for (int j = t + 1; j < rank; j++)
                    AddScaledReal(rhs, f.Slice(48 * j + 32, 16), -h[j * rows + t]);
                double invDiag = 1.0 / h[t * rows + t];
                var dstC = f.Slice(48 * t + 32, 16);
                for (int k = 0; k < 16; k++)
                    dstC[k] = rhs[k] * invDiag;
            }
            return true;
        }

        private void ApplyBlockReal(
            Span<double> h, ReadOnlySpan<double> vBuf, ReadOnlySpan<double> m,
            int colStart, int totalCols, int start, int n, int bs)
        {
            if (Vector512.IsHardwareAccelerated)
                ApplyBlockRealAvx512(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
            else if (Vector256.IsHardwareAccelerated)
                ApplyBlockRealAvx2(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
            else if (Vector128.IsHardwareAccelerated)
                ApplyBlockReal128(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
            else
                ApplyBlockRealScalar(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockRealAvx512(
            Span<double> h, ReadOnlySpan<double> vBuf, ReadOnlySpan<double> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            int vecLen = n >> 3;
            int col = colStart;
            InlineBuf64<double> workBuf = default;
            Span<double> w = workBuf[..32];
            Span<double> u = workBuf[32..64];

            for (; col + 3 < totalCols; col += 4)
            {
                int b0 = col * rows + start;
                var c0 = MemoryMarshal.Cast<double, Vector512<double>>(h.Slice(b0, n))[..vecLen];
                var c1 = MemoryMarshal.Cast<double, Vector512<double>>(h.Slice(b0 + rows, n))[..vecLen];
                var c2 = MemoryMarshal.Cast<double, Vector512<double>>(h.Slice(b0 + 2 * rows, n))[..vecLen];
                var c3 = MemoryMarshal.Cast<double, Vector512<double>>(h.Slice(b0 + 3 * rows, n))[..vecLen];

                int k = 0;
                for (; k + 3 < bs; k += 4)
                {
                    var v0 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    var v2 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice((k + 2) * n, n))[..vecLen];
                    var v3 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice((k + 3) * n, n))[..vecLen];
                    var d00 = Vector512<double>.Zero;
                    var d01 = Vector512<double>.Zero;
                    var d02 = Vector512<double>.Zero;
                    var d03 = Vector512<double>.Zero;
                    var d10 = Vector512<double>.Zero;
                    var d11 = Vector512<double>.Zero;
                    var d12 = Vector512<double>.Zero;
                    var d13 = Vector512<double>.Zero;
                    var d20 = Vector512<double>.Zero;
                    var d21 = Vector512<double>.Zero;
                    var d22 = Vector512<double>.Zero;
                    var d23 = Vector512<double>.Zero;
                    var d30 = Vector512<double>.Zero;
                    var d31 = Vector512<double>.Zero;
                    var d32 = Vector512<double>.Zero;
                    var d33 = Vector512<double>.Zero;
                    for (int i = 0; i < vecLen; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var x2 = c2[i];
                        var x3 = c3[i];
                        var r0 = v0[i];
                        d00 = Fma512(r0, x0, d00);
                        d01 = Fma512(r0, x1, d01);
                        d02 = Fma512(r0, x2, d02);
                        d03 = Fma512(r0, x3, d03);
                        var r1 = v1[i];
                        d10 = Fma512(r1, x0, d10);
                        d11 = Fma512(r1, x1, d11);
                        d12 = Fma512(r1, x2, d12);
                        d13 = Fma512(r1, x3, d13);
                        var r2 = v2[i];
                        d20 = Fma512(r2, x0, d20);
                        d21 = Fma512(r2, x1, d21);
                        d22 = Fma512(r2, x2, d22);
                        d23 = Fma512(r2, x3, d23);
                        var r3 = v3[i];
                        d30 = Fma512(r3, x0, d30);
                        d31 = Fma512(r3, x1, d31);
                        d32 = Fma512(r3, x2, d32);
                        d33 = Fma512(r3, x3, d33);
                    }
                    int wOff = k << 2;
                    w[wOff] = Vector512.Sum(d00);
                    w[wOff + 1] = Vector512.Sum(d01);
                    w[wOff + 2] = Vector512.Sum(d02);
                    w[wOff + 3] = Vector512.Sum(d03);
                    w[wOff + 4] = Vector512.Sum(d10);
                    w[wOff + 5] = Vector512.Sum(d11);
                    w[wOff + 6] = Vector512.Sum(d12);
                    w[wOff + 7] = Vector512.Sum(d13);
                    w[wOff + 8] = Vector512.Sum(d20);
                    w[wOff + 9] = Vector512.Sum(d21);
                    w[wOff + 10] = Vector512.Sum(d22);
                    w[wOff + 11] = Vector512.Sum(d23);
                    w[wOff + 12] = Vector512.Sum(d30);
                    w[wOff + 13] = Vector512.Sum(d31);
                    w[wOff + 14] = Vector512.Sum(d32);
                    w[wOff + 15] = Vector512.Sum(d33);
                }
                for (; k < bs; k++)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int wOff = k << 2;
                    w[wOff] = DotReal(vk, h.Slice(b0, n));
                    w[wOff + 1] = DotReal(vk, h.Slice(b0 + rows, n));
                    w[wOff + 2] = DotReal(vk, h.Slice(b0 + 2 * rows, n));
                    w[wOff + 3] = DotReal(vk, h.Slice(b0 + 3 * rows, n));
                }

                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (int j = 0; j <= r; j++)
                    {
                        double mrj = m[mRow + j];
                        int wRow = j << 2;
                        s0 += mrj * w[wRow];
                        s1 += mrj * w[wRow + 1];
                        s2 += mrj * w[wRow + 2];
                        s3 += mrj * w[wRow + 3];
                    }
                    int uRow = r << 2;
                    u[uRow] = s0;
                    u[uRow + 1] = s1;
                    u[uRow + 2] = s2;
                    u[uRow + 3] = s3;
                }

                k = 0;
                for (; k + 3 < bs; k += 4)
                {
                    var v0 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    var v2 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice((k + 2) * n, n))[..vecLen];
                    var v3 = MemoryMarshal.Cast<double, Vector512<double>>(vBuf.Slice((k + 3) * n, n))[..vecLen];
                    int uOff = k << 2;
                    var u00 = Vector512.Create(u[uOff]);
                    var u01 = Vector512.Create(u[uOff + 1]);
                    var u02 = Vector512.Create(u[uOff + 2]);
                    var u03 = Vector512.Create(u[uOff + 3]);
                    var u10 = Vector512.Create(u[uOff + 4]);
                    var u11 = Vector512.Create(u[uOff + 5]);
                    var u12 = Vector512.Create(u[uOff + 6]);
                    var u13 = Vector512.Create(u[uOff + 7]);
                    var u20 = Vector512.Create(u[uOff + 8]);
                    var u21 = Vector512.Create(u[uOff + 9]);
                    var u22 = Vector512.Create(u[uOff + 10]);
                    var u23 = Vector512.Create(u[uOff + 11]);
                    var u30 = Vector512.Create(u[uOff + 12]);
                    var u31 = Vector512.Create(u[uOff + 13]);
                    var u32 = Vector512.Create(u[uOff + 14]);
                    var u33 = Vector512.Create(u[uOff + 15]);
                    for (int i = 0; i < vecLen; i++)
                    {
                        var r0 = v0[i];
                        var r1 = v1[i];
                        var r2 = v2[i];
                        var r3 = v3[i];
                        c0[i] = Fma512(r3, u30, Fma512(r2, u20, Fma512(r1, u10, Fma512(r0, u00, c0[i]))));
                        c1[i] = Fma512(r3, u31, Fma512(r2, u21, Fma512(r1, u11, Fma512(r0, u01, c1[i]))));
                        c2[i] = Fma512(r3, u32, Fma512(r2, u22, Fma512(r1, u12, Fma512(r0, u02, c2[i]))));
                        c3[i] = Fma512(r3, u33, Fma512(r2, u23, Fma512(r1, u13, Fma512(r0, u03, c3[i]))));
                    }
                }
                for (; k < bs; k++)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int uOff = k << 2;
                    AddScaledReal(h.Slice(b0, n), vk, u[uOff]);
                    AddScaledReal(h.Slice(b0 + rows, n), vk, u[uOff + 1]);
                    AddScaledReal(h.Slice(b0 + 2 * rows, n), vk, u[uOff + 2]);
                    AddScaledReal(h.Slice(b0 + 3 * rows, n), vk, u[uOff + 3]);
                }
            }

            ApplyBlockRealTail(h, vBuf, m, col, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockRealAvx2(
            Span<double> h, ReadOnlySpan<double> vBuf, ReadOnlySpan<double> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            int vecLen = n >> 2;
            int col = colStart;
            InlineBuf64<double> workBuf = default;
            Span<double> w = workBuf[..32];
            Span<double> u = workBuf[32..64];

            for (; col + 3 < totalCols; col += 4)
            {
                int b0 = col * rows + start;
                var c0 = MemoryMarshal.Cast<double, Vector256<double>>(h.Slice(b0, n))[..vecLen];
                var c1 = MemoryMarshal.Cast<double, Vector256<double>>(h.Slice(b0 + rows, n))[..vecLen];
                var c2 = MemoryMarshal.Cast<double, Vector256<double>>(h.Slice(b0 + 2 * rows, n))[..vecLen];
                var c3 = MemoryMarshal.Cast<double, Vector256<double>>(h.Slice(b0 + 3 * rows, n))[..vecLen];

                int k = 0;
                for (; k + 1 < bs; k += 2)
                {
                    var v0 = MemoryMarshal.Cast<double, Vector256<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<double, Vector256<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    var d00 = Vector256<double>.Zero;
                    var d01 = Vector256<double>.Zero;
                    var d02 = Vector256<double>.Zero;
                    var d03 = Vector256<double>.Zero;
                    var d10 = Vector256<double>.Zero;
                    var d11 = Vector256<double>.Zero;
                    var d12 = Vector256<double>.Zero;
                    var d13 = Vector256<double>.Zero;
                    for (int i = 0; i < vecLen; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var x2 = c2[i];
                        var x3 = c3[i];
                        var r0 = v0[i];
                        d00 = Fma256(r0, x0, d00);
                        d01 = Fma256(r0, x1, d01);
                        d02 = Fma256(r0, x2, d02);
                        d03 = Fma256(r0, x3, d03);
                        var r1 = v1[i];
                        d10 = Fma256(r1, x0, d10);
                        d11 = Fma256(r1, x1, d11);
                        d12 = Fma256(r1, x2, d12);
                        d13 = Fma256(r1, x3, d13);
                    }
                    int wOff = k << 2;
                    w[wOff] = Vector256.Sum(d00);
                    w[wOff + 1] = Vector256.Sum(d01);
                    w[wOff + 2] = Vector256.Sum(d02);
                    w[wOff + 3] = Vector256.Sum(d03);
                    w[wOff + 4] = Vector256.Sum(d10);
                    w[wOff + 5] = Vector256.Sum(d11);
                    w[wOff + 6] = Vector256.Sum(d12);
                    w[wOff + 7] = Vector256.Sum(d13);
                }
                if (k < bs)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int wOff = k << 2;
                    w[wOff] = DotReal(vk, h.Slice(b0, n));
                    w[wOff + 1] = DotReal(vk, h.Slice(b0 + rows, n));
                    w[wOff + 2] = DotReal(vk, h.Slice(b0 + 2 * rows, n));
                    w[wOff + 3] = DotReal(vk, h.Slice(b0 + 3 * rows, n));
                }

                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (int j = 0; j <= r; j++)
                    {
                        double mrj = m[mRow + j];
                        int wRow = j << 2;
                        s0 += mrj * w[wRow];
                        s1 += mrj * w[wRow + 1];
                        s2 += mrj * w[wRow + 2];
                        s3 += mrj * w[wRow + 3];
                    }
                    int uRow = r << 2;
                    u[uRow] = s0;
                    u[uRow + 1] = s1;
                    u[uRow + 2] = s2;
                    u[uRow + 3] = s3;
                }

                k = 0;
                for (; k + 1 < bs; k += 2)
                {
                    var v0 = MemoryMarshal.Cast<double, Vector256<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<double, Vector256<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    int uOff = k << 2;
                    var u00 = Vector256.Create(u[uOff]);
                    var u01 = Vector256.Create(u[uOff + 1]);
                    var u02 = Vector256.Create(u[uOff + 2]);
                    var u03 = Vector256.Create(u[uOff + 3]);
                    var u10 = Vector256.Create(u[uOff + 4]);
                    var u11 = Vector256.Create(u[uOff + 5]);
                    var u12 = Vector256.Create(u[uOff + 6]);
                    var u13 = Vector256.Create(u[uOff + 7]);
                    for (int i = 0; i < vecLen; i++)
                    {
                        var r0 = v0[i];
                        var r1 = v1[i];
                        c0[i] = Fma256(r1, u10, Fma256(r0, u00, c0[i]));
                        c1[i] = Fma256(r1, u11, Fma256(r0, u01, c1[i]));
                        c2[i] = Fma256(r1, u12, Fma256(r0, u02, c2[i]));
                        c3[i] = Fma256(r1, u13, Fma256(r0, u03, c3[i]));
                    }
                }
                if (k < bs)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int uOff = k << 2;
                    AddScaledReal(h.Slice(b0, n), vk, u[uOff]);
                    AddScaledReal(h.Slice(b0 + rows, n), vk, u[uOff + 1]);
                    AddScaledReal(h.Slice(b0 + 2 * rows, n), vk, u[uOff + 2]);
                    AddScaledReal(h.Slice(b0 + 3 * rows, n), vk, u[uOff + 3]);
                }
            }

            ApplyBlockRealTail(h, vBuf, m, col, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockReal128(
            Span<double> h, ReadOnlySpan<double> vBuf, ReadOnlySpan<double> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            int vecLen = n >> 1;
            int col = colStart;
            InlineBuf64<double> workBuf = default;
            Span<double> w = workBuf[..32];
            Span<double> u = workBuf[32..64];

            for (; col + 3 < totalCols; col += 4)
            {
                int b0 = col * rows + start;
                var c0 = MemoryMarshal.Cast<double, Vector128<double>>(h.Slice(b0, n))[..vecLen];
                var c1 = MemoryMarshal.Cast<double, Vector128<double>>(h.Slice(b0 + rows, n))[..vecLen];
                var c2 = MemoryMarshal.Cast<double, Vector128<double>>(h.Slice(b0 + 2 * rows, n))[..vecLen];
                var c3 = MemoryMarshal.Cast<double, Vector128<double>>(h.Slice(b0 + 3 * rows, n))[..vecLen];

                for (int k = 0; k < bs; k++)
                {
                    var v0 = MemoryMarshal.Cast<double, Vector128<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var d0 = Vector128<double>.Zero;
                    var d1 = Vector128<double>.Zero;
                    var d2 = Vector128<double>.Zero;
                    var d3 = Vector128<double>.Zero;
                    for (int i = 0; i < vecLen; i++)
                    {
                        var r0 = v0[i];
                        d0 = Fma128(r0, c0[i], d0);
                        d1 = Fma128(r0, c1[i], d1);
                        d2 = Fma128(r0, c2[i], d2);
                        d3 = Fma128(r0, c3[i], d3);
                    }
                    int wOff = k << 2;
                    w[wOff] = Vector128.Sum(d0);
                    w[wOff + 1] = Vector128.Sum(d1);
                    w[wOff + 2] = Vector128.Sum(d2);
                    w[wOff + 3] = Vector128.Sum(d3);
                }

                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (int j = 0; j <= r; j++)
                    {
                        double mrj = m[mRow + j];
                        int wRow = j << 2;
                        s0 += mrj * w[wRow];
                        s1 += mrj * w[wRow + 1];
                        s2 += mrj * w[wRow + 2];
                        s3 += mrj * w[wRow + 3];
                    }
                    int uRow = r << 2;
                    u[uRow] = s0;
                    u[uRow + 1] = s1;
                    u[uRow + 2] = s2;
                    u[uRow + 3] = s3;
                }

                for (int k = 0; k < bs; k++)
                {
                    var v0 = MemoryMarshal.Cast<double, Vector128<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    int uOff = k << 2;
                    var u0 = Vector128.Create(u[uOff]);
                    var u1 = Vector128.Create(u[uOff + 1]);
                    var u2 = Vector128.Create(u[uOff + 2]);
                    var u3 = Vector128.Create(u[uOff + 3]);
                    for (int i = 0; i < vecLen; i++)
                    {
                        var r0 = v0[i];
                        c0[i] = Fma128(r0, u0, c0[i]);
                        c1[i] = Fma128(r0, u1, c1[i]);
                        c2[i] = Fma128(r0, u2, c2[i]);
                        c3[i] = Fma128(r0, u3, c3[i]);
                    }
                }
            }

            ApplyBlockRealTail(h, vBuf, m, col, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockRealScalar(
            Span<double> h, ReadOnlySpan<double> vBuf, ReadOnlySpan<double> m,
            int colStart, int totalCols, int start, int n, int bs, int rows) =>
            ApplyBlockRealTail(h, vBuf, m, colStart, totalCols, start, n, bs, rows);

        private static void ApplyBlockRealTail(
            Span<double> h, ReadOnlySpan<double> vBuf, ReadOnlySpan<double> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            InlineBuf16<double> workBuf = default;
            Span<double> w = workBuf[..8];
            Span<double> u = workBuf[8..16];
            for (int col = colStart; col < totalCols; col++)
            {
                var c = h.Slice(col * rows + start, n);
                for (int k = 0; k < bs; k++)
                    w[k] = DotReal(vBuf.Slice(k * n, n), c);
                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    double sum = 0;
                    for (int j = 0; j <= r; j++)
                        sum += m[mRow + j] * w[j];
                    u[r] = sum;
                }
                for (int k = 0; k < bs; k++)
                    AddScaledReal(c, vBuf.Slice(k * n, n), u[k]);
            }
        }

        // Fused register-blocked residual & adjoint: 4 fibres (AVX-512) or 2 fibres (AVX2) live in
        // 8 vector registers across all rank terms, eliminating 64 KB residual traffic and stack spills.
        private double ResidualAndAdjointReal(ReadOnlySpan<double> f, Span<double> g, bool computeGradient)
        {
            if (computeGradient)
                g.Clear();
            double sumSq = 0;

            if (Vector512.IsHardwareAccelerated)
            {
                for (int i = 0; i < 16; i++)
                {
                    int iLo = i & 3, iHi = i >> 2;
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
                        for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                        {
                            var ft = f.Slice(aOff, 48);
                            var ct = MemoryMarshal.Cast<double, Vector512<double>>(ft.Slice(32, 16));
                            var c0 = ct[0];
                            var c1 = ct[1];
                            double at = ft[i];
                            var s0 = Vector512.Create(at * ft[16 + j]);
                            var s1 = Vector512.Create(at * ft[17 + j]);
                            var s2 = Vector512.Create(at * ft[18 + j]);
                            var s3 = Vector512.Create(at * ft[19 + j]);
                            e00 = Fma512(c0, s0, e00);
                            e01 = Fma512(c1, s0, e01);
                            e10 = Fma512(c0, s1, e10);
                            e11 = Fma512(c1, s1, e11);
                            e20 = Fma512(c0, s2, e20);
                            e21 = Fma512(c1, s2, e21);
                            e30 = Fma512(c0, s3, e30);
                            e31 = Fma512(c1, s3, e31);
                        }
                        if (iLo == (j >> 2))
                        {
                            var uLo = UnitVecLo512[iHi];
                            var uHi = UnitVecHi512[iHi];
                            e00 -= uLo;
                            e10 -= uHi;
                            e21 -= uLo;
                            e31 -= uHi;
                        }
                        sumSq += Vector512.Sum(
                            Fma512(e00, e00, e01 * e01) + Fma512(e10, e10, e11 * e11)
                            + Fma512(e20, e20, e21 * e21) + Fma512(e30, e30, e31 * e31));
                        if (computeGradient)
                        {
                            for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                            {
                                var ft = f.Slice(aOff, 48);
                                var gt = g.Slice(aOff, 48);
                                var ct = MemoryMarshal.Cast<double, Vector512<double>>(ft.Slice(32, 16));
                                var c0 = ct[0];
                                var c1 = ct[1];
                                double d0 = Vector512.Sum(Fma512(c0, e00, c1 * e01));
                                double d1 = Vector512.Sum(Fma512(c0, e10, c1 * e11));
                                double d2 = Vector512.Sum(Fma512(c0, e20, c1 * e21));
                                double d3 = Vector512.Sum(Fma512(c0, e30, c1 * e31));
                                double at = ft[i];
                                gt[i] += ft[16 + j] * d0 + ft[17 + j] * d1 + ft[18 + j] * d2 + ft[19 + j] * d3;
                                gt[16 + j] += at * d0;
                                gt[17 + j] += at * d1;
                                gt[18 + j] += at * d2;
                                gt[19 + j] += at * d3;
                            }
                        }
                    }
                }
                return sumSq * 0.5;
            }

            if (Vector256.IsHardwareAccelerated)
            {
                for (int i = 0; i < 16; i++)
                {
                    int iLo = i & 3, iHi = i >> 2;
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
                        for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                        {
                            var ft = f.Slice(aOff, 48);
                            var ct = MemoryMarshal.Cast<double, Vector256<double>>(ft.Slice(32, 16));
                            var c0 = ct[0];
                            var c1 = ct[1];
                            var c2 = ct[2];
                            var c3 = ct[3];
                            double at = ft[i];
                            var s0 = Vector256.Create(at * ft[16 + j]);
                            var s1 = Vector256.Create(at * ft[17 + j]);
                            e00 = Fma256(c0, s0, e00);
                            e01 = Fma256(c1, s0, e01);
                            e02 = Fma256(c2, s0, e02);
                            e03 = Fma256(c3, s0, e03);
                            e10 = Fma256(c0, s1, e10);
                            e11 = Fma256(c1, s1, e11);
                            e12 = Fma256(c2, s1, e12);
                            e13 = Fma256(c3, s1, e13);
                        }
                        if (iLo == (j >> 2))
                        {
                            var u = UnitVec256[iHi];
                            if ((j & 2) == 0)
                            {
                                e00 -= u;
                                e11 -= u;
                            }
                            else
                            {
                                e02 -= u;
                                e13 -= u;
                            }
                        }
                        sumSq += Vector256.Sum(
                            (Fma256(e00, e00, e01 * e01) + Fma256(e02, e02, e03 * e03))
                            + (Fma256(e10, e10, e11 * e11) + Fma256(e12, e12, e13 * e13)));
                        if (computeGradient)
                        {
                            for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                            {
                                var ft = f.Slice(aOff, 48);
                                var gt = g.Slice(aOff, 48);
                                var ct = MemoryMarshal.Cast<double, Vector256<double>>(ft.Slice(32, 16));
                                var c0 = ct[0];
                                var c1 = ct[1];
                                var c2 = ct[2];
                                var c3 = ct[3];
                                double d0 = Vector256.Sum(Fma256(c0, e00, c1 * e01) + Fma256(c2, e02, c3 * e03));
                                double d1 = Vector256.Sum(Fma256(c0, e10, c1 * e11) + Fma256(c2, e12, c3 * e13));
                                double at = ft[i];
                                gt[i] += ft[16 + j] * d0 + ft[17 + j] * d1;
                                gt[16 + j] += at * d0;
                                gt[17 + j] += at * d1;
                            }
                        }
                    }
                }
                return sumSq * 0.5;
            }

            InlineBuf16<double> rowBuf = default;
            Span<double> row = rowBuf;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    row.Clear();
                    for (int t = 0; t < rank; t++)
                    {
                        int aOff = 48 * t;
                        AddScaledReal(row, f.Slice(aOff + 32, 16), f[aOff + i] * f[aOff + 16 + j]);
                    }
                    if ((i & 3) == (j >> 2))
                        row[((j & 3) << 2) | (i >> 2)] -= 1.0;
                    sumSq += DotReal(row, row);
                    if (computeGradient)
                    {
                        for (int t = 0; t < rank; t++)
                        {
                            int aOff = 48 * t;
                            double cDot = DotReal(f.Slice(aOff + 32, 16), row);
                            g[aOff + i] += f[aOff + 16 + j] * cDot;
                            g[aOff + 16 + j] += f[aOff + i] * cDot;
                        }
                    }
                }
            return sumSq * 0.5;
        }

        public double Evaluate(ReadOnlySpan<double> x, Span<double> g, bool computeGradient)
        {
            int n = 48 * rank;
            var f = Factors.AsSpan(0, n);
            InlineBuf256<double> scaleBuf = default;
            Span<double> scale = scaleBuf;
            for (int a = 0; a < n; a += 48)
                for (int b = a; b < a + 32; b += 16)
                {
                    double inverse = 1 / NormReal(x.Slice(b, 16));
                    if (!(inverse > 0) || !double.IsFinite(inverse))
                        return double.PositiveInfinity;
                    scale[b >> 4] = inverse;
                    for (int i = b; i < b + 16; i++)
                        f[i] = x[i] * inverse;
                }

            int matLen = rows * (rank + 16);
            int panelLen = 8 * rows;
            double[] matrix = ArrayPool<double>.Shared.Rent(matLen + panelLen);
            bool solved = Solve(f, matrix.AsSpan(0, matLen), matrix.AsSpan(matLen, panelLen));
            ArrayPool<double>.Shared.Return(matrix);
            if (!solved)
                return double.PositiveInfinity;

            double loss = ResidualAndAdjointReal(f, g, computeGradient);
            Relative = Math.Sqrt(2 * loss) / 8;

            for (int a = 0; a < n; a += 48)
            {
                if (computeGradient)
                {
                    for (int b = a; b < a + 32; b += 16)
                    {
                        var fb = f.Slice(b, 16);
                        var gb = g.Slice(b, 16);
                        double radial = DotReal(fb, gb);
                        double invScale = scale[b >> 4];
                        for (int i = 0; i < 16; i++)
                            gb[i] = (gb[i] - radial * fb[i]) * invScale;
                    }
                }
                if (ridge > 0)
                {
                    var fc = f.Slice(a + 32, 16);
                    loss += 0.5 * ridge * DotReal(fc, fc);
                }
            }
            return !computeGradient || double.IsFinite(DotReal(g, g)) ? loss : double.PositiveInfinity;
        }
    }

    // =========================================================================
    // Complex Householder variable projection (4-col AVX-512 blocked + fused register ResidualAndAdjoint).
    // =========================================================================

    private sealed class ComplexProjection
    {
        private readonly int rank;
        private readonly int rows;
        private readonly double ridge;
        private readonly bool pooled;
        public readonly Complex[] Factors;
        public double Relative { get; private set; }

        internal ComplexProjection(int rank, double ridge, bool pooled)
        {
            this.rank = rank;
            this.ridge = ridge;
            this.pooled = pooled;
            // Round rows to a multiple of 4 Complex (8 doubles = 1 Vector512<double>) so reflector loops have zero tail.
            rows = ridge == 0 ? 256 : 256 + ((rank + 3) & ~3);
            Factors = pooled ? ArrayPool<Complex>.Shared.Rent(48 * rank) : GC.AllocateUninitializedArray<Complex>(48 * rank);
        }

        internal void ReturnPooled()
        {
            if (pooled)
                ArrayPool<Complex>.Shared.Return(Factors);
        }

        private bool Solve(Span<Complex> f, Span<Complex> h, Span<Complex> vBuf)
        {
            double sqrtRidge = ridge != 0 ? Math.Sqrt(ridge) : 0;
            for (int t = 0; t < rank; t++)
            {
                int colBase = t * rows;
                var ft = f.Slice(48 * t, 48);
                var bSpan = ft.Slice(16, 16);
                if (Vector512.IsHardwareAccelerated)
                {
                    var vb = MemoryMarshal.Cast<Complex, Vector512<double>>(bSpan);
                    var signFlip = SignFlipEven512;
                    var b0 = vb[0];
                    var b1 = vb[1];
                    var b2 = vb[2];
                    var b3 = vb[3];
                    var bn0 = SwapComplex512(b0) ^ signFlip;
                    var bn1 = SwapComplex512(b1) ^ signFlip;
                    var bn2 = SwapComplex512(b2) ^ signFlip;
                    var bn3 = SwapComplex512(b3) ^ signFlip;
                    for (int i = 0; i < 16; i++)
                    {
                        Complex ai = ft[i];
                        var ar = Vector512.Create(ai.Real);
                        var aim = Vector512.Create(ai.Imaginary);
                        var vd = MemoryMarshal.Cast<Complex, Vector512<double>>(h.Slice(colBase + (i << 4), 16));
                        vd[0] = Fma512(bn0, aim, b0 * ar);
                        vd[1] = Fma512(bn1, aim, b1 * ar);
                        vd[2] = Fma512(bn2, aim, b2 * ar);
                        vd[3] = Fma512(bn3, aim, b3 * ar);
                    }
                }
                else if (Vector256.IsHardwareAccelerated)
                {
                    var vb = MemoryMarshal.Cast<Complex, Vector256<double>>(bSpan);
                    var signFlip = SignFlipEven256;
                    for (int i = 0; i < 16; i++)
                    {
                        Complex ai = ft[i];
                        var ar = Vector256.Create(ai.Real);
                        var aim = Vector256.Create(ai.Imaginary);
                        var vd = MemoryMarshal.Cast<Complex, Vector256<double>>(h.Slice(colBase + (i << 4), 16));
                        for (int k = 0; k < 8; k++)
                        {
                            var bk = vb[k];
                            vd[k] = Fma256(SwapComplex256(bk) ^ signFlip, aim, bk * ar);
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < 16; i++)
                    {
                        Complex ai = ft[i];
                        int rowBase = colBase + (i << 4);
                        for (int j = 0; j < 16; j++)
                            h[rowBase + j] = Product(ai, bSpan[j]);
                    }
                }
                if (rows > 256)
                {
                    h.Slice(colBase + 256, rows - 256).Clear();
                    if (ridge != 0)
                        h[colBase + 256 + t] = sqrtRidge;
                }
            }
            h.Slice(rank * rows, 16 * rows).Clear();
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        h[(rank + 4 * k + i) * rows + 16 * (4 * i + j) + 4 * j + k] = Complex.One;

            // Compact-WY blocked Householder QR (nb = 8): factors 8-column panels in L1D
            // and applies (I + V * M * V^H) to trailing columns in a single cache pass.
            int totalCols = rank + 16;
            InlineBuf64<Complex> mBuf = default;
            Span<Complex> m = mBuf;
            InlineBuf8<Complex> zBuf = default;
            Span<Complex> z = zBuf;
            for (int t0 = 0; t0 < rank; t0 += 8)
            {
                int bs = Math.Min(8, rank - t0);
                int start = t0 & ~3;
                int end = ridge == 0 ? 256 : (256 + t0 + bs + 3) & ~3;
                int n = end - start;
                for (int k = 0; k < bs; k++)
                {
                    int t = t0 + k;
                    int lead = t - start;
                    var vk = vBuf.Slice(k * n, n);
                    vk[..lead].Clear();
                    h.Slice(t * rows + t, end - t).CopyTo(vk[lead..]);
                    double norm = NormComplex(vk);
                    if (!(norm > 1e-14) || !double.IsFinite(norm))
                        return false;
                    Complex pivot = vk[lead];
                    double mag = Complex.Abs(pivot);
                    Complex diag = mag == 0 ? -norm : pivot * (-norm / mag);
                    vk[lead] = pivot - diag;
                    double beta = -1 / (norm * (norm + mag));
                    h[t * rows + t] = diag;

                    for (int col = t + 1; col < t0 + bs; col++)
                    {
                        var dst = h.Slice(col * rows + start, n);
                        AddScaledComplex(dst, vk, beta * InnerComplex(vk, dst));
                    }

                    int mRow = k << 3;
                    m[mRow + k] = beta;
                    for (int j = 0; j < k; j++)
                        z[j] = beta * InnerComplex(vk, vBuf.Slice(j * n, n));
                    for (int c = 0; c < k; c++)
                    {
                        Complex sum = Complex.Zero;
                        for (int j = c; j < k; j++)
                            sum += Product(z[j], m[(j << 3) + c]);
                        m[mRow + c] = sum;
                    }
                }

                ApplyBlockComplex(h, vBuf, m, t0 + bs, totalCols, start, n, bs);
            }

            // Vectorized back-substitution across all 16 k coordinates at once.
            InlineBuf16<Complex> rhsBuf = default;
            Span<Complex> rhs = rhsBuf;
            for (int t = rank - 1; t >= 0; t--)
            {
                for (int k = 0; k < 16; k++)
                    rhs[k] = h[(rank + k) * rows + t];
                for (int j = t + 1; j < rank; j++)
                    AddScaledComplex(rhs, f.Slice(48 * j + 32, 16), -h[j * rows + t]);
                Complex invDiag = Complex.One / h[t * rows + t];
                var dstC = f.Slice(48 * t + 32, 16);
                for (int k = 0; k < 16; k++)
                    dstC[k] = Product(rhs[k], invDiag);
            }
            return true;
        }

        private void ApplyBlockComplex(
            Span<Complex> h, ReadOnlySpan<Complex> vBuf, ReadOnlySpan<Complex> m,
            int colStart, int totalCols, int start, int n, int bs)
        {
            if (Vector512.IsHardwareAccelerated)
                ApplyBlockComplexAvx512(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
            else if (Vector256.IsHardwareAccelerated)
                ApplyBlockComplexAvx2(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
            else if (Vector128.IsHardwareAccelerated)
                ApplyBlockComplex128(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
            else
                ApplyBlockComplexScalar(h, vBuf, m, colStart, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockComplexAvx512(
            Span<Complex> h, ReadOnlySpan<Complex> vBuf, ReadOnlySpan<Complex> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            int vecLen = n >> 2;
            int col = colStart;
            var signFlip = SignFlipEven512;
            InlineBuf48<Complex> workBuf = default;
            Span<Complex> w = workBuf[..16];
            Span<Complex> u = workBuf[16..32];

            for (; col + 1 < totalCols; col += 2)
            {
                int b0 = col * rows + start;
                var c0 = MemoryMarshal.Cast<Complex, Vector512<double>>(h.Slice(b0, n))[..vecLen];
                var c1 = MemoryMarshal.Cast<Complex, Vector512<double>>(h.Slice(b0 + rows, n))[..vecLen];

                int k = 0;
                for (; k + 3 < bs; k += 4)
                {
                    var v0 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    var v2 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice((k + 2) * n, n))[..vecLen];
                    var v3 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice((k + 3) * n, n))[..vecLen];
                    var r00 = Vector512<double>.Zero;
                    var i00 = Vector512<double>.Zero;
                    var r01 = Vector512<double>.Zero;
                    var i01 = Vector512<double>.Zero;
                    var r10 = Vector512<double>.Zero;
                    var i10 = Vector512<double>.Zero;
                    var r11 = Vector512<double>.Zero;
                    var i11 = Vector512<double>.Zero;
                    var r20 = Vector512<double>.Zero;
                    var i20 = Vector512<double>.Zero;
                    var r21 = Vector512<double>.Zero;
                    var i21 = Vector512<double>.Zero;
                    var r30 = Vector512<double>.Zero;
                    var i30 = Vector512<double>.Zero;
                    var r31 = Vector512<double>.Zero;
                    var i31 = Vector512<double>.Zero;
                    for (int i = 0; i < vecLen; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var va = v0[i];
                        var van = SwapComplex512(va) ^ signFlip;
                        r00 = Fma512(va, x0, r00);
                        i00 = Fma512(van, x0, i00);
                        r01 = Fma512(va, x1, r01);
                        i01 = Fma512(van, x1, i01);

                        var vb = v1[i];
                        var vbn = SwapComplex512(vb) ^ signFlip;
                        r10 = Fma512(vb, x0, r10);
                        i10 = Fma512(vbn, x0, i10);
                        r11 = Fma512(vb, x1, r11);
                        i11 = Fma512(vbn, x1, i11);

                        var vc = v2[i];
                        var vcn = SwapComplex512(vc) ^ signFlip;
                        r20 = Fma512(vc, x0, r20);
                        i20 = Fma512(vcn, x0, i20);
                        r21 = Fma512(vc, x1, r21);
                        i21 = Fma512(vcn, x1, i21);

                        var vd = v3[i];
                        var vdn = SwapComplex512(vd) ^ signFlip;
                        r30 = Fma512(vd, x0, r30);
                        i30 = Fma512(vdn, x0, i30);
                        r31 = Fma512(vd, x1, r31);
                        i31 = Fma512(vdn, x1, i31);
                    }
                    int wOff = k << 1;
                    w[wOff] = new(Vector512.Sum(r00), Vector512.Sum(i00));
                    w[wOff + 1] = new(Vector512.Sum(r01), Vector512.Sum(i01));
                    w[wOff + 2] = new(Vector512.Sum(r10), Vector512.Sum(i10));
                    w[wOff + 3] = new(Vector512.Sum(r11), Vector512.Sum(i11));
                    w[wOff + 4] = new(Vector512.Sum(r20), Vector512.Sum(i20));
                    w[wOff + 5] = new(Vector512.Sum(r21), Vector512.Sum(i21));
                    w[wOff + 6] = new(Vector512.Sum(r30), Vector512.Sum(i30));
                    w[wOff + 7] = new(Vector512.Sum(r31), Vector512.Sum(i31));
                }
                for (; k < bs; k++)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int wOff = k << 1;
                    w[wOff] = InnerComplex(vk, h.Slice(b0, n));
                    w[wOff + 1] = InnerComplex(vk, h.Slice(b0 + rows, n));
                }

                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    Complex s0 = Complex.Zero, s1 = Complex.Zero;
                    for (int j = 0; j <= r; j++)
                    {
                        Complex mrj = m[mRow + j];
                        int wRow = j << 1;
                        s0 += Product(mrj, w[wRow]);
                        s1 += Product(mrj, w[wRow + 1]);
                    }
                    int uRow = r << 1;
                    u[uRow] = s0;
                    u[uRow + 1] = s1;
                }

                k = 0;
                for (; k + 3 < bs; k += 4)
                {
                    var v0 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    var v2 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice((k + 2) * n, n))[..vecLen];
                    var v3 = MemoryMarshal.Cast<Complex, Vector512<double>>(vBuf.Slice((k + 3) * n, n))[..vecLen];
                    int uOff = k << 1;
                    var ur00 = Vector512.Create(u[uOff].Real);
                    var ui00 = Vector512.Create(u[uOff].Imaginary);
                    var ur01 = Vector512.Create(u[uOff + 1].Real);
                    var ui01 = Vector512.Create(u[uOff + 1].Imaginary);
                    var ur10 = Vector512.Create(u[uOff + 2].Real);
                    var ui10 = Vector512.Create(u[uOff + 2].Imaginary);
                    var ur11 = Vector512.Create(u[uOff + 3].Real);
                    var ui11 = Vector512.Create(u[uOff + 3].Imaginary);
                    var ur20 = Vector512.Create(u[uOff + 4].Real);
                    var ui20 = Vector512.Create(u[uOff + 4].Imaginary);
                    var ur21 = Vector512.Create(u[uOff + 5].Real);
                    var ui21 = Vector512.Create(u[uOff + 5].Imaginary);
                    var ur30 = Vector512.Create(u[uOff + 6].Real);
                    var ui30 = Vector512.Create(u[uOff + 6].Imaginary);
                    var ur31 = Vector512.Create(u[uOff + 7].Real);
                    var ui31 = Vector512.Create(u[uOff + 7].Imaginary);
                    for (int i = 0; i < vecLen; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var va = v0[i];
                        var van = SwapComplex512(va) ^ signFlip;
                        x0 = Fma512(van, ui00, Fma512(va, ur00, x0));
                        x1 = Fma512(van, ui01, Fma512(va, ur01, x1));

                        var vb = v1[i];
                        var vbn = SwapComplex512(vb) ^ signFlip;
                        x0 = Fma512(vbn, ui10, Fma512(vb, ur10, x0));
                        x1 = Fma512(vbn, ui11, Fma512(vb, ur11, x1));

                        var vc = v2[i];
                        var vcn = SwapComplex512(vc) ^ signFlip;
                        x0 = Fma512(vcn, ui20, Fma512(vc, ur20, x0));
                        x1 = Fma512(vcn, ui21, Fma512(vc, ur21, x1));

                        var vd = v3[i];
                        var vdn = SwapComplex512(vd) ^ signFlip;
                        x0 = Fma512(vdn, ui30, Fma512(vd, ur30, x0));
                        x1 = Fma512(vdn, ui31, Fma512(vd, ur31, x1));

                        c0[i] = x0;
                        c1[i] = x1;
                    }
                }
                for (; k < bs; k++)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int uOff = k << 1;
                    AddScaledComplex(h.Slice(b0, n), vk, u[uOff]);
                    AddScaledComplex(h.Slice(b0 + rows, n), vk, u[uOff + 1]);
                }
            }

            ApplyBlockComplexTail(h, vBuf, m, col, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockComplexAvx2(
            Span<Complex> h, ReadOnlySpan<Complex> vBuf, ReadOnlySpan<Complex> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            int vecLen = n >> 1;
            int col = colStart;
            var signFlip = SignFlipEven256;
            InlineBuf48<Complex> workBuf = default;
            Span<Complex> w = workBuf[..16];
            Span<Complex> u = workBuf[16..32];

            for (; col + 1 < totalCols; col += 2)
            {
                int b0 = col * rows + start;
                var c0 = MemoryMarshal.Cast<Complex, Vector256<double>>(h.Slice(b0, n))[..vecLen];
                var c1 = MemoryMarshal.Cast<Complex, Vector256<double>>(h.Slice(b0 + rows, n))[..vecLen];

                int k = 0;
                for (; k + 1 < bs; k += 2)
                {
                    var v0 = MemoryMarshal.Cast<Complex, Vector256<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<Complex, Vector256<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    var r00 = Vector256<double>.Zero;
                    var i00 = Vector256<double>.Zero;
                    var r01 = Vector256<double>.Zero;
                    var i01 = Vector256<double>.Zero;
                    var r10 = Vector256<double>.Zero;
                    var i10 = Vector256<double>.Zero;
                    var r11 = Vector256<double>.Zero;
                    var i11 = Vector256<double>.Zero;
                    for (int i = 0; i < vecLen; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var va = v0[i];
                        var van = SwapComplex256(va) ^ signFlip;
                        r00 = Fma256(va, x0, r00);
                        i00 = Fma256(van, x0, i00);
                        r01 = Fma256(va, x1, r01);
                        i01 = Fma256(van, x1, i01);

                        var vb = v1[i];
                        var vbn = SwapComplex256(vb) ^ signFlip;
                        r10 = Fma256(vb, x0, r10);
                        i10 = Fma256(vbn, x0, i10);
                        r11 = Fma256(vb, x1, r11);
                        i11 = Fma256(vbn, x1, i11);
                    }
                    int wOff = k << 1;
                    w[wOff] = new(Vector256.Sum(r00), Vector256.Sum(i00));
                    w[wOff + 1] = new(Vector256.Sum(r01), Vector256.Sum(i01));
                    w[wOff + 2] = new(Vector256.Sum(r10), Vector256.Sum(i10));
                    w[wOff + 3] = new(Vector256.Sum(r11), Vector256.Sum(i11));
                }
                if (k < bs)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int wOff = k << 1;
                    w[wOff] = InnerComplex(vk, h.Slice(b0, n));
                    w[wOff + 1] = InnerComplex(vk, h.Slice(b0 + rows, n));
                }

                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    Complex s0 = Complex.Zero, s1 = Complex.Zero;
                    for (int j = 0; j <= r; j++)
                    {
                        Complex mrj = m[mRow + j];
                        int wRow = j << 1;
                        s0 += Product(mrj, w[wRow]);
                        s1 += Product(mrj, w[wRow + 1]);
                    }
                    int uRow = r << 1;
                    u[uRow] = s0;
                    u[uRow + 1] = s1;
                }

                k = 0;
                for (; k + 1 < bs; k += 2)
                {
                    var v0 = MemoryMarshal.Cast<Complex, Vector256<double>>(vBuf.Slice(k * n, n))[..vecLen];
                    var v1 = MemoryMarshal.Cast<Complex, Vector256<double>>(vBuf.Slice((k + 1) * n, n))[..vecLen];
                    int uOff = k << 1;
                    var ur00 = Vector256.Create(u[uOff].Real);
                    var ui00 = Vector256.Create(u[uOff].Imaginary);
                    var ur01 = Vector256.Create(u[uOff + 1].Real);
                    var ui01 = Vector256.Create(u[uOff + 1].Imaginary);
                    var ur10 = Vector256.Create(u[uOff + 2].Real);
                    var ui10 = Vector256.Create(u[uOff + 2].Imaginary);
                    var ur11 = Vector256.Create(u[uOff + 3].Real);
                    var ui11 = Vector256.Create(u[uOff + 3].Imaginary);
                    for (int i = 0; i < vecLen; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var va = v0[i];
                        var van = SwapComplex256(va) ^ signFlip;
                        x0 = Fma256(van, ui00, Fma256(va, ur00, x0));
                        x1 = Fma256(van, ui01, Fma256(va, ur01, x1));

                        var vb = v1[i];
                        var vbn = SwapComplex256(vb) ^ signFlip;
                        x0 = Fma256(vbn, ui10, Fma256(vb, ur10, x0));
                        x1 = Fma256(vbn, ui11, Fma256(vb, ur11, x1));

                        c0[i] = x0;
                        c1[i] = x1;
                    }
                }
                if (k < bs)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int uOff = k << 1;
                    AddScaledComplex(h.Slice(b0, n), vk, u[uOff]);
                    AddScaledComplex(h.Slice(b0 + rows, n), vk, u[uOff + 1]);
                }
            }

            ApplyBlockComplexTail(h, vBuf, m, col, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockComplex128(
            Span<Complex> h, ReadOnlySpan<Complex> vBuf, ReadOnlySpan<Complex> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            int col = colStart;
            var signFlip = SignFlipEven128;
            InlineBuf48<Complex> workBuf = default;
            Span<Complex> w = workBuf[..16];
            Span<Complex> u = workBuf[16..32];

            for (; col + 1 < totalCols; col += 2)
            {
                int b0 = col * rows + start;
                var c0 = MemoryMarshal.Cast<Complex, Vector128<double>>(h.Slice(b0, n))[..n];
                var c1 = MemoryMarshal.Cast<Complex, Vector128<double>>(h.Slice(b0 + rows, n))[..n];

                int k = 0;
                for (; k + 1 < bs; k += 2)
                {
                    var v0 = MemoryMarshal.Cast<Complex, Vector128<double>>(vBuf.Slice(k * n, n))[..n];
                    var v1 = MemoryMarshal.Cast<Complex, Vector128<double>>(vBuf.Slice((k + 1) * n, n))[..n];
                    var r00 = Vector128<double>.Zero;
                    var i00 = Vector128<double>.Zero;
                    var r01 = Vector128<double>.Zero;
                    var i01 = Vector128<double>.Zero;
                    var r10 = Vector128<double>.Zero;
                    var i10 = Vector128<double>.Zero;
                    var r11 = Vector128<double>.Zero;
                    var i11 = Vector128<double>.Zero;
                    for (int i = 0; i < n; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var va = v0[i];
                        var van = SwapComplex128(va) ^ signFlip;
                        r00 = Fma128(va, x0, r00);
                        i00 = Fma128(van, x0, i00);
                        r01 = Fma128(va, x1, r01);
                        i01 = Fma128(van, x1, i01);

                        var vb = v1[i];
                        var vbn = SwapComplex128(vb) ^ signFlip;
                        r10 = Fma128(vb, x0, r10);
                        i10 = Fma128(vbn, x0, i10);
                        r11 = Fma128(vb, x1, r11);
                        i11 = Fma128(vbn, x1, i11);
                    }
                    int wOff = k << 1;
                    w[wOff] = new(Vector128.Sum(r00), Vector128.Sum(i00));
                    w[wOff + 1] = new(Vector128.Sum(r01), Vector128.Sum(i01));
                    w[wOff + 2] = new(Vector128.Sum(r10), Vector128.Sum(i10));
                    w[wOff + 3] = new(Vector128.Sum(r11), Vector128.Sum(i11));
                }
                if (k < bs)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int wOff = k << 1;
                    w[wOff] = InnerComplex(vk, h.Slice(b0, n));
                    w[wOff + 1] = InnerComplex(vk, h.Slice(b0 + rows, n));
                }

                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    Complex s0 = Complex.Zero, s1 = Complex.Zero;
                    for (int j = 0; j <= r; j++)
                    {
                        Complex mrj = m[mRow + j];
                        int wRow = j << 1;
                        s0 += Product(mrj, w[wRow]);
                        s1 += Product(mrj, w[wRow + 1]);
                    }
                    int uRow = r << 1;
                    u[uRow] = s0;
                    u[uRow + 1] = s1;
                }

                k = 0;
                for (; k + 1 < bs; k += 2)
                {
                    var v0 = MemoryMarshal.Cast<Complex, Vector128<double>>(vBuf.Slice(k * n, n))[..n];
                    var v1 = MemoryMarshal.Cast<Complex, Vector128<double>>(vBuf.Slice((k + 1) * n, n))[..n];
                    int uOff = k << 1;
                    var ur00 = Vector128.Create(u[uOff].Real);
                    var ui00 = Vector128.Create(u[uOff].Imaginary);
                    var ur01 = Vector128.Create(u[uOff + 1].Real);
                    var ui01 = Vector128.Create(u[uOff + 1].Imaginary);
                    var ur10 = Vector128.Create(u[uOff + 2].Real);
                    var ui10 = Vector128.Create(u[uOff + 2].Imaginary);
                    var ur11 = Vector128.Create(u[uOff + 3].Real);
                    var ui11 = Vector128.Create(u[uOff + 3].Imaginary);
                    for (int i = 0; i < n; i++)
                    {
                        var x0 = c0[i];
                        var x1 = c1[i];
                        var va = v0[i];
                        var van = SwapComplex128(va) ^ signFlip;
                        x0 = Fma128(van, ui00, Fma128(va, ur00, x0));
                        x1 = Fma128(van, ui01, Fma128(va, ur01, x1));

                        var vb = v1[i];
                        var vbn = SwapComplex128(vb) ^ signFlip;
                        x0 = Fma128(vbn, ui10, Fma128(vb, ur10, x0));
                        x1 = Fma128(vbn, ui11, Fma128(vb, ur11, x1));

                        c0[i] = x0;
                        c1[i] = x1;
                    }
                }
                if (k < bs)
                {
                    var vk = vBuf.Slice(k * n, n);
                    int uOff = k << 1;
                    AddScaledComplex(h.Slice(b0, n), vk, u[uOff]);
                    AddScaledComplex(h.Slice(b0 + rows, n), vk, u[uOff + 1]);
                }
            }

            ApplyBlockComplexTail(h, vBuf, m, col, totalCols, start, n, bs, rows);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        private static void ApplyBlockComplexScalar(
            Span<Complex> h, ReadOnlySpan<Complex> vBuf, ReadOnlySpan<Complex> m,
            int colStart, int totalCols, int start, int n, int bs, int rows) =>
            ApplyBlockComplexTail(h, vBuf, m, colStart, totalCols, start, n, bs, rows);

        private static void ApplyBlockComplexTail(
            Span<Complex> h, ReadOnlySpan<Complex> vBuf, ReadOnlySpan<Complex> m,
            int colStart, int totalCols, int start, int n, int bs, int rows)
        {
            InlineBuf16<Complex> workBuf = default;
            Span<Complex> w = workBuf[..8];
            Span<Complex> u = workBuf[8..16];
            for (int col = colStart; col < totalCols; col++)
            {
                var c = h.Slice(col * rows + start, n);
                for (int k = 0; k < bs; k++)
                    w[k] = InnerComplex(vBuf.Slice(k * n, n), c);
                for (int r = 0; r < bs; r++)
                {
                    int mRow = r << 3;
                    Complex sum = Complex.Zero;
                    for (int j = 0; j <= r; j++)
                        sum += Product(m[mRow + j], w[j]);
                    u[r] = sum;
                }
                for (int k = 0; k < bs; k++)
                    AddScaledComplex(c, vBuf.Slice(k * n, n), u[k]);
            }
        }

        // Fused register-blocked complex residual & adjoint: 2 fibres (8 ZMMs) stay in registers across
        // all rank terms with inline 1-cycle SwapNeg and zero residual memory traffic or pool rentals.
        private double ResidualAndAdjointComplex(ReadOnlySpan<Complex> f, Span<Complex> g, bool computeGradient)
        {
            if (computeGradient)
                g.Clear();
            double sumSq = 0;

            if (Vector512.IsHardwareAccelerated)
            {
                var signFlip = SignFlipEven512;
                for (int i = 0; i < 16; i++)
                {
                    int iLo = i & 3, iHi = i >> 2;
                    for (int j = 0; j < 16; j += 2)
                    {
                        var e00 = Vector512<double>.Zero;
                        var e01 = Vector512<double>.Zero;
                        var e02 = Vector512<double>.Zero;
                        var e03 = Vector512<double>.Zero;
                        var e10 = Vector512<double>.Zero;
                        var e11 = Vector512<double>.Zero;
                        var e12 = Vector512<double>.Zero;
                        var e13 = Vector512<double>.Zero;
                        for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                        {
                            var ft = f.Slice(aOff, 48);
                            var ct = MemoryMarshal.Cast<Complex, Vector512<double>>(ft.Slice(32, 16));
                            Complex at = ft[i];
                            Complex ab0 = Product(at, ft[16 + j]);
                            Complex ab1 = Product(at, ft[17 + j]);
                            var vr0 = Vector512.Create(ab0.Real);
                            var vi0 = Vector512.Create(ab0.Imaginary);
                            var vr1 = Vector512.Create(ab1.Real);
                            var vi1 = Vector512.Create(ab1.Imaginary);

                            var c0 = ct[0];
                            var cn0 = SwapComplex512(c0) ^ signFlip;
                            e00 = Fma512(cn0, vi0, Fma512(c0, vr0, e00));
                            e10 = Fma512(cn0, vi1, Fma512(c0, vr1, e10));

                            var c1 = ct[1];
                            var cn1 = SwapComplex512(c1) ^ signFlip;
                            e01 = Fma512(cn1, vi0, Fma512(c1, vr0, e01));
                            e11 = Fma512(cn1, vi1, Fma512(c1, vr1, e11));

                            var c2 = ct[2];
                            var cn2 = SwapComplex512(c2) ^ signFlip;
                            e02 = Fma512(cn2, vi0, Fma512(c2, vr0, e02));
                            e12 = Fma512(cn2, vi1, Fma512(c2, vr1, e12));

                            var c3 = ct[3];
                            var cn3 = SwapComplex512(c3) ^ signFlip;
                            e03 = Fma512(cn3, vi0, Fma512(c3, vr0, e03));
                            e13 = Fma512(cn3, vi1, Fma512(c3, vr1, e13));
                        }
                        if (iLo == (j >> 2))
                        {
                            var u = UnitComplex512[iHi];
                            if ((j & 2) == 0)
                            {
                                e00 -= u;
                                e11 -= u;
                            }
                            else
                            {
                                e02 -= u;
                                e13 -= u;
                            }
                        }
                        sumSq += Vector512.Sum(
                            (Fma512(e00, e00, e01 * e01) + Fma512(e02, e02, e03 * e03))
                            + (Fma512(e10, e10, e11 * e11) + Fma512(e12, e12, e13 * e13)));
                        if (computeGradient)
                        {
                            for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                            {
                                var ft = f.Slice(aOff, 48);
                                var gt = g.Slice(aOff, 48);
                                var ct = MemoryMarshal.Cast<Complex, Vector512<double>>(ft.Slice(32, 16));

                                var c0 = ct[0];
                                var cn0 = SwapComplex512(c0) ^ signFlip;
                                var re0 = c0 * e00;
                                var im0 = cn0 * e00;
                                var re1 = c0 * e10;
                                var im1 = cn0 * e10;

                                var c1 = ct[1];
                                var cn1 = SwapComplex512(c1) ^ signFlip;
                                re0 = Fma512(c1, e01, re0);
                                im0 = Fma512(cn1, e01, im0);
                                re1 = Fma512(c1, e11, re1);
                                im1 = Fma512(cn1, e11, im1);

                                var c2 = ct[2];
                                var cn2 = SwapComplex512(c2) ^ signFlip;
                                re0 = Fma512(c2, e02, re0);
                                im0 = Fma512(cn2, e02, im0);
                                re1 = Fma512(c2, e12, re1);
                                im1 = Fma512(cn2, e12, im1);

                                var c3 = ct[3];
                                var cn3 = SwapComplex512(c3) ^ signFlip;
                                re0 = Fma512(c3, e03, re0);
                                im0 = Fma512(cn3, e03, im0);
                                re1 = Fma512(c3, e13, re1);
                                im1 = Fma512(cn3, e13, im1);

                                Complex d0 = new(Vector512.Sum(re0), Vector512.Sum(im0));
                                Complex d1 = new(Vector512.Sum(re1), Vector512.Sum(im1));
                                Complex conjA = Complex.Conjugate(ft[i]);
                                gt[i] += Product(Complex.Conjugate(ft[16 + j]), d0)
                                    + Product(Complex.Conjugate(ft[17 + j]), d1);
                                gt[16 + j] += Product(conjA, d0);
                                gt[17 + j] += Product(conjA, d1);
                            }
                        }
                    }
                }
                return sumSq * 0.5;
            }

            if (Vector256.IsHardwareAccelerated)
            {
                var signFlip = SignFlipEven256;
                InlineBuf16<Complex> eBuf = default;
                Span<Complex> eSpan = eBuf;
                var eVec = MemoryMarshal.Cast<Complex, Vector256<double>>(eSpan);
                for (int i = 0; i < 16; i++)
                    for (int j = 0; j < 16; j++)
                    {
                        eSpan.Clear();
                        for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                        {
                            var ft = f.Slice(aOff, 48);
                            var ct = MemoryMarshal.Cast<Complex, Vector256<double>>(ft.Slice(32, 16));
                            Complex ab = Product(ft[i], ft[16 + j]);
                            var vr = Vector256.Create(ab.Real);
                            var vi = Vector256.Create(ab.Imaginary);
                            for (int k = 0; k < 8; k++)
                            {
                                var ck = ct[k];
                                eVec[k] = Fma256(SwapComplex256(ck) ^ signFlip, vi, Fma256(ck, vr, eVec[k]));
                            }
                        }
                        if ((i & 3) == (j >> 2))
                            eSpan[((j & 3) << 2) | (i >> 2)] -= Complex.One;
                        var sqAcc = Vector256<double>.Zero;
                        for (int k = 0; k < 8; k++)
                            sqAcc = Fma256(eVec[k], eVec[k], sqAcc);
                        sumSq += Vector256.Sum(sqAcc);
                        if (computeGradient)
                        {
                            for (int t = 0, aOff = 0; t < rank; t++, aOff += 48)
                            {
                                var ft = f.Slice(aOff, 48);
                                var gt = g.Slice(aOff, 48);
                                var ct = MemoryMarshal.Cast<Complex, Vector256<double>>(ft.Slice(32, 16));
                                var reAcc = Vector256<double>.Zero;
                                var imAcc = Vector256<double>.Zero;
                                for (int k = 0; k < 8; k++)
                                {
                                    var ck = ct[k];
                                    var ek = eVec[k];
                                    reAcc = Fma256(ck, ek, reAcc);
                                    imAcc = Fma256(SwapComplex256(ck) ^ signFlip, ek, imAcc);
                                }
                                Complex contraction = new(Vector256.Sum(reAcc), Vector256.Sum(imAcc));
                                gt[i] += Product(Complex.Conjugate(ft[16 + j]), contraction);
                                gt[16 + j] += Product(Complex.Conjugate(ft[i]), contraction);
                            }
                        }
                    }
                return sumSq * 0.5;
            }

            InlineBuf16<Complex> rowBuf = default;
            Span<Complex> row = rowBuf;
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    row.Clear();
                    for (int t = 0; t < rank; t++)
                    {
                        int aOff = 48 * t;
                        AddScaledComplex(row, f.Slice(aOff + 32, 16), Product(f[aOff + i], f[aOff + 16 + j]));
                    }
                    if ((i & 3) == (j >> 2))
                        row[((j & 3) << 2) | (i >> 2)] -= Complex.One;
                    sumSq += DotComplex(row, row);
                    if (computeGradient)
                    {
                        for (int t = 0; t < rank; t++)
                        {
                            int aOff = 48 * t;
                            Complex contraction = InnerComplex(f.Slice(aOff + 32, 16), row);
                            int u = aOff + i, v = aOff + 16 + j;
                            g[u] += Product(Complex.Conjugate(f[v]), contraction);
                            g[v] += Product(Complex.Conjugate(f[u]), contraction);
                        }
                    }
                }
            return sumSq * 0.5;
        }

        public double Evaluate(ReadOnlySpan<Complex> x, Span<Complex> g, bool computeGradient)
        {
            int n = 48 * rank;
            var f = Factors.AsSpan(0, n);
            InlineBuf256<double> scaleBuf = default;
            Span<double> scale = scaleBuf;
            for (int a = 0; a < n; a += 48)
                for (int b = a; b < a + 32; b += 16)
                {
                    double inverse = 1 / NormComplex(x.Slice(b, 16));
                    if (!(inverse > 0) || !double.IsFinite(inverse))
                        return double.PositiveInfinity;
                    scale[b >> 4] = inverse;
                    for (int i = b; i < b + 16; i++)
                        f[i] = x[i] * inverse;
                }

            int matLen = rows * (rank + 16);
            int panelLen = 8 * rows;
            Complex[] matrix = ArrayPool<Complex>.Shared.Rent(matLen + panelLen);
            bool solved = Solve(f, matrix.AsSpan(0, matLen), matrix.AsSpan(matLen, panelLen));
            ArrayPool<Complex>.Shared.Return(matrix);
            if (!solved)
                return double.PositiveInfinity;

            double loss = ResidualAndAdjointComplex(f, g, computeGradient);
            Relative = Math.Sqrt(2 * loss) / 8;

            for (int a = 0; a < n; a += 48)
            {
                if (computeGradient)
                {
                    for (int b = a; b < a + 32; b += 16)
                    {
                        var fb = f.Slice(b, 16);
                        var gb = g.Slice(b, 16);
                        double radial = DotComplex(fb, gb);
                        double invScale = scale[b >> 4];
                        for (int i = 0; i < 16; i++)
                            gb[i] = (gb[i] - radial * fb[i]) * invScale;
                    }
                }
                if (ridge > 0)
                {
                    var fc = f.Slice(a + 32, 16);
                    loss += 0.5 * ridge * DotComplex(fc, fc);
                }
            }
            return !computeGradient || double.IsFinite(DotComplex(g, g)) ? loss : double.PositiveInfinity;
        }
    }
}
