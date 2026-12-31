using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

internal static partial class LiveGauge
{
    private const int MaxHeight = 65536;

    // For a normalized leg x, a lattice vector has the form
    // (q, q round(M x_1) - M p_1, ..., q round(M x_k) - M p_k).
    // Use a few coordinates to propose q, then check every coordinate.
    // Fraction-free Gram-Schmidt follows src/RankLatticeLift.cs.
    internal static int Lattice(double[] x, double tolerance)
    {
        ArgumentNullException.ThrowIfNull(x);
        return Lattice(x.AsSpan(), tolerance);
    }

    private static int Lattice(ReadOnlySpan<double> x, double tolerance)
    {
        long m = (long)Math.Ceiling(1 / tolerance);
        InlineBuf4<long> valuesBuf = default;
        Span<long> values = valuesBuf;
        int count = 0;
        for (int idx = 0; idx < x.Length; idx++)
        {
            long value = (long)Math.Round(m * Math.Abs(x[idx]));
            if (value <= 1 || value >= m - 1 || values[..count].Contains(value))
                continue;
            values[count++] = value;
            if (count == 4)
                break;
        }
        if (count == 0)
            return 1;

        if (m <= 1_000_000 && TryLatticeFast(values[..count], m, out int fastResult))
            return fastResult;
        return LatticeExact(values[..count], m);
    }

    // Zero-allocation Modified Gram-Schmidt LLL with exact long basis vectors for m <= 10^6.
    // Falls back to exact fraction-free BigInteger LLL if any entry grows large or loses precision.
    private static bool TryLatticeFast(ReadOnlySpan<long> values, long m, out int result)
    {
        int n = values.Length + 1;
        InlineBuf32<long> bBuf = default;
        InlineBuf32<double> gsoBuf = default;
        InlineBuf32<double> muBuf = default;
        InlineBuf8<double> normSqBuf = default;
        Span<long> b = bBuf;
        Span<double> gso = gsoBuf;
        Span<double> mu = muBuf;
        Span<double> normSq = normSqBuf;

        b[0] = 1;
        for (int i = 1; i < n; i++)
        {
            b[i] = values[i - 1];
            b[i * 5 + i] = m;
        }

        static bool UpdateGso(int i, Span<long> b, Span<double> gso, Span<double> mu, Span<double> normSq, int n)
        {
            int row = i * 5;
            for (int h = 0; h < n; h++)
                gso[row + h] = b[row + h];
            for (int j = 0; j < i; j++)
            {
                int jRow = j * 5;
                double dot = 0;
                for (int h = 0; h < n; h++)
                    dot += gso[row + h] * gso[jRow + h];
                double mij = dot / normSq[j];
                if (!double.IsFinite(mij))
                    return false;
                mu[row + j] = mij;
                for (int h = 0; h < n; h++)
                    gso[row + h] -= mij * gso[jRow + h];
            }
            double ns = 0;
            for (int h = 0; h < n; h++)
                ns += gso[row + h] * gso[row + h];
            if (!(ns > 1e-6 && double.IsFinite(ns)))
                return false;
            normSq[i] = ns;
            return true;
        }

        if (!UpdateGso(0, b, gso, mu, normSq, n))
        {
            result = 0;
            return false;
        }

        int k = 1;
        for (int steps = 0; k < n && steps < 512; steps++)
        {
            if (!UpdateGso(k, b, gso, mu, normSq, n))
            {
                result = 0;
                return false;
            }
            int kRow = k * 5;
            for (int j = k - 1; j >= 0; j--)
            {
                double mij = mu[kRow + j];
                if (Math.Abs(mij) <= 0.5)
                    continue;
                double qd = Math.Round(mij);
                if (!(Math.Abs(qd) <= 1e9))
                {
                    result = 0;
                    return false;
                }
                long q = (long)qd;
                if (q == 0)
                    continue;
                int jRow = j * 5;
                for (int h = 0; h < n; h++)
                {
                    Int128 next = (Int128)b[kRow + h] - (Int128)q * b[jRow + h];
                    if (Int128.Abs(next) > 1_000_000_000_000L)
                    {
                        result = 0;
                        return false;
                    }
                    b[kRow + h] = (long)next;
                }
                for (int h = 0; h < j; h++)
                    mu[kRow + h] -= q * mu[jRow + h];
                mu[kRow + j] -= q;
            }
            double mk = mu[kRow + k - 1];
            if (4.0 * (normSq[k] + mk * mk * normSq[k - 1]) >= 3.0 * normSq[k - 1])
                k++;
            else
            {
                int prevRow = (k - 1) * 5;
                for (int h = 0; h < n; h++)
                    (b[kRow + h], b[prevRow + h]) = (b[prevRow + h], b[kRow + h]);
                if (k == 1)
                {
                    if (!UpdateGso(0, b, gso, mu, normSq, n))
                    {
                        result = 0;
                        return false;
                    }
                }
                else
                    k--;
            }
        }

        if (k < n)
        {
            result = 0;
            return false;
        }
        long q0 = Math.Abs(b[0]);
        result = q0 <= MaxHeight ? (int)q0 : 0;
        return true;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int LatticeExact(ReadOnlySpan<long> values, long m)
    {
        int n = values.Length + 1;
        InlineBuf32<BigInteger> bBuf = default;
        InlineBuf32<BigInteger> lBuf = default;
        InlineBuf8<BigInteger> dBuf = default;
        Span<BigInteger> b = bBuf;
        Span<BigInteger> l = lBuf;
        Span<BigInteger> d = dBuf;

        b[0] = 1;
        for (int i = 1; i < n; i++)
        {
            b[i] = values[i - 1];
            b[i * 5 + i] = m;
        }
        d[0] = 1;

        static void GramRow(int i, Span<BigInteger> b, Span<BigInteger> l, Span<BigInteger> d, int n)
        {
            int iRow = i * 5;
            for (int j = 0; j <= i; j++)
            {
                int jRow = j * 5;
                BigInteger u = 0;
                for (int h = 0; h < n; h++)
                    u += b[iRow + h] * b[jRow + h];
                for (int h = 0; h < j; h++)
                {
                    u = d[h + 1] * u - l[iRow + h] * l[jRow + h];
                    if (h > 0)
                        u /= d[h]; // d[0] = 1.
                }
                if (i == j)
                    d[i + 1] = u;
                else
                    l[iRow + j] = u;
            }
        }

        GramRow(0, b, l, d, n);
        int k = 1;
        for (int steps = 0; k < n && steps < 512; steps++)
        {
            // The step reads only rows 0..k. A swap invalidates rows k-1
            // onward, so rebuild each row only when it reaches the front.
            GramRow(k, b, l, d, n);
            int kRow = k * 5;
            for (int j = k - 1; j >= 0; j--)
            {
                var den = d[j + 1];
                var t = l[kRow + j];
                if (t.IsZero)
                    continue;
                // Since den is positive, floor(den / 2) also tests 2 * |t| <= den.
                BigInteger half = den >> 1;
                if (BigInteger.Abs(t) <= half)
                    continue;
                BigInteger q = (t + (t.Sign > 0 ? half : -half)) / den;
                int jRow = j * 5;
                for (int h = 0; h < n; h++)
                    b[kRow + h] -= q * b[jRow + h];
                for (int h = 0; h < j; h++)
                    l[kRow + h] -= q * l[jRow + h];
                l[kRow + j] -= q * den;
            }
            if (4 * (d[k - 1] * d[k + 1] + l[kRow + k - 1] * l[kRow + k - 1]) >= 3 * d[k] * d[k])
                k++;
            else
            {
                int prevRow = (k - 1) * 5;
                for (int h = 0; h < n; h++)
                    (b[kRow + h], b[prevRow + h]) = (b[prevRow + h], b[kRow + h]);
                if (k == 1)
                    GramRow(0, b, l, d, n);
                else
                    k--;
            }
        }
        var result = BigInteger.Abs(b[0]);
        return result <= MaxHeight ? (int)result : 0;
    }

    private static (long P, int Q) Fraction(double value, double epsilon, int limit)
    {
        double x = Math.Abs(value), tail = x;
        long a = 0, b = 1, c = 1, d = 0;
        while (double.IsFinite(tail) && tail < 1e10)
        {
            long digit = (long)tail;
            long q = b + digit * d;
            if (q > limit)
                break;
            long p = a + digit * c;
            if (Math.Abs(x - (double)p / q) <= epsilon)
                return (Math.Sign(value) * p, (int)q);
            (a, b, c, d) = (c, d, p, q);
            tail = 1 / (tail - digit);
        }
        return (0, 0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int GcdInt(int a, int b)
    {
        while (b != 0)
        {
            int t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Int128 GcdInt128(Int128 a, Int128 b)
    {
        while (b != 0)
        {
            Int128 t = a % b;
            a = b;
            b = t;
        }
        return a;
    }

    internal static int Height(ReadOnlySpan<double> ratios, double epsilon, ref int latticeBudget)
    {
        // Try cheap convergents first. A short simultaneous relation can fit
        // even when separate convergents have an excessive common denominator.
        int h = 1;
        for (int i = 0; i < ratios.Length; i++)
        {
            int den = Fraction(ratios[i], epsilon, MaxHeight).Q;
            if (den == 0)
            {
                h = 0;
                break;
            }
            long lcm = (long)(h / GcdInt(h, den)) * den;
            if (lcm > MaxHeight)
            {
                h = 0;
                break;
            }
            h = (int)lcm;
        }
        static bool Fits(ReadOnlySpan<double> ratios, double epsilon, int q)
        {
            if (q <= 0)
                return false;
            for (int i = 0; i < ratios.Length; i++)
            {
                double v = ratios[i];
                if (!(Math.Abs(v - Math.Round(q * v) / q) <= epsilon))
                    return false;
            }
            return true;
        }
        if (Fits(ratios, epsilon, h))
            return h;
        if (latticeBudget == 0)
            return 0;
        // Count even a provable miss against the same per-candidate work limit.
        latticeBudget--;
        if (!MayFitTogether(ratios, epsilon))
            return 0;
        int q = Lattice(ratios, epsilon);
        return Fits(ratios, epsilon, q) ? q : 0;
    }

    // Any accepted normalized coordinate x satisfies |qx - p| <= q * epsilon
    // up to the rounding of p/q. Quantize x to a fraction with 32 bits and
    // allow a full extra unit for both roundings. Discarding the high word
    // removes p. Shifting by the tolerance turns the wraparound interval
    // about zero into [0, 2 * q * tolerance].
    // Uses additive stepping mod 2^32 (replacing 5 vector multiplies with 5 1-cycle adds)
    // and 2x unrolling across Vector512 / Vector256 / Vector128.
    internal static bool MayFitTogether(ReadOnlySpan<double> ratios, double epsilon)
    {
        // At 1e-7 the upper endpoint is at most 2 * 65536 * 431.
        // The filter loses selectivity at coarser tolerances.
        if (!Vector.IsHardwareAccelerated || !(epsilon > 0 && epsilon <= 1e-7))
            return true;

        const double scale = 1L << 32;
        uint margin = 1 + (uint)Math.Ceiling(epsilon * scale);
        InlineBuf4<uint> samplesBuf = default;
        Span<uint> samples = samplesBuf;
        int n = 0;
        for (int idx = 0; idx < ratios.Length; idx++)
        {
            double x = Math.Abs(ratios[idx]);
            if (!(x > epsilon && x < 1 - epsilon))
                continue;
            uint fixedPoint = unchecked((uint)(long)Math.Round(x * scale));
            if (samples[..n].Contains(fixedPoint))
                continue;
            samples[n++] = fixedPoint;
            if (n == 4)
                break;
        }
        if (n == 0)
            return true;
        samples[n..].Clear();

        uint sa = unchecked(samples[0] + margin);
        uint sb = unchecked(samples[1] + margin);
        uint sc = unchecked(samples[2] + margin);
        uint sd = unchecked(samples[3] + margin);
        uint sw = 2 * margin;

        if (Vector512.IsHardwareAccelerated)
        {
            var q = Vector512<uint>.Indices + Vector512<uint>.One;
            var a = q * Vector512.Create(sa);
            var b = q * Vector512.Create(sb);
            var c = q * Vector512.Create(sc);
            var d = q * Vector512.Create(sd);
            var w = q * Vector512.Create(sw);
            var stepA = Vector512.Create(unchecked(16u * sa));
            var stepB = Vector512.Create(unchecked(16u * sb));
            var stepC = Vector512.Create(unchecked(16u * sc));
            var stepD = Vector512.Create(unchecked(16u * sd));
            var stepW = Vector512.Create(16u * sw);
            for (int i = 0; i < MaxHeight; i += 64)
            {
                var hit0 = Vector512.LessThanOrEqual(Vector512.Max(Vector512.Max(a, b), Vector512.Max(c, d)), w);
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
                var hit1 = Vector512.LessThanOrEqual(Vector512.Max(Vector512.Max(a, b), Vector512.Max(c, d)), w);
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
                var hit2 = Vector512.LessThanOrEqual(Vector512.Max(Vector512.Max(a, b), Vector512.Max(c, d)), w);
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
                var hit3 = Vector512.LessThanOrEqual(Vector512.Max(Vector512.Max(a, b), Vector512.Max(c, d)), w);
                if (((hit0 | hit1) | (hit2 | hit3)) != Vector512<uint>.Zero)
                    return true;
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
            }
            return false;
        }

        if (Vector256.IsHardwareAccelerated)
        {
            var q = Vector256<uint>.Indices + Vector256<uint>.One;
            var a = q * Vector256.Create(sa);
            var b = q * Vector256.Create(sb);
            var c = q * Vector256.Create(sc);
            var d = q * Vector256.Create(sd);
            var w = q * Vector256.Create(sw);
            var stepA = Vector256.Create(unchecked(8u * sa));
            var stepB = Vector256.Create(unchecked(8u * sb));
            var stepC = Vector256.Create(unchecked(8u * sc));
            var stepD = Vector256.Create(unchecked(8u * sd));
            var stepW = Vector256.Create(8u * sw);
            for (int i = 0; i < MaxHeight; i += 16)
            {
                var hit0 = Vector256.LessThanOrEqual(Vector256.Max(Vector256.Max(a, b), Vector256.Max(c, d)), w);
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
                var hit1 = Vector256.LessThanOrEqual(Vector256.Max(Vector256.Max(a, b), Vector256.Max(c, d)), w);
                if ((hit0 | hit1) != Vector256<uint>.Zero)
                    return true;
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
            }
            return false;
        }

        {
            var q = Vector128<uint>.Indices + Vector128<uint>.One;
            var a = q * Vector128.Create(sa);
            var b = q * Vector128.Create(sb);
            var c = q * Vector128.Create(sc);
            var d = q * Vector128.Create(sd);
            var w = q * Vector128.Create(sw);
            var stepA = Vector128.Create(unchecked(4u * sa));
            var stepB = Vector128.Create(unchecked(4u * sb));
            var stepC = Vector128.Create(unchecked(4u * sc));
            var stepD = Vector128.Create(unchecked(4u * sd));
            var stepW = Vector128.Create(4u * sw);
            for (int i = 0; i < MaxHeight; i += 8)
            {
                var hit0 = Vector128.LessThanOrEqual(Vector128.Max(Vector128.Max(a, b), Vector128.Max(c, d)), w);
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
                var hit1 = Vector128.LessThanOrEqual(Vector128.Max(Vector128.Max(a, b), Vector128.Max(c, d)), w);
                if ((hit0 | hit1) != Vector128<uint>.Zero)
                    return true;
                a += stepA;
                b += stepB;
                c += stepC;
                d += stepD;
                w += stepW;
            }
            return false;
        }
    }

    // Zero-allocation Int128 fast path for Pack (covers all Fit.Search and almost all Solve calls).
    private static bool Pack(ReadOnlySpan<int> term, long numerator, Int128 denominator, Span<int> output)
    {
        if (numerator <= 0 || denominator <= 0)
            return false;
        Int128 gcd = GcdInt128(numerator, denominator);
        numerator /= (long)gcd;
        denominator /= gcd;
        InlineBuf4<int> peaksBuf = default;
        Span<int> peaks = peaksBuf;
        for (int i = 0; i < 3; i++)
        {
            int peak = 0;
            int off = i << 4;
            for (int j = 0; j < 16; j++)
                peak = Math.Max(peak, Math.Abs(term[off + j]));
            if (peak == 0)
                return false;
            peaks[i] = peak;
        }
        InlineBuf4<int> multBuf = default;
        Span<int> multipliers = multBuf;
        multipliers[0] = Scale;
        multipliers[1] = Scale;
        multipliers[2] = Scale;
        for (int k = 0; k < 3 && denominator > 1; k++)
        {
            int i = 0;
            for (int j = 1; j < 3; j++)
                if (peaks[j] > peaks[i])
                    i = j;
            int divisor = GcdInt(Scale, (int)(denominator % Scale));
            denominator /= divisor;
            multipliers[i] /= divisor;
            peaks[i] = 0;
        }
        if (denominator != 1)
            return false;
        int carry = 0;
        long smallest = long.MaxValue;
        for (int i = 0; i < 3; i++)
        {
            long peak = 0;
            int off = i << 4;
            long mult = multipliers[i];
            for (int j = 0; j < 16; j++)
            {
                int k = off + j;
                long v = term[k] * mult;
                if (Math.Abs(v) > int.MaxValue)
                    return false;
                output[k] = (int)v;
                peak = Math.Max(peak, Math.Abs(v));
            }
            if (peak < smallest)
                (carry, smallest) = (i, peak);
        }
        if ((Int128)smallest * numerator > int.MaxValue)
            return false;
        int carryOff = carry << 4;
        int num32 = (int)numerator;
        for (int j = 0; j < 16; j++)
            output[carryOff + j] *= num32;
        return true;
    }

    // Distribute the reduced weight across the three legs when denominator exceeds Int128.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool PackBig(ReadOnlySpan<int> term, BigInteger numerator, BigInteger denominator, Span<int> output)
    {
        if (numerator <= 0 || denominator <= 0)
            return false;
        var gcd = BigInteger.GreatestCommonDivisor(numerator, denominator);
        numerator /= gcd;
        denominator /= gcd;
        InlineBuf4<int> peaksBuf = default;
        Span<int> peaks = peaksBuf;
        for (int i = 0; i < 3; i++)
        {
            int peak = 0;
            int off = i << 4;
            for (int j = 0; j < 16; j++)
                peak = Math.Max(peak, Math.Abs(term[off + j]));
            if (peak == 0)
                return false;
            peaks[i] = peak;
        }
        InlineBuf4<int> multBuf = default;
        Span<int> multipliers = multBuf;
        multipliers[0] = Scale;
        multipliers[1] = Scale;
        multipliers[2] = Scale;
        for (int k = 0; k < 3 && denominator > 1; k++)
        {
            int i = 0;
            for (int j = 1; j < 3; j++)
                if (peaks[j] > peaks[i])
                    i = j;
            int divisor = (int)BigInteger.GreatestCommonDivisor(Scale, denominator);
            denominator /= divisor;
            multipliers[i] /= divisor;
            peaks[i] = 0;
        }
        if (denominator != 1)
            return false;
        int carry = 0;
        long smallest = long.MaxValue;
        for (int i = 0; i < 3; i++)
        {
            long peak = 0;
            int off = i << 4;
            long mult = multipliers[i];
            for (int j = 0; j < 16; j++)
            {
                int k = off + j;
                long v = term[k] * mult;
                if (Math.Abs(v) > int.MaxValue)
                    return false;
                output[k] = (int)v;
                peak = Math.Max(peak, Math.Abs(v));
            }
            if (peak < smallest)
                (carry, smallest) = (i, peak);
        }
        if (smallest * numerator > int.MaxValue)
            return false;
        int carryOff = carry << 4;
        int num32 = (int)numerator;
        for (int j = 0; j < 16; j++)
            output[carryOff + j] *= num32;
        return true;
    }
}
