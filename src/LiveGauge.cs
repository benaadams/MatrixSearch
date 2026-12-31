using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class LiveGauge
{
    private const int Scale = 720720;

    [InlineArray(4)]
    private struct Leg
    {
        private Vec first;
    }

    // Input is 46 to 48 consecutive row-major U,V,W triples. All three frames
    // share one set of scratch buffers. Only a verified hit escapes the call.
    internal static int[]? Recover(double[] factors)
    {
        if (factors.Length % 48 != 0 || factors.Length / 48 is < 46 or > 48)
            return null;
        int count = factors.Length / 16;
        var columns = ArrayPool<Leg>.Shared.Rent(count);
        var values = ArrayPool<double>.Shared.Rent(factors.Length);
        var scratch = ArrayPool<int>.Shared.Rent(3 * factors.Length);
        var solveWork = ArrayPool<ulong>.Shared.Rent(82 * 64);
        var linePool = ArrayPool<Line>.Shared.Rent(FramePoolSize);

        Span<Leg> legs = columns.AsSpan(0, count);
        InlineBuf256<double> peaksBuf = default;
        Span<double> peaks = peaksBuf[..count];
        int[]? answer = null;
        bool valid = true;
        for (int k = 0; k < count; k++)
        {
            var x = factors.AsSpan(16 * k, 16);
            double peak = Peak(x);
            if (!(peak > 0 && double.IsFinite(peak)))
            {
                valid = false;
                break;
            }
            peaks[k] = peak;
            for (int i = 0; i < 4; i++)
                legs[k][i] = new(x[i] / peak, x[i + 4] / peak, x[i + 8] / peak, x[i + 12] / peak);
        }

        if (valid)
        {
            var fit = new Fit(scratch, solveWork, factors.Length);
            Span<double> ratios = values.AsSpan(0, factors.Length);
            Span<Line> poolSpan = linePool.AsSpan(0, FramePoolSize);
            if (Frames.TryBuildCanonical(legs, peaks, products: false, poolSpan, ratios) && fit.Search(ratios, grid: true))
                answer = fit.Result();
            else
            {
                factors.CopyTo(ratios);
                if (fit.Search(ratios, grid: false))
                    answer = fit.Result();
                else if (Frames.TryBuildCanonical(legs, peaks, products: true, poolSpan, ratios) && fit.Search(ratios, grid: true))
                    answer = fit.Result();
            }
        }

        ArrayPool<Line>.Shared.Return(linePool);
        ArrayPool<ulong>.Shared.Return(solveWork);
        ArrayPool<int>.Shared.Return(scratch);
        ArrayPool<double>.Shared.Return(values);
        ArrayPool<Leg>.Shared.Return(columns);
        return answer;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double Peak(ReadOnlySpan<double> values)
    {
        if (values.Length == 16)
        {
            if (Vector512.IsHardwareAccelerated)
            {
                var v = MemoryMarshal.Cast<double, Vector512<double>>(values);
                var m = Vector512.Max(Vector512.Abs(v[0]), Vector512.Abs(v[1]));
                var m256 = Vector256.Max(m.GetLower(), m.GetUpper());
                var m128 = Vector128.Max(m256.GetLower(), m256.GetUpper());
                return Math.Max(m128.ToScalar(), m128.GetElement(1));
            }
            if (Vector256.IsHardwareAccelerated)
            {
                var v = MemoryMarshal.Cast<double, Vector256<double>>(values);
                var m = Vector256.Max(
                    Vector256.Max(Vector256.Abs(v[0]), Vector256.Abs(v[1])),
                    Vector256.Max(Vector256.Abs(v[2]), Vector256.Abs(v[3])));
                var m128 = Vector128.Max(m.GetLower(), m.GetUpper());
                return Math.Max(m128.ToScalar(), m128.GetElement(1));
            }
            if (Vector128.IsHardwareAccelerated)
            {
                var v = MemoryMarshal.Cast<double, Vector128<double>>(values);
                var m0 = Vector128.Max(Vector128.Abs(v[0]), Vector128.Abs(v[1]));
                var m1 = Vector128.Max(Vector128.Abs(v[2]), Vector128.Abs(v[3]));
                var m2 = Vector128.Max(Vector128.Abs(v[4]), Vector128.Abs(v[5]));
                var m3 = Vector128.Max(Vector128.Abs(v[6]), Vector128.Abs(v[7]));
                var m = Vector128.Max(Vector128.Max(m0, m1), Vector128.Max(m2, m3));
                return Math.Max(m.ToScalar(), m.GetElement(1));
            }
        }
        double peak = 0;
        for (int i = 0; i < values.Length; i++)
            peak = Math.Max(peak, Math.Abs(values[i]));
        return peak;
    }

    private ref struct Fit(Span<int> scratch, Span<ulong> solveWork, int length)
    {
        private readonly Span<int> terms = scratch[..length];
        private readonly Span<int> previous = scratch.Slice(length, length);
        private readonly Span<int> candidate = scratch.Slice(2 * length, length);
        private readonly Span<ulong> work = solveWork;
        private int latticeBudget = 48, solveBudget = 18;
        private int previousMissing;

        internal readonly int[] Result() => candidate.ToArray();

        internal bool Search(Span<double> ratios, bool grid)
        {
            int rank = ratios.Length / 48;
            InlineBuf48<double> weightsBuf = default;
            Span<double> weights = weightsBuf[..rank];
            weights.Fill(1);
            for (int t = 0; t < rank; t++)
            {
                double w = 1;
                int termBase = 48 * t;
                for (int mode = 0; mode < 3; mode++)
                {
                    var leg = ratios.Slice(termBase + (mode << 4), 16);
                    double peak = Peak(leg);
                    if (!(peak > 0 && double.IsFinite(peak)))
                        return false;
                    w *= peak;
                    if (Vector512.IsHardwareAccelerated)
                    {
                        var v = MemoryMarshal.Cast<double, Vector512<double>>(leg);
                        var vp = Vector512.Create(peak);
                        v[0] /= vp;
                        v[1] /= vp;
                    }
                    else if (Vector256.IsHardwareAccelerated)
                    {
                        var v = MemoryMarshal.Cast<double, Vector256<double>>(leg);
                        var vp = Vector256.Create(peak);
                        v[0] /= vp;
                        v[1] /= vp;
                        v[2] /= vp;
                        v[3] /= vp;
                    }
                    else
                    {
                        for (int j = 0; j < 16; j++)
                            leg[j] /= peak;
                    }
                }
                weights[t] = w;
            }

            // Missing legs can stay unwritten across tolerance passes. Match
            // the previous complete input only within the current frame.
            terms.Clear();
            previousMissing = -2;
            ReadOnlySpan<double> tolerances = [1e-10, 1e-7, 1e-5, .001, .01];
            foreach (double epsilon in tolerances)
            {
                int missing = -1;
                bool packed = true, failed = false;
                for (int t = 0; t < rank && !failed; t++)
                {
                    long divisor = 1;
                    var term = terms.Slice(t * 48, 48);
                    for (int i = 0; i < 3; i++)
                    {
                        if (missing == i)
                            continue;
                        var leg = ratios.Slice(48 * t + (i << 4), 16);
                        int q = Height(leg, epsilon, ref latticeBudget);
                        if (q == 0)
                        {
                            if (missing >= 0)
                            {
                                failed = true;
                                break;
                            }
                            missing = i;
                            continue;
                        }
                        divisor *= q;
                        int legOff = i << 4;
                        for (int j = 0; j < 16; j++)
                            term[legOff + j] = (int)Math.Round(q * leg[j]);
                    }
                    if (missing >= 0 || !packed)
                        continue;
                    var (p, den) = Fraction(weights[t], epsilon * Math.Max(weights[t], 1), 1000000);
                    packed = Pack(term, p, (Int128)den * divisor, candidate.Slice(t * 48, 48));
                }
                if (failed)
                    continue;
                if (missing < 0 && packed && Exact(candidate))
                    return true;
                if (Complete(missing))
                    return true;
            }

            // A nearby simple grid can give two exact modes even when the
            // supplied representative has weights outside the output grid.
            if (!grid || solveBudget == 0)
                return false;
            for (int q = 1; q <= 4; q *= 2)
            {
                for (int k = 0; k < ratios.Length; k++)
                    terms[k] = (int)Math.Round(q * ratios[k]);
                if (Complete(-1))
                    return true;
            }
            return false;
        }

        private bool Complete(int missing)
        {
            if (previousMissing == missing && terms.SequenceEqual(previous))
                return false;
            terms.CopyTo(previous);
            previousMissing = missing;
            for (int i = 0; i < 3 && solveBudget > 0; i++)
            {
                if (missing >= 0 && missing != i)
                    continue;
                solveBudget--;
                if (Solve(terms, i, candidate, work))
                    return true;
            }
            return false;
        }
    }

    // At most 48 products of three signed 32-bit values fit in Int128.
    // Accumulates 16 c-coordinates per (a, b) fibre, skipping zero A*B terms and failing fast.
    private static bool Exact(ReadOnlySpan<int> factors)
    {
        const long unit = (long)Scale * Scale * Scale;
        InlineBuf16<Int128> rowBuf = default;
        Span<Int128> row = rowBuf;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
            {
                row.Clear();
                for (int t = 0; t < factors.Length; t += 48)
                {
                    long ab = (long)factors[t + a] * factors[t + 16 + b];
                    if (ab == 0)
                        continue;
                    var cSpan = factors.Slice(t + 32, 16);
                    for (int c = 0; c < 16; c++)
                        row[c] += (Int128)ab * cSpan[c];
                }
                int targetC = (a & 3) == (b >> 2) ? ((b & 3) << 2) | (a >> 2) : -1;
                for (int c = 0; c < 16; c++)
                    if (row[c] != (c == targetC ? unit : 0))
                        return false;
            }
        return true;
    }
}
