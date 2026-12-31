using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

// Solve the 256 x rank system from two integer legs, with 16 RHS.
// A unique solution modulo the Mersenne prime p = 2^31 - 1 supplies candidates for rational lifting.
internal static partial class LiveGauge
{
    private const int Prime = 2147483647;
    private const ulong PrimeU64 = 0x7FFFFFFFUL;

    // Exact reduction mod (2^31 - 1) for any 0 <= x < (2^31 - 2) * 2^31 (covers a + b * c for a, b, c < Prime).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint MersenneMod(ulong x)
    {
        ulong t = (x & PrimeU64) + (x >> 31);
        return (uint)((t + ((t + 1UL) >> 31)) & PrimeU64);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint MersenneModInt(int x)
    {
        if (x >= 0)
            return x == Prime ? 0u : (uint)x;
        int r = x + Prime;
        return r >= 0 ? (uint)r : (uint)(r + Prime);
    }

    private static uint MersenneInv(uint a)
    {
        uint result = 1;
        uint b = a;
        uint exp = (uint)(Prime - 2);
        while (exp != 0)
        {
            if ((exp & 1) != 0)
                result = MersenneMod((ulong)result * b);
            b = MersenneMod((ulong)b * b);
            exp >>= 1;
        }
        return result;
    }

    private static (int Numerator, int Denominator) Lift(uint residue)
    {
        long a = Prime, b = residue, c = 0, d = 1;
        while (b > 32767)
        {
            long q = a / b;
            (a, b, c, d) = (b, a - q * b, d, c - q * d);
        }
        if (Math.Abs(d) > 32767)
            return default;
        return ((int)b * Math.Sign(d), (int)Math.Abs(d));
    }

    // Vectorized element-wise Mersenne multiply: dst[i] = (a[i] * b[i]) mod (2^31 - 1).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void MulMersenneRow(ReadOnlySpan<ulong> a, ReadOnlySpan<ulong> b, Span<ulong> dst, int rankStride)
    {
        if (Avx512F.IsSupported)
        {
            int vecCount = rankStride >> 3;
            var va = MemoryMarshal.Cast<ulong, Vector512<ulong>>(a[..rankStride])[..vecCount];
            var vb = MemoryMarshal.Cast<ulong, Vector512<ulong>>(b[..rankStride])[..vecCount];
            var vd = MemoryMarshal.Cast<ulong, Vector512<ulong>>(dst[..rankStride])[..vecCount];
            var vMask = Vector512.Create(PrimeU64);
            var vOne = Vector512.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = Avx512F.Multiply(va[v].AsUInt32(), vb[v].AsUInt32());
                var t = (prod & vMask) + (prod >>> 31);
                vd[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        if (Avx2.IsSupported)
        {
            int vecCount = rankStride >> 2;
            var va = MemoryMarshal.Cast<ulong, Vector256<ulong>>(a[..rankStride])[..vecCount];
            var vb = MemoryMarshal.Cast<ulong, Vector256<ulong>>(b[..rankStride])[..vecCount];
            var vd = MemoryMarshal.Cast<ulong, Vector256<ulong>>(dst[..rankStride])[..vecCount];
            var vMask = Vector256.Create(PrimeU64);
            var vOne = Vector256.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = Avx2.Multiply(va[v].AsUInt32(), vb[v].AsUInt32());
                var t = (prod & vMask) + (prod >>> 31);
                vd[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            int vecCount = rankStride >> 1;
            var va = MemoryMarshal.Cast<ulong, Vector128<ulong>>(a[..rankStride])[..vecCount];
            var vb = MemoryMarshal.Cast<ulong, Vector128<ulong>>(b[..rankStride])[..vecCount];
            var vd = MemoryMarshal.Cast<ulong, Vector128<ulong>>(dst[..rankStride])[..vecCount];
            var vMask = Vector128.Create(PrimeU64);
            var vOne = Vector128.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = Sse2.IsSupported ? Sse2.Multiply(va[v].AsUInt32(), vb[v].AsUInt32()) : va[v] * vb[v];
                var t = (prod & vMask) + (prod >>> 31);
                vd[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        for (int i = 0; i < rankStride; i++)
            dst[i] = MersenneMod(a[i] * b[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleMersenneRow(ReadOnlySpan<ulong> src, Span<ulong> dst, int start, int stride, uint inv)
    {
        if (Avx512F.IsSupported)
        {
            int vecStart = start & ~7;
            int vecCount = (stride - vecStart) >> 3;
            var vs = MemoryMarshal.Cast<ulong, Vector512<ulong>>(src.Slice(vecStart, vecCount << 3))[..vecCount];
            var vd = MemoryMarshal.Cast<ulong, Vector512<ulong>>(dst.Slice(vecStart, vecCount << 3))[..vecCount];
            var vInv = Vector512.Create(inv);
            var vMask = Vector512.Create(PrimeU64);
            var vOne = Vector512.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = Avx512F.Multiply(vs[v].AsUInt32(), vInv);
                var t = (prod & vMask) + (prod >>> 31);
                vd[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        if (Avx2.IsSupported)
        {
            int vecStart = start & ~3;
            int vecCount = (stride - vecStart) >> 2;
            var vs = MemoryMarshal.Cast<ulong, Vector256<ulong>>(src.Slice(vecStart, vecCount << 2))[..vecCount];
            var vd = MemoryMarshal.Cast<ulong, Vector256<ulong>>(dst.Slice(vecStart, vecCount << 2))[..vecCount];
            var vInv = Vector256.Create(inv);
            var vMask = Vector256.Create(PrimeU64);
            var vOne = Vector256.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = Avx2.Multiply(vs[v].AsUInt32(), vInv);
                var t = (prod & vMask) + (prod >>> 31);
                vd[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            int vecStart = start & ~1;
            int vecCount = (stride - vecStart) >> 1;
            var vs = MemoryMarshal.Cast<ulong, Vector128<ulong>>(src.Slice(vecStart, vecCount << 1))[..vecCount];
            var vd = MemoryMarshal.Cast<ulong, Vector128<ulong>>(dst.Slice(vecStart, vecCount << 1))[..vecCount];
            var vInv = Vector128.Create((ulong)inv);
            var vMask = Vector128.Create(PrimeU64);
            var vOne = Vector128.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = Sse2.IsSupported ? Sse2.Multiply(vs[v].AsUInt32(), vInv.AsUInt32()) : vs[v] * vInv;
                var t = (prod & vMask) + (prod >>> 31);
                vd[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        for (int i = start; i < stride; i++)
            dst[i] = MersenneMod(src[i] * inv);
    }

    // Computes row[k] = (row[k] + negMult * pivot[k]) mod (2^31 - 1) across aligned vector lanes.
    // Because pivot[0..column-1] == 0 and pivot[n..stride-1] == 0, vector alignment at column & ~7 is exact.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void EliminateMersenneRow(Span<ulong> row, ReadOnlySpan<ulong> pivot, int start, int stride, uint negMult)
    {
        if (Avx512F.IsSupported)
        {
            int vecStart = start & ~7;
            int vecCount = (stride - vecStart) >> 3;
            var vr = MemoryMarshal.Cast<ulong, Vector512<ulong>>(row.Slice(vecStart, vecCount << 3))[..vecCount];
            var vp = MemoryMarshal.Cast<ulong, Vector512<ulong>>(pivot.Slice(vecStart, vecCount << 3))[..vecCount];
            var vNeg = Vector512.Create(negMult);
            var vMask = Vector512.Create(PrimeU64);
            var vOne = Vector512.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = vr[v] + Avx512F.Multiply(vp[v].AsUInt32(), vNeg);
                var t = (prod & vMask) + (prod >>> 31);
                vr[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        if (Avx2.IsSupported)
        {
            int vecStart = start & ~3;
            int vecCount = (stride - vecStart) >> 2;
            var vr = MemoryMarshal.Cast<ulong, Vector256<ulong>>(row.Slice(vecStart, vecCount << 2))[..vecCount];
            var vp = MemoryMarshal.Cast<ulong, Vector256<ulong>>(pivot.Slice(vecStart, vecCount << 2))[..vecCount];
            var vNeg = Vector256.Create(negMult);
            var vMask = Vector256.Create(PrimeU64);
            var vOne = Vector256.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var prod = vr[v] + Avx2.Multiply(vp[v].AsUInt32(), vNeg);
                var t = (prod & vMask) + (prod >>> 31);
                vr[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            int vecStart = start & ~1;
            int vecCount = (stride - vecStart) >> 1;
            var vr = MemoryMarshal.Cast<ulong, Vector128<ulong>>(row.Slice(vecStart, vecCount << 1))[..vecCount];
            var vp = MemoryMarshal.Cast<ulong, Vector128<ulong>>(pivot.Slice(vecStart, vecCount << 1))[..vecCount];
            var vNeg = Vector128.Create((ulong)negMult);
            var vMask = Vector128.Create(PrimeU64);
            var vOne = Vector128.Create(1UL);
            for (int v = 0; v < vecCount; v++)
            {
                var mul = Sse2.IsSupported ? Sse2.Multiply(vp[v].AsUInt32(), vNeg.AsUInt32()) : vp[v] * vNeg;
                var prod = vr[v] + mul;
                var t = (prod & vMask) + (prod >>> 31);
                vr[v] = (t + ((t + vOne) >>> 31)) & vMask;
            }
            return;
        }
        for (int k = start; k < stride; k++)
            row[k] = MersenneMod(row[k] + negMult * pivot[k]);
    }

    private static bool Solve(ReadOnlySpan<int> terms, int missing, Span<int> result, Span<ulong> work)
    {
        int rank = terms.Length / 48, n = rank + 16;
        int stride = (n + 7) & ~7;
        int rankStride = (rank + 7) & ~7;
        int next = 16 * ((missing + 1) % 3), last = 16 * ((missing + 2) % 3);

        // Layout in work (82 * 64 ulongs): [pivots: 48*stride] [row: stride] [aMat: 16*rankStride] [bMat: 16*rankStride].
        Span<ulong> rows = work[..(rank * stride)];
        Span<ulong> row = work.Slice(rank * stride, stride);
        int matBase = (rank + 1) * stride;
        Span<ulong> aMat = work.Slice(matBase, 16 * rankStride);
        Span<ulong> bMat = work.Slice(matBase + 16 * rankStride, 16 * rankStride);

        // Pre-pack unsigned mod-p leg tables contiguously in i so each of the 256 rows builds via pure SIMD.
        aMat.Clear();
        bMat.Clear();
        for (int i = 0; i < rank; i++)
        {
            int tNext = 48 * i + next;
            int tLast = 48 * i + last;
            for (int k = 0; k < 16; k++)
            {
                aMat[k * rankStride + i] = MersenneModInt(terms[tNext + k]);
                bMat[k * rankStride + i] = MersenneModInt(terms[tLast + k]);
            }
        }

        ulong pivots = 0;
        for (int a = 0; a < 16; a++)
        {
            var aRow = aMat.Slice(a * rankStride, rankStride);
            int aLo = a & 3, aHi = a >> 2;
            for (int b = 0; b < 16; b++)
            {
                var bRow = bMat.Slice(b * rankStride, rankStride);
                MulMersenneRow(aRow, bRow, row, rankStride);
                row[rank..].Clear();
                if (aLo == (b >> 2))
                    row[rank + (((b & 3) << 2) | aHi)] = 1;

                int column = 0;
                for (; column < rank; column++)
                {
                    uint multiplier = (uint)row[column];
                    if (multiplier == 0)
                        continue;
                    var pivot = rows.Slice(column * stride, stride);
                    if ((pivots & (1UL << column)) == 0)
                    {
                        uint inverse = MersenneInv(multiplier);
                        ScaleMersenneRow(row, pivot, column, stride, inverse);
                        pivot[..column].Clear();
                        pivot[column] = 1;
                        pivot[n..].Clear();
                        pivots |= 1UL << column;
                        break;
                    }
                    EliminateMersenneRow(row, pivot, column + 1, stride, (uint)Prime - multiplier);
                }
                if (column == rank && row[rank..n].ContainsAnyExcept(0UL))
                    return false;
            }
        }
        if (BitOperations.PopCount(pivots) != rank)
            return false;

        // Back-substitution only updates columns [rank..n-1] (exactly 16 entries).
        for (int i = rank - 1; i >= 0; i--)
        {
            var current = rows.Slice(i * stride, stride);
            for (int j = i + 1; j < rank; j++)
            {
                uint multiplier = (uint)current[j];
                if (multiplier == 0)
                    continue;
                var pivot = rows.Slice(j * stride, stride);
                uint negMult = (uint)Prime - multiplier;
                if (Avx512F.IsSupported)
                {
                    var vc = MemoryMarshal.Cast<ulong, Vector512<ulong>>(current.Slice(rank, 16));
                    var vp = MemoryMarshal.Cast<ulong, Vector512<ulong>>(pivot.Slice(rank, 16));
                    var vNeg = Vector512.Create(negMult);
                    var vMask = Vector512.Create(PrimeU64);
                    var vOne = Vector512.Create(1UL);
                    var p0 = vc[0] + Avx512F.Multiply(vp[0].AsUInt32(), vNeg);
                    var t0 = (p0 & vMask) + (p0 >>> 31);
                    vc[0] = (t0 + ((t0 + vOne) >>> 31)) & vMask;
                    var p1 = vc[1] + Avx512F.Multiply(vp[1].AsUInt32(), vNeg);
                    var t1 = (p1 & vMask) + (p1 >>> 31);
                    vc[1] = (t1 + ((t1 + vOne) >>> 31)) & vMask;
                }
                else if (Avx2.IsSupported)
                {
                    var vc = MemoryMarshal.Cast<ulong, Vector256<ulong>>(current.Slice(rank, 16));
                    var vp = MemoryMarshal.Cast<ulong, Vector256<ulong>>(pivot.Slice(rank, 16));
                    var vNeg = Vector256.Create(negMult);
                    var vMask = Vector256.Create(PrimeU64);
                    var vOne = Vector256.Create(1UL);
                    for (int v = 0; v < 4; v++)
                    {
                        var p = vc[v] + Avx2.Multiply(vp[v].AsUInt32(), vNeg);
                        var t = (p & vMask) + (p >>> 31);
                        vc[v] = (t + ((t + vOne) >>> 31)) & vMask;
                    }
                }
                else
                {
                    for (int k = rank; k < n; k++)
                        current[k] = MersenneMod(current[k] + negMult * pivot[k]);
                }
            }
        }

        InlineBuf16<(int Numerator, int Denominator)> fractionsBuf = default;
        Span<(int Numerator, int Denominator)> fractions = fractionsBuf;
        InlineBuf48<int> coeffBuf = default;
        Span<int> coeff = coeffBuf;
        for (int i = 0; i < rank; i++)
        {
            Int128 common = 1;
            bool overflow = false;
            int rowBase = i * stride + rank;
            for (int j = 0; j < 16; j++)
            {
                fractions[j] = Lift((uint)rows[rowBase + j]);
                int q = fractions[j].Denominator;
                if (q == 0)
                    return false;
                if (!overflow)
                {
                    int g = GcdInt(q, (int)(common % q));
                    int qStep = q / g;
                    if (common > Int128.MaxValue / qStep)
                        overflow = true;
                    else
                        common *= qStep;
                }
            }
            terms.Slice(i * 48, 48).CopyTo(coeff);
            int legOff = missing << 4;
            if (!overflow)
            {
                for (int j = 0; j < 16; j++)
                {
                    var (p, q) = fractions[j];
                    Int128 step = common / q;
                    if (p != 0 && step > int.MaxValue / Math.Abs(p))
                        return false;
                    coeff[legOff + j] = (int)(step * p);
                }
                if (!Pack(coeff, 1, common, result.Slice(i * 48, 48)))
                    return false;
            }
            else
            {
                BigInteger commonBig = 1;
                for (int j = 0; j < 16; j++)
                {
                    int q = fractions[j].Denominator;
                    commonBig *= q / BigInteger.GreatestCommonDivisor(commonBig, q);
                }
                for (int j = 0; j < 16; j++)
                {
                    var (p, q) = fractions[j];
                    BigInteger z = commonBig / q * p;
                    if (BigInteger.Abs(z) > int.MaxValue)
                        return false;
                    coeff[legOff + j] = (int)z;
                }
                if (!PackBig(coeff, 1, commonBig, result.Slice(i * 48, 48)))
                    return false;
            }
        }
        return Exact(result);
    }
}
