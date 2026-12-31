using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

/// <summary>
/// Precomputed small-modulus arithmetic tables and cross-architecture SIMD helpers
/// (AVX-512, AVX2, SSSE3/SSE2, ARM64 Neon, and scalar) for finite-field linear algebra.
/// </summary>
internal static class PrimeFieldSimd
{
    internal const int MaxSmallModulus = 15;
    internal const int MaxCachedInverseModulus = 257;

    /// <summary>Precomputed tables for a small modulus <c>2 &lt;= p &lt;= 15</c>.</summary>
    internal sealed class SmallModTable
    {
        internal readonly int P;
        internal readonly ushort MagicUInt16;
        internal readonly ushort MagicExactUInt16;
        internal readonly ulong MagicUInt32;
        internal readonly byte[] Inv;
        internal readonly byte[] Neg;
        internal readonly byte[] ModP;
        internal readonly byte[] MulMod;
        internal readonly ushort[] MulAndInvPacked;
        internal readonly ushort[] ModAndInvPacked;
        internal readonly int[] InvInt;
        internal readonly Vector128<byte> Mod128;
        internal readonly Vector256<byte> Mod256;
        internal readonly Vector512<byte> Mod512;
        internal readonly Vector128<ushort> MagicExact128;
        internal readonly Vector128<ushort> ModUShort128;
        internal readonly Vector256<ushort> MagicExact256;
        internal readonly Vector256<ushort> ModUShort256;
        internal readonly Vector128<byte>[] MulLut128;
        internal readonly Vector128<byte>[] NegMulLut128;
        internal readonly Vector256<byte>[] MulLut256;
        internal readonly Vector256<byte>[] NegMulLut256;
        internal readonly Vector512<byte>[] MulLut512;
        internal readonly Vector512<byte>[] NegMulLut512;

        internal SmallModTable(int p)
        {
            P = p;
            MagicUInt16 = (ushort)(65536 / p);
            MagicExactUInt16 = (ushort)((65536 + p - 1) / p);
            MagicUInt32 = ((1UL << 32) + (ulong)p - 1UL) / (ulong)p;
            Inv = new byte[16];
            InvInt = new int[p];
            Neg = new byte[16];
            ModP = new byte[256];
            MulMod = new byte[256];
            MulAndInvPacked = new ushort[256];
            ModAndInvPacked = new ushort[256];
            for (int v = 1; v < p; v++)
            {
                int inv = TryReciprocal(v, p);
                Inv[v] = (byte)inv;
                InvInt[v] = inv;
                Neg[v] = (byte)(p - v);
            }
            for (int u = 0; u < 256; u++)
            {
                byte r = (byte)(u % p);
                ModP[u] = r;
                ModAndInvPacked[u] = r == 0 ? (ushort)0 : (ushort)((r << 4) | Inv[r]);
            }
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                {
                    byte prod = (byte)((a * b) % p);
                    MulMod[(a << 4) | b] = prod;
                    MulAndInvPacked[(a << 4) | b] = prod == 0 ? (ushort)0 : (ushort)((prod << 4) | Inv[prod]);
                }

            Mod128 = Vector128.Create((byte)p);
            Mod256 = Vector256.Create((byte)p);
            Mod512 = Vector512.Create((byte)p);
            MagicExact128 = Vector128.Create(MagicExactUInt16);
            ModUShort128 = Vector128.Create((ushort)p);
            MagicExact256 = Vector256.Create(MagicExactUInt16);
            ModUShort256 = Vector256.Create((ushort)p);

            MulLut128 = new Vector128<byte>[16];
            NegMulLut128 = new Vector128<byte>[16];
            MulLut256 = new Vector256<byte>[16];
            NegMulLut256 = new Vector256<byte>[16];
            MulLut512 = new Vector512<byte>[16];
            NegMulLut512 = new Vector512<byte>[16];
            Span<byte> lane = stackalloc byte[16];
            for (int s = 0; s < 16; s++)
            {
                for (int b = 0; b < 16; b++)
                    lane[b] = MulMod[(s << 4) | b];
                var v128 = Vector128.Create<byte>(lane);
                var v256 = Vector256.Create(v128, v128);
                MulLut128[s] = v128;
                MulLut256[s] = v256;
                MulLut512[s] = Vector512.Create(v256, v256);
            }
            for (int v = 1; v < p; v++)
            {
                int neg = Neg[v];
                NegMulLut128[v] = MulLut128[neg];
                NegMulLut256[v] = MulLut256[neg];
                NegMulLut512[v] = MulLut512[neg];
            }
        }
    }

    internal static readonly SmallModTable?[] SmallTables = BuildSmallTables();
    private static readonly int[]?[] InverseTables = BuildInverseTables();

    /// <summary>The 64 nonzero monomial indices of the 4x4 matrix multiplication tensor T_4.</summary>
    internal static readonly ushort[] TargetIndices64 = BuildTargetIndices64();

    private static SmallModTable?[] BuildSmallTables()
    {
        var tables = new SmallModTable?[MaxSmallModulus + 1];
        for (int p = 2; p <= MaxSmallModulus; p++)
            tables[p] = new SmallModTable(p);
        return tables;
    }

    private static int[]?[] BuildInverseTables()
    {
        var tables = new int[]?[MaxCachedInverseModulus + 1];
        for (int p = 2; p <= MaxCachedInverseModulus; p++)
        {
            if (p <= MaxSmallModulus)
            {
                tables[p] = SmallTables[p]!.InvInt;
                continue;
            }
            if (!IsPrime(p))
                continue;
            int[] inv = new int[p];
            for (int v = 1; v < p; v++)
                inv[v] = TryReciprocal(v, p);
            tables[p] = inv;
        }
        return tables;
    }

    private static bool IsPrime(int n)
    {
        if (n < 2)
            return false;
        if ((n & 1) == 0)
            return n == 2;
        for (int d = 3; d * d <= n; d += 2)
            if (n % d == 0)
                return false;
        return true;
    }

    private static int TryReciprocal(int value, int p)
    {
        int t = 0, newT = 1, r = p, newR = value % p;
        if (newR < 0)
            newR += p;
        while (newR != 0)
        {
            int q = r / newR;
            (t, newT) = (newT, t - q * newT);
            (r, newR) = (newR, r - q * newR);
        }
        return r == 1 ? (t < 0 ? t + p : t) : 0;
    }

    private static ushort[] BuildTargetIndices64()
    {
        var ids = new ushort[64];
        int pos = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 4; k++)
                    ids[pos++] = (ushort)(((4 * i + j) << 8) | ((4 * j + k) << 4) | (4 * k + i));
        return ids;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static SmallModTable GetSmallTable(int p) => SmallTables[p]!;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int[]? TryGetInverseTable(int p) =>
        (uint)p <= MaxCachedInverseModulus ? InverseTables[p] : null;

    /// <summary>
    /// Extracts a 16-bit mask with bit <c>i</c> set iff <c>src[i] &gt; 0</c>, for canonical nonnegative 16-int legs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint NonZeroMask16(ReadOnlySpan<int> src) =>
        NonZeroMask16(ref MemoryMarshal.GetReference(src));

    /// <summary>
    /// Extracts a 16-bit mask with bit <c>i</c> set iff <c>src[i] != 0</c>, for arbitrary (possibly signed) 16-int legs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint AnyNonZeroMask16(ReadOnlySpan<int> src) =>
        AnyNonZeroMask16(ref MemoryMarshal.GetReference(src));

    /// <summary>
    /// Extracts a 16-bit mask with bit <c>i</c> set iff <c>src[i] &gt; 0</c>, for canonical nonnegative 16-int legs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint NonZeroMask16(ref int src)
    {
        if (Vector512.IsHardwareAccelerated)
            return (uint)Vector512.GreaterThan(Vector512.LoadUnsafe(ref src), Vector512<int>.Zero).ExtractMostSignificantBits();
        if (Vector256.IsHardwareAccelerated)
        {
            uint lo = Vector256.GreaterThan(Vector256.LoadUnsafe(ref src), Vector256<int>.Zero).ExtractMostSignificantBits();
            uint hi = Vector256.GreaterThan(Vector256.LoadUnsafe(ref src, 8), Vector256<int>.Zero).ExtractMostSignificantBits();
            return lo | (hi << 8);
        }
        if (Vector128.IsHardwareAccelerated)
        {
            uint m0 = Vector128.GreaterThan(Vector128.LoadUnsafe(ref src), Vector128<int>.Zero).ExtractMostSignificantBits();
            uint m1 = Vector128.GreaterThan(Vector128.LoadUnsafe(ref src, 4), Vector128<int>.Zero).ExtractMostSignificantBits();
            uint m2 = Vector128.GreaterThan(Vector128.LoadUnsafe(ref src, 8), Vector128<int>.Zero).ExtractMostSignificantBits();
            uint m3 = Vector128.GreaterThan(Vector128.LoadUnsafe(ref src, 12), Vector128<int>.Zero).ExtractMostSignificantBits();
            return m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
        }
        uint mask = 0;
        for (int i = 0; i < 16; i++)
            if (Unsafe.Add(ref src, i) != 0)
                mask |= 1u << i;
        return mask;
    }

    /// <summary>
    /// Extracts a 16-bit mask with bit <c>i</c> set iff <c>src[i] != 0</c>, for arbitrary (possibly signed) 16-int legs.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint AnyNonZeroMask16(ref int src)
    {
        if (Vector512.IsHardwareAccelerated)
            return (~(uint)Vector512.Equals(Vector512.LoadUnsafe(ref src), Vector512<int>.Zero).ExtractMostSignificantBits()) & 0xFFFFu;
        if (Vector256.IsHardwareAccelerated)
        {
            uint lo = Vector256.Equals(Vector256.LoadUnsafe(ref src), Vector256<int>.Zero).ExtractMostSignificantBits();
            uint hi = Vector256.Equals(Vector256.LoadUnsafe(ref src, 8), Vector256<int>.Zero).ExtractMostSignificantBits();
            return (~(lo | (hi << 8))) & 0xFFFFu;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            uint m0 = Vector128.Equals(Vector128.LoadUnsafe(ref src), Vector128<int>.Zero).ExtractMostSignificantBits();
            uint m1 = Vector128.Equals(Vector128.LoadUnsafe(ref src, 4), Vector128<int>.Zero).ExtractMostSignificantBits();
            uint m2 = Vector128.Equals(Vector128.LoadUnsafe(ref src, 8), Vector128<int>.Zero).ExtractMostSignificantBits();
            uint m3 = Vector128.Equals(Vector128.LoadUnsafe(ref src, 12), Vector128<int>.Zero).ExtractMostSignificantBits();
            return (~(m0 | (m1 << 4) | (m2 << 8) | (m3 << 12))) & 0xFFFFu;
        }
        uint mask = 0;
        for (int i = 0; i < 16; i++)
            if (Unsafe.Add(ref src, i) != 0)
                mask |= 1u << i;
        return mask;
    }

    /// <summary>Loads 16 canonical nonnegative ints (in 0..65535) into a single <see cref="Vector256{T}"/> of <see cref="ushort"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<ushort> LoadLegUInt16(ref int src)
    {
        if (Avx512F.IsSupported)
            return Avx512F.ConvertToVector256UInt16(Vector512.LoadUnsafe(ref src));
        if (Avx2.IsSupported)
        {
            var packed = Avx2.PackUnsignedSaturate(
                Vector256.LoadUnsafe(ref src),
                Vector256.LoadUnsafe(ref src, 8));
            return Avx2.Permute4x64(packed.AsUInt64(), 0xD8).AsUInt16();
        }
        return Vector256.Narrow(
            Vector256.LoadUnsafe(ref src).AsUInt32(),
            Vector256.LoadUnsafe(ref src, 8).AsUInt32());
    }

    /// <summary>Returns <see langword="true"/> iff every element of <paramref name="values"/> lies in <c>[0, limit - 1]</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AllInCanonicalRange(ReadOnlySpan<int> values, int limit)
    {
        nuint len = (nuint)values.Length;
        nuint i = 0;
        uint uLimit = (uint)limit;
        ref uint src = ref Unsafe.As<int, uint>(ref MemoryMarshal.GetReference(values));
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var max0 = Vector512<uint>.Zero;
            var max1 = Vector512<uint>.Zero;
            for (; i + 32 <= len; i += 32)
            {
                max0 = Vector512.Max(max0, Vector512.LoadUnsafe(ref src, i));
                max1 = Vector512.Max(max1, Vector512.LoadUnsafe(ref src, i + 16));
            }
            for (; i + 16 <= len; i += 16)
                max0 = Vector512.Max(max0, Vector512.LoadUnsafe(ref src, i));
            if (Vector512.GreaterThanOrEqualAny(Vector512.Max(max0, max1), Vector512.Create(uLimit)))
                return false;
        }
        else if (Vector256.IsHardwareAccelerated && len >= 8)
        {
            var max0 = Vector256<uint>.Zero;
            var max1 = Vector256<uint>.Zero;
            for (; i + 16 <= len; i += 16)
            {
                max0 = Vector256.Max(max0, Vector256.LoadUnsafe(ref src, i));
                max1 = Vector256.Max(max1, Vector256.LoadUnsafe(ref src, i + 8));
            }
            for (; i + 8 <= len; i += 8)
                max0 = Vector256.Max(max0, Vector256.LoadUnsafe(ref src, i));
            if (Vector256.GreaterThanOrEqualAny(Vector256.Max(max0, max1), Vector256.Create(uLimit)))
                return false;
        }
        else if (Vector128.IsHardwareAccelerated && len >= 4)
        {
            var max = Vector128<uint>.Zero;
            for (; i + 4 <= len; i += 4)
                max = Vector128.Max(max, Vector128.LoadUnsafe(ref src, i));
            if (Vector128.GreaterThanOrEqualAny(max, Vector128.Create(uLimit)))
                return false;
        }
        for (; i < len; i++)
            if (Unsafe.Add(ref src, i) >= uLimit)
                return false;
        return true;
    }

    /// <summary>Computes high 16 bits of unsigned 16x16 product for 32 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<ushort> MultiplyHighUInt16(Vector512<ushort> a, Vector512<ushort> b) =>
        Avx512BW.MultiplyHigh(a, b);

    /// <summary>Computes high 16 bits of unsigned 16x16 product for 16 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<ushort> MultiplyHighUInt16(Vector256<ushort> a, Vector256<ushort> b) =>
        Avx2.MultiplyHigh(a, b);

    /// <summary>Computes high 16 bits of unsigned 16x16 product for 8 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<ushort> MultiplyHighUInt16(Vector128<ushort> a, Vector128<ushort> b)
    {
        if (Sse2.IsSupported)
            return Sse2.MultiplyHigh(a, b);
        if (AdvSimd.IsSupported)
        {
            var lo = AdvSimd.MultiplyWideningLower(a.GetLower(), b.GetLower());
            var hi = AdvSimd.MultiplyWideningUpper(a, b);
            return AdvSimd.ShiftRightLogicalNarrowingUpper(
                AdvSimd.ShiftRightLogicalNarrowingLower(lo, 16), hi, 16);
        }
        var (wLo, wHi) = Vector128.Widen(a);
        var (bLo, bHi) = Vector128.Widen(b);
        return Vector128.Narrow((wLo * bLo) >>> 16, (wHi * bHi) >>> 16);
    }

    /// <summary>Computes high 32 bits of unsigned 32x32 product for 16 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<uint> MultiplyHighUInt32(Vector512<uint> v, Vector512<uint> m)
    {
        var even = Avx512F.Multiply(v, m);
        var odd = Avx512F.Multiply(Avx512F.ShiftRightLogical(v.AsUInt64(), 32).AsUInt32(), m);
        return (Avx512F.ShiftRightLogical(even, 32) | (odd & Vector512.Create(0xFFFF_FFFF_0000_0000UL))).AsUInt32();
    }

    /// <summary>Computes high 32 bits of unsigned 32x32 product for 8 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<uint> MultiplyHighUInt32(Vector256<uint> v, Vector256<uint> m)
    {
        var even = Avx2.Multiply(v, m);
        var odd = Avx2.Multiply(Avx2.ShiftRightLogical(v.AsUInt64(), 32).AsUInt32(), m);
        return (Avx2.ShiftRightLogical(even, 32) | (odd & Vector256.Create(0xFFFF_FFFF_0000_0000UL))).AsUInt32();
    }

    /// <summary>Computes high 32 bits of unsigned 32x32 product for 4 lanes.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<uint> MultiplyHighUInt32(Vector128<uint> v, Vector128<uint> m)
    {
        if (Sse2.IsSupported)
        {
            var even = Sse2.Multiply(v, m);
            var odd = Sse2.Multiply(Sse2.ShiftRightLogical(v.AsUInt64(), 32).AsUInt32(), m);
            return (Sse2.ShiftRightLogical(even, 32) | (odd & Vector128.Create(0xFFFF_FFFF_0000_0000UL))).AsUInt32();
        }
        if (AdvSimd.IsSupported)
        {
            var lo = AdvSimd.MultiplyWideningLower(v.GetLower(), m.GetLower());
            var hi = AdvSimd.MultiplyWideningUpper(v, m);
            return AdvSimd.ShiftRightLogicalNarrowingUpper(
                AdvSimd.ShiftRightLogicalNarrowingLower(lo, 32), hi, 32);
        }
        var (wLo, wHi) = Vector128.Widen(v);
        var (mLo, mHi) = Vector128.Widen(m);
        return Vector128.Narrow((wLo * mLo) >>> 32, (wHi * mHi) >>> 32);
    }

    /// <summary>In-lane 16-byte table lookup for indices in 0..15 across SSSE3, ARM64 Neon, and scalar.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<byte> ShuffleBytes16(Vector128<byte> table, Vector128<byte> indices)
    {
        if (Ssse3.IsSupported)
            return Ssse3.Shuffle(table, indices);
        if (AdvSimd.Arm64.IsSupported)
            return AdvSimd.Arm64.VectorTableLookup(table, indices);
        return Vector128.Shuffle(table, indices);
    }

    /// <summary>
    /// Computes <c>dst[i] = (dst[i] + mult * src[i]) % p</c> for canonical byte vectors with <c>p &lt;= 15</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void RowAddMulModSmall(ref byte dst, ref byte src, int length, int mult, SmallModTable tbl)
    {
        nuint i = 0, len = (nuint)length;
        if (Avx512BW.IsSupported && len >= 64)
        {
            var lut512 = tbl.MulLut512[mult];
            var mod512 = tbl.Mod512;
            for (; i + 64 <= len; i += 64)
            {
                var prod = Avx512BW.Shuffle(lut512, Vector512.LoadUnsafe(ref src, i));
                var sum = Vector512.LoadUnsafe(ref dst, i) + prod;
                Vector512.Min(sum, sum - mod512).StoreUnsafe(ref dst, i);
            }
        }
        if (Avx2.IsSupported && len - i >= 32)
        {
            var lut256 = tbl.MulLut256[mult];
            var mod256 = tbl.Mod256;
            for (; i + 32 <= len; i += 32)
            {
                var prod = Avx2.Shuffle(lut256, Vector256.LoadUnsafe(ref src, i));
                var sum = Vector256.LoadUnsafe(ref dst, i) + prod;
                Vector256.Min(sum, sum - mod256).StoreUnsafe(ref dst, i);
            }
        }
        if ((Ssse3.IsSupported || AdvSimd.Arm64.IsSupported) && len - i >= 16)
        {
            var lut128 = tbl.MulLut128[mult];
            var mod128 = tbl.Mod128;
            for (; i + 16 <= len; i += 16)
            {
                var prod = ShuffleBytes16(lut128, Vector128.LoadUnsafe(ref src, i));
                var sum = Vector128.LoadUnsafe(ref dst, i) + prod;
                Vector128.Min(sum, sum - mod128).StoreUnsafe(ref dst, i);
            }
        }
        if (i < len)
        {
            ref byte modP = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
            for (; i < len; i++)
                Unsafe.Add(ref dst, i) = Unsafe.Add(ref modP, Unsafe.Add(ref dst, i) + mult * Unsafe.Add(ref src, i));
        }
    }

    /// <summary>
    /// Computes <c>row[i] = (row[i] * scale) % p</c> for canonical byte vectors with <c>p &lt;= 15</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void RowScaleModSmall(ref byte row, int length, int scale, SmallModTable tbl)
    {
        if (scale == 1)
            return;
        nuint i = 0, len = (nuint)length;
        if (Avx512BW.IsSupported && len >= 64)
        {
            var lut512 = tbl.MulLut512[scale];
            for (; i + 64 <= len; i += 64)
                Avx512BW.Shuffle(lut512, Vector512.LoadUnsafe(ref row, i)).StoreUnsafe(ref row, i);
        }
        if (Avx2.IsSupported && len - i >= 32)
        {
            var lut256 = tbl.MulLut256[scale];
            for (; i + 32 <= len; i += 32)
                Avx2.Shuffle(lut256, Vector256.LoadUnsafe(ref row, i)).StoreUnsafe(ref row, i);
        }
        if ((Ssse3.IsSupported || AdvSimd.Arm64.IsSupported) && len - i >= 16)
        {
            var lut128 = tbl.MulLut128[scale];
            for (; i + 16 <= len; i += 16)
                ShuffleBytes16(lut128, Vector128.LoadUnsafe(ref row, i)).StoreUnsafe(ref row, i);
        }
        if (i < len)
        {
            ref byte mulRow = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(tbl.MulMod), scale << 4);
            for (; i < len; i++)
                Unsafe.Add(ref row, i) = Unsafe.Add(ref mulRow, Unsafe.Add(ref row, i));
        }
    }

    /// <summary>
    /// Computes <c>dst[i] = (src[i] * scale) % p</c> for canonical byte vectors with <c>p &lt;= 15</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void RowCopyScaleModSmall(ref byte dst, ref byte src, int length, int scale, SmallModTable tbl)
    {
        nuint i = 0, len = (nuint)length;
        if (Avx512BW.IsSupported && len >= 64)
        {
            var lut512 = tbl.MulLut512[scale];
            for (; i + 64 <= len; i += 64)
                Avx512BW.Shuffle(lut512, Vector512.LoadUnsafe(ref src, i)).StoreUnsafe(ref dst, i);
        }
        if (Avx2.IsSupported && len - i >= 32)
        {
            var lut256 = tbl.MulLut256[scale];
            for (; i + 32 <= len; i += 32)
                Avx2.Shuffle(lut256, Vector256.LoadUnsafe(ref src, i)).StoreUnsafe(ref dst, i);
        }
        if ((Ssse3.IsSupported || AdvSimd.Arm64.IsSupported) && len - i >= 16)
        {
            var lut128 = tbl.MulLut128[scale];
            for (; i + 16 <= len; i += 16)
                ShuffleBytes16(lut128, Vector128.LoadUnsafe(ref src, i)).StoreUnsafe(ref dst, i);
        }
        if (i < len)
        {
            ref byte mulRow = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(tbl.MulMod), scale << 4);
            for (; i < len; i++)
                Unsafe.Add(ref dst, i) = Unsafe.Add(ref mulRow, Unsafe.Add(ref src, i));
        }
    }

    /// <summary>
    /// Packs 16 canonical nonnegative ints into a single <see cref="Vector128{T}"/> of <see cref="byte"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<byte> PackLeg16ToBytes(ref int src)
    {
        if (Avx512F.IsSupported)
            return Avx512F.ConvertToVector128Byte(Vector512.LoadUnsafe(ref src));
        if (Vector256.IsHardwareAccelerated)
        {
            var u16 = Vector256.Narrow(
                Vector256.LoadUnsafe(ref src).AsUInt32(),
                Vector256.LoadUnsafe(ref src, 8).AsUInt32());
            return Vector128.Narrow(u16.GetLower(), u16.GetUpper());
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var lo16 = Vector128.Narrow(
                Vector128.LoadUnsafe(ref src).AsUInt32(),
                Vector128.LoadUnsafe(ref src, 4).AsUInt32());
            var hi16 = Vector128.Narrow(
                Vector128.LoadUnsafe(ref src, 8).AsUInt32(),
                Vector128.LoadUnsafe(ref src, 12).AsUInt32());
            return Vector128.Narrow(lo16, hi16);
        }
        return Vector128.Create(
            (byte)Unsafe.Add(ref src, 0), (byte)Unsafe.Add(ref src, 1),
            (byte)Unsafe.Add(ref src, 2), (byte)Unsafe.Add(ref src, 3),
            (byte)Unsafe.Add(ref src, 4), (byte)Unsafe.Add(ref src, 5),
            (byte)Unsafe.Add(ref src, 6), (byte)Unsafe.Add(ref src, 7),
            (byte)Unsafe.Add(ref src, 8), (byte)Unsafe.Add(ref src, 9),
            (byte)Unsafe.Add(ref src, 10), (byte)Unsafe.Add(ref src, 11),
            (byte)Unsafe.Add(ref src, 12), (byte)Unsafe.Add(ref src, 13),
            (byte)Unsafe.Add(ref src, 14), (byte)Unsafe.Add(ref src, 15));
    }

    /// <summary>
    /// Converts canonical <see cref="int"/> array elements in <c>0..255</c> to <see cref="byte"/> using SIMD narrowing.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void NarrowCanonicalIntsToBytes(ReadOnlySpan<int> src, Span<byte> dst)
    {
        nuint i = 0, len = (nuint)src.Length;
        ref int sRef = ref MemoryMarshal.GetReference(src);
        ref byte dRef = ref MemoryMarshal.GetReference(dst);
        if (Avx512F.IsSupported)
        {
            for (; i + 16 <= len; i += 16)
                Avx512F.ConvertToVector128Byte(Vector512.LoadUnsafe(ref sRef, i)).StoreUnsafe(ref dRef, i);
        }
        else if (Vector256.IsHardwareAccelerated)
        {
            for (; i + 16 <= len; i += 16)
            {
                var u16 = Vector256.Narrow(
                    Vector256.LoadUnsafe(ref sRef, i).AsUInt32(),
                    Vector256.LoadUnsafe(ref sRef, i + 8).AsUInt32());
                Vector128.Narrow(u16.GetLower(), u16.GetUpper()).StoreUnsafe(ref dRef, i);
            }
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            for (; i + 16 <= len; i += 16)
            {
                var lo16 = Vector128.Narrow(
                    Vector128.LoadUnsafe(ref sRef, i).AsUInt32(),
                    Vector128.LoadUnsafe(ref sRef, i + 4).AsUInt32());
                var hi16 = Vector128.Narrow(
                    Vector128.LoadUnsafe(ref sRef, i + 8).AsUInt32(),
                    Vector128.LoadUnsafe(ref sRef, i + 12).AsUInt32());
                Vector128.Narrow(lo16, hi16).StoreUnsafe(ref dRef, i);
            }
        }
        for (; i < len; i++)
            Unsafe.Add(ref dRef, i) = (byte)Unsafe.Add(ref sRef, i);
    }

    /// <summary>Returns <see langword="true"/> iff all 16 consecutive ints at <paramref name="src"/> lie in <c>[0, limit - 1]</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool AllCanonical16(ref int src, int limit)
    {
        uint uLimit = (uint)limit;
        ref uint uSrc = ref Unsafe.As<int, uint>(ref src);
        if (Vector512.IsHardwareAccelerated)
            return !Vector512.GreaterThanOrEqualAny(Vector512.LoadUnsafe(ref uSrc), Vector512.Create(uLimit));
        if (Vector256.IsHardwareAccelerated)
        {
            var m = Vector256.Max(Vector256.LoadUnsafe(ref uSrc), Vector256.LoadUnsafe(ref uSrc, 8));
            return !Vector256.GreaterThanOrEqualAny(m, Vector256.Create(uLimit));
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var m0 = Vector128.Max(Vector128.LoadUnsafe(ref uSrc), Vector128.LoadUnsafe(ref uSrc, 4));
            var m1 = Vector128.Max(Vector128.LoadUnsafe(ref uSrc, 8), Vector128.LoadUnsafe(ref uSrc, 12));
            return !Vector128.GreaterThanOrEqualAny(Vector128.Max(m0, m1), Vector128.Create(uLimit));
        }
        for (int i = 0; i < 16; i++)
            if (Unsafe.Add(ref uSrc, i) >= uLimit)
                return false;
        return true;
    }

    /// <summary>Returns a 16-bit mask with bit <c>i</c> set iff lane <c>i</c> of <paramref name="v"/> is nonzero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static uint NonZeroMaskBytes16(Vector128<byte> v)
    {
        if (Vector128.IsHardwareAccelerated)
            return (~Vector128.Equals(v, Vector128<byte>.Zero).ExtractMostSignificantBits()) & 0xFFFFu;
        uint mask = 0;
        for (int i = 0; i < 16; i++)
            if (v.GetElement(i) != 0)
                mask |= 1u << i;
        return mask;
    }

    /// <summary>Returns a 64-bit mask with bit <c>i</c> set iff byte <c>i</c> of <paramref name="row"/> is nonzero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ulong NonZeroMaskBytes64(ref byte row)
    {
        if (Vector512.IsHardwareAccelerated)
            return ~Vector512.Equals(Vector512.LoadUnsafe(ref row), Vector512<byte>.Zero).ExtractMostSignificantBits();
        if (Vector256.IsHardwareAccelerated)
        {
            ulong lo = Vector256.Equals(Vector256.LoadUnsafe(ref row), Vector256<byte>.Zero).ExtractMostSignificantBits();
            ulong hi = Vector256.Equals(Vector256.LoadUnsafe(ref row, 32), Vector256<byte>.Zero).ExtractMostSignificantBits();
            return ~(lo | (hi << 32));
        }
        if (Vector128.IsHardwareAccelerated)
        {
            ulong m0 = Vector128.Equals(Vector128.LoadUnsafe(ref row), Vector128<byte>.Zero).ExtractMostSignificantBits();
            ulong m1 = Vector128.Equals(Vector128.LoadUnsafe(ref row, 16), Vector128<byte>.Zero).ExtractMostSignificantBits();
            ulong m2 = Vector128.Equals(Vector128.LoadUnsafe(ref row, 32), Vector128<byte>.Zero).ExtractMostSignificantBits();
            ulong m3 = Vector128.Equals(Vector128.LoadUnsafe(ref row, 48), Vector128<byte>.Zero).ExtractMostSignificantBits();
            return ~(m0 | (m1 << 16) | (m2 << 32) | (m3 << 48));
        }
        ulong mask = 0;
        for (int i = 0; i < 64; i++)
            if (Unsafe.Add(ref row, i) != 0)
                mask |= 1UL << i;
        return mask;
    }

    /// <summary>Extracts byte <paramref name="index"/> (in 0..15) from <paramref name="v"/> without spilling to memory.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int GetByteElement16(Vector128<byte> v, int index)
    {
        if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
            return ShuffleBytes16(v, Vector128.CreateScalar((uint)index).AsByte()).ToScalar();
        return v.GetElement(index);
    }

    /// <summary>
    /// Narrows 16 canonical <see cref="ushort"/> lanes (each in <c>0..127</c>) to a single <see cref="Vector128{T}"/> of <see cref="byte"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<byte> NarrowUInt16ToBytes16(Vector256<ushort> v)
    {
        if (Avx512BW.VL.IsSupported)
            return Avx512BW.VL.ConvertToVector128Byte(v);
        if (Sse2.IsSupported)
            return Sse2.PackUnsignedSaturate(v.GetLower().AsInt16(), v.GetUpper().AsInt16());
        return Vector128.Narrow(v.GetLower(), v.GetUpper());
    }

    /// <summary>
    /// Packs 16 canonical byte lanes (each in <c>0..15</c>) into 16 4-bit nibbles inside one <see cref="ulong"/>:
    /// <c>sum_{i=0..15} v[i] &lt;&lt; (4 * i)</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ulong PackNibbles16(Vector128<byte> v)
    {
        if (Ssse3.IsSupported)
        {
            var pairs = Ssse3.MultiplyAddAdjacent(
                v,
                Vector128.Create((sbyte)1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16, 1, 16));
            return Sse2.PackUnsignedSaturate(pairs, pairs).AsUInt64().ToScalar();
        }
        if (AdvSimd.Arm64.IsSupported)
        {
            var even = AdvSimd.Arm64.UnzipEven(v, v);
            var odd = AdvSimd.Arm64.UnzipOdd(v, v);
            return (even | AdvSimd.ShiftLeftLogical(odd, 4)).AsUInt64().ToScalar();
        }
        ulong packed = 0;
        for (int i = 0; i < 16; i++)
            packed |= (ulong)v.GetElement(i) << (i << 2);
        return packed;
    }

    /// <summary>
    /// Computes elementwise <c>(a[i] * b[i]) % p</c> for 16 canonical byte lanes (<c>0 &lt;= a[i], b[i] &lt; p &lt;= 15</c>).
    /// Uses exact ceiling magic multiply <c>q = (prod * ceil(65536/p)) &gt;&gt; 16</c> with zero correction branch.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<byte> MultiplyBytes16ModSmall(Vector128<byte> a, Vector128<byte> b, SmallModTable tbl)
    {
        if (Avx2.IsSupported)
        {
            var prod = Avx2.ConvertToVector256Int16(a).AsUInt16() * Avx2.ConvertToVector256Int16(b).AsUInt16();
            var rem = prod - Avx2.MultiplyHigh(prod, tbl.MagicExact256) * tbl.ModUShort256;
            if (Avx512BW.VL.IsSupported)
                return Avx512BW.VL.ConvertToVector128Byte(rem);
            return Sse2.PackUnsignedSaturate(rem.GetLower().AsInt16(), rem.GetUpper().AsInt16());
        }
        if (AdvSimd.Arm64.IsSupported)
        {
            var lo = AdvSimd.MultiplyWideningLower(a.GetLower(), b.GetLower());
            var hi = AdvSimd.MultiplyWideningUpper(a, b);
            var rLo = lo - MultiplyHighUInt16(lo, tbl.MagicExact128) * tbl.ModUShort128;
            var rHi = hi - MultiplyHighUInt16(hi, tbl.MagicExact128) * tbl.ModUShort128;
            return AdvSimd.ExtractNarrowingUpper(
                AdvSimd.ExtractNarrowingLower(rLo), rHi);
        }
        if (Sse2.IsSupported)
        {
            var (aLo, aHi) = Vector128.Widen(a);
            var (bLo, bHi) = Vector128.Widen(b);
            var pLo = aLo * bLo;
            var pHi = aHi * bHi;
            var rLo = pLo - Sse2.MultiplyHigh(pLo, tbl.MagicExact128) * tbl.ModUShort128;
            var rHi = pHi - Sse2.MultiplyHigh(pHi, tbl.MagicExact128) * tbl.ModUShort128;
            return Sse2.PackUnsignedSaturate(rLo.AsInt16(), rHi.AsInt16());
        }
        ref byte mulMod = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
        return Vector128.Create(
            Unsafe.Add(ref mulMod, (a.GetElement(0) << 4) | b.GetElement(0)),
            Unsafe.Add(ref mulMod, (a.GetElement(1) << 4) | b.GetElement(1)),
            Unsafe.Add(ref mulMod, (a.GetElement(2) << 4) | b.GetElement(2)),
            Unsafe.Add(ref mulMod, (a.GetElement(3) << 4) | b.GetElement(3)),
            Unsafe.Add(ref mulMod, (a.GetElement(4) << 4) | b.GetElement(4)),
            Unsafe.Add(ref mulMod, (a.GetElement(5) << 4) | b.GetElement(5)),
            Unsafe.Add(ref mulMod, (a.GetElement(6) << 4) | b.GetElement(6)),
            Unsafe.Add(ref mulMod, (a.GetElement(7) << 4) | b.GetElement(7)),
            Unsafe.Add(ref mulMod, (a.GetElement(8) << 4) | b.GetElement(8)),
            Unsafe.Add(ref mulMod, (a.GetElement(9) << 4) | b.GetElement(9)),
            Unsafe.Add(ref mulMod, (a.GetElement(10) << 4) | b.GetElement(10)),
            Unsafe.Add(ref mulMod, (a.GetElement(11) << 4) | b.GetElement(11)),
            Unsafe.Add(ref mulMod, (a.GetElement(12) << 4) | b.GetElement(12)),
            Unsafe.Add(ref mulMod, (a.GetElement(13) << 4) | b.GetElement(13)),
            Unsafe.Add(ref mulMod, (a.GetElement(14) << 4) | b.GetElement(14)),
            Unsafe.Add(ref mulMod, (a.GetElement(15) << 4) | b.GetElement(15)));
    }

    /// <summary>
    /// Inserts a 16-byte canonical column vector into a pivot-indexed <c>16 x 16</c> byte echelon basis over <c>F_p</c> (<c>p &lt;= 15</c>).
    /// Overload taking loop-invariant hoisted table references to eliminate per-iteration pointer reloads.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool TryInsertColumn16ModSmall(
        Vector128<byte> col,
        ref byte basisRef,
        ref uint basisMask,
        Vector128<byte> mod128,
        ref Vector128<byte> mulLutRef,
        ref Vector128<byte> negMulLutRef,
        ref byte invRef,
        bool skipStoreOnLast,
        int currentRank,
        int targetRank)
    {
        uint nz = NonZeroMaskBytes16(col);
        if (nz == 0)
            return false;
        while (true)
        {
            int piv = BitOperations.TrailingZeroCount(nz);
            uint bit = 1u << piv;
            if ((basisMask & bit) == 0)
            {
                basisMask |= bit;
                if (!skipStoreOnLast || currentRank + 1 < targetRank)
                {
                    int val = GetByteElement16(col, piv);
                    int inv = Unsafe.Add(ref invRef, val);
                    if (inv != 1)
                        col = ShuffleBytes16(Unsafe.Add(ref mulLutRef, inv), col);
                    col.StoreUnsafe(ref basisRef, (nuint)(piv << 4));
                }
                return true;
            }
            int v = GetByteElement16(col, piv);
            var prod = ShuffleBytes16(Unsafe.Add(ref negMulLutRef, v), Vector128.LoadUnsafe(ref basisRef, (nuint)(piv << 4)));
            var sum = col + prod;
            col = Vector128.Min(sum, sum - mod128);
            nz = NonZeroMaskBytes16(col);
            if (nz == 0)
                return false;
        }
    }

    /// <summary>
    /// Inserts a 16-byte canonical column vector into a pivot-indexed <c>16 x 16</c> byte echelon basis over <c>F_p</c> (<c>p &lt;= 15</c>).
    /// Returns <see langword="true"/> iff the column increased the rank.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool TryInsertColumn16ModSmall(
        Vector128<byte> col,
        ref byte basisRef,
        ref uint basisMask,
        SmallModTable tbl,
        bool skipStoreOnLast,
        int currentRank,
        int targetRank) =>
        TryInsertColumn16ModSmall(
            col,
            ref basisRef,
            ref basisMask,
            tbl.Mod128,
            ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128),
            ref MemoryMarshal.GetArrayDataReference(tbl.NegMulLut128),
            ref MemoryMarshal.GetArrayDataReference(tbl.Inv),
            skipStoreOnLast,
            currentRank,
            targetRank);

    /// <summary>
    /// Scalar fallback for inserting a 16-byte canonical column into a pivot-indexed <c>16 x 16</c> byte echelon basis (<c>p &lt;= 15</c>).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool TryInsertColumn16ModSmallScalar(
        ref byte colRef,
        uint nz,
        ref byte basisRef,
        ref uint basisMask,
        SmallModTable tbl,
        bool skipStoreOnLast,
        int currentRank,
        int targetRank)
    {
        if (nz == 0)
            return false;
        ref byte modPRef = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
        ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
        ref byte negRef = ref MemoryMarshal.GetArrayDataReference(tbl.Neg);
        ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
        while (nz != 0)
        {
            int piv = BitOperations.TrailingZeroCount(nz);
            uint bit = 1u << piv;
            ref byte bRow = ref Unsafe.Add(ref basisRef, piv << 4);
            if ((basisMask & bit) == 0)
            {
                basisMask |= bit;
                if (!skipStoreOnLast || currentRank + 1 < targetRank)
                {
                    int scale = Unsafe.Add(ref invRef, Unsafe.Add(ref colRef, piv));
                    ref byte mulRow = ref Unsafe.Add(ref mulModRef, scale << 4);
                    Unsafe.Add(ref bRow, piv) = 1;
                    for (int j = piv + 1; j < 16; j++)
                        Unsafe.Add(ref bRow, j) = Unsafe.Add(ref mulRow, Unsafe.Add(ref colRef, j));
                }
                return true;
            }
            int mult = Unsafe.Add(ref negRef, Unsafe.Add(ref colRef, piv));
            Unsafe.Add(ref colRef, piv) = 0;
            nz &= nz - 1;
            for (int j = piv + 1; j < 16; j++)
            {
                byte bv = Unsafe.Add(ref bRow, j);
                if (bv == 0)
                    continue;
                byte nv = Unsafe.Add(ref modPRef, Unsafe.Add(ref colRef, j) + mult * bv);
                Unsafe.Add(ref colRef, j) = nv;
                if (nv != 0)
                    nz |= 1u << j;
                else
                    nz &= ~(1u << j);
            }
        }
        return false;
    }

    /// <summary>
    /// Computes <c>x % p</c> without division for nonnegative <c>0 &lt;= x &lt;= 18_000_000</c> and <c>2 &lt;= p &lt;= 15</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int ModSmallPositive(int x, SmallModTable tbl)
    {
        if ((uint)x < 256u)
            return Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(tbl.ModP), x);
        int q = (int)(((ulong)(uint)x * tbl.MagicUInt32) >> 32);
        return x - q * tbl.P;
    }

    /// <summary>Returns the number of nonzero bytes in a 256-byte span using wide SIMD.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int CountNonZeroBytes256(ReadOnlySpan<byte> row)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var z = Vector512<byte>.Zero;
            return BitOperations.PopCount(~Vector512.Equals(Vector512.Create<byte>(row), z).ExtractMostSignificantBits())
                + BitOperations.PopCount(~Vector512.Equals(Vector512.Create<byte>(row[64..]), z).ExtractMostSignificantBits())
                + BitOperations.PopCount(~Vector512.Equals(Vector512.Create<byte>(row[128..]), z).ExtractMostSignificantBits())
                + BitOperations.PopCount(~Vector512.Equals(Vector512.Create<byte>(row[192..]), z).ExtractMostSignificantBits());
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var z = Vector256<byte>.Zero;
            int cnt = 0;
            for (int o = 0; o < 256; o += 32)
                cnt += BitOperations.PopCount(~Vector256.Equals(Vector256.Create<byte>(row[o..]), z).ExtractMostSignificantBits());
            return cnt;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var z = Vector128<byte>.Zero;
            int cnt = 0;
            for (int o = 0; o < 256; o += 16)
                cnt += BitOperations.PopCount((~Vector128.Equals(Vector128.Create<byte>(row[o..]), z).ExtractMostSignificantBits()) & 0xFFFFu);
            return cnt;
        }
        int total = 0;
        for (int i = 0; i < 256; i++)
            if (row[i] != 0)
                total++;
        return total;
    }

    /// <summary>Copies <paramref name="src"/> into <paramref name="dst"/> while bitwise-ORing each element with <paramref name="mask"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void BitwiseOrInt32(ReadOnlySpan<int> src, int mask, Span<int> dst)
    {
        int len = src.Length;
        if (len >= 4)
        {
            BitwiseOrInt32Wide(src, mask, dst);
            return;
        }
        for (int i = 0; i < len; i++)
            dst[i] = src[i] | mask;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void BitwiseOrInt32Wide(ReadOnlySpan<int> src, int mask, Span<int> dst)
    {
        int len = src.Length;
        int i = 0;
        if (Vector512.IsHardwareAccelerated && len >= 16)
        {
            var vMask = Vector512.Create(mask);
            for (; i + 16 <= len; i += 16)
                (Vector512.Create<int>(src[i..]) | vMask).CopyTo(dst[i..]);
        }
        if (Vector256.IsHardwareAccelerated && i + 8 <= len)
        {
            var vMask = Vector256.Create(mask);
            for (; i + 8 <= len; i += 8)
                (Vector256.Create<int>(src[i..]) | vMask).CopyTo(dst[i..]);
        }
        if (Vector128.IsHardwareAccelerated && i + 4 <= len)
        {
            var vMask = Vector128.Create(mask);
            for (; i + 4 <= len; i += 4)
                (Vector128.Create<int>(src[i..]) | vMask).CopyTo(dst[i..]);
        }
        for (; i < len; i++)
            dst[i] = src[i] | mask;
    }

    /// <summary>Returns the number of nonzero bytes in a 256-byte row using wide SIMD.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int CountNonZeroBytes256(ref byte row)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var z = Vector512<byte>.Zero;
            return BitOperations.PopCount(~Vector512.Equals(Vector512.LoadUnsafe(ref row), z).ExtractMostSignificantBits())
                + BitOperations.PopCount(~Vector512.Equals(Vector512.LoadUnsafe(ref row, 64), z).ExtractMostSignificantBits())
                + BitOperations.PopCount(~Vector512.Equals(Vector512.LoadUnsafe(ref row, 128), z).ExtractMostSignificantBits())
                + BitOperations.PopCount(~Vector512.Equals(Vector512.LoadUnsafe(ref row, 192), z).ExtractMostSignificantBits());
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var z = Vector256<byte>.Zero;
            int cnt = 0;
            for (nuint o = 0; o < 256; o += 32)
                cnt += BitOperations.PopCount(~Vector256.Equals(Vector256.LoadUnsafe(ref row, o), z).ExtractMostSignificantBits());
            return cnt;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var z = Vector128<byte>.Zero;
            int cnt = 0;
            for (nuint o = 0; o < 256; o += 16)
                cnt += BitOperations.PopCount((~Vector128.Equals(Vector128.LoadUnsafe(ref row, o), z).ExtractMostSignificantBits()) & 0xFFFFu);
            return cnt;
        }
        int total = 0;
        for (int i = 0; i < 256; i++)
            if (Unsafe.Add(ref row, i) != 0)
                total++;
        return total;
    }

    /// <summary>Returns <see langword="true"/> iff all 256 bytes at <paramref name="row"/> are zero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool IsZeroBytes256(ref byte row)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var orAll = Vector512.LoadUnsafe(ref row) | Vector512.LoadUnsafe(ref row, 64)
                | Vector512.LoadUnsafe(ref row, 128) | Vector512.LoadUnsafe(ref row, 192);
            return Vector512.EqualsAll(orAll, Vector512<byte>.Zero);
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var or0 = Vector256.LoadUnsafe(ref row) | Vector256.LoadUnsafe(ref row, 32)
                | Vector256.LoadUnsafe(ref row, 64) | Vector256.LoadUnsafe(ref row, 96);
            var or1 = Vector256.LoadUnsafe(ref row, 128) | Vector256.LoadUnsafe(ref row, 160)
                | Vector256.LoadUnsafe(ref row, 192) | Vector256.LoadUnsafe(ref row, 224);
            return Vector256.EqualsAll(or0 | or1, Vector256<byte>.Zero);
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var acc = Vector128<byte>.Zero;
            for (nuint o = 0; o < 256; o += 16)
                acc |= Vector128.LoadUnsafe(ref row, o);
            return Vector128.EqualsAll(acc, Vector128<byte>.Zero);
        }
        for (int i = 0; i < 256; i++)
            if (Unsafe.Add(ref row, i) != 0)
                return false;
        return true;
    }

    /// <summary>Returns the index of the first nonzero byte in a 256-byte row, or <c>-1</c> if all zero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int FirstNonZeroByte256(ref byte row)
    {
        if (Vector512.IsHardwareAccelerated)
        {
            var z = Vector512<byte>.Zero;
            for (nuint o = 0; o < 256; o += 64)
            {
                ulong nz = ~Vector512.Equals(Vector512.LoadUnsafe(ref row, o), z).ExtractMostSignificantBits();
                if (nz != 0)
                    return (int)o + BitOperations.TrailingZeroCount(nz);
            }
            return -1;
        }
        if (Vector256.IsHardwareAccelerated)
        {
            var z = Vector256<byte>.Zero;
            for (nuint o = 0; o < 256; o += 32)
            {
                uint nz = ~Vector256.Equals(Vector256.LoadUnsafe(ref row, o), z).ExtractMostSignificantBits();
                if (nz != 0)
                    return (int)o + BitOperations.TrailingZeroCount(nz);
            }
            return -1;
        }
        if (Vector128.IsHardwareAccelerated)
        {
            var z = Vector128<byte>.Zero;
            for (nuint o = 0; o < 256; o += 16)
            {
                uint nz = (~Vector128.Equals(Vector128.LoadUnsafe(ref row, o), z).ExtractMostSignificantBits()) & 0xFFFFu;
                if (nz != 0)
                    return (int)o + BitOperations.TrailingZeroCount(nz);
            }
            return -1;
        }
        for (int i = 0; i < 256; i++)
            if (Unsafe.Add(ref row, i) != 0)
                return i;
        return -1;
    }
}

/// <summary>Fixed-size inline buffer of 16 elements (avoids stackalloc GS security cookies and dynamic frame probes).</summary>
[InlineArray(16)]
internal struct InlineBuf16<T>
{
    private T _e0;
}

/// <summary>Fixed-size inline buffer of 48 elements.</summary>
[InlineArray(48)]
internal struct InlineBuf48<T>
{
    private T _e0;
}

/// <summary>Fixed-size inline buffer of 64 elements.</summary>
[InlineArray(64)]
internal struct InlineBuf64<T>
{
    private T _e0;
}

/// <summary>Fixed-size inline buffer of 256 elements.</summary>
[InlineArray(256)]
internal struct InlineBuf256<T>
{
    private T _e0;
}
