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
        internal readonly byte[] Inv;
        internal readonly byte[] Neg;
        internal readonly byte[] ModP;
        internal readonly byte[] MulMod;
        internal readonly int[] InvInt;
        internal readonly Vector128<byte> Mod128;
        internal readonly Vector256<byte> Mod256;
        internal readonly Vector512<byte> Mod512;
        internal readonly Vector128<byte>[] MulLut128;
        internal readonly Vector256<byte>[] MulLut256;
        internal readonly Vector512<byte>[] MulLut512;

        internal SmallModTable(int p)
        {
            P = p;
            MagicUInt16 = (ushort)(65536 / p);
            Inv = new byte[16];
            InvInt = new int[p];
            Neg = new byte[16];
            ModP = new byte[256];
            MulMod = new byte[256];
            for (int v = 1; v < p; v++)
            {
                int inv = TryReciprocal(v, p);
                Inv[v] = (byte)inv;
                InvInt[v] = inv;
                Neg[v] = (byte)(p - v);
            }
            for (int u = 0; u < 256; u++)
                ModP[u] = (byte)(u % p);
            for (int a = 0; a < 16; a++)
                for (int b = 0; b < 16; b++)
                    MulMod[(a << 4) | b] = (byte)((a * b) % p);

            Mod128 = Vector128.Create((byte)p);
            Mod256 = Vector256.Create((byte)p);
            Mod512 = Vector512.Create((byte)p);

            MulLut128 = new Vector128<byte>[16];
            MulLut256 = new Vector256<byte>[16];
            MulLut512 = new Vector512<byte>[16];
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
}
