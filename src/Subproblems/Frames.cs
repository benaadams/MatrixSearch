using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static readonly int[] IdentityFrame48Data = BuildIdentityFrame48Data();
        private static readonly int[] Identity4x4Data = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

        private static int[] BuildIdentityFrame48Data()
        {
            int[] f = new int[48];
            for (int a = 0; a < 3; a++)
                for (int i = 0; i < 4; i++)
                    f[16 * a + 5 * i] = 1;
            return f;
        }

        internal static int[] IdentityFrame48() => (int[])IdentityFrame48Data.Clone();

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static bool IsIdentityFrame48(int[]? frame)
        {
            if (frame is not { Length: 48 })
                return true;
            ref int fRef = ref MemoryMarshal.GetArrayDataReference(frame);
            ref int idRef = ref MemoryMarshal.GetArrayDataReference(IdentityFrame48Data);
            if (Vector512.IsHardwareAccelerated)
            {
                return Vector512.EqualsAll(Vector512.LoadUnsafe(ref fRef), Vector512.LoadUnsafe(ref idRef)) &&
                    Vector512.EqualsAll(Vector512.LoadUnsafe(ref fRef, 16), Vector512.LoadUnsafe(ref idRef, 16)) &&
                    Vector512.EqualsAll(Vector512.LoadUnsafe(ref fRef, 32), Vector512.LoadUnsafe(ref idRef, 32));
            }
            if (Vector256.IsHardwareAccelerated)
            {
                for (nuint i = 0; i < 48; i += 8)
                    if (!Vector256.EqualsAll(Vector256.LoadUnsafe(ref fRef, i), Vector256.LoadUnsafe(ref idRef, i)))
                        return false;
                return true;
            }
            if (Vector128.IsHardwareAccelerated)
            {
                for (nuint i = 0; i < 48; i += 4)
                    if (!Vector128.EqualsAll(Vector128.LoadUnsafe(ref fRef, i), Vector128.LoadUnsafe(ref idRef, i)))
                        return false;
                return true;
            }
            for (int i = 0; i < 48; i++)
                if (Unsafe.Add(ref fRef, i) != Unsafe.Add(ref idRef, i))
                    return false;
            return true;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static bool IsIdentity4x4(ref int matRef)
        {
            ref int idRef = ref MemoryMarshal.GetArrayDataReference(Identity4x4Data);
            if (Vector512.IsHardwareAccelerated)
                return Vector512.EqualsAll(Vector512.LoadUnsafe(ref matRef), Vector512.LoadUnsafe(ref idRef));
            if (Vector256.IsHardwareAccelerated)
                return Vector256.EqualsAll(Vector256.LoadUnsafe(ref matRef), Vector256.LoadUnsafe(ref idRef)) &&
                    Vector256.EqualsAll(Vector256.LoadUnsafe(ref matRef, 8), Vector256.LoadUnsafe(ref idRef, 8));
            if (Vector128.IsHardwareAccelerated)
                return Vector128.EqualsAll(Vector128.LoadUnsafe(ref matRef), Vector128.LoadUnsafe(ref idRef)) &&
                    Vector128.EqualsAll(Vector128.LoadUnsafe(ref matRef, 4), Vector128.LoadUnsafe(ref idRef, 4)) &&
                    Vector128.EqualsAll(Vector128.LoadUnsafe(ref matRef, 8), Vector128.LoadUnsafe(ref idRef, 8)) &&
                    Vector128.EqualsAll(Vector128.LoadUnsafe(ref matRef, 12), Vector128.LoadUnsafe(ref idRef, 12));
            for (int i = 0; i < 16; i++)
                if (Unsafe.Add(ref matRef, i) != Unsafe.Add(ref idRef, i))
                    return false;
            return true;
        }

        [SkipLocalsInit]
        private static bool TryInvert4x4Mod(ReadOnlySpan<int> mat, Span<int> invOut, int p)
        {
            if (IsIdentity4x4(ref MemoryMarshal.GetReference(mat)))
            {
                Identity4x4Data.AsSpan().CopyTo(invOut);
                return true;
            }
            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
                ref byte negRef = ref MemoryMarshal.GetArrayDataReference(tbl.Neg);
                ref byte modPRef = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);
                ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
                Span<byte> augB = stackalloc byte[32];
                augB.Clear();
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        int v = mat[4 * i + j];
                        augB[8 * i + j] = (byte)((uint)v < (uint)p ? v : Mod(v, p));
                    }
                    augB[8 * i + 4 + i] = 1;
                }
                for (int col = 0; col < 4; col++)
                {
                    int piv = col;
                    while (piv < 4 && augB[8 * piv + col] == 0)
                        piv++;
                    if (piv == 4)
                        return false;
                    if (piv != col)
                        for (int j = col; j < 8; j++)
                            (augB[8 * col + j], augB[8 * piv + j]) = (augB[8 * piv + j], augB[8 * col + j]);
                    int scale = Unsafe.Add(ref invRef, augB[8 * col + col]);
                    if (scale != 1)
                    {
                        ref byte mulRow = ref Unsafe.Add(ref mulModRef, scale << 4);
                        for (int j = col; j < 8; j++)
                            augB[8 * col + j] = Unsafe.Add(ref mulRow, augB[8 * col + j]);
                    }
                    for (int i = 0; i < 4; i++)
                    {
                        if (i == col || augB[8 * i + col] == 0)
                            continue;
                        int mult = Unsafe.Add(ref negRef, augB[8 * i + col]);
                        for (int j = col; j < 8; j++)
                            augB[8 * i + j] = Unsafe.Add(ref modPRef, augB[8 * i + j] + mult * augB[8 * col + j]);
                    }
                }
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                        invOut[4 * i + j] = augB[8 * i + 4 + j];
                return true;
            }

            Span<int> aug = stackalloc int[32];
            aug.Clear();
            for (int i = 0; i < 4; i++)
            {
                for (int j = 0; j < 4; j++)
                    aug[8 * i + j] = Mod(mat[4 * i + j], p);
                aug[8 * i + 4 + i] = 1;
            }
            for (int col = 0; col < 4; col++)
            {
                int piv = col;
                while (piv < 4 && aug[8 * piv + col] == 0)
                    piv++;
                if (piv == 4)
                    return false;
                if (piv != col)
                    for (int j = col; j < 8; j++)
                        (aug[8 * col + j], aug[8 * piv + j]) = (aug[8 * piv + j], aug[8 * col + j]);
                int inv = Reciprocal(aug[8 * col + col], p);
                for (int j = col; j < 8; j++)
                    aug[8 * col + j] = (int)((long)aug[8 * col + j] * inv % p);
                for (int i = 0; i < 4; i++)
                {
                    if (i == col || aug[8 * i + col] == 0)
                        continue;
                    int f = aug[8 * i + col];
                    for (int j = col; j < 8; j++)
                        aug[8 * i + j] = Mod(aug[8 * i + j] - (int)((long)f * aug[8 * col + j] % p), p);
                }
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    invOut[4 * i + j] = aug[8 * i + 4 + j];
            return true;
        }

        private static void Invert4x4Mod(ReadOnlySpan<int> mat, Span<int> invOut, int p)
        {
            if (!TryInvert4x4Mod(mat, invOut, p))
                Identity4x4Data.AsSpan().CopyTo(invOut);
        }

        // Invert the three 4x4 inverse-basis blocks H_a = M_a^{-1} back to M_a = H_a^{-1} (mod p)
        // so RestoreOriginalFrame(origX, forward48, p, ...) evaluates the lane's sheared working frame.
        internal static int[]? InvertFrame48(int[]? basisInv48, int p)
        {
            if (basisInv48 is not { Length: Width } || IsIdentityFrame48(basisInv48))
                return null;
            var hInverse = ReducedCoordinates(basisInv48, p, stackalloc int[Width]);
            int[] forward = new int[Width];
            for (int a = 0; a < 3; a++)
            {
                if (!TryInvert4x4Mod(hInverse.Slice(16 * a, 16), forward.AsSpan(16 * a, 16), p))
                    return null;
            }
            return IsIdentityFrame48(forward) ? null : forward;
        }

        // Map sheared factors y back to original unsheared coordinates via
        // L_a^{orig} = H_a * L_a * H_{(a+1)%3}^{-1}, where H_a = M_a^{-1} is stored in basisInv48.
        internal static int[] UnapplyBasisFrame(ReadOnlySpan<int> y, int[] basisInv48, int p)
        {
            int[] orig = new int[y.Length];
            if (IsIdentityFrame48(basisInv48))
                ReducedCoordinates(y, p, orig).CopyTo(orig);
            else
                RestoreOriginalFrame(y, basisInv48, p, orig);
            return orig;
        }

        [SkipLocalsInit]
        private static void RestoreOriginalFrame(ReadOnlySpan<int> y, int[] basisInv48, int p, Span<int> orig)
        {
            // Reduce before multiplying so signed representatives cannot overflow
            // the four-term sums. Each matrix is consumed before writing output,
            // so signed inputs can safely alias orig as scratch.
            y = ReducedCoordinates(y, p, orig);
            var hInverse = ReducedCoordinates(basisInv48, p, stackalloc int[Width]);
            Span<int> hForward = stackalloc int[48];
            for (int a = 0; a < 3; a++)
                Invert4x4Mod(hInverse.Slice(16 * a, 16), hForward.Slice(16 * a, 16), p);
            TransformFrameCanonical(y, hInverse, hForward, p, orig);
        }

        // Applies L_a' = left48[a] * L_a * right48[(a+1)%3] (mod p) for canonical inputs in [0, p - 1].
        // Safe when src aliases dst (each 4x4 matrix is fully read before its 16 outputs are written).
        [SkipLocalsInit]
        private static void TransformFrameCanonical(ReadOnlySpan<int> src, ReadOnlySpan<int> left48,
            ReadOnlySpan<int> right48, int p, Span<int> dst)
        {
            ArgumentOutOfRangeException.ThrowIfNotEqual(src.Length % Width, 0, nameof(src));
            ArgumentOutOfRangeException.ThrowIfLessThan(dst.Length, src.Length, nameof(dst));
            ArgumentOutOfRangeException.ThrowIfLessThan(left48.Length, Width, nameof(left48));
            ArgumentOutOfRangeException.ThrowIfLessThan(right48.Length, Width, nameof(right48));
            int len = src.Length;
            ref int srcRef = ref MemoryMarshal.GetReference(src);
            ref int dstRef = ref MemoryMarshal.GetReference(dst);
            ref int leftRef = ref MemoryMarshal.GetReference(left48);
            ref int rightRef = ref MemoryMarshal.GetReference(right48);

            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                Span<int> tmpSmall = !Vector128.IsHardwareAccelerated ? stackalloc int[16] : default;
                for (int a = 0; a < 3; a++)
                {
                    ref int lMat = ref Unsafe.Add(ref leftRef, a << 4);
                    ref int rMat = ref Unsafe.Add(ref rightRef, ((a + 1) % 3) << 4);
                    bool lId = IsIdentity4x4(ref lMat);
                    bool rId = IsIdentity4x4(ref rMat);
                    int aOff = a << 4;

                    if (lId && rId)
                    {
                        if (!Unsafe.AreSame(ref srcRef, ref dstRef))
                        {
                            for (int t = 0; t < len; t += Width)
                                CopyLeg16(ref Unsafe.Add(ref srcRef, t + aOff), ref Unsafe.Add(ref dstRef, t + aOff));
                        }
                        continue;
                    }

                    if (Avx2.IsSupported)
                    {
                        BuildLeftCols256(ref lMat, out var l0, out var l1, out var l2, out var l3);
                        BuildRightRows256(ref rMat, out var r0, out var r1, out var r2, out var r3);
                        var magic = tbl.MagicExact256;
                        var mod = tbl.ModUShort256;

                        if (!lId && !rId)
                        {
                            for (int t = 0; t < len; t += Width)
                            {
                                int off = t + aOff;
                                var v = PrimeFieldSimd.LoadLegUInt16(ref Unsafe.Add(ref srcRef, off));
                                v = MulLeft4x4ModSmall256(l0, l1, l2, l3, v, magic, mod);
                                v = MulRight4x4ModSmall256(v, r0, r1, r2, r3, magic, mod);
                                StoreLegUInt16ToInt32(v, ref Unsafe.Add(ref dstRef, off));
                            }
                        }
                        else if (!lId)
                        {
                            for (int t = 0; t < len; t += Width)
                            {
                                int off = t + aOff;
                                var v = PrimeFieldSimd.LoadLegUInt16(ref Unsafe.Add(ref srcRef, off));
                                v = MulLeft4x4ModSmall256(l0, l1, l2, l3, v, magic, mod);
                                StoreLegUInt16ToInt32(v, ref Unsafe.Add(ref dstRef, off));
                            }
                        }
                        else
                        {
                            for (int t = 0; t < len; t += Width)
                            {
                                int off = t + aOff;
                                var v = PrimeFieldSimd.LoadLegUInt16(ref Unsafe.Add(ref srcRef, off));
                                v = MulRight4x4ModSmall256(v, r0, r1, r2, r3, magic, mod);
                                StoreLegUInt16ToInt32(v, ref Unsafe.Add(ref dstRef, off));
                            }
                        }
                        continue;
                    }

                    if (Vector128.IsHardwareAccelerated)
                    {
                        var magic = tbl.MagicExact128;
                        var mod = tbl.ModUShort128;
                        BuildLeftCols128(ref lMat, out var l0Lo, out var l0Hi, out var l1Lo, out var l1Hi,
                            out var l2Lo, out var l2Hi, out var l3Lo, out var l3Hi);
                        BuildRightRows128(ref rMat, out var r0, out var r1, out var r2, out var r3);
                        for (int t = 0; t < len; t += Width)
                        {
                            int off = t + aOff;
                            LoadLegUInt16Pair128(ref Unsafe.Add(ref srcRef, off), out var vLo, out var vHi);
                            if (!lId)
                                MulLeft4x4ModSmall128(l0Lo, l0Hi, l1Lo, l1Hi, l2Lo, l2Hi, l3Lo, l3Hi,
                                    vLo, vHi, magic, mod, out vLo, out vHi);
                            if (!rId)
                                MulRight4x4ModSmall128(vLo, vHi, r0, r1, r2, r3, magic, mod, out vLo, out vHi);
                            StoreLegUInt16Pair128ToInt32(vLo, vHi, ref Unsafe.Add(ref dstRef, off));
                        }
                        continue;
                    }

                    // Scalar small-modulus path (zero idiv via exact ushort magic multiply).
                    ushort magicS = tbl.MagicExactUInt16;
                    for (int t = 0; t < len; t += Width)
                    {
                        int off = t + aOff;
                        ref int matRef = ref Unsafe.Add(ref srcRef, off);
                        ref int outRef = ref Unsafe.Add(ref dstRef, off);
                        if (!lId && !rId)
                        {
                            Mul4x4ScalarSmall(ref lMat, ref matRef, ref MemoryMarshal.GetReference(tmpSmall), p, magicS);
                            Mul4x4ScalarSmall(ref MemoryMarshal.GetReference(tmpSmall), ref rMat, ref outRef, p, magicS);
                        }
                        else if (!lId)
                        {
                            Mul4x4ScalarSmall(ref lMat, ref matRef, ref MemoryMarshal.GetReference(tmpSmall), p, magicS);
                            tmpSmall.CopyTo(dst.Slice(off, 16));
                        }
                        else
                        {
                            Mul4x4ScalarSmall(ref matRef, ref rMat, ref MemoryMarshal.GetReference(tmpSmall), p, magicS);
                            tmpSmall.CopyTo(dst.Slice(off, 16));
                        }
                    }
                }
                return;
            }

            // General modulus path (p > 15).
            Span<int> tmp = stackalloc int[16];
            for (int a = 0; a < 3; a++)
            {
                var hLeft = left48.Slice(16 * a, 16);
                var hRight = right48.Slice(16 * ((a + 1) % 3), 16);
                bool lId = IsIdentity4x4(ref Unsafe.Add(ref leftRef, a << 4));
                bool rId = IsIdentity4x4(ref Unsafe.Add(ref rightRef, ((a + 1) % 3) << 4));
                int aOff = a << 4;
                if (lId && rId)
                {
                    if (!Unsafe.AreSame(ref srcRef, ref dstRef))
                        for (int t = 0; t < len; t += Width)
                            CopyLeg16(ref Unsafe.Add(ref srcRef, t + aOff), ref Unsafe.Add(ref dstRef, t + aOff));
                    continue;
                }
                for (int t = 0; t < len; t += Width)
                {
                    var mat = src.Slice(t + aOff, 16);
                    if (!lId && !rId)
                    {
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                            {
                                long s = 0;
                                for (int k = 0; k < 4; k++)
                                    s += (long)hLeft[4 * i + k] * mat[4 * k + j];
                                tmp[4 * i + j] = (int)(s % p);
                            }
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                            {
                                long s = 0;
                                for (int k = 0; k < 4; k++)
                                    s += (long)tmp[4 * i + k] * hRight[4 * k + j];
                                dst[t + aOff + 4 * i + j] = (int)(s % p);
                            }
                    }
                    else if (!lId)
                    {
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                            {
                                long s = 0;
                                for (int k = 0; k < 4; k++)
                                    s += (long)hLeft[4 * i + k] * mat[4 * k + j];
                                tmp[4 * i + j] = (int)(s % p);
                            }
                        tmp.CopyTo(dst.Slice(t + aOff, 16));
                    }
                    else
                    {
                        for (int i = 0; i < 4; i++)
                            for (int j = 0; j < 4; j++)
                            {
                                long s = 0;
                                for (int k = 0; k < 4; k++)
                                    s += (long)mat[4 * i + k] * hRight[4 * k + j];
                                tmp[4 * i + j] = (int)(s % p);
                            }
                        tmp.CopyTo(dst.Slice(t + aOff, 16));
                    }
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void CopyLeg16(ref int src, ref int dst)
        {
            if (Vector512.IsHardwareAccelerated)
                Vector512.LoadUnsafe(ref src).StoreUnsafe(ref dst);
            else if (Vector256.IsHardwareAccelerated)
            {
                Vector256.LoadUnsafe(ref src).StoreUnsafe(ref dst);
                Vector256.LoadUnsafe(ref src, 8).StoreUnsafe(ref dst, 8);
            }
            else if (Vector128.IsHardwareAccelerated)
            {
                Vector128.LoadUnsafe(ref src).StoreUnsafe(ref dst);
                Vector128.LoadUnsafe(ref src, 4).StoreUnsafe(ref dst, 4);
                Vector128.LoadUnsafe(ref src, 8).StoreUnsafe(ref dst, 8);
                Vector128.LoadUnsafe(ref src, 12).StoreUnsafe(ref dst, 12);
            }
            else
            {
                for (int i = 0; i < 16; i++)
                    Unsafe.Add(ref dst, i) = Unsafe.Add(ref src, i);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void BuildLeftCols256(ref int lMat, out Vector256<ushort> c0, out Vector256<ushort> c1,
            out Vector256<ushort> c2, out Vector256<ushort> c3)
        {
            var m = PrimeFieldSimd.LoadLegUInt16(ref lMat);
            c0 = Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0x00), 0x00);
            c1 = Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0x55), 0x55);
            c2 = Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0xAA), 0xAA);
            c3 = Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0xFF), 0xFF);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void BuildRightRows256(ref int rMat, out Vector256<ushort> r0, out Vector256<ushort> r1,
            out Vector256<ushort> r2, out Vector256<ushort> r3)
        {
            var m = PrimeFieldSimd.LoadLegUInt16(ref rMat).AsUInt64();
            r0 = Avx2.Permute4x64(m, 0x00).AsUInt16();
            r1 = Avx2.Permute4x64(m, 0x55).AsUInt16();
            r2 = Avx2.Permute4x64(m, 0xAA).AsUInt16();
            r3 = Avx2.Permute4x64(m, 0xFF).AsUInt16();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<ushort> MulLeft4x4ModSmall256(
            Vector256<ushort> l0, Vector256<ushort> l1, Vector256<ushort> l2, Vector256<ushort> l3,
            Vector256<ushort> m, Vector256<ushort> magic, Vector256<ushort> mod)
        {
            var m64 = m.AsUInt64();
            var raw = l0 * Avx2.Permute4x64(m64, 0x00).AsUInt16()
                + l1 * Avx2.Permute4x64(m64, 0x55).AsUInt16()
                + l2 * Avx2.Permute4x64(m64, 0xAA).AsUInt16()
                + l3 * Avx2.Permute4x64(m64, 0xFF).AsUInt16();
            return raw - Avx2.MultiplyHigh(raw, magic) * mod;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector256<ushort> MulRight4x4ModSmall256(
            Vector256<ushort> m,
            Vector256<ushort> r0, Vector256<ushort> r1, Vector256<ushort> r2, Vector256<ushort> r3,
            Vector256<ushort> magic, Vector256<ushort> mod)
        {
            var raw = Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0x00), 0x00) * r0
                + Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0x55), 0x55) * r1
                + Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0xAA), 0xAA) * r2
                + Avx2.ShuffleHigh(Avx2.ShuffleLow(m, 0xFF), 0xFF) * r3;
            return raw - Avx2.MultiplyHigh(raw, magic) * mod;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void StoreLegUInt16ToInt32(Vector256<ushort> v, ref int dst)
        {
            if (Avx512F.IsSupported)
            {
                Avx512F.ConvertToVector512Int32(v).StoreUnsafe(ref dst);
                return;
            }
            Avx2.ConvertToVector256Int32(v.GetLower()).StoreUnsafe(ref dst);
            Avx2.ConvertToVector256Int32(v.GetUpper()).StoreUnsafe(ref dst, 8);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void LoadLegUInt16Pair128(ref int src, out Vector128<ushort> lo, out Vector128<ushort> hi)
        {
            lo = Vector128.Narrow(Vector128.LoadUnsafe(ref src).AsUInt32(), Vector128.LoadUnsafe(ref src, 4).AsUInt32());
            hi = Vector128.Narrow(Vector128.LoadUnsafe(ref src, 8).AsUInt32(), Vector128.LoadUnsafe(ref src, 12).AsUInt32());
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void StoreLegUInt16Pair128ToInt32(Vector128<ushort> lo, Vector128<ushort> hi, ref int dst)
        {
            var (w0, w1) = Vector128.Widen(lo);
            var (w2, w3) = Vector128.Widen(hi);
            w0.AsInt32().StoreUnsafe(ref dst);
            w1.AsInt32().StoreUnsafe(ref dst, 4);
            w2.AsInt32().StoreUnsafe(ref dst, 8);
            w3.AsInt32().StoreUnsafe(ref dst, 12);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<ushort> BroadcastRowLane128(Vector128<ushort> v, int lane)
        {
            if (Sse2.IsSupported)
            {
                return lane switch
                {
                    0 => Sse2.ShuffleHigh(Sse2.ShuffleLow(v, 0x00), 0x00),
                    1 => Sse2.ShuffleHigh(Sse2.ShuffleLow(v, 0x55), 0x55),
                    2 => Sse2.ShuffleHigh(Sse2.ShuffleLow(v, 0xAA), 0xAA),
                    _ => Sse2.ShuffleHigh(Sse2.ShuffleLow(v, 0xFF), 0xFF),
                };
            }
            ushort r0 = v.GetElement(lane), r1 = v.GetElement(4 + lane);
            return Vector128.Create(r0, r0, r0, r0, r1, r1, r1, r1);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<ushort> DupHalf64(Vector128<ushort> v, bool upper)
        {
            if (Sse2.IsSupported)
                return upper ? Sse2.UnpackHigh(v.AsUInt64(), v.AsUInt64()).AsUInt16() : Sse2.UnpackLow(v.AsUInt64(), v.AsUInt64()).AsUInt16();
            if (AdvSimd.Arm64.IsSupported)
                return upper
                    ? AdvSimd.Arm64.DuplicateSelectedScalarToVector128(v.AsUInt64(), 1).AsUInt16()
                    : AdvSimd.Arm64.DuplicateSelectedScalarToVector128(v.AsUInt64(), 0).AsUInt16();
            ulong q = v.AsUInt64().GetElement(upper ? 1 : 0);
            return Vector128.Create(q).AsUInt16();
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void BuildLeftCols128(ref int lMat,
            out Vector128<ushort> c0Lo, out Vector128<ushort> c0Hi,
            out Vector128<ushort> c1Lo, out Vector128<ushort> c1Hi,
            out Vector128<ushort> c2Lo, out Vector128<ushort> c2Hi,
            out Vector128<ushort> c3Lo, out Vector128<ushort> c3Hi)
        {
            LoadLegUInt16Pair128(ref lMat, out var lo, out var hi);
            c0Lo = BroadcastRowLane128(lo, 0);
            c0Hi = BroadcastRowLane128(hi, 0);
            c1Lo = BroadcastRowLane128(lo, 1);
            c1Hi = BroadcastRowLane128(hi, 1);
            c2Lo = BroadcastRowLane128(lo, 2);
            c2Hi = BroadcastRowLane128(hi, 2);
            c3Lo = BroadcastRowLane128(lo, 3);
            c3Hi = BroadcastRowLane128(hi, 3);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void BuildRightRows128(ref int rMat,
            out Vector128<ushort> r0, out Vector128<ushort> r1, out Vector128<ushort> r2, out Vector128<ushort> r3)
        {
            LoadLegUInt16Pair128(ref rMat, out var lo, out var hi);
            r0 = DupHalf64(lo, upper: false);
            r1 = DupHalf64(lo, upper: true);
            r2 = DupHalf64(hi, upper: false);
            r3 = DupHalf64(hi, upper: true);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void MulLeft4x4ModSmall128(
            Vector128<ushort> l0Lo, Vector128<ushort> l0Hi,
            Vector128<ushort> l1Lo, Vector128<ushort> l1Hi,
            Vector128<ushort> l2Lo, Vector128<ushort> l2Hi,
            Vector128<ushort> l3Lo, Vector128<ushort> l3Hi,
            Vector128<ushort> mLo, Vector128<ushort> mHi,
            Vector128<ushort> magic, Vector128<ushort> mod,
            out Vector128<ushort> outLo, out Vector128<ushort> outHi)
        {
            var r0 = DupHalf64(mLo, upper: false);
            var r1 = DupHalf64(mLo, upper: true);
            var r2 = DupHalf64(mHi, upper: false);
            var r3 = DupHalf64(mHi, upper: true);
            var rawLo = l0Lo * r0 + l1Lo * r1 + l2Lo * r2 + l3Lo * r3;
            var rawHi = l0Hi * r0 + l1Hi * r1 + l2Hi * r2 + l3Hi * r3;
            outLo = rawLo - PrimeFieldSimd.MultiplyHighUInt16(rawLo, magic) * mod;
            outHi = rawHi - PrimeFieldSimd.MultiplyHighUInt16(rawHi, magic) * mod;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void MulRight4x4ModSmall128(
            Vector128<ushort> mLo, Vector128<ushort> mHi,
            Vector128<ushort> r0, Vector128<ushort> r1, Vector128<ushort> r2, Vector128<ushort> r3,
            Vector128<ushort> magic, Vector128<ushort> mod,
            out Vector128<ushort> outLo, out Vector128<ushort> outHi)
        {
            var rawLo = BroadcastRowLane128(mLo, 0) * r0 + BroadcastRowLane128(mLo, 1) * r1 +
                BroadcastRowLane128(mLo, 2) * r2 + BroadcastRowLane128(mLo, 3) * r3;
            var rawHi = BroadcastRowLane128(mHi, 0) * r0 + BroadcastRowLane128(mHi, 1) * r1 +
                BroadcastRowLane128(mHi, 2) * r2 + BroadcastRowLane128(mHi, 3) * r3;
            outLo = rawLo - PrimeFieldSimd.MultiplyHighUInt16(rawLo, magic) * mod;
            outHi = rawHi - PrimeFieldSimd.MultiplyHighUInt16(rawHi, magic) * mod;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void Mul4x4ScalarSmall(ref int a, ref int b, ref int dst, int p, ushort magic)
        {
            for (int i = 0; i < 4; i++)
            {
                int row = i << 2;
                int a0 = Unsafe.Add(ref a, row), a1 = Unsafe.Add(ref a, row + 1);
                int a2 = Unsafe.Add(ref a, row + 2), a3 = Unsafe.Add(ref a, row + 3);
                for (int j = 0; j < 4; j++)
                {
                    int s = a0 * Unsafe.Add(ref b, j) + a1 * Unsafe.Add(ref b, 4 + j) +
                        a2 * Unsafe.Add(ref b, 8 + j) + a3 * Unsafe.Add(ref b, 12 + j);
                    int q = (s * magic) >> 16;
                    Unsafe.Add(ref dst, row + j) = s - q * p;
                }
            }
        }
    }
}
