using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Theorem 4 partial-identity ancestor distance constraint:
        // Protected F7 Split & Skew require >= 11 changed products over F_7 (Theorem 4(2));
        // Prime lane F7 Skew (F_7) & Prime lane F11 Split (F_11) require >= 10 changed products (Theorem 4(1)).
        private struct CombinedSlot7
        {
            internal ulong A;
            internal ulong B;
            internal ulong C;
            internal ulong Mask0;
            internal ulong Mask1;
            internal ulong Mask2;
        }

        private struct FlatSlot11
        {
            internal ulong A;
            internal ulong B;
            internal ulong C;
            internal ulong Mask;
        }

        private sealed class PartialAncestorIndex(
            CombinedSlot7[] slots7, int req7_0, int req7_1, int req7_2,
            FlatSlot11[] slots11, int req11)
        {
            internal readonly CombinedSlot7[] Slots7 = slots7;
            internal readonly int Mask7 = slots7.Length - 1;
            internal readonly int MaxRetain7_0 = 47 - req7_0;
            internal readonly int MaxRetain7_1 = 47 - req7_1;
            internal readonly int MaxRetain7_2 = 47 - req7_2;

            internal readonly FlatSlot11[] Slots11 = slots11;
            internal readonly int Mask11 = slots11.Length - 1;
            internal readonly int MaxRetain11 = 47 - req11;
        }

        private static readonly Lazy<PartialAncestorIndex?> PartialAncestorLookup = new(LoadPartialAncestorIndex);

        // Each F7 or F11 coordinate fits in four bits. Make the first two legs
        // monic and carry their scales into the third, giving a lossless key.
        private readonly record struct PartialProduct(ulong A, ulong B, ulong C)
        {
            internal static PartialProduct Create(ReadOnlySpan<int> term, int p)
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                int scale = 1;
                ulong a = PackSpan(term[..16], tbl, ref scale, monic: true);
                if (a == 0)
                    return default;
                ulong b = PackSpan(term.Slice(16, 16), tbl, ref scale, monic: true);
                if (b == 0)
                    return default;
                ulong c = PackSpan(term.Slice(32, 16), tbl, ref scale, monic: false);
                return c == 0 ? default : new(a, b, c);
            }

            private static ulong PackSpan(ReadOnlySpan<int> leg, PrimeFieldSimd.SmallModTable tbl, ref int scale, bool monic)
            {
                ref int legRef = ref MemoryMarshal.GetReference(leg);
                int p = tbl.P;
                if (PrimeFieldSimd.AllCanonical16(ref legRef, p))
                    return PackCanonicalLeg(ref legRef,
                        ref MemoryMarshal.GetArrayDataReference(tbl.Inv),
                        ref MemoryMarshal.GetArrayDataReference(tbl.MulMod),
                        ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128),
                        ref scale, monic);

                ulong packed = 0;
                int factor = monic ? 0 : scale;
                ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
                ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
                for (int i = 0; i < 16; i++)
                {
                    int value = Unsafe.Add(ref legRef, i);
                    if ((uint)value >= (uint)p)
                        value = Mod(value, p);
                    if (value == 0)
                        continue;
                    if (factor == 0)
                    {
                        factor = Unsafe.Add(ref invRef, value);
                        scale = Unsafe.Add(ref mulModRef, (scale << 4) | value);
                    }
                    packed |= (ulong)Unsafe.Add(ref mulModRef, (factor << 4) | value) << (i << 2);
                }
                return packed;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong PackCanonicalLeg(ref int legRef, ref byte invRef, ref byte mulModRef,
            ref Vector128<byte> mulLutRef, ref int scale, bool monic)
        {
            if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
            {
                var v = PrimeFieldSimd.PackLeg16ToBytes(ref legRef);
                uint mask = PrimeFieldSimd.NonZeroMaskBytes16(v);
                if (mask == 0)
                    return 0;
                int factor;
                if (monic)
                {
                    int first = BitOperations.TrailingZeroCount(mask);
                    int vFirst = Unsafe.Add(ref legRef, first);
                    factor = Unsafe.Add(ref invRef, vFirst);
                    scale = Unsafe.Add(ref mulModRef, (scale << 4) | vFirst);
                }
                else
                {
                    factor = scale;
                }
                v = PrimeFieldSimd.ShuffleBytes16(Unsafe.Add(ref mulLutRef, factor), v);
                return PrimeFieldSimd.PackNibbles16(v);
            }
            uint maskS = PrimeFieldSimd.NonZeroMask16(ref legRef);
            if (maskS == 0)
                return 0;
            int factorS;
            ulong packed = 0;
            if (monic)
            {
                int first = BitOperations.TrailingZeroCount(maskS);
                int vFirst = Unsafe.Add(ref legRef, first);
                factorS = Unsafe.Add(ref invRef, vFirst);
                scale = Unsafe.Add(ref mulModRef, (scale << 4) | vFirst);
                packed = 1UL << (first << 2);
                maskS &= maskS - 1;
            }
            else
            {
                factorS = scale;
            }
            ref byte mulRow = ref Unsafe.Add(ref mulModRef, factorS << 4);
            for (; maskS != 0; maskS &= maskS - 1)
            {
                int i = BitOperations.TrailingZeroCount(maskS);
                packed |= (ulong)Unsafe.Add(ref mulRow, Unsafe.Add(ref legRef, i)) << (i << 2);
            }
            return packed;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static ulong PackCanonicalByteLeg(Vector128<byte> v, ref byte invRef, ref byte mulModRef,
            ref Vector128<byte> mulLutRef, ref int scale, bool monic)
        {
            uint mask = PrimeFieldSimd.NonZeroMaskBytes16(v);
            if (mask == 0)
                return 0;
            int factor;
            if (monic)
            {
                int first = BitOperations.TrailingZeroCount(mask);
                int vFirst = PrimeFieldSimd.GetByteElement16(v, first);
                factor = Unsafe.Add(ref invRef, vFirst);
                scale = Unsafe.Add(ref mulModRef, (scale << 4) | vFirst);
            }
            else
            {
                factor = scale;
            }
            v = PrimeFieldSimd.ShuffleBytes16(Unsafe.Add(ref mulLutRef, factor), v);
            return PrimeFieldSimd.PackNibbles16(v);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static int HashPartialKey(ulong a, ulong b, ulong c, int mask) =>
            (int)(((a * 0x9E3779B97F4A7C15UL) ^ (b * 0xBF58476D1CE4E5B9UL) ^ (c * 0x94D049BB133111EBUL)) >> 50) & mask;

        private static PartialAncestorIndex? LoadPartialAncestorIndex()
        {
            if (!File.Exists("fixtures/partial.json"))
                return null;
            using var doc = JsonDocument.Parse(File.ReadAllBytes("fixtures/partial.json"));
            var raw = doc.RootElement.EnumerateArray().Select(row =>
                row.GetProperty("terms").Deserialize<int[][][]>()!
                    .SelectMany(term => term.SelectMany(leg => leg)).ToArray()).ToArray();
            if (raw.Length < 4)
                return null;

            for (int idx = 0; idx < 4; idx++)
                if (raw[idx].Length != 47 * Width)
                    throw new InvalidDataException("A partial ancestor must contain exactly 47 products.");

            // Combined 512-slot flat open-addressed table for all 3 F7 ancestors (<= 141 keys -> <= 27.5% load factor).
            var slots7 = new CombinedSlot7[512];
            int mask7 = slots7.Length - 1;
            for (int r = 0; r < 3; r++)
            {
                int[] terms = raw[r];
                for (int t = 0; t < 47; t++)
                {
                    var key = PartialProduct.Create(terms.AsSpan(t * Width, Width), 7);
                    if (key.A == 0)
                        continue;
                    int pos = HashPartialKey(key.A, key.B, key.C, mask7);
                    while (true)
                    {
                        ref var slot = ref slots7[pos];
                        if (slot.A == 0)
                        {
                            slot.A = key.A;
                            slot.B = key.B;
                            slot.C = key.C;
                            break;
                        }
                        if (slot.A == key.A && slot.B == key.B && slot.C == key.C)
                            break;
                        pos = (pos + 1) & mask7;
                    }
                    ulong bit = 1UL << t;
                    if (r == 0)
                        slots7[pos].Mask0 |= bit;
                    else if (r == 1)
                        slots7[pos].Mask1 |= bit;
                    else
                        slots7[pos].Mask2 |= bit;
                }
            }

            // 128-slot flat open-addressed table for the single F11 ancestor (<= 47 keys -> <= 36.7% load factor).
            var slots11 = new FlatSlot11[128];
            int mask11 = slots11.Length - 1;
            int[] terms11 = raw[3];
            for (int t = 0; t < 47; t++)
            {
                var key = PartialProduct.Create(terms11.AsSpan(t * Width, Width), 11);
                if (key.A == 0)
                    continue;
                int pos = HashPartialKey(key.A, key.B, key.C, mask11);
                while (true)
                {
                    ref var slot = ref slots11[pos];
                    if (slot.A == 0)
                    {
                        slot.A = key.A;
                        slot.B = key.B;
                        slot.C = key.C;
                        slot.Mask = 1UL << t;
                        break;
                    }
                    if (slot.A == key.A && slot.B == key.B && slot.C == key.C)
                    {
                        slot.Mask |= 1UL << t;
                        break;
                    }
                    pos = (pos + 1) & mask11;
                }
            }

            return new PartialAncestorIndex(slots7, 11, 11, 10, slots11, 10);
        }

        // Returns (UnchangedCoreMask, MinCoreDropsRequired) where every exact repair window S
        // must satisfy PopCount(S & UnchangedCoreMask) >= MinCoreDropsRequired.
        internal static (ulong CoreMask, int MinCoreDrops) DetectPartialAncestorConstraint(
            ReadOnlySpan<int> x, int p, int[]? basisInv48 = null)
        {
            if (p is not (7 or 11))
                return (0UL, 0);
            var index = PartialAncestorLookup.Value;
            if (index is null)
                return (0UL, 0);

            var tbl = PrimeFieldSimd.GetSmallTable(p);
            if (!PrimeFieldSimd.AllInCanonicalRange(x, p))
                return DetectPartialAncestorNonCanonical(x, p, basisInv48, tbl, index);

            var (m1, d1) = p == 7 ? MatchCanonicalFrame7(x, tbl, index) : MatchCanonicalFrame11(x, tbl, index);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                var (m2, d2) = MatchRestoredFrame(x, basisInv48, p, tbl, index);
                if (d2 > d1)
                    return (m2, d2);
            }
            return (m1, d1);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        [SkipLocalsInit]
        private static (ulong CoreMask, int MinCoreDrops) DetectPartialAncestorNonCanonical(
            ReadOnlySpan<int> x, int p, int[]? basisInv48, PrimeFieldSimd.SmallModTable tbl, PartialAncestorIndex index)
        {
            Span<int> reducedScratch = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
            var cand = ReducedCoordinates(x, p, reducedScratch);
            var (m1, d1) = p == 7 ? MatchCanonicalFrame7(cand, tbl, index) : MatchCanonicalFrame11(cand, tbl, index);
            if (basisInv48 is { Length: 48 } && !IsIdentityFrame48(basisInv48))
            {
                var (m2, d2) = MatchRestoredFrame(cand, basisInv48, p, tbl, index);
                if (d2 > d1)
                    return (m2, d2);
            }
            return (m1, d1);
        }

        private static (ulong Mask, int Need) MatchCanonicalFrame7(ReadOnlySpan<int> cand,
            PrimeFieldSimd.SmallModTable tbl, PartialAncestorIndex index)
        {
            int n = cand.Length / Width;
            ref int candRef = ref MemoryMarshal.GetReference(cand);
            ref var slotsRef = ref MemoryMarshal.GetArrayDataReference(index.Slots7);
            ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            ref var mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
            int mask7 = index.Mask7;

            ulong used0 = 0, used1 = 0, used2 = 0;
            ulong matched0 = 0, matched1 = 0, matched2 = 0;
            int shared0 = 0, shared1 = 0, shared2 = 0;

            for (int t = 0; t < n; t++)
            {
                int off = Width * t;
                int scale = 1;
                ulong a = PackCanonicalLeg(ref Unsafe.Add(ref candRef, off), ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                if (a == 0)
                    continue;
                ulong b = PackCanonicalLeg(ref Unsafe.Add(ref candRef, off + 16), ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                if (b == 0)
                    continue;
                ulong c = PackCanonicalLeg(ref Unsafe.Add(ref candRef, off + 32), ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: false);
                if (c == 0)
                    continue;
                ProbeSlot7(a, b, c, t, ref slotsRef, mask7,
                    ref used0, ref matched0, ref shared0,
                    ref used1, ref matched1, ref shared1,
                    ref used2, ref matched2, ref shared2);
            }
            return BestMatch7(index, matched0, shared0, matched1, shared1, matched2, shared2);
        }

        private static (ulong Mask, int Need) MatchCanonicalFrame11(ReadOnlySpan<int> cand,
            PrimeFieldSimd.SmallModTable tbl, PartialAncestorIndex index)
        {
            int n = cand.Length / Width;
            ref int candRef = ref MemoryMarshal.GetReference(cand);
            ref var slotsRef = ref MemoryMarshal.GetArrayDataReference(index.Slots11);
            ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            ref var mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
            int mask11 = index.Mask11;

            ulong used = 0, matched = 0;
            int shared = 0;

            for (int t = 0; t < n; t++)
            {
                int off = Width * t;
                int scale = 1;
                ulong a = PackCanonicalLeg(ref Unsafe.Add(ref candRef, off), ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                if (a == 0)
                    continue;
                ulong b = PackCanonicalLeg(ref Unsafe.Add(ref candRef, off + 16), ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                if (b == 0)
                    continue;
                ulong c = PackCanonicalLeg(ref Unsafe.Add(ref candRef, off + 32), ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: false);
                if (c == 0)
                    continue;
                ProbeSlot11(a, b, c, t, ref slotsRef, mask11, ref used, ref matched, ref shared);
            }
            int need = shared - index.MaxRetain11;
            return need > 0 ? (matched, need) : (0UL, 0);
        }

        // Fused frame restoration + key packing + hash probe without materializing an intermediate int[] tensor.
        [SkipLocalsInit]
        private static (ulong Mask, int Need) MatchRestoredFrame(ReadOnlySpan<int> cand, int[] basisInv48, int p,
            PrimeFieldSimd.SmallModTable tbl, PartialAncestorIndex index)
        {
            if (Avx2.IsSupported)
                return MatchRestoredFrameAvx2(cand, basisInv48, p, tbl, index);

            Span<int> orig = cand.Length <= 64 * Width ? stackalloc int[cand.Length] : new int[cand.Length];
            RestoreOriginalFrame(cand, basisInv48, p, orig);
            return p == 7 ? MatchCanonicalFrame7(orig, tbl, index) : MatchCanonicalFrame11(orig, tbl, index);
        }

        [SkipLocalsInit]
        private static (ulong Mask, int Need) MatchRestoredFrameAvx2(ReadOnlySpan<int> cand, int[] basisInv48, int p,
            PrimeFieldSimd.SmallModTable tbl, PartialAncestorIndex index)
        {
            var hInverse = ReducedCoordinates(basisInv48, p, stackalloc int[Width]);
            Span<int> hForward = stackalloc int[48];
            for (int a = 0; a < 3; a++)
                Invert4x4Mod(hInverse.Slice(16 * a, 16), hForward.Slice(16 * a, 16), p);

            ref int leftRef = ref MemoryMarshal.GetReference(hInverse);
            ref int rightRef = ref MemoryMarshal.GetReference(hForward);

            bool lId0 = IsIdentity4x4(ref leftRef), rId0 = IsIdentity4x4(ref Unsafe.Add(ref rightRef, 16));
            bool lId1 = IsIdentity4x4(ref Unsafe.Add(ref leftRef, 16)), rId1 = IsIdentity4x4(ref Unsafe.Add(ref rightRef, 32));
            bool lId2 = IsIdentity4x4(ref Unsafe.Add(ref leftRef, 32)), rId2 = IsIdentity4x4(ref rightRef);

            Vector256<ushort> l00 = default, l01 = default, l02 = default, l03 = default;
            Vector256<ushort> r00 = default, r01 = default, r02 = default, r03 = default;
            Vector256<ushort> l10 = default, l11 = default, l12 = default, l13 = default;
            Vector256<ushort> r10 = default, r11 = default, r12 = default, r13 = default;
            Vector256<ushort> l20 = default, l21 = default, l22 = default, l23 = default;
            Vector256<ushort> r20 = default, r21 = default, r22 = default, r23 = default;

            if (!lId0)
                BuildLeftCols256(ref leftRef, out l00, out l01, out l02, out l03);
            if (!rId0)
                BuildRightRows256(ref Unsafe.Add(ref rightRef, 16), out r00, out r01, out r02, out r03);
            if (!lId1)
                BuildLeftCols256(ref Unsafe.Add(ref leftRef, 16), out l10, out l11, out l12, out l13);
            if (!rId1)
                BuildRightRows256(ref Unsafe.Add(ref rightRef, 32), out r10, out r11, out r12, out r13);
            if (!lId2)
                BuildLeftCols256(ref Unsafe.Add(ref leftRef, 32), out l20, out l21, out l22, out l23);
            if (!rId2)
                BuildRightRows256(ref rightRef, out r20, out r21, out r22, out r23);

            var magic = tbl.MagicExact256;
            var mod = tbl.ModUShort256;
            ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
            ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
            ref var mulLutRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulLut128);
            int n = cand.Length / Width;
            ref int candRef = ref MemoryMarshal.GetReference(cand);

            if (p == 7)
            {
                ref var slotsRef = ref MemoryMarshal.GetArrayDataReference(index.Slots7);
                int mask7 = index.Mask7;
                ulong used0 = 0, used1 = 0, used2 = 0;
                ulong matched0 = 0, matched1 = 0, matched2 = 0;
                int shared0 = 0, shared1 = 0, shared2 = 0;

                for (int t = 0; t < n; t++)
                {
                    int off = Width * t;
                    int scale = 1;
                    var v0 = TransformLegToBytesAvx2(ref Unsafe.Add(ref candRef, off), lId0, rId0,
                        l00, l01, l02, l03, r00, r01, r02, r03, magic, mod);
                    ulong a = PackCanonicalByteLeg(v0, ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                    if (a == 0)
                        continue;
                    var v1 = TransformLegToBytesAvx2(ref Unsafe.Add(ref candRef, off + 16), lId1, rId1,
                        l10, l11, l12, l13, r10, r11, r12, r13, magic, mod);
                    ulong b = PackCanonicalByteLeg(v1, ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                    if (b == 0)
                        continue;
                    var v2 = TransformLegToBytesAvx2(ref Unsafe.Add(ref candRef, off + 32), lId2, rId2,
                        l20, l21, l22, l23, r20, r21, r22, r23, magic, mod);
                    ulong c = PackCanonicalByteLeg(v2, ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: false);
                    if (c == 0)
                        continue;
                    ProbeSlot7(a, b, c, t, ref slotsRef, mask7,
                        ref used0, ref matched0, ref shared0,
                        ref used1, ref matched1, ref shared1,
                        ref used2, ref matched2, ref shared2);
                }
                return BestMatch7(index, matched0, shared0, matched1, shared1, matched2, shared2);
            }
            else
            {
                ref var slotsRef = ref MemoryMarshal.GetArrayDataReference(index.Slots11);
                int mask11 = index.Mask11;
                ulong used = 0, matched = 0;
                int shared = 0;

                for (int t = 0; t < n; t++)
                {
                    int off = Width * t;
                    int scale = 1;
                    var v0 = TransformLegToBytesAvx2(ref Unsafe.Add(ref candRef, off), lId0, rId0,
                        l00, l01, l02, l03, r00, r01, r02, r03, magic, mod);
                    ulong a = PackCanonicalByteLeg(v0, ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                    if (a == 0)
                        continue;
                    var v1 = TransformLegToBytesAvx2(ref Unsafe.Add(ref candRef, off + 16), lId1, rId1,
                        l10, l11, l12, l13, r10, r11, r12, r13, magic, mod);
                    ulong b = PackCanonicalByteLeg(v1, ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: true);
                    if (b == 0)
                        continue;
                    var v2 = TransformLegToBytesAvx2(ref Unsafe.Add(ref candRef, off + 32), lId2, rId2,
                        l20, l21, l22, l23, r20, r21, r22, r23, magic, mod);
                    ulong c = PackCanonicalByteLeg(v2, ref invRef, ref mulModRef, ref mulLutRef, ref scale, monic: false);
                    if (c == 0)
                        continue;
                    ProbeSlot11(a, b, c, t, ref slotsRef, mask11, ref used, ref matched, ref shared);
                }
                int need = shared - index.MaxRetain11;
                return need > 0 ? (matched, need) : (0UL, 0);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static Vector128<byte> TransformLegToBytesAvx2(ref int srcRef, bool lId, bool rId,
            Vector256<ushort> l0, Vector256<ushort> l1, Vector256<ushort> l2, Vector256<ushort> l3,
            Vector256<ushort> r0, Vector256<ushort> r1, Vector256<ushort> r2, Vector256<ushort> r3,
            Vector256<ushort> magic, Vector256<ushort> mod)
        {
            if (lId && rId)
                return PrimeFieldSimd.PackLeg16ToBytes(ref srcRef);
            var v = PrimeFieldSimd.LoadLegUInt16(ref srcRef);
            if (!lId)
                v = MulLeft4x4ModSmall256(l0, l1, l2, l3, v, magic, mod);
            if (!rId)
                v = MulRight4x4ModSmall256(v, r0, r1, r2, r3, magic, mod);
            return PrimeFieldSimd.NarrowUInt16ToBytes16(v);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ProbeSlot7(ulong a, ulong b, ulong c, int t, ref CombinedSlot7 slotsRef, int mask7,
            ref ulong used0, ref ulong matched0, ref int shared0,
            ref ulong used1, ref ulong matched1, ref int shared1,
            ref ulong used2, ref ulong matched2, ref int shared2)
        {
            int pos = HashPartialKey(a, b, c, mask7);
            while (true)
            {
                ref var s = ref Unsafe.Add(ref slotsRef, pos);
                if (s.A == 0)
                    return;
                if (s.A == a && s.B == b && s.C == c)
                {
                    ulong bit = 1UL << t;
                    ulong m0 = s.Mask0 & ~used0;
                    if (m0 != 0)
                    {
                        used0 |= m0 & unchecked(0UL - m0);
                        matched0 |= bit;
                        shared0++;
                    }
                    ulong m1 = s.Mask1 & ~used1;
                    if (m1 != 0)
                    {
                        used1 |= m1 & unchecked(0UL - m1);
                        matched1 |= bit;
                        shared1++;
                    }
                    ulong m2 = s.Mask2 & ~used2;
                    if (m2 != 0)
                    {
                        used2 |= m2 & unchecked(0UL - m2);
                        matched2 |= bit;
                        shared2++;
                    }
                    return;
                }
                pos = (pos + 1) & mask7;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ProbeSlot11(ulong a, ulong b, ulong c, int t, ref FlatSlot11 slotsRef, int mask11,
            ref ulong used, ref ulong matched, ref int shared)
        {
            int pos = HashPartialKey(a, b, c, mask11);
            while (true)
            {
                ref var s = ref Unsafe.Add(ref slotsRef, pos);
                if (s.A == 0)
                    return;
                if (s.A == a && s.B == b && s.C == c)
                {
                    ulong av = s.Mask & ~used;
                    if (av != 0)
                    {
                        used |= av & unchecked(0UL - av);
                        matched |= 1UL << t;
                        shared++;
                    }
                    return;
                }
                pos = (pos + 1) & mask11;
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static (ulong Mask, int Need) BestMatch7(PartialAncestorIndex index,
            ulong matched0, int shared0, ulong matched1, int shared1, ulong matched2, int shared2)
        {
            ulong bestMask = 0;
            int bestNeed = 0;
            int n0 = shared0 - index.MaxRetain7_0;
            if (n0 > bestNeed)
            {
                bestNeed = n0;
                bestMask = matched0;
            }
            int n1 = shared1 - index.MaxRetain7_1;
            if (n1 > bestNeed)
            {
                bestNeed = n1;
                bestMask = matched1;
            }
            int n2 = shared2 - index.MaxRetain7_2;
            if (n2 > bestNeed)
            {
                bestNeed = n2;
                bestMask = matched2;
            }
            return (bestMask, bestNeed);
        }
    }
}
