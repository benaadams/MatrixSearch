using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Each nonzero pair coefficient c determines exactly one replacement value
        // that clears the cell: old + residual / c. All other replacements lose
        // the cells that are already correct. Tally all p choices in one scan.
        [SkipLocalsInit]
        internal static void ScoreCoordinateValues(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> residual,
            int index, ReadOnlySpan<int> inverse, Span<int> deltas)
        {
            if ((uint)index >= (uint)x.Length || x.Length % Width != 0 || residual.Length < 4096 || deltas.Length < p)
                throw new IndexOutOfRangeException();
            deltas.Clear();
            int term = Math.DivRem(index, Width, out int rem);
            int axis = rem >> 4;
            int coordinate = rem & 15;
            int start = term * Width;
            int left = start + 16 * ((axis + 1) % 3);
            int right = start + 16 * ((axis + 2) % 3);

            int baseIdx = coordinate << (8 - 4 * axis);
            int shiftB = 8 - 4 * ((axis + 1) % 3);
            int shiftC = 8 - 4 * ((axis + 2) % 3);

            if (PrimeFieldSimd.IsSmallPrime(p))
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                ref int xRef = ref MemoryMarshal.GetReference(x);
                ref int resRef = ref MemoryMarshal.GetReference(residual);
                ref int dRef = ref MemoryMarshal.GetReference(deltas);
                ref byte invRef = ref MemoryMarshal.GetArrayDataReference(tbl.Inv);
                ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
                ref byte modPRef = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);

                int curRaw = Unsafe.Add(ref xRef, index);
                int current = (uint)curRaw < (uint)p ? curRaw : Mod(curRaw, p);

                Span<byte> bBuf = stackalloc byte[16];
                Span<byte> cBuf = stackalloc byte[16];
                uint maskB = LoadCanonicalLeg16(ref Unsafe.Add(ref xRef, left), p, bBuf);
                uint maskC = LoadCanonicalLeg16(ref Unsafe.Add(ref xRef, right), p, cBuf);
                ref byte bRef = ref MemoryMarshal.GetReference(bBuf);
                ref byte cRef = ref MemoryMarshal.GetReference(cBuf);

                int lost = 0;
                for (uint mb = maskB; mb != 0; mb &= mb - 1)
                {
                    int j = BitOperations.TrailingZeroCount(mb);
                    int bRow = Unsafe.Add(ref bRef, j) << 4;
                    int baseJ = baseIdx | (j << shiftB);
                    for (uint mc = maskC; mc != 0; mc &= mc - 1)
                    {
                        int k = BitOperations.TrailingZeroCount(mc);
                        int errRaw = Unsafe.Add(ref resRef, baseJ | (k << shiftC));
                        if (errRaw == 0)
                        {
                            lost++;
                            continue;
                        }
                        int error = (uint)errRaw < (uint)p ? errRaw : Mod(errRaw, p);
                        if (error == 0)
                        {
                            lost++;
                            continue;
                        }
                        int prod = Unsafe.Add(ref mulModRef, bRow | Unsafe.Add(ref cRef, k));
                        int invBC = Unsafe.Add(ref invRef, prod);
                        int target = Unsafe.Add(ref modPRef, current + Unsafe.Add(ref mulModRef, (error << 4) | invBC));
                        Unsafe.Add(ref dRef, target)--;
                    }
                }
                for (int value = 0; value < p; value++)
                    Unsafe.Add(ref dRef, value) += lost;
                Unsafe.Add(ref dRef, current) = 0;
                return;
            }

            int curLarge = Mod(x[index], p);
            int lostLarge = 0;
            for (int j = 0; j < 16; j++)
            {
                int b = Mod(x[left + j], p);
                if (b == 0)
                    continue;
                int baseJ = baseIdx | (j << shiftB);
                for (int k = 0; k < 16; k++)
                {
                    int c = Mod(x[right + k], p);
                    if (c == 0)
                        continue;
                    int error = residual[baseJ | (k << shiftC)];
                    if (error == 0)
                        lostLarge++;
                    else
                        deltas[(curLarge + error * inverse[b * c % p]) % p]--;
                }
            }
            for (int value = 0; value < p; value++)
                deltas[value] += lostLarge;
            deltas[curLarge] = 0;
        }

        // Exact O(16^2) incremental tensor-error change when x[coordIdx] is replaced by newVal (mod p).
        [SkipLocalsInit]
        internal static int SingleCoordErrorDelta(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> res, int coordIdx, int newVal)
        {
            if ((uint)coordIdx >= (uint)x.Length || x.Length % Width != 0 || res.Length < 4096)
                throw new IndexOutOfRangeException();
            int oldVal = Mod(x[coordIdx], p);
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0)
                return 0;
            int term = Math.DivRem(coordIdx, Width, out int rem);
            int a = rem >> 4;
            int i = rem & 15;
            int baseT = term * Width;
            int offB = baseT + 16 * ((a + 1) % 3);
            int offC = baseT + 16 * ((a + 2) % 3);

            int baseIdx = i << (8 - 4 * a);
            int shiftB = 8 - 4 * ((a + 1) % 3);
            int shiftC = 8 - 4 * ((a + 2) % 3);

            if (p >= 2 && p <= PrimeFieldSimd.MaxSmallModulus)
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                ref int xRef = ref MemoryMarshal.GetReference(x);
                ref int resRef = ref MemoryMarshal.GetReference(res);
                ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);

                Span<byte> bBuf = stackalloc byte[16];
                Span<byte> cBuf = stackalloc byte[16];
                uint maskB = LoadCanonicalLeg16(ref Unsafe.Add(ref xRef, offB), p, bBuf);
                uint maskC = LoadCanonicalLeg16(ref Unsafe.Add(ref xRef, offC), p, cBuf);
                ref byte bRef = ref MemoryMarshal.GetReference(bBuf);
                ref byte cRef = ref MemoryMarshal.GetReference(cBuf);
                int diffRow = diff << 4;

                int effect = 0;
                for (uint mb = maskB; mb != 0; mb &= mb - 1)
                {
                    int j = BitOperations.TrailingZeroCount(mb);
                    int uRow = Unsafe.Add(ref mulModRef, diffRow | Unsafe.Add(ref bRef, j)) << 4;
                    int baseJ = baseIdx | (j << shiftB);
                    for (uint mc = maskC; mc != 0; mc &= mc - 1)
                    {
                        int k = BitOperations.TrailingZeroCount(mc);
                        int eRaw = Unsafe.Add(ref resRef, baseJ | (k << shiftC));
                        int e = (uint)eRaw < (uint)p ? eRaw : Mod(eRaw, p);
                        if (e == 0)
                            effect++;
                        else if (e == Unsafe.Add(ref mulModRef, uRow | Unsafe.Add(ref cRef, k)))
                            effect--;
                    }
                }
                return effect;
            }

            int effectLarge = 0;
            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0)
                    continue;
                int u = bv * diff % p;
                int baseJ = baseIdx | (j << shiftB);
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0)
                        continue;
                    int e = Mod(res[baseJ | (k << shiftC)], p);
                    effectLarge += e == 0 ? 1 : (e - u * cv) % p == 0 ? -1 : 0;
                }
            }
            return effectLarge;
        }

        [SkipLocalsInit]
        internal static void ApplySingleCoordResidualDelta(ReadOnlySpan<int> x, int p, Span<int> res, int coordIdx, int oldVal, int newVal)
        {
            if ((uint)coordIdx >= (uint)x.Length || x.Length % Width != 0 || res.Length < 4096)
                throw new IndexOutOfRangeException();
            int diff = Mod(newVal - oldVal, p);
            if (diff == 0)
                return;
            int term = Math.DivRem(coordIdx, Width, out int rem);
            int a = rem >> 4;
            int i = rem & 15;
            int baseT = term * Width;
            int offB = baseT + 16 * ((a + 1) % 3);
            int offC = baseT + 16 * ((a + 2) % 3);

            int baseIdx = i << (8 - 4 * a);
            int shiftB = 8 - 4 * ((a + 1) % 3);
            int shiftC = 8 - 4 * ((a + 2) % 3);

            if (p >= 2 && p <= PrimeFieldSimd.MaxSmallModulus)
            {
                var tbl = PrimeFieldSimd.GetSmallTable(p);
                ref int xRef = ref MemoryMarshal.GetReference(x);
                ref int resRef = ref MemoryMarshal.GetReference(res);
                ref byte mulModRef = ref MemoryMarshal.GetArrayDataReference(tbl.MulMod);
                ref byte negRef = ref MemoryMarshal.GetArrayDataReference(tbl.Neg);
                ref byte modPRef = ref MemoryMarshal.GetArrayDataReference(tbl.ModP);

                Span<byte> bBuf = stackalloc byte[16];
                Span<byte> cBuf = stackalloc byte[16];
                uint maskB = LoadCanonicalLeg16(ref Unsafe.Add(ref xRef, offB), p, bBuf);
                uint maskC = LoadCanonicalLeg16(ref Unsafe.Add(ref xRef, offC), p, cBuf);
                ref byte bRef = ref MemoryMarshal.GetReference(bBuf);
                ref byte cRef = ref MemoryMarshal.GetReference(cBuf);
                int negDiffRow = Unsafe.Add(ref negRef, diff) << 4;

                for (uint mb = maskB; mb != 0; mb &= mb - 1)
                {
                    int j = BitOperations.TrailingZeroCount(mb);
                    int negURow = Unsafe.Add(ref mulModRef, negDiffRow | Unsafe.Add(ref bRef, j)) << 4;
                    int baseJ = baseIdx | (j << shiftB);
                    for (uint mc = maskC; mc != 0; mc &= mc - 1)
                    {
                        int k = BitOperations.TrailingZeroCount(mc);
                        int idx = baseJ | (k << shiftC);
                        int curRaw = Unsafe.Add(ref resRef, idx);
                        int cur = (uint)curRaw < (uint)p ? curRaw : Mod(curRaw, p);
                        int delta = Unsafe.Add(ref mulModRef, negURow | Unsafe.Add(ref cRef, k));
                        Unsafe.Add(ref resRef, idx) = Unsafe.Add(ref modPRef, cur + delta);
                    }
                }
                return;
            }

            for (int j = 0; j < 16; j++)
            {
                int bv = Mod(x[offB + j], p);
                if (bv == 0)
                    continue;
                int u = bv * diff % p;
                int baseJ = baseIdx | (j << shiftB);
                for (int k = 0; k < 16; k++)
                {
                    int cv = Mod(x[offC + k], p);
                    if (cv == 0)
                        continue;
                    int idx = baseJ | (k << shiftC);
                    res[idx] = Mod(res[idx] - u * cv, p);
                }
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint LoadCanonicalLeg16(ref int src, int p, Span<byte> dst)
        {
            if (PrimeFieldSimd.AllCanonical16(ref src, p))
            {
                var v = PrimeFieldSimd.PackLeg16ToBytes(ref src);
                v.StoreUnsafe(ref MemoryMarshal.GetReference(dst));
                return PrimeFieldSimd.NonZeroMaskBytes16(v);
            }
            ref byte dRef = ref MemoryMarshal.GetReference(dst);
            uint mask = 0;
            for (int i = 0; i < 16; i++)
            {
                int v = Mod(Unsafe.Add(ref src, i), p);
                Unsafe.Add(ref dRef, i) = (byte)v;
                if (v != 0)
                    mask |= 1u << i;
            }
            return mask;
        }
    }
}
