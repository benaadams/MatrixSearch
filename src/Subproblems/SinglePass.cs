using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Bitmask O(216) check of Proposition 4: counts <2, 2, 2> blocks b where |A_b^{(3)}(P)| + |A_b^{(2)}(P)| < 7,
        // proving no single-leg-per-product pass (even editing all R products simultaneously) can reach 7 active products on b.
        internal static int CountOnePassUnreachableBlocks(ReadOnlySpan<int> x, int p)
        {
            int n = x.Length / Width;
            if (n == 0 || p < 2)
                return 0;
            InlineBuf256<ulong> legSubBuf = default;
            Span<ulong> legSubActive = legSubBuf[..(3 * 36)];
            FillSubmatrixActivity(x, legSubActive, p);

            int unreachable = 0;
            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong ge2 = (l0 & l1) | (l0 & l2) | (l1 & l2);
                if (BitOperations.PopCount(ge2) < 7)
                    unreachable++;
            }
            return unreachable;
        }

        // Exact one-pass necessary condition for a single-leg GPU PrepareJoint solve (x, p, starts, axes, blocks):
        // accounts for frozen products outside `starts`, the two frozen legs on every editable product in `starts`,
        // and per-coordinate locks in `blocks` across all 216 <2, 2, 2> subproblems (activity >= 7, 4D leg spans = 4,
        // and 16D paired-column Winograd ranks >= 7). Applies strictly to that single pass (subsequent passes rotate axes).
        internal static bool CanCloseAll216InOnePass(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> starts,
            ReadOnlySpan<int> axes, int[]?[][]? blocks, out int obstructedBlocks)
        {
            obstructedBlocks = 0;
            int n = x.Length / Width;
            if (n == 0 || p < 2)
                return true;
            if (p <= PrimeFieldSimd.MaxSmallModulus)
                return CanCloseAll216InOnePassSmall(x, p, starts, axes, blocks, out obstructedBlocks);
            return CanCloseAll216InOnePassGeneral(x, p, starts, axes, blocks, out obstructedBlocks);
        }

        private static byte ComputeFreeMask4(int[]?[]? slotBlock, int axis, int[] ca)
        {
            if (slotBlock == null)
                return 0xF;
            byte mask = 0;
            for (int j = 0; j < 16; j++)
            {
                int col = (axis << 4) + j;
                int[]? img = col < slotBlock.Length ? slotBlock[col] : null;
                if (img == null)
                {
                    for (int h = 0; h < 4; h++)
                        if (ca[h] == j)
                            mask |= (byte)(1 << h);
                }
                else if (img.Length > 0)
                {
                    for (int h = 0; h < 4; h++)
                    {
                        int u = (axis << 4) + ca[h];
                        if (u < img.Length && img[u] != 0)
                            mask |= (byte)(1 << h);
                    }
                }
            }
            return mask;
        }

        private static bool CanCloseAll216InOnePassSmall(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> starts,
            ReadOnlySpan<int> axes, int[]?[][]? blocks, out int obstructedBlocks)
        {
            obstructedBlocks = 0;
            int n = x.Length / Width;
            var table = PrimeFieldSimd.GetSmallTable(p);
            byte[] inv = table.Inv;
            byte[] modP = table.ModP;
            byte[] mulMod = table.MulMod;

            byte[] xModArr = ArrayPool<byte>.Shared.Rent(x.Length);
            Span<byte> xMod = xModArr.AsSpan(0, x.Length);
            if (PrimeFieldSimd.AllInCanonicalRange(x, p))
                PrimeFieldSimd.NarrowCanonicalIntsToBytes(x, xMod);
            else
                for (int i = 0; i < x.Length; i++)
                    xMod[i] = (byte)Mod(x[i], p);

            InlineBuf64<int> editSlotBuf = default;
            Span<int> editSlot = editSlotBuf;
            editSlot[..n].Fill(-1);
            for (int k = 0; k < starts.Length; k++)
            {
                int t = starts[k] / Width;
                if ((uint)t < (uint)n)
                    editSlot[t] = k;
            }

            InlineBuf256<ulong> legSubBuf = default;
            Span<ulong> legSubActive = legSubBuf[..(3 * 36)];
            FillSubmatrixActivity(x, legSubActive, p);

            InlineBuf64<int> maxProdsBuf = default;
            InlineBuf64<sbyte> prodEditAxisBuf = default;
            InlineBuf64<byte> prodFreeMaskBuf = default;
            InlineBuf16<byte> basis4Buf = default;
            InlineBuf4<byte> v4Buf = default;
            InlineBuf256<byte> basis16Buf = default;
            InlineBuf16<byte> row16Buf = default;

            Span<int> maxProds = maxProdsBuf;
            Span<sbyte> prodEditAxis = prodEditAxisBuf;
            Span<byte> prodFreeMask = prodFreeMaskBuf;
            Span<byte> basis4 = basis4Buf;
            Span<byte> v4 = v4Buf;
            Span<byte> basis16 = basis16Buf;
            Span<byte> row16 = row16Buf;

            static void Insert4Small(Span<byte> v, Span<byte> rref, ref int pivMask, ref int rk, int mod, byte[] invTbl, byte[] modTbl, byte[] mulTbl)
            {
                for (int c = 0; c < 4; c++)
                {
                    if (((pivMask >> c) & 1) == 0)
                        continue;
                    byte f = v[c];
                    if (f == 0)
                        continue;
                    int mult = mod - f;
                    int rOff = c << 2;
                    for (int j = c; j < 4; j++)
                        v[j] = modTbl[v[j] + mult * rref[rOff + j]];
                }
                for (int c = 0; c < 4; c++)
                {
                    byte vc = v[c];
                    if (vc == 0)
                        continue;
                    int mulOff = invTbl[vc] << 4;
                    int rOff = c << 2;
                    for (int j = c; j < 4; j++)
                        rref[rOff + j] = mulTbl[mulOff | v[j]];
                    pivMask |= 1 << c;
                    rk++;
                    return;
                }
            }

            static void Insert16Cap7Small(Span<byte> row, Span<byte> basis, ref uint basisMask, ref int rk, PrimeFieldSimd.SmallModTable tbl)
            {
                if (rk >= 7)
                    return;
                if (Ssse3.IsSupported || AdvSimd.Arm64.IsSupported)
                {
                    if (PrimeFieldSimd.TryInsertColumn16ModSmall(
                            Vector128.Create(row), ref MemoryMarshal.GetReference(basis), ref basisMask,
                            tbl, skipStoreOnLast: true, currentRank: rk, targetRank: 7))
                        rk++;
                    return;
                }
                uint nz = 0;
                for (int c = 0; c < 16; c++)
                    if (row[c] != 0)
                        nz |= 1u << c;
                if (nz == 0)
                    return;
                if (PrimeFieldSimd.TryInsertColumn16ModSmallScalar(
                        ref MemoryMarshal.GetReference(row), nz, ref MemoryMarshal.GetReference(basis), ref basisMask,
                        tbl, skipStoreOnLast: true, currentRank: rk, targetRank: 7))
                    rk++;
            }

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                var bc = BlockCoords216[b];
                int mc = 0;
                for (int t = 0; t < n; t++)
                {
                    ulong bit = 1UL << t;
                    bool h0 = (l0 & bit) != 0, h1 = (l1 & bit) != 0, h2 = (l2 & bit) != 0;
                    int k = editSlot[t];
                    if (k < 0)
                    {
                        if (h0 && h1 && h2)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                        continue;
                    }
                    int e = axes[k];
                    bool frozenOk = e switch
                    {
                        0 => h1 && h2,
                        1 => h2 && h0,
                        _ => h0 && h1,
                    };
                    if (!frozenOk)
                        continue;
                    byte fm = ComputeFreeMask4(blocks?[k], e, bc[e]);
                    if (fm == 0)
                    {
                        bool he = e == 0 ? h0 : e == 1 ? h1 : h2;
                        if (he)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                    }
                    else
                    {
                        maxProds[mc] = t;
                        prodEditAxis[mc] = (sbyte)e;
                        prodFreeMask[mc] = fm;
                        mc++;
                    }
                }

                if (mc < 7)
                {
                    obstructedBlocks++;
                    continue;
                }

                bool blockBlocked = false;
                for (int a = 0; a < 3 && !blockBlocked; a++)
                {
                    // (1) One-pass 4D local leg span check on mode a.
                    int pivMask4 = 0;
                    int fixedSpanRk = 0;
                    int editOnA = 0;
                    var ca = bc[a];
                    int c0 = ca[0], c1 = ca[1], c2 = ca[2], c3 = ca[3];
                    int aOffBase = a << 4;
                    for (int idx = 0; idx < mc; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            editOnA++;
                            continue;
                        }
                        if (fixedSpanRk < 4)
                        {
                            int off = Width * maxProds[idx] + aOffBase;
                            v4[0] = xMod[off + c0];
                            v4[1] = xMod[off + c1];
                            v4[2] = xMod[off + c2];
                            v4[3] = xMod[off + c3];
                            Insert4Small(v4, basis4, ref pivMask4, ref fixedSpanRk, p, inv, modP, mulMod);
                        }
                    }
                    if (fixedSpanRk + editOnA < 4)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedSpanRk < 4)
                    {
                        int reachSpanRk = fixedSpanRk;
                        for (int idx = 0; idx < mc && reachSpanRk < 4; idx++)
                        {
                            if (prodEditAxis[idx] != a)
                                continue;
                            int off = Width * maxProds[idx] + aOffBase;
                            v4[0] = xMod[off + c0];
                            v4[1] = xMod[off + c1];
                            v4[2] = xMod[off + c2];
                            v4[3] = xMod[off + c3];
                            Insert4Small(v4, basis4, ref pivMask4, ref reachSpanRk, p, inv, modP, mulMod);
                            byte fm = prodFreeMask[idx];
                            for (int h = 0; h < 4 && reachSpanRk < 4; h++)
                            {
                                if ((fm & (1 << h)) == 0)
                                    continue;
                                v4.Clear();
                                v4[h] = 1;
                                Insert4Small(v4, basis4, ref pivMask4, ref reachSpanRk, p, inv, modP, mulMod);
                            }
                        }
                        if (reachSpanRk < 4)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }

                    // (2) One-pass 16D paired-column Winograd rank check on mode a (pairing bAx and cAx).
                    int bAx = a == 2 ? 0 : a + 1;
                    int cAx = bAx == 2 ? 0 : bAx + 1;
                    var cb = bc[bAx];
                    var cc = bc[cAx];
                    int b0 = cb[0], b1 = cb[1], b2 = cb[2], b3 = cb[3];
                    int k0 = cc[0], k1 = cc[1], k2 = cc[2], k3 = cc[3];
                    uint basisMask16 = 0;
                    int fixedPairRk = 0;
                    int editPairCount = 0;
                    for (int idx = 0; idx < mc; idx++)
                    {
                        sbyte ea = prodEditAxis[idx];
                        if (ea == bAx || ea == cAx)
                        {
                            editPairCount++;
                            continue;
                        }
                        if (fixedPairRk < 7)
                        {
                            int t = maxProds[idx];
                            int offB = Width * t + (bAx << 4), offC = Width * t + (cAx << 4);
                            byte cv0 = xMod[offC + k0], cv1 = xMod[offC + k1], cv2 = xMod[offC + k2], cv3 = xMod[offC + k3];
                            int mB0 = xMod[offB + b0] << 4;
                            row16[0] = mulMod[mB0 | cv0];
                            row16[1] = mulMod[mB0 | cv1];
                            row16[2] = mulMod[mB0 | cv2];
                            row16[3] = mulMod[mB0 | cv3];
                            int mB1 = xMod[offB + b1] << 4;
                            row16[4] = mulMod[mB1 | cv0];
                            row16[5] = mulMod[mB1 | cv1];
                            row16[6] = mulMod[mB1 | cv2];
                            row16[7] = mulMod[mB1 | cv3];
                            int mB2 = xMod[offB + b2] << 4;
                            row16[8] = mulMod[mB2 | cv0];
                            row16[9] = mulMod[mB2 | cv1];
                            row16[10] = mulMod[mB2 | cv2];
                            row16[11] = mulMod[mB2 | cv3];
                            int mB3 = xMod[offB + b3] << 4;
                            row16[12] = mulMod[mB3 | cv0];
                            row16[13] = mulMod[mB3 | cv1];
                            row16[14] = mulMod[mB3 | cv2];
                            row16[15] = mulMod[mB3 | cv3];
                            Insert16Cap7Small(row16, basis16, ref basisMask16, ref fixedPairRk, table);
                        }
                    }
                    if (fixedPairRk + editPairCount < 7)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedPairRk < 7)
                    {
                        int reachPairRk = fixedPairRk;
                        for (int idx = 0; idx < mc && reachPairRk < 7; idx++)
                        {
                            sbyte ea = prodEditAxis[idx];
                            if (ea != bAx && ea != cAx)
                                continue;
                            int t = maxProds[idx];
                            int offB = Width * t + (bAx << 4), offC = Width * t + (cAx << 4);
                            byte cv0 = xMod[offC + k0], cv1 = xMod[offC + k1], cv2 = xMod[offC + k2], cv3 = xMod[offC + k3];
                            int mB0 = xMod[offB + b0] << 4;
                            row16[0] = mulMod[mB0 | cv0];
                            row16[1] = mulMod[mB0 | cv1];
                            row16[2] = mulMod[mB0 | cv2];
                            row16[3] = mulMod[mB0 | cv3];
                            int mB1 = xMod[offB + b1] << 4;
                            row16[4] = mulMod[mB1 | cv0];
                            row16[5] = mulMod[mB1 | cv1];
                            row16[6] = mulMod[mB1 | cv2];
                            row16[7] = mulMod[mB1 | cv3];
                            int mB2 = xMod[offB + b2] << 4;
                            row16[8] = mulMod[mB2 | cv0];
                            row16[9] = mulMod[mB2 | cv1];
                            row16[10] = mulMod[mB2 | cv2];
                            row16[11] = mulMod[mB2 | cv3];
                            int mB3 = xMod[offB + b3] << 4;
                            row16[12] = mulMod[mB3 | cv0];
                            row16[13] = mulMod[mB3 | cv1];
                            row16[14] = mulMod[mB3 | cv2];
                            row16[15] = mulMod[mB3 | cv3];
                            Insert16Cap7Small(row16, basis16, ref basisMask16, ref reachPairRk, table);
                            byte fm = prodFreeMask[idx];
                            if (ea == bAx)
                            {
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0)
                                        continue;
                                    row16.Clear();
                                    int rBase = h << 2;
                                    row16[rBase] = cv0;
                                    row16[rBase + 1] = cv1;
                                    row16[rBase + 2] = cv2;
                                    row16[rBase + 3] = cv3;
                                    Insert16Cap7Small(row16, basis16, ref basisMask16, ref reachPairRk, table);
                                }
                            }
                            else
                            {
                                byte bv0 = xMod[offB + b0], bv1 = xMod[offB + b1], bv2 = xMod[offB + b2], bv3 = xMod[offB + b3];
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0)
                                        continue;
                                    row16.Clear();
                                    row16[h] = bv0;
                                    row16[4 + h] = bv1;
                                    row16[8 + h] = bv2;
                                    row16[12 + h] = bv3;
                                    Insert16Cap7Small(row16, basis16, ref basisMask16, ref reachPairRk, table);
                                }
                            }
                        }
                        if (reachPairRk < 7)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }

                    // (3) One-pass local 2x2 cross-flattening matrix-rank-sum >= 8 check on mode a.
                    int maxSigma = 0;
                    for (int idx = 0; idx < mc && maxSigma < 8; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            maxSigma += 2;
                            continue;
                        }
                        int off = Width * maxProds[idx] + aOffBase;
                        int det2 = xMod[off + c0] * xMod[off + c3] - xMod[off + c1] * xMod[off + c2];
                        bool zero = det2 == 0 || (det2 > 0 ? modP[det2] == 0 : modP[-det2] == 0);
                        maxSigma += zero ? 1 : 2;
                    }
                    if (maxSigma < 8)
                    {
                        blockBlocked = true;
                        break;
                    }
                }

                if (blockBlocked)
                    obstructedBlocks++;
            }

            ArrayPool<byte>.Shared.Return(xModArr);
            return obstructedBlocks == 0;
        }

        private static bool CanCloseAll216InOnePassGeneral(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> starts,
            ReadOnlySpan<int> axes, int[]?[][]? blocks, out int obstructedBlocks)
        {
            obstructedBlocks = 0;
            int n = x.Length / Width;
            InlineBuf64<int> editSlotBuf = default;
            Span<int> editSlot = editSlotBuf;
            editSlot[..n].Fill(-1);
            for (int k = 0; k < starts.Length; k++)
            {
                int t = starts[k] / Width;
                if ((uint)t < (uint)n)
                    editSlot[t] = k;
            }

            int[] invArr = ArrayPool<int>.Shared.Rent(p);
            Span<int> inv = invArr.AsSpan(0, p);
            for (int v = 1; v < p; v++)
                inv[v] = Reciprocal(v, p);

            InlineBuf256<ulong> legSubBuf = default;
            Span<ulong> legSubActive = legSubBuf[..(3 * 36)];
            FillSubmatrixActivity(x, legSubActive, p);

            InlineBuf64<int> maxProdsBuf = default;
            InlineBuf64<sbyte> prodEditAxisBuf = default;
            InlineBuf64<byte> prodFreeMaskBuf = default;
            InlineBuf16<int> basis4Buf = default;
            InlineBuf4<bool> piv4Buf = default;
            InlineBuf4<int> v4Buf = default;
            InlineBuf256<int> basis16Buf = default;
            InlineBuf8<int> pivCol16Buf = default;
            InlineBuf16<int> row16Buf = default;

            Span<int> maxProds = maxProdsBuf;
            Span<sbyte> prodEditAxis = prodEditAxisBuf;
            Span<byte> prodFreeMask = prodFreeMaskBuf;
            Span<int> basis4 = basis4Buf;
            Span<bool> piv4 = piv4Buf;
            Span<int> v4 = v4Buf;
            Span<int> basis16 = basis16Buf[..(7 * 16)];
            Span<int> pivCol16 = pivCol16Buf[..7];
            Span<int> row16 = row16Buf;

            static bool Insert4(Span<int> v, Span<int> rref, Span<bool> hasPiv, ref int rk, int mod, ReadOnlySpan<int> invTbl)
            {
                for (int c = 0; c < 4; c++)
                {
                    if (!hasPiv[c] || v[c] == 0)
                        continue;
                    int f = v[c];
                    for (int j = c; j < 4; j++)
                        v[j] = Mod(v[j] - f * rref[4 * c + j], mod);
                }
                for (int c = 0; c < 4; c++)
                {
                    if (v[c] == 0)
                        continue;
                    int scale = invTbl[v[c]];
                    for (int j = c; j < 4; j++)
                        rref[4 * c + j] = v[j] * scale % mod;
                    hasPiv[c] = true;
                    rk++;
                    return true;
                }
                return false;
            }

            static void Insert16Cap7(Span<int> v, Span<int> basis, Span<int> pivCols, ref int rk, int mod, ReadOnlySpan<int> invTbl)
            {
                if (rk >= 7)
                    return;
                for (int r = 0; r < rk; r++)
                {
                    int pc = pivCols[r];
                    int f = v[pc];
                    if (f == 0)
                        continue;
                    int bOff = 16 * r;
                    for (int j = pc; j < 16; j++)
                        v[j] = Mod(v[j] - f * basis[bOff + j], mod);
                }
                for (int c = 0; c < 16; c++)
                {
                    if (v[c] == 0)
                        continue;
                    if (rk == 6)
                    {
                        rk = 7;
                        return;
                    }
                    int scale = invTbl[v[c]];
                    int dst = 16 * rk;
                    basis.Slice(dst, 16).Clear();
                    for (int j = c; j < 16; j++)
                        basis[dst + j] = v[j] * scale % mod;
                    pivCols[rk++] = c;
                    return;
                }
            }

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                var bc = BlockCoords216[b];
                int mc = 0;
                for (int t = 0; t < n; t++)
                {
                    ulong bit = 1UL << t;
                    bool h0 = (l0 & bit) != 0, h1 = (l1 & bit) != 0, h2 = (l2 & bit) != 0;
                    int k = editSlot[t];
                    if (k < 0)
                    {
                        if (h0 && h1 && h2)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                        continue;
                    }
                    int e = axes[k];
                    bool frozenOk = e switch
                    {
                        0 => h1 && h2,
                        1 => h2 && h0,
                        _ => h0 && h1,
                    };
                    if (!frozenOk)
                        continue;
                    byte fm = ComputeFreeMask4(blocks?[k], e, bc[e]);
                    if (fm == 0)
                    {
                        bool he = e == 0 ? h0 : e == 1 ? h1 : h2;
                        if (he)
                        {
                            maxProds[mc] = t;
                            prodEditAxis[mc] = -1;
                            prodFreeMask[mc] = 0;
                            mc++;
                        }
                    }
                    else
                    {
                        maxProds[mc] = t;
                        prodEditAxis[mc] = (sbyte)e;
                        prodFreeMask[mc] = fm;
                        mc++;
                    }
                }

                if (mc < 7)
                {
                    obstructedBlocks++;
                    continue;
                }

                bool blockBlocked = false;
                for (int a = 0; a < 3 && !blockBlocked; a++)
                {
                    basis4.Clear();
                    piv4.Clear();
                    int fixedSpanRk = 0;
                    int editOnA = 0;
                    var ca = bc[a];
                    for (int idx = 0; idx < mc; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            editOnA++;
                            continue;
                        }
                        if (fixedSpanRk < 4)
                        {
                            int off = Width * maxProds[idx] + 16 * a;
                            v4[0] = Mod(x[off + ca[0]], p);
                            v4[1] = Mod(x[off + ca[1]], p);
                            v4[2] = Mod(x[off + ca[2]], p);
                            v4[3] = Mod(x[off + ca[3]], p);
                            Insert4(v4, basis4, piv4, ref fixedSpanRk, p, inv);
                        }
                    }
                    if (fixedSpanRk + editOnA < 4)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedSpanRk < 4)
                    {
                        int reachSpanRk = fixedSpanRk;
                        for (int idx = 0; idx < mc && reachSpanRk < 4; idx++)
                        {
                            if (prodEditAxis[idx] != a)
                                continue;
                            int off = Width * maxProds[idx] + 16 * a;
                            v4[0] = Mod(x[off + ca[0]], p);
                            v4[1] = Mod(x[off + ca[1]], p);
                            v4[2] = Mod(x[off + ca[2]], p);
                            v4[3] = Mod(x[off + ca[3]], p);
                            Insert4(v4, basis4, piv4, ref reachSpanRk, p, inv);
                            byte fm = prodFreeMask[idx];
                            for (int h = 0; h < 4 && reachSpanRk < 4; h++)
                            {
                                if ((fm & (1 << h)) == 0)
                                    continue;
                                v4.Clear();
                                v4[h] = 1;
                                Insert4(v4, basis4, piv4, ref reachSpanRk, p, inv);
                            }
                        }
                        if (reachSpanRk < 4)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }

                    int bAx = (a + 1) % 3, cAx = (a + 2) % 3;
                    var cb = bc[bAx];
                    var cc = bc[cAx];
                    int fixedPairRk = 0;
                    int editPairCount = 0;
                    for (int idx = 0; idx < mc; idx++)
                    {
                        sbyte ea = prodEditAxis[idx];
                        if (ea == bAx || ea == cAx)
                        {
                            editPairCount++;
                            continue;
                        }
                        if (fixedPairRk < 7)
                        {
                            int t = maxProds[idx];
                            int offB = Width * t + 16 * bAx, offC = Width * t + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(x[offB + cb[j]], p);
                                for (int k = 0; k < 4; k++)
                                    row16[4 * j + k] = bv * Mod(x[offC + cc[k]], p) % p;
                            }
                            Insert16Cap7(row16, basis16, pivCol16, ref fixedPairRk, p, inv);
                        }
                    }
                    if (fixedPairRk + editPairCount < 7)
                    {
                        blockBlocked = true;
                        break;
                    }
                    if (fixedPairRk < 7)
                    {
                        int reachPairRk = fixedPairRk;
                        for (int idx = 0; idx < mc && reachPairRk < 7; idx++)
                        {
                            sbyte ea = prodEditAxis[idx];
                            if (ea != bAx && ea != cAx)
                                continue;
                            int t = maxProds[idx];
                            int offB = Width * t + 16 * bAx, offC = Width * t + 16 * cAx;
                            for (int j = 0; j < 4; j++)
                            {
                                int bv = Mod(x[offB + cb[j]], p);
                                for (int k = 0; k < 4; k++)
                                    row16[4 * j + k] = bv * Mod(x[offC + cc[k]], p) % p;
                            }
                            Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                            byte fm = prodFreeMask[idx];
                            if (ea == bAx)
                            {
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0)
                                        continue;
                                    row16.Clear();
                                    for (int k = 0; k < 4; k++)
                                        row16[4 * h + k] = Mod(x[offC + cc[k]], p);
                                    Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                                }
                            }
                            else
                            {
                                for (int h = 0; h < 4 && reachPairRk < 7; h++)
                                {
                                    if ((fm & (1 << h)) == 0)
                                        continue;
                                    row16.Clear();
                                    for (int j = 0; j < 4; j++)
                                        row16[4 * j + h] = Mod(x[offB + cb[j]], p);
                                    Insert16Cap7(row16, basis16, pivCol16, ref reachPairRk, p, inv);
                                }
                            }
                        }
                        if (reachPairRk < 7)
                        {
                            blockBlocked = true;
                            break;
                        }
                    }

                    int maxSigma = 0;
                    for (int idx = 0; idx < mc && maxSigma < 8; idx++)
                    {
                        if (prodEditAxis[idx] == a)
                        {
                            maxSigma += 2;
                            continue;
                        }
                        int off = Width * maxProds[idx] + 16 * a;
                        int det2 = (Mod(x[off + ca[0]], p) * Mod(x[off + ca[3]], p) -
                            Mod(x[off + ca[1]], p) * Mod(x[off + ca[2]], p)) % p;
                        maxSigma += det2 == 0 ? 1 : 2;
                    }
                    if (maxSigma < 8)
                    {
                        blockBlocked = true;
                        break;
                    }
                }

                if (blockBlocked)
                    obstructedBlocks++;
            }

            ArrayPool<int>.Shared.Return(invArr);
            return obstructedBlocks == 0;
        }
    }
}
