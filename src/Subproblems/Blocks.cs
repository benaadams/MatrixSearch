using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // 216 coordinate-pair restrictions (I, J, K) in C(4, 2)^3 mapping T_4 to <2, 2, 2>.
        // Over every field F:
        // (1) Winograd (1971): |A_b(P)| >= 7 active products on each of the 216 blocks;
        // (2) Local 4D conciseness: dim span{u_{b,r}^{(a)} : r in A_b(P)} = 4 on all 3 legs,
        //     with ||Pi_b(T_4 - P)||_0 >= 2 * (4 - min_a s_{b,a}(P)) and 27 disjoint 8-block partition floors;
        // (3) Local 16D paired-column Winograd rank: rk{u_{b,r}^{(b)} x u_{b,r}^{(c)} : r in A_b(P)} >= 7,
        //     yielding monotone co-loop matroid replacement covers |S \ C_{b,a}(P)| >= 7 - rho_{b,a}(P)
        //     and |S \ L_{b,a}(P)| >= 4 - s_{b,a}(P).
        internal static readonly int[][] IndexPairs2x2 =
        [
            [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]
        ];

        // The 3 partitions of {0, 1, 2, 3} into two complementary 2-element index pairs:
        // ({0,1}, {2,3}) -> (0, 5), ({0,2}, {1,3}) -> (1, 4), ({0,3}, {1,2}) -> (2, 3).
        private static readonly int[][] DisjointPairSplits3 =
        [
            [0, 5], [1, 4], [2, 3]
        ];

        internal static readonly ushort[] SubmatrixMasks36 = BuildSubmatrixMasks36();
        internal static readonly byte[] SubmatrixCoords36 = BuildSubmatrixCoords36();
        internal static readonly Vector128<byte>[] SubmatrixRepeatShuf36 = BuildSubmatrixRepeatShuf36();
        internal static readonly Vector128<byte>[] SubmatrixBroadcastShuf36 = BuildSubmatrixBroadcastShuf36();
        internal static readonly (int M0, int M1, int M2)[] BlockMaskTriples216 = BuildBlockTriples216();
        internal static readonly int[][][] BlockCoords216 = BuildBlockCoords216();
        internal static readonly byte[] BlockCoordsFlat216 = BuildBlockCoordsFlat216();

        // For each pair of 2-bit indices (u, v) in {0..3}^2 (key = (u << 2) | v):
        // stride-4 entry [4*key + 0] is count (1 if u != v, 3 if u == v), followed by the matching
        // pair indices scaled by 36 (for i), 6 (for j), or 1 (for k).
        private static readonly byte[] PairsContainingI36 = BuildPairsContaining(36);
        private static readonly byte[] PairsContainingJ6 = BuildPairsContaining(6);
        private static readonly byte[] PairsContainingK1 = BuildPairsContaining(1);

        private static ushort[] BuildSubmatrixMasks36()
        {
            var masks = new ushort[36];
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                {
                    ushort m = 0;
                    foreach (int i in IndexPairs2x2[r])
                        foreach (int j in IndexPairs2x2[c])
                            m |= (ushort)(1 << (4 * i + j));
                    masks[6 * r + c] = m;
                }
            return masks;
        }

        private static byte[] BuildSubmatrixCoords36()
        {
            var coords = new byte[36 * 4];
            for (int r = 0; r < 6; r++)
                for (int c = 0; c < 6; c++)
                {
                    int off = (6 * r + c) * 4;
                    int pos = 0;
                    foreach (int i in IndexPairs2x2[r])
                        foreach (int j in IndexPairs2x2[c])
                            coords[off + pos++] = (byte)(4 * i + j);
                }
            return coords;
        }

        private static Vector128<byte>[] BuildSubmatrixRepeatShuf36()
        {
            var res = new Vector128<byte>[36];
            for (int m = 0; m < 36; m++)
            {
                int o = m * 4;
                byte c0 = SubmatrixCoords36[o], c1 = SubmatrixCoords36[o + 1];
                byte c2 = SubmatrixCoords36[o + 2], c3 = SubmatrixCoords36[o + 3];
                res[m] = Vector128.Create(c0, c1, c2, c3, c0, c1, c2, c3, c0, c1, c2, c3, c0, c1, c2, c3);
            }
            return res;
        }

        private static Vector128<byte>[] BuildSubmatrixBroadcastShuf36()
        {
            var res = new Vector128<byte>[36];
            for (int m = 0; m < 36; m++)
            {
                int o = m * 4;
                byte c0 = SubmatrixCoords36[o], c1 = SubmatrixCoords36[o + 1];
                byte c2 = SubmatrixCoords36[o + 2], c3 = SubmatrixCoords36[o + 3];
                res[m] = Vector128.Create(c0, c0, c0, c0, c1, c1, c1, c1, c2, c2, c2, c2, c3, c3, c3, c3);
            }
            return res;
        }

        private static byte[] BuildPairsContaining(int scale)
        {
            var table = new byte[16 * 4];
            for (int u = 0; u < 4; u++)
                for (int v = 0; v < 4; v++)
                {
                    int key = (u << 2) | v;
                    int count = 0;
                    for (int p = 0; p < 6; p++)
                    {
                        var pair = IndexPairs2x2[p];
                        if ((pair[0] == u || pair[1] == u) && (pair[0] == v || pair[1] == v))
                            table[(key << 2) + 1 + count++] = (byte)(p * scale);
                    }
                    table[key << 2] = (byte)count;
                }
            return table;
        }

        // Transpose the term supports once. Each 2x2 restriction is the union of
        // its four coordinate masks, shared across all six choices of the third index.
        private static void FillSubmatrixActivity(ReadOnlySpan<int> x, Span<ulong> activity, int p) =>
            FillSubmatrixActivity(ReducedCoordinates(x, p), activity, stackalloc ulong[Width]);

        private static void FillCoordinateSupport(ReadOnlySpan<int> x, Span<ulong> support)
        {
            int n = x.Length / Width;
            ArgumentOutOfRangeException.ThrowIfGreaterThan(n, 64);
            support.Clear();
            ref int xRef = ref MemoryMarshal.GetReference(x);
            ref ulong sRef = ref MemoryMarshal.GetReference(support);
            for (int t = 0; t < n; t++)
            {
                ulong bit = 1UL << t;
                int row = Width * t;
                for (uint m = PrimeFieldSimd.AnyNonZeroMask16(ref Unsafe.Add(ref xRef, row)); m != 0; m &= m - 1)
                    Unsafe.Add(ref sRef, BitOperations.TrailingZeroCount(m)) |= bit;
                for (uint m = PrimeFieldSimd.AnyNonZeroMask16(ref Unsafe.Add(ref xRef, row + 16)); m != 0; m &= m - 1)
                    Unsafe.Add(ref sRef, 16 + BitOperations.TrailingZeroCount(m)) |= bit;
                for (uint m = PrimeFieldSimd.AnyNonZeroMask16(ref Unsafe.Add(ref xRef, row + 32)); m != 0; m &= m - 1)
                    Unsafe.Add(ref sRef, 32 + BitOperations.TrailingZeroCount(m)) |= bit;
            }
        }

        // Packs canonical (0..p-1) factors into axis-major 16-byte rows (axis * 1024 + t * 16)
        // while simultaneously extracting all 48 coordinate support bitmasks in a single pass.
        private static void PackCanonicalBytesAndSupport(ReadOnlySpan<int> x, int n, Span<byte> xBytes, Span<ulong> support)
        {
            ArgumentOutOfRangeException.ThrowIfGreaterThan(n, 64);
            support.Clear();
            ref int xRef = ref MemoryMarshal.GetReference(x);
            ref byte bRef = ref MemoryMarshal.GetReference(xBytes);
            ref ulong sRef = ref MemoryMarshal.GetReference(support);
            for (int t = 0; t < n; t++)
            {
                ulong bit = 1UL << t;
                int row = Width * t;
                nuint tOff = (nuint)(t << 4);

                var v0 = PrimeFieldSimd.PackLeg16ToBytes(ref Unsafe.Add(ref xRef, row));
                v0.StoreUnsafe(ref bRef, tOff);
                for (uint m = PrimeFieldSimd.NonZeroMaskBytes16(v0); m != 0; m &= m - 1)
                    Unsafe.Add(ref sRef, BitOperations.TrailingZeroCount(m)) |= bit;

                var v1 = PrimeFieldSimd.PackLeg16ToBytes(ref Unsafe.Add(ref xRef, row + 16));
                v1.StoreUnsafe(ref bRef, 1024u + tOff);
                for (uint m = PrimeFieldSimd.NonZeroMaskBytes16(v1); m != 0; m &= m - 1)
                    Unsafe.Add(ref sRef, 16 + BitOperations.TrailingZeroCount(m)) |= bit;

                var v2 = PrimeFieldSimd.PackLeg16ToBytes(ref Unsafe.Add(ref xRef, row + 32));
                v2.StoreUnsafe(ref bRef, 2048u + tOff);
                for (uint m = PrimeFieldSimd.NonZeroMaskBytes16(v2); m != 0; m &= m - 1)
                    Unsafe.Add(ref sRef, 32 + BitOperations.TrailingZeroCount(m)) |= bit;
            }
        }

        private static void FillSubmatrixActivityFromSupport(ReadOnlySpan<ulong> support, Span<ulong> activity)
        {
            ref ulong s0 = ref MemoryMarshal.GetReference(support);
            ref ulong s1 = ref Unsafe.Add(ref s0, 16);
            ref ulong s2 = ref Unsafe.Add(ref s0, 32);
            ref ulong actRef = ref MemoryMarshal.GetReference(activity);
            ref byte coords = ref MemoryMarshal.GetArrayDataReference(SubmatrixCoords36);
            for (int m = 0; m < 36; m++)
            {
                int off = m << 2;
                int c0 = Unsafe.Add(ref coords, off);
                int c1 = Unsafe.Add(ref coords, off + 1);
                int c2 = Unsafe.Add(ref coords, off + 2);
                int c3 = Unsafe.Add(ref coords, off + 3);
                Unsafe.Add(ref actRef, m) = Unsafe.Add(ref s0, c0) | Unsafe.Add(ref s0, c1) | Unsafe.Add(ref s0, c2) | Unsafe.Add(ref s0, c3);
                Unsafe.Add(ref actRef, 36 + m) = Unsafe.Add(ref s1, c0) | Unsafe.Add(ref s1, c1) | Unsafe.Add(ref s1, c2) | Unsafe.Add(ref s1, c3);
                Unsafe.Add(ref actRef, 72 + m) = Unsafe.Add(ref s2, c0) | Unsafe.Add(ref s2, c1) | Unsafe.Add(ref s2, c2) | Unsafe.Add(ref s2, c3);
            }
        }

        // Simultaneously computes submatrix activity (3 * 36 ulongs) and disjoint first-nonzero
        // and last-nonzero bucket masks (each 3 * 36 * 4 ulongs) for branchless SIMD triangular certificates.
        private static void FillSubmatrixActivityAndBuckets(ReadOnlySpan<ulong> support, Span<ulong> activity,
            Span<ulong> firstBuckets, Span<ulong> lastBuckets)
        {
            ref ulong sBase = ref MemoryMarshal.GetReference(support);
            ref ulong actRef = ref MemoryMarshal.GetReference(activity);
            ref ulong fRef = ref MemoryMarshal.GetReference(firstBuckets);
            ref ulong lRef = ref MemoryMarshal.GetReference(lastBuckets);
            ref byte coords = ref MemoryMarshal.GetArrayDataReference(SubmatrixCoords36);

            for (int a = 0; a < 3; a++)
            {
                ref ulong sA = ref Unsafe.Add(ref sBase, a << 4);
                int actBase = a * 36;
                int bBase = a * 144;
                for (int m = 0; m < 36; m++)
                {
                    int off = m << 2;
                    ulong m0 = Unsafe.Add(ref sA, Unsafe.Add(ref coords, off));
                    ulong m1 = Unsafe.Add(ref sA, Unsafe.Add(ref coords, off + 1));
                    ulong m2 = Unsafe.Add(ref sA, Unsafe.Add(ref coords, off + 2));
                    ulong m3 = Unsafe.Add(ref sA, Unsafe.Add(ref coords, off + 3));

                    ulong u01 = m0 | m1;
                    ulong u012 = u01 | m2;
                    Unsafe.Add(ref actRef, actBase + m) = u012 | m3;

                    int bo = bBase + (m << 2);
                    Unsafe.Add(ref fRef, bo) = m0;
                    Unsafe.Add(ref fRef, bo + 1) = m1 & ~m0;
                    Unsafe.Add(ref fRef, bo + 2) = m2 & ~u01;
                    Unsafe.Add(ref fRef, bo + 3) = m3 & ~u012;

                    ulong d32 = m3 | m2;
                    ulong d321 = d32 | m1;
                    Unsafe.Add(ref lRef, bo) = m3;
                    Unsafe.Add(ref lRef, bo + 1) = m2 & ~m3;
                    Unsafe.Add(ref lRef, bo + 2) = m1 & ~d32;
                    Unsafe.Add(ref lRef, bo + 3) = m0 & ~d321;
                }
            }
        }

        private static void FillSubmatrixActivity(ReadOnlySpan<int> x, Span<ulong> activity, Span<ulong> support)
        {
            FillCoordinateSupport(x, support);
            FillSubmatrixActivityFromSupport(support, activity);
        }

        private static ReadOnlySpan<int> ReducedCoordinates(ReadOnlySpan<int> x, int p, Span<int> scratch = default)
        {
            if (p < 2 || PrimeFieldSimd.AllInCanonicalRange(x, p))
                return x;
            // Build all activity masks from residues. Nonzero multiples of p are absent.
            Span<int> reduced = scratch.Length >= x.Length ? scratch[..x.Length] : GC.AllocateUninitializedArray<int>(x.Length);
            for (int i = 0; i < reduced.Length; i++)
                reduced[i] = Mod(x[i], p);
            return reduced;
        }

        private static (int M0, int M1, int M2)[] BuildBlockTriples216()
        {
            var triples = new (int, int, int)[216];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                        triples[idx++] = (6 * i + j, 6 * j + k, 6 * k + i);
            return triples;
        }

        private static int[][][] BuildBlockCoords216()
        {
            var blocks = new int[216][][];
            int idx = 0;
            for (int i = 0; i < 6; i++)
                for (int j = 0; j < 6; j++)
                    for (int k = 0; k < 6; k++)
                    {
                        blocks[idx++] =
                        [
                            RectCoords(IndexPairs2x2[i], IndexPairs2x2[j]),
                            RectCoords(IndexPairs2x2[j], IndexPairs2x2[k]),
                            RectCoords(IndexPairs2x2[k], IndexPairs2x2[i]),
                        ];
                    }
            return blocks;

            static int[] RectCoords(int[] rows, int[] cols)
            {
                int[] res = new int[4];
                int pos = 0;
                foreach (int r in rows)
                    foreach (int c in cols)
                        res[pos++] = 4 * r + c;
                return res;
            }
        }

        private static byte[] BuildBlockCoordsFlat216()
        {
            var flat = new byte[216 * 12];
            for (int b = 0; b < 216; b++)
            {
                var bc = BlockCoords216[b];
                int o = b * 12;
                for (int a = 0; a < 3; a++)
                    for (int h = 0; h < 4; h++)
                        flat[o + 4 * a + h] = (byte)bc[a][h];
            }
            return flat;
        }

        internal readonly record struct SubproblemSummary(
            int MinActive,
            int DeficientBlocks,
            int TotalDeficit,
            int WorstBlock,
            bool WorstFromOriginalFrame,
            ulong WorstActiveMask,
            ulong WorstTwoLegDonors,
            ulong WorstOneLegDonors,
            ulong WorstZeroLegDonors,
            ulong[] DeficientActiveMasks,
            int[] DeficientBlockIds,
            int SpanDeficientBlocks = 0,
            int SpanTotalDeficit = 0,
            int PairedDeficientBlocks = 0,
            int ExactBlocks = 0,
            int PartitionErrorFloor = 0,
            int WorstSpanBlock = -1,
            bool WorstSpanFromOriginalFrame = false,
            ulong WorstSpanActiveMask = 0,
            ulong WorstSpanCoLoopsMask = 0,
            int MaxCoLoopNeed = 0,
            (ulong CoLoopMask, byte NeedOutside)[]? CoLoopCovers = null,
            int StructuralPartitionFloor = 0,
            int OrigPartitionErrorFloor = 0,
            int LocalRankSumDeficientBlocks = 0);

        // Sparse SIMD residual-to-block hit scatter: scans residual[0..4095] skipping all-zero
        // 64-int / 32-int / 16-int chunks and scatters each nonzero coordinate to the 1, 3, 9, or 27
        // <2, 2, 2> blocks containing it. Each block has at most 64 coordinates so byte fits exact counts.
        internal static void CountBlockResidualHits(ReadOnlySpan<int> residual, Span<byte> blockHits216)
        {
            blockHits216[..216].Clear();
            if (residual.Length < 4096)
                return;
            ref int resRef = ref MemoryMarshal.GetReference(residual);
            ref byte hitsRef = ref MemoryMarshal.GetReference(blockHits216);
            ref byte iTbl = ref MemoryMarshal.GetArrayDataReference(PairsContainingI36);
            ref byte jTbl = ref MemoryMarshal.GetArrayDataReference(PairsContainingJ6);
            ref byte kTbl = ref MemoryMarshal.GetArrayDataReference(PairsContainingK1);

            if (Vector512.IsHardwareAccelerated)
            {
                for (int baseChunk = 0; baseChunk < 256; baseChunk += 4)
                {
                    int off = baseChunk << 4;
                    var v0 = Vector512.LoadUnsafe(ref resRef, (nuint)off);
                    var v1 = Vector512.LoadUnsafe(ref resRef, (nuint)(off + 16));
                    var v2 = Vector512.LoadUnsafe(ref resRef, (nuint)(off + 32));
                    var v3 = Vector512.LoadUnsafe(ref resRef, (nuint)(off + 48));
                    if (Vector512.EqualsAll(v0 | v1 | v2 | v3, Vector512<int>.Zero))
                        continue;
                    ScatterChunk(baseChunk, (~(uint)Vector512.Equals(v0, Vector512<int>.Zero).ExtractMostSignificantBits()) & 0xFFFFu,
                        ref hitsRef, ref iTbl, ref jTbl, ref kTbl);
                    ScatterChunk(baseChunk + 1, (~(uint)Vector512.Equals(v1, Vector512<int>.Zero).ExtractMostSignificantBits()) & 0xFFFFu,
                        ref hitsRef, ref iTbl, ref jTbl, ref kTbl);
                    ScatterChunk(baseChunk + 2, (~(uint)Vector512.Equals(v2, Vector512<int>.Zero).ExtractMostSignificantBits()) & 0xFFFFu,
                        ref hitsRef, ref iTbl, ref jTbl, ref kTbl);
                    ScatterChunk(baseChunk + 3, (~(uint)Vector512.Equals(v3, Vector512<int>.Zero).ExtractMostSignificantBits()) & 0xFFFFu,
                        ref hitsRef, ref iTbl, ref jTbl, ref kTbl);
                }
                return;
            }
            if (Vector256.IsHardwareAccelerated)
            {
                for (int baseChunk = 0; baseChunk < 256; baseChunk += 2)
                {
                    int off = baseChunk << 4;
                    var a0 = Vector256.LoadUnsafe(ref resRef, (nuint)off);
                    var a1 = Vector256.LoadUnsafe(ref resRef, (nuint)(off + 8));
                    var b0 = Vector256.LoadUnsafe(ref resRef, (nuint)(off + 16));
                    var b1 = Vector256.LoadUnsafe(ref resRef, (nuint)(off + 24));
                    if (Vector256.EqualsAll(a0 | a1 | b0 | b1, Vector256<int>.Zero))
                        continue;
                    uint m0 = (~(Vector256.Equals(a0, Vector256<int>.Zero).ExtractMostSignificantBits() |
                        (Vector256.Equals(a1, Vector256<int>.Zero).ExtractMostSignificantBits() << 8))) & 0xFFFFu;
                    uint m1 = (~(Vector256.Equals(b0, Vector256<int>.Zero).ExtractMostSignificantBits() |
                        (Vector256.Equals(b1, Vector256<int>.Zero).ExtractMostSignificantBits() << 8))) & 0xFFFFu;
                    ScatterChunk(baseChunk, m0, ref hitsRef, ref iTbl, ref jTbl, ref kTbl);
                    ScatterChunk(baseChunk + 1, m1, ref hitsRef, ref iTbl, ref jTbl, ref kTbl);
                }
                return;
            }
            for (int chunk = 0; chunk < 256; chunk++)
            {
                uint mask = PrimeFieldSimd.AnyNonZeroMask16(ref Unsafe.Add(ref resRef, chunk << 4));
                if (mask != 0)
                    ScatterChunk(chunk, mask, ref hitsRef, ref iTbl, ref jTbl, ref kTbl);
            }

            [MethodImpl(MethodImplOptions.AggressiveInlining)]
            static void ScatterChunk(int chunk, uint nzMask, ref byte hitsRef, ref byte iTbl, ref byte jTbl, ref byte kTbl)
            {
                if (nzMask == 0)
                    return;
                int c0 = chunk >> 4;
                int c1 = chunk & 15;
                int r0Shifted = c0 & 0xC;
                int k1Shifted = (c1 & 3) << 2;
                int jOff = (((c0 & 3) << 2) | (c1 >> 2)) << 2;
                int jCnt = Unsafe.Add(ref jTbl, jOff);
                int j0 = Unsafe.Add(ref jTbl, jOff + 1);

                for (; nzMask != 0; nzMask &= nzMask - 1)
                {
                    int c2 = BitOperations.TrailingZeroCount(nzMask);
                    int iOff = (r0Shifted | (c2 & 3)) << 2;
                    int kOff = (k1Shifted | (c2 >> 2)) << 2;
                    int iCnt = Unsafe.Add(ref iTbl, iOff);
                    int kCnt = Unsafe.Add(ref kTbl, kOff);
                    if ((iCnt | jCnt | kCnt) == 1)
                    {
                        Unsafe.Add(ref hitsRef, Unsafe.Add(ref iTbl, iOff + 1) + j0 + Unsafe.Add(ref kTbl, kOff + 1))++;
                        continue;
                    }
                    for (int ii = 1; ii <= iCnt; ii++)
                    {
                        int i36 = Unsafe.Add(ref iTbl, iOff + ii);
                        for (int jj = 1; jj <= jCnt; jj++)
                        {
                            int ij = i36 + Unsafe.Add(ref jTbl, jOff + jj);
                            for (int kk = 1; kk <= kCnt; kk++)
                                Unsafe.Add(ref hitsRef, ij + Unsafe.Add(ref kTbl, kOff + kk))++;
                        }
                    }
                }
            }
        }

        // Count how many of the 216 <2, 2, 2> blocks compute T_2 with zero error in the given residual.
        [SkipLocalsInit]
        internal static int CountExactBlocksFromResidual(ReadOnlySpan<int> residual)
        {
            if (residual.Length < 4096)
                return 0;
            Span<byte> hits = stackalloc byte[256];
            CountBlockResidualHits(residual, hits);
            ref byte hRef = ref MemoryMarshal.GetReference(hits);
            int exact = 0;
            if (Vector512.IsHardwareAccelerated)
            {
                hits[216..].Fill(1);
                exact += BitOperations.PopCount(Vector512.Equals(Vector512.LoadUnsafe(ref hRef), Vector512<byte>.Zero).ExtractMostSignificantBits());
                exact += BitOperations.PopCount(Vector512.Equals(Vector512.LoadUnsafe(ref hRef, 64), Vector512<byte>.Zero).ExtractMostSignificantBits());
                exact += BitOperations.PopCount(Vector512.Equals(Vector512.LoadUnsafe(ref hRef, 128), Vector512<byte>.Zero).ExtractMostSignificantBits());
                exact += BitOperations.PopCount(Vector512.Equals(Vector512.LoadUnsafe(ref hRef, 192), Vector512<byte>.Zero).ExtractMostSignificantBits());
                return exact;
            }
            if (Vector256.IsHardwareAccelerated)
            {
                hits[216..].Fill(1);
                for (nuint o = 0; o < 224; o += 32)
                    exact += BitOperations.PopCount(Vector256.Equals(Vector256.LoadUnsafe(ref hRef, o), Vector256<byte>.Zero).ExtractMostSignificantBits());
                return exact;
            }
            for (int b = 0; b < 216; b++)
                if (Unsafe.Add(ref hRef, b) == 0)
                    exact++;
            return exact;
        }

        [SkipLocalsInit]
        internal static bool BlocksAreExact(ReadOnlySpan<int> x, int p, ReadOnlySpan<int> blockIds, ReadOnlySpan<int> precomputedResidual = default)
        {
            if (blockIds.IsEmpty)
                return true;
            if (!precomputedResidual.IsEmpty && precomputedResidual.Length < 4096)
                throw new ArgumentOutOfRangeException(nameof(precomputedResidual));
            ArgumentOutOfRangeException.ThrowIfNotEqual(x.Length % Width, 0, nameof(x));
            int n = x.Length / Width;
            Span<int> act = n <= 64 ? stackalloc int[64] : new int[n];
            ref byte flatRef = ref MemoryMarshal.GetArrayDataReference(BlockCoordsFlat216);
            ref int xRef = ref MemoryMarshal.GetReference(x);
            for (int bi = 0; bi < blockIds.Length; bi++)
            {
                int b = blockIds[bi];
                if ((uint)b >= 216)
                    continue;
                int bOff = b * 12;
                if (!precomputedResidual.IsEmpty)
                {
                    ref int resRef = ref MemoryMarshal.GetReference(precomputedResidual);
                    for (int i0 = 0; i0 < 4; i0++)
                    {
                        int u0 = Unsafe.Add(ref flatRef, bOff + i0) << 8;
                        for (int i1 = 0; i1 < 4; i1++)
                        {
                            int u01 = u0 | (Unsafe.Add(ref flatRef, bOff + 4 + i1) << 4);
                            for (int i2 = 0; i2 < 4; i2++)
                                if (Unsafe.Add(ref resRef, u01 | Unsafe.Add(ref flatRef, bOff + 8 + i2)) != 0)
                                    return false;
                        }
                    }
                    continue;
                }

                int ac = 0;
                int a0 = Unsafe.Add(ref flatRef, bOff), a1 = Unsafe.Add(ref flatRef, bOff + 1), a2 = Unsafe.Add(ref flatRef, bOff + 2), a3 = Unsafe.Add(ref flatRef, bOff + 3);
                int b0 = Unsafe.Add(ref flatRef, bOff + 4), b1 = Unsafe.Add(ref flatRef, bOff + 5), b2 = Unsafe.Add(ref flatRef, bOff + 6), b3 = Unsafe.Add(ref flatRef, bOff + 7);
                int c0 = Unsafe.Add(ref flatRef, bOff + 8), c1 = Unsafe.Add(ref flatRef, bOff + 9), c2 = Unsafe.Add(ref flatRef, bOff + 10), c3 = Unsafe.Add(ref flatRef, bOff + 11);
                for (int t = 0; t < n; t++)
                {
                    int off = Width * t;
                    if ((Unsafe.Add(ref xRef, off + a0) | Unsafe.Add(ref xRef, off + a1) | Unsafe.Add(ref xRef, off + a2) | Unsafe.Add(ref xRef, off + a3)) == 0)
                        continue;
                    if ((Unsafe.Add(ref xRef, off + 16 + b0) | Unsafe.Add(ref xRef, off + 16 + b1) | Unsafe.Add(ref xRef, off + 16 + b2) | Unsafe.Add(ref xRef, off + 16 + b3)) == 0)
                        continue;
                    if ((Unsafe.Add(ref xRef, off + 32 + c0) | Unsafe.Add(ref xRef, off + 32 + c1) | Unsafe.Add(ref xRef, off + 32 + c2) | Unsafe.Add(ref xRef, off + 32 + c3)) == 0)
                        continue;
                    act[ac++] = t;
                }
                if (ac < 7)
                    return false;
                for (int i0 = 0; i0 < 4; i0++)
                {
                    int u0 = Unsafe.Add(ref flatRef, bOff + i0);
                    for (int i1 = 0; i1 < 4; i1++)
                    {
                        int u1 = Unsafe.Add(ref flatRef, bOff + 4 + i1);
                        for (int i2 = 0; i2 < 4; i2++)
                        {
                            int u2 = Unsafe.Add(ref flatRef, bOff + 8 + i2);
                            int want = (u0 & 3) == (u1 >> 2) && (u1 & 3) == (u2 >> 2) && (u2 & 3) == (u0 >> 2) ? 1 : 0;
                            int got = 0;
                            for (int idx = 0; idx < ac; idx++)
                            {
                                int off = Width * act[idx];
                                int v0 = Unsafe.Add(ref xRef, off + u0);
                                if (v0 == 0)
                                    continue;
                                int v1 = Unsafe.Add(ref xRef, off + 16 + u1);
                                if (v1 == 0)
                                    continue;
                                int v2 = Unsafe.Add(ref xRef, off + 32 + u2);
                                if (v2 == 0)
                                    continue;
                                got += (int)((long)v0 * v1 % p * v2 % p);
                            }
                            if (Mod(want - got, p) != 0)
                                return false;
                        }
                    }
                }
            }
            return true;
        }
    }
}
