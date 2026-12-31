using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Each synchronous frame materializes its covers before the next frame or merge.
        // At most ten masks per block can enter this scratch map.
        [ThreadStatic]
        private static Dictionary<ulong, byte>? coverScratch;

        private static Dictionary<ulong, byte> BeginCovers()
        {
            var map = coverScratch ??= [];
            map.Clear();
            return map;
        }

        private static void RequireOutside(Dictionary<ulong, byte> map, ulong mask, byte need)
        {
            ref byte current = ref CollectionsMarshal.GetValueRefOrAddDefault(map, mask, out _);
            if (need > current)
                current = need;
        }

        private static (ulong CoLoopMask, byte NeedOutside)[] SnapshotCovers(Dictionary<ulong, byte> map)
        {
            var covers = new (ulong, byte)[map.Count];
            int i = 0;
            foreach (var pair in map)
                covers[i++] = (pair.Key, pair.Value);
            return covers;
        }

        [SkipLocalsInit]
        internal static SubproblemSummary Evaluate216SingleFrame(ReadOnlySpan<int> x, ReadOnlySpan<int> residual,
            bool fromOriginalFrame = false, int p = 0)
        {
            if (p >= 2 && !PrimeFieldSimd.IsSmallPrime(p))
                return Evaluate216SingleFrameLargeP(x, residual, fromOriginalFrame, p);

            int n = x.Length / Width;
            ulong fullMask = n >= 64 ? ulong.MaxValue : (1UL << n) - 1;
            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            Span<ulong> support = stackalloc ulong[Width];
            Span<ulong> firstBuckets = p >= 2 ? stackalloc ulong[3 * 36 * 4] : default;
            Span<ulong> lastBuckets = p >= 2 ? stackalloc ulong[3 * 36 * 4] : default;
            Span<byte> xBytes = p >= 2 ? stackalloc byte[3 * 64 * 16] : default;
            Span<byte> pairedBasis = p >= 2 ? stackalloc byte[16 * 16] : default;
            x = ReducedCoordinates(x, p);
            if (p >= 2)
            {
                PackCanonicalBytesAndSupport(x, n, xBytes, support);
                FillSubmatrixActivityAndBuckets(support, legSubActive, firstBuckets, lastBuckets);
            }
            else
            {
                FillSubmatrixActivity(x, legSubActive, support);
            }

            bool hasResidual = !residual.IsEmpty;
            Span<byte> blockResHits = stackalloc byte[256];
            if (hasResidual)
                CountBlockResidualHits(residual, blockResHits);

            var tbl = p >= 2 ? PrimeFieldSimd.GetSmallTable(p) : null;
            ref byte xBytesBase = ref (p >= 2 ? ref MemoryMarshal.GetReference(xBytes) : ref Unsafe.NullRef<byte>());
            ref ulong firstBase = ref (p >= 2 ? ref MemoryMarshal.GetReference(firstBuckets) : ref Unsafe.NullRef<ulong>());
            ref ulong lastBase = ref (p >= 2 ? ref MemoryMarshal.GetReference(lastBuckets) : ref Unsafe.NullRef<ulong>());
            ref byte basisRef = ref (p >= 2 ? ref MemoryMarshal.GetReference(pairedBasis) : ref Unsafe.NullRef<byte>());
            ref byte subCoordsRef = ref MemoryMarshal.GetArrayDataReference(SubmatrixCoords36);
            ref byte hitsRef = ref MemoryMarshal.GetReference(blockResHits);

            int minActive = n + 1;
            int deficientBlocks = 0;
            int totalDeficit = 0;
            int spanDeficientBlocks = 0;
            int spanTotalDeficit = 0;
            int pairedDeficientBlocks = 0;
            int localRankSumDeficientBlocks = 0;
            int exactBlocks = 0;
            int worstBlock = 0;
            int worstResHits = -1;
            ulong worstActive = 0, worstTwo = 0, worstOne = 0, worstZero = 0;

            int worstSpanBlock = -1;
            int worstSpanScore = int.MaxValue;
            ulong worstSpanActive = 0, worstSpanCoLoops = 0;
            int maxCoLoopNeed = 0;

            Span<ulong> defMasks = stackalloc ulong[216];
            Span<int> defIds = stackalloc int[216];
            Dictionary<ulong, byte>? coLoopNeeds = null;

            Span<byte> blockStructLb = stackalloc byte[216];
            Span<byte> blockLb = stackalloc byte[216];

            void AddCover(ulong coLoopMask, int need)
            {
                if (need <= 0)
                    return;
                if (need > maxCoLoopNeed)
                    maxCoLoopNeed = need;
                if (p < 2)
                    return;
                RequireOutside(coLoopNeeds ??= BeginCovers(), coLoopMask, (byte)need);
            }

            var triples = BlockMaskTriples216;

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = triples[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                if (count < 7)
                {
                    defMasks[deficientBlocks] = active;
                    defIds[deficientBlocks++] = b;
                    int actNeed = 7 - count;
                    totalDeficit += actNeed;
                    AddCover(active, actNeed);
                }

                int resHits = 0;
                int inexact = 0;
                if (hasResidual)
                {
                    resHits = Unsafe.Add(ref hitsRef, b);
                    if (resHits == 0)
                        exactBlocks++;
                    else
                        inexact = 1;
                }
                else if (count < 7)
                {
                    inexact = 1;
                }

                int minS = 4;
                int minP = 7;
                int minSig = 8;
                if (tbl is not null)
                {
                    ulong spanDefCoLoopUnion = 0;
                    int fOff0 = m0 << 2, fOff1 = 144 + (m1 << 2), fOff2 = 288 + (m2 << 2);

                    if (Avx2.IsSupported && count >= 8)
                    {
                        // Common hot path (count >= 8): load and mask f0, f1, f2 once and reuse across all 6 checks.
                        var vAct = Vector256.Create(active);
                        var vf0 = Vector256.LoadUnsafe(ref firstBase, (nuint)fOff0) & vAct;
                        var vf1 = Vector256.LoadUnsafe(ref firstBase, (nuint)fOff1) & vAct;
                        var vf2 = Vector256.LoadUnsafe(ref firstBase, (nuint)fOff2) & vAct;
                        var vZero = Vector256<ulong>.Zero;

                        bool leg0Ok = !Vector256.EqualsAny(vf0, vZero);
                        bool leg1Ok = !Vector256.EqualsAny(vf1, vZero);
                        bool leg2Ok = !Vector256.EqualsAny(vf2, vZero);
                        bool pair0Ok = HasSevenBucketPairsVec256(vf1, vf2);
                        bool pair1Ok = HasSevenBucketPairsVec256(vf2, vf0);
                        bool pair2Ok = HasSevenBucketPairsVec256(vf0, vf1);

                        if (!(leg0Ok & leg1Ok & leg2Ok & pair0Ok & pair1Ok & pair2Ok))
                        {
                            for (int a = 0; a < 3; a++)
                            {
                                bool lOk = a == 0 ? leg0Ok : a == 1 ? leg1Ok : leg2Ok;
                                bool pOk = a == 0 ? pair0Ok : a == 1 ? pair1Ok : pair2Ok;
                                int sRk = 4;
                                if (!lOk)
                                {
                                    int mA = a == 0 ? m0 : a == 1 ? m1 : m2;
                                    int bktOffA = a == 0 ? fOff0 : a == 1 ? fOff1 : fOff2;
                                    ref byte xA = ref Unsafe.Add(ref xBytesBase, a << 10);
                                    ref byte coordsA = ref Unsafe.Add(ref subCoordsRef, mA << 2);
                                    if (!HasFourBucketCertificate(ref Unsafe.Add(ref lastBase, bktOffA), active) &&
                                        !HasLegRank4Small(ref xA, ref coordsA, active, tbl))
                                    {
                                        sRk = Rank4WithCoLoopsSmall(ref xA, ref coordsA, active, tbl, out ulong sCoLoops);
                                        spanTotalDeficit += 4 - sRk;
                                        AddCover(sCoLoops, 4 - sRk);
                                        spanDefCoLoopUnion |= sCoLoops;
                                        if (sRk < minS)
                                            minS = sRk;
                                    }
                                }
                                if (!pOk)
                                {
                                    int bAx = a == 2 ? 0 : a + 1;
                                    int cAx = bAx == 2 ? 0 : bAx + 1;
                                    int mB = bAx == 0 ? m0 : bAx == 1 ? m1 : m2;
                                    int mC = cAx == 0 ? m0 : cAx == 1 ? m1 : m2;
                                    int bktOffB = bAx == 0 ? fOff0 : bAx == 1 ? fOff1 : fOff2;
                                    int bktOffC = cAx == 0 ? fOff0 : cAx == 1 ? fOff1 : fOff2;
                                    int pRk = RestrictedPairedRankAfterFirst(
                                        ref Unsafe.Add(ref firstBase, bktOffB), ref Unsafe.Add(ref firstBase, bktOffC),
                                        ref Unsafe.Add(ref lastBase, bktOffB), ref Unsafe.Add(ref lastBase, bktOffC),
                                        ref Unsafe.Add(ref xBytesBase, bAx << 10), ref Unsafe.Add(ref xBytesBase, cAx << 10),
                                        mB, mC, active, tbl, ref basisRef, out ulong pCoLoops);
                                    if (pRk < 7)
                                    {
                                        AddCover(pCoLoops, 7 - pRk);
                                        if (sRk == 4)
                                            spanDefCoLoopUnion |= pCoLoops;
                                        if (pRk < minP)
                                            minP = pRk;
                                    }
                                }
                            }
                        }
                    }
                    else
                    {
                        for (int a = 0; a < 3; a++)
                        {
                            int bAx = a == 2 ? 0 : a + 1;
                            int cAx = bAx == 2 ? 0 : bAx + 1;
                            int mA = a == 0 ? m0 : a == 1 ? m1 : m2;
                            int mB = bAx == 0 ? m0 : bAx == 1 ? m1 : m2;
                            int mC = cAx == 0 ? m0 : cAx == 1 ? m1 : m2;
                            ref byte xA = ref Unsafe.Add(ref xBytesBase, a << 10);
                            ref byte coordsA = ref Unsafe.Add(ref subCoordsRef, mA << 2);

                            if (count < 8)
                            {
                                ulong rank2ActiveMask = RestrictedRankTwoMaskSmall(ref xA, ref coordsA, active, tbl);
                                int sigma = count + BitOperations.PopCount(rank2ActiveMask);
                                if (sigma < 8)
                                {
                                    AddCover(rank2ActiveMask, (8 - sigma + 1) >> 1);
                                    if (sigma < minSig)
                                        minSig = sigma;
                                }
                            }

                            int bktOffA = a == 0 ? fOff0 : a == 1 ? fOff1 : fOff2;
                            int sRk;
                            ulong sCoLoops = 0;
                            if (count >= 4 &&
                                (HasFourBucketCertificate(ref Unsafe.Add(ref firstBase, bktOffA), active) ||
                                 HasFourBucketCertificate(ref Unsafe.Add(ref lastBase, bktOffA), active) ||
                                 HasLegRank4Small(ref xA, ref coordsA, active, tbl)))
                            {
                                sRk = 4;
                            }
                            else
                            {
                                sRk = Rank4WithCoLoopsSmall(ref xA, ref coordsA, active, tbl, out sCoLoops);
                                spanTotalDeficit += 4 - sRk;
                                AddCover(sCoLoops, 4 - sRk);
                                spanDefCoLoopUnion |= sCoLoops;
                                if (sRk < minS)
                                    minS = sRk;
                            }

                            int bktOffB = bAx == 0 ? fOff0 : bAx == 1 ? fOff1 : fOff2;
                            int bktOffC = cAx == 0 ? fOff0 : cAx == 1 ? fOff1 : fOff2;
                            ref ulong fbB = ref Unsafe.Add(ref firstBase, bktOffB);
                            ref ulong fbC = ref Unsafe.Add(ref firstBase, bktOffC);
                            int pRk;
                            ulong pCoLoops = 0;
                            if (count >= 7 && HasSevenBucketPairs(ref fbB, ref fbC, active))
                            {
                                pRk = 7;
                            }
                            else if (count < 7)
                            {
                                pRk = PairedRankCap7WithCoLoopsSmall(
                                    ref Unsafe.Add(ref xBytesBase, bAx << 10),
                                    ref Unsafe.Add(ref xBytesBase, cAx << 10),
                                    mB, mC, active, tbl, out pCoLoops);
                            }
                            else
                            {
                                pRk = RestrictedPairedRankAfterFirst(
                                    ref fbB, ref fbC,
                                    ref Unsafe.Add(ref lastBase, bktOffB), ref Unsafe.Add(ref lastBase, bktOffC),
                                    ref Unsafe.Add(ref xBytesBase, bAx << 10), ref Unsafe.Add(ref xBytesBase, cAx << 10),
                                    mB, mC, active, tbl, ref basisRef, out pCoLoops);
                            }
                            if (pRk < 7)
                            {
                                AddCover(pCoLoops, 7 - pRk);
                                if (sRk == 4)
                                    spanDefCoLoopUnion |= pCoLoops;
                                if (pRk < minP)
                                    minP = pRk;
                            }
                        }
                    }

                    if (minS < 4)
                    {
                        spanDeficientBlocks++;
                        if (!hasResidual)
                            inexact = 1;
                    }
                    if (minP < 7)
                    {
                        pairedDeficientBlocks++;
                        if (!hasResidual)
                            inexact = 1;
                    }
                    if (minSig < 8)
                    {
                        localRankSumDeficientBlocks++;
                        if (!hasResidual)
                            inexact = 1;
                    }
                    if (minS < 4 || minP < 7 || minSig < 8)
                    {
                        int sc = 512 * minS + 64 * minP + 8 * minSig + count - resHits;
                        if (sc < worstSpanScore)
                        {
                            worstSpanScore = sc;
                            worstSpanBlock = b;
                            worstSpanActive = active;
                            worstSpanCoLoops = spanDefCoLoopUnion;
                        }
                    }
                }
                else
                {
                    minP = Math.Min(7, count);
                    minSig = Math.Min(8, 2 * count);
                }

                int structLb = Math.Max(2 * (4 - minS), Math.Max(7 - minP, 8 - minSig));
                blockStructLb[b] = (byte)structLb;
                blockLb[b] = (byte)Math.Max(inexact, structLb);

                if (count < minActive || (count == minActive && resHits > worstResHits))
                {
                    minActive = count;
                    worstResHits = resHits;
                    worstBlock = b;
                    worstActive = active;
                    worstTwo = ((l0 & l1) | (l0 & l2) | (l1 & l2)) & ~active;
                    worstOne = (l0 ^ l1 ^ l2) & ~active;
                    worstZero = fullMask & ~(l0 | l1 | l2);
                }
            }

            ComputePartitionFloors(blockStructLb, blockLb, out int partitionFloor, out int structuralPartitionFloor);

            return new(
                minActive,
                deficientBlocks,
                totalDeficit,
                worstBlock,
                fromOriginalFrame,
                worstActive,
                worstTwo,
                worstOne,
                worstZero,
                defMasks[..deficientBlocks].ToArray(),
                defIds[..deficientBlocks].ToArray(),
                spanDeficientBlocks,
                spanTotalDeficit,
                pairedDeficientBlocks,
                exactBlocks,
                partitionFloor,
                worstSpanBlock,
                fromOriginalFrame,
                worstSpanActive,
                worstSpanCoLoops,
                maxCoLoopNeed,
                coLoopNeeds is null ? null : SnapshotCovers(coLoopNeeds),
                structuralPartitionFloor,
                partitionFloor,
                localRankSumDeficientBlocks);
        }

        [MethodImpl(MethodImplOptions.NoInlining)]
        [SkipLocalsInit]
        private static SubproblemSummary Evaluate216SingleFrameLargeP(ReadOnlySpan<int> x, ReadOnlySpan<int> residual,
            bool fromOriginalFrame, int p)
        {
            int n = x.Length / Width;
            ulong fullMask = n >= 64 ? ulong.MaxValue : (1UL << n) - 1;
            Span<ulong> legSubActive = stackalloc ulong[3 * 36];
            Span<ulong> support = stackalloc ulong[Width];
            x = ReducedCoordinates(x, p);
            FillSubmatrixActivity(x, legSubActive, support);

            int[]? cachedInv = PrimeFieldSimd.TryGetInverseTable(p);
            Span<int> invBuf = cachedInv is null ? (p <= 512 ? stackalloc int[p] : new int[p]) : default;
            if (cachedInv is null)
            {
                invBuf[0] = 0;
                for (int v = 1; v < p; v++)
                    invBuf[v] = Reciprocal(v, p);
            }
            ReadOnlySpan<int> inv = cachedInv is not null ? cachedInv : invBuf;

            bool hasResidual = !residual.IsEmpty;
            Span<byte> blockResHits = stackalloc byte[256];
            if (hasResidual)
                CountBlockResidualHits(residual, blockResHits);

            int minActive = n + 1;
            int deficientBlocks = 0;
            int totalDeficit = 0;
            int spanDeficientBlocks = 0;
            int spanTotalDeficit = 0;
            int pairedDeficientBlocks = 0;
            int localRankSumDeficientBlocks = 0;
            int exactBlocks = 0;
            int worstBlock = 0;
            int worstResHits = -1;
            ulong worstActive = 0, worstTwo = 0, worstOne = 0, worstZero = 0;

            int worstSpanBlock = -1;
            int worstSpanScore = int.MaxValue;
            ulong worstSpanActive = 0, worstSpanCoLoops = 0;
            int maxCoLoopNeed = 0;

            Span<ulong> defMasks = stackalloc ulong[216];
            Span<int> defIds = stackalloc int[216];
            Dictionary<ulong, byte>? coLoopNeeds = null;

            Span<byte> blockStructLb = stackalloc byte[216];
            Span<byte> blockLb = stackalloc byte[216];
            Span<int> actProds = stackalloc int[64];
            Span<int> legMat = stackalloc int[4 * 64];
            Span<int> pairMat = stackalloc int[16 * 64];

            void AddCover(ulong coLoopMask, int need)
            {
                if (need <= 0)
                    return;
                if (need > maxCoLoopNeed)
                    maxCoLoopNeed = need;
                RequireOutside(coLoopNeeds ??= BeginCovers(), coLoopMask, (byte)need);
            }

            for (int b = 0; b < 216; b++)
            {
                var (m0, m1, m2) = BlockMaskTriples216[b];
                ulong l0 = legSubActive[m0], l1 = legSubActive[36 + m1], l2 = legSubActive[72 + m2];
                ulong active = l0 & l1 & l2;
                int count = BitOperations.PopCount(active);
                if (count < 7)
                {
                    defMasks[deficientBlocks] = active;
                    defIds[deficientBlocks++] = b;
                    int actNeed = 7 - count;
                    totalDeficit += actNeed;
                    AddCover(active, actNeed);
                }

                int resHits = 0;
                int inexact = 0;
                if (hasResidual)
                {
                    resHits = blockResHits[b];
                    if (resHits == 0)
                        exactBlocks++;
                    else
                        inexact = 1;
                }
                else if (count < 7)
                {
                    inexact = 1;
                }

                int ac = 0;
                for (ulong bits = active; bits != 0; bits &= bits - 1)
                    actProds[ac++] = BitOperations.TrailingZeroCount(bits);
                var bc = BlockCoords216[b];
                int minS = 4;
                int minP = 7;
                int minSig = 8;
                ulong spanDefCoLoopUnion = 0;
                for (int a = 0; a < 3; a++)
                {
                    var ca = bc[a];
                    ulong rank2ActiveMask = ac < 8 ? RestrictedRankTwoMask(x, p, a, ca, actProds[..ac]) : 0;
                    int sigma = ac + BitOperations.PopCount(rank2ActiveMask);
                    if (sigma < 8)
                    {
                        AddCover(rank2ActiveMask, (8 - sigma + 1) / 2);
                        if (sigma < minSig)
                            minSig = sigma;
                    }
                    int sRk = RestrictedLegRank(x, p, a, ca, active, actProds[..ac], support, inv, legMat, out ulong sCoLoops);
                    if (sRk < 4)
                    {
                        spanTotalDeficit += 4 - sRk;
                        AddCover(sCoLoops, 4 - sRk);
                        spanDefCoLoopUnion |= sCoLoops;
                    }
                    if (sRk < minS)
                        minS = sRk;

                    int pRk = RestrictedPairedRank(x, p, a, bc, active, actProds[..ac], support, inv, pairMat, out ulong pCoLoops);
                    if (pRk < 7)
                    {
                        AddCover(pCoLoops, 7 - pRk);
                        if (sRk == 4)
                            spanDefCoLoopUnion |= pCoLoops;
                        if (pRk < minP)
                            minP = pRk;
                    }
                }
                if (minS < 4)
                {
                    spanDeficientBlocks++;
                    if (!hasResidual)
                        inexact = 1;
                }
                if (minP < 7)
                {
                    pairedDeficientBlocks++;
                    if (!hasResidual)
                        inexact = 1;
                }
                if (minSig < 8)
                {
                    localRankSumDeficientBlocks++;
                    if (!hasResidual)
                        inexact = 1;
                }
                if (minS < 4 || minP < 7 || minSig < 8)
                {
                    int sc = 512 * minS + 64 * minP + 8 * minSig + count - resHits;
                    if (sc < worstSpanScore)
                    {
                        worstSpanScore = sc;
                        worstSpanBlock = b;
                        worstSpanActive = active;
                        worstSpanCoLoops = spanDefCoLoopUnion;
                    }
                }

                int structLb = Math.Max(2 * (4 - minS), Math.Max(7 - minP, 8 - minSig));
                blockStructLb[b] = (byte)structLb;
                blockLb[b] = (byte)Math.Max(inexact, structLb);

                if (count < minActive || (count == minActive && resHits > worstResHits))
                {
                    minActive = count;
                    worstResHits = resHits;
                    worstBlock = b;
                    worstActive = active;
                    worstTwo = ((l0 & l1) | (l0 & l2) | (l1 & l2)) & ~active;
                    worstOne = (l0 ^ l1 ^ l2) & ~active;
                    worstZero = fullMask & ~(l0 | l1 | l2);
                }
            }

            ComputePartitionFloors(blockStructLb, blockLb, out int partitionFloor, out int structuralPartitionFloor);

            return new(
                minActive,
                deficientBlocks,
                totalDeficit,
                worstBlock,
                fromOriginalFrame,
                worstActive,
                worstTwo,
                worstOne,
                worstZero,
                defMasks[..deficientBlocks].ToArray(),
                defIds[..deficientBlocks].ToArray(),
                spanDeficientBlocks,
                spanTotalDeficit,
                pairedDeficientBlocks,
                exactBlocks,
                partitionFloor,
                worstSpanBlock,
                fromOriginalFrame,
                worstSpanActive,
                worstSpanCoLoops,
                maxCoLoopNeed,
                coLoopNeeds is null ? null : SnapshotCovers(coLoopNeeds),
                structuralPartitionFloor,
                partitionFloor,
                localRankSumDeficientBlocks);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static void ComputePartitionFloors(ReadOnlySpan<byte> blockStructLb, ReadOnlySpan<byte> blockLb,
            out int partitionFloor, out int structuralPartitionFloor)
        {
            ref byte stRef = ref MemoryMarshal.GetReference(blockStructLb);
            ref byte lbRef = ref MemoryMarshal.GetReference(blockLb);
            int pFloor = 0;
            int sFloor = 0;
            // DisjointPairSplits3 pairs are (pi, 5 - pi) for pi in {0, 1, 2}.
            for (int pi = 0; pi < 3; pi++)
            {
                int i0 = 36 * pi;
                int i1 = 36 * (5 - pi);
                for (int pj = 0; pj < 3; pj++)
                {
                    int j0 = 6 * pj;
                    int j1 = 6 * (5 - pj);
                    int b00 = i0 + j0, b01 = i0 + j1, b10 = i1 + j0, b11 = i1 + j1;
                    for (int pk = 0; pk < 3; pk++)
                    {
                        int k0 = pk;
                        int k1 = 5 - pk;
                        int sumStruct =
                            Unsafe.Add(ref stRef, b00 + k0) + Unsafe.Add(ref stRef, b00 + k1) +
                            Unsafe.Add(ref stRef, b01 + k0) + Unsafe.Add(ref stRef, b01 + k1) +
                            Unsafe.Add(ref stRef, b10 + k0) + Unsafe.Add(ref stRef, b10 + k1) +
                            Unsafe.Add(ref stRef, b11 + k0) + Unsafe.Add(ref stRef, b11 + k1);
                        int sumLb =
                            Unsafe.Add(ref lbRef, b00 + k0) + Unsafe.Add(ref lbRef, b00 + k1) +
                            Unsafe.Add(ref lbRef, b01 + k0) + Unsafe.Add(ref lbRef, b01 + k1) +
                            Unsafe.Add(ref lbRef, b10 + k0) + Unsafe.Add(ref lbRef, b10 + k1) +
                            Unsafe.Add(ref lbRef, b11 + k0) + Unsafe.Add(ref lbRef, b11 + k1);
                        if (sumLb > pFloor)
                            pFloor = sumLb;
                        if (sumStruct > sFloor)
                            sFloor = sumStruct;
                    }
                }
            }
            partitionFloor = pFloor;
            structuralPartitionFloor = sFloor;
        }

        [SkipLocalsInit]
        internal static SubproblemSummary Evaluate216(ReadOnlySpan<int> x, int p, int[]? basisInv48 = null, ReadOnlySpan<int> residual = default)
        {
            var cur = Evaluate216SingleFrame(x, residual, fromOriginalFrame: false, p: p);
            if (basisInv48 is not { Length: 48 } || IsIdentityFrame48(basisInv48))
                return cur;
            Span<int> origX = x.Length <= 64 * Width ? stackalloc int[x.Length] : new int[x.Length];
            RestoreOriginalFrame(x, basisInv48, p, origX);
            Span<int> origRes = residual.IsEmpty ? [] : stackalloc int[4096];
            if (!residual.IsEmpty)
                FieldResidual(origX, p, origRes);
            var orig = Evaluate216SingleFrame(origX, origRes, fromOriginalFrame: true, p: p);

            // Merge co-loop cover inequalities across both frames (product index t is invariant under basis change!).
            (ulong CoLoopMask, byte NeedOutside)[]? mergedCovers = cur.CoLoopCovers;
            if (mergedCovers is null)
            {
                mergedCovers = orig.CoLoopCovers;
            }
            else if (orig.CoLoopCovers is { Length: > 0 })
            {
                var map = BeginCovers();
                foreach (var (m, need) in mergedCovers)
                    map[m] = need;
                foreach (var (m, need) in orig.CoLoopCovers)
                    RequireOutside(map, m, need);
                mergedCovers = SnapshotCovers(map);
            }

            bool pickOrigSpan = orig.SpanDeficientBlocks > cur.SpanDeficientBlocks ||
                (orig.SpanDeficientBlocks == cur.SpanDeficientBlocks && (orig.PairedDeficientBlocks > cur.PairedDeficientBlocks ||
                    (orig.PairedDeficientBlocks == cur.PairedDeficientBlocks && orig.LocalRankSumDeficientBlocks > cur.LocalRankSumDeficientBlocks)));
            int mergedWorstSpanBlock = pickOrigSpan && orig.WorstSpanBlock >= 0 ? orig.WorstSpanBlock : cur.WorstSpanBlock;
            bool mergedWorstSpanOrig = pickOrigSpan && orig.WorstSpanBlock >= 0;
            ulong mergedWorstSpanActive = mergedWorstSpanOrig ? orig.WorstSpanActiveMask : cur.WorstSpanActiveMask;
            ulong mergedWorstSpanCoLoops = mergedWorstSpanOrig ? orig.WorstSpanCoLoopsMask : cur.WorstSpanCoLoopsMask;

            if (orig.DeficientBlocks == 0 && cur.DeficientBlocks == 0)
            {
                return cur with
                {
                    MinActive = Math.Min(cur.MinActive, orig.MinActive),
                    SpanDeficientBlocks = Math.Max(cur.SpanDeficientBlocks, orig.SpanDeficientBlocks),
                    SpanTotalDeficit = Math.Max(cur.SpanTotalDeficit, orig.SpanTotalDeficit),
                    PairedDeficientBlocks = Math.Max(cur.PairedDeficientBlocks, orig.PairedDeficientBlocks),
                    LocalRankSumDeficientBlocks = Math.Max(cur.LocalRankSumDeficientBlocks, orig.LocalRankSumDeficientBlocks),
                    ExactBlocks = cur.ExactBlocks,
                    PartitionErrorFloor = cur.PartitionErrorFloor,
                    StructuralPartitionFloor = cur.StructuralPartitionFloor,
                    OrigPartitionErrorFloor = orig.PartitionErrorFloor,
                    WorstSpanBlock = mergedWorstSpanBlock,
                    WorstSpanFromOriginalFrame = mergedWorstSpanOrig,
                    WorstSpanActiveMask = mergedWorstSpanActive,
                    WorstSpanCoLoopsMask = mergedWorstSpanCoLoops,
                    MaxCoLoopNeed = Math.Max(cur.MaxCoLoopNeed, orig.MaxCoLoopNeed),
                    CoLoopCovers = mergedCovers,
                };
            }

            var mergedMasks = new List<ulong>(cur.DeficientActiveMasks.Length + orig.DeficientActiveMasks.Length);
            var mergedIds = new List<int>(cur.DeficientBlockIds.Length + orig.DeficientBlockIds.Length);
            var seenMasks = new HashSet<ulong>();
            for (int i = 0; i < cur.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(cur.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(cur.DeficientActiveMasks[i]);
                    mergedIds.Add(cur.DeficientBlockIds[i]);
                }
            for (int i = 0; i < orig.DeficientActiveMasks.Length; i++)
                if (seenMasks.Add(orig.DeficientActiveMasks[i]))
                {
                    mergedMasks.Add(orig.DeficientActiveMasks[i]);
                    mergedIds.Add(-1 - orig.DeficientBlockIds[i]);
                }

            bool pickOrigWorst = orig.MinActive < cur.MinActive ||
                (orig.MinActive == cur.MinActive && orig.TotalDeficit > cur.TotalDeficit);
            var chosen = pickOrigWorst ? orig : cur;
            return chosen with
            {
                MinActive = Math.Min(cur.MinActive, orig.MinActive),
                DeficientBlocks = Math.Max(cur.DeficientBlocks, orig.DeficientBlocks),
                TotalDeficit = Math.Max(cur.TotalDeficit, orig.TotalDeficit),
                DeficientActiveMasks = [.. mergedMasks],
                DeficientBlockIds = [.. mergedIds],
                SpanDeficientBlocks = Math.Max(cur.SpanDeficientBlocks, orig.SpanDeficientBlocks),
                SpanTotalDeficit = Math.Max(cur.SpanTotalDeficit, orig.SpanTotalDeficit),
                PairedDeficientBlocks = Math.Max(cur.PairedDeficientBlocks, orig.PairedDeficientBlocks),
                LocalRankSumDeficientBlocks = Math.Max(cur.LocalRankSumDeficientBlocks, orig.LocalRankSumDeficientBlocks),
                ExactBlocks = cur.ExactBlocks,
                PartitionErrorFloor = cur.PartitionErrorFloor,
                StructuralPartitionFloor = cur.StructuralPartitionFloor,
                OrigPartitionErrorFloor = orig.PartitionErrorFloor,
                WorstSpanBlock = mergedWorstSpanBlock,
                WorstSpanFromOriginalFrame = mergedWorstSpanOrig,
                WorstSpanActiveMask = mergedWorstSpanActive,
                WorstSpanCoLoopsMask = mergedWorstSpanCoLoops,
                MaxCoLoopNeed = Math.Max(cur.MaxCoLoopNeed, orig.MaxCoLoopNeed),
                CoLoopCovers = mergedCovers,
            };
        }

        // Necessary condition for an exact single-step replacement on windowMask:
        // |windowMask \ A_b| >= 7 - |A_b|.
        internal static bool Violates216BlockCover(ReadOnlySpan<ulong> deficientActiveMasks, ulong windowMask)
        {
            for (int i = 0; i < deficientActiveMasks.Length; i++)
            {
                ulong a = deficientActiveMasks[i];
                int needOutside = 7 - BitOperations.PopCount(a);
                if (needOutside > 0 && BitOperations.PopCount(windowMask & ~a) < needOutside)
                    return true;
            }
            return false;
        }

        // Stronger co-loop matroid replacement cover across all 216 <2, 2, 2> subproblems:
        // enforces |S \ C_{b,a}(P)| >= 7 - rho_{b,a}(P) and |S \ L_{b,a}(P)| >= 4 - s_{b,a}(P)
        // in addition to |S \ A_b(P)| >= 7 - |A_b(P)|, remaining valid when |A_b(P)| >= 7.
        internal static bool Violates216CoLoopCover(ReadOnlySpan<(ulong CoLoopMask, byte NeedOutside)> covers, ulong windowMask)
        {
            for (int i = 0; i < covers.Length; i++)
            {
                var (coLoops, need) = covers[i];
                if (BitOperations.PopCount(windowMask & ~coLoops) < need)
                    return true;
            }
            return false;
        }
    }
}
