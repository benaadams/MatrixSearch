using System.Buffers;
using System.Buffers.Binary;
using System.Runtime.CompilerServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        internal readonly record struct HomogeneousCheck(int NewSpill, int RatioMismatch, bool LinearCompatible)
        {
            internal int Violations => NewSpill + RatioMismatch;
            internal bool Quiet => Violations == 0;
        }

        // Compact hybrid sparse/dense upper-triangular Jacobian basis:
        // Lengths[cur] == 0: no pivot; < 0: -count sparse entries in Sparse[Offsets[cur]..];
        // > 0: dense byte slice of length Lengths[cur] in Dense[Offsets[cur]..] covering [cur..cur+len-1].
        internal sealed class JacobianPivotRows(int[] offsets, int[] lengths, ushort[] sparse, byte[] dense)
        {
            internal readonly int[] Offsets = offsets;
            internal readonly int[] Lengths = lengths;
            internal readonly ushort[] Sparse = sparse;
            internal readonly byte[] Dense = dense;

            internal static JacobianPivotRows FromSparse(ushort[]?[] rows)
            {
                int total = 0;
                for (int i = 0; i < rows.Length; i++)
                    if (rows[i] is { Length: > 0 } r)
                        total += r.Length;
                int[] offsets = new int[rows.Length];
                int[] lengths = new int[rows.Length];
                ushort[] sparse = new ushort[total];
                int pos = 0;
                for (int i = 0; i < rows.Length; i++)
                {
                    if (rows[i] is not { Length: > 0 } r)
                        continue;
                    offsets[i] = pos;
                    lengths[i] = -r.Length;
                    r.CopyTo(sparse, pos);
                    pos += r.Length;
                }
                return new(offsets, lengths, sparse, []);
            }
        }

        // All reductions use the parent's J. K_0 annihilates a candidate residual precisely
        // when its remainder is a scalar multiple of the parent's remainder.
        internal sealed class HomogeneousQuotient(int p, JacobianPivotRows rows, byte[] parent)
        {
            internal HomogeneousQuotient(int p, ushort[]?[] rows, byte[] parent)
                : this(p, JacobianPivotRows.FromSparse(rows), parent)
            {
            }
            private readonly int anchor = Array.FindIndex(parent, v => v != 0);
            private readonly PrimeFieldSimd.SmallModTable table = PrimeFieldSimd.IsSmallPrime(p)
                ? PrimeFieldSimd.GetSmallTable(p)
                : throw new ArgumentException("Expected a small prime modulus in [2, 13].", nameof(p));
            internal const int MaxFeedback = 6;

            internal ReadOnlySpan<byte> ParentRemainder => parent;
            internal PrimeFieldSimd.SmallModTable Table => table;

            internal void ReduceToRemainder(ReadOnlySpan<int> residual, Span<byte> reduced)
            {
                for (int i = 0; i < 4096; i++)
                    reduced[i] = (byte)Mod(residual[i], p);
                ReduceInPlaceFrom(reduced, 0);
            }

            private void ReduceInPlaceFrom(Span<byte> reduced, int startCell)
            {
                byte[] modP = table.ModP;
                int[] offsets = rows.Offsets;
                int[] lengths = rows.Lengths;
                ushort[] sparse = rows.Sparse;
                byte[] dense = rows.Dense;

                for (int i = startCell; i < 4096; i++)
                {
                    if ((i & 7) == 0 && i <= 4088 && BinaryPrimitives.ReadUInt64LittleEndian(reduced.Slice(i, 8)) == 0)
                    {
                        i += 7;
                        continue;
                    }
                    byte v = reduced[i];
                    if (v == 0)
                        continue;
                    int plen = lengths[i];
                    if (plen == 0)
                        continue;
                    int mult = p - v;
                    int off = offsets[i];
                    if (plen > 0)
                    {
                        int vecStart = i & ~63;
                        PrimeFieldSimd.RowAddMulModSmall64(reduced.Slice(vecStart, plen), dense.AsSpan(off, plen), mult, table);
                    }
                    else
                    {
                        int count = -plen;
                        reduced[i] = 0;
                        for (int k = 1; k < count; k++)
                        {
                            ushort pk = sparse[off + k];
                            int j = pk >> 4;
                            reduced[j] = modP[reduced[j] + mult * (pk & 15)];
                        }
                    }
                }
            }

            // Reduces a sparse tensor column (packed as (cell << 4) | val, 1 <= val < p) modulo im(J(P_parent)),
            // starting elimination at min(cell) and writing nonzero non-pivot remainder entries to outPacked.
            internal int ReduceSparseColumn(ReadOnlySpan<ushort> rawPacked, Span<byte> scratch4096, Span<ushort> outPacked)
            {
                if (rawPacked.IsEmpty)
                    return 0;
                int minCell = 4096;
                for (int i = 0; i < rawPacked.Length; i++)
                {
                    int c = rawPacked[i] >> 4;
                    if (c < minCell)
                        minCell = c;
                }
                scratch4096[(minCell & ~63)..4096].Clear();
                byte[] modP = table.ModP;
                for (int i = 0; i < rawPacked.Length; i++)
                {
                    ushort pk = rawPacked[i];
                    int c = pk >> 4;
                    scratch4096[c] = modP[scratch4096[c] + (pk & 15)];
                }
                ReduceInPlaceFrom(scratch4096, minCell);
                int outLen = 0;
                for (int i = minCell; i < 4096; i++)
                {
                    if ((i & 7) == 0 && i <= 4088 && BinaryPrimitives.ReadUInt64LittleEndian(scratch4096.Slice(i, 8)) == 0)
                    {
                        i += 7;
                        continue;
                    }
                    byte rv = scratch4096[i];
                    if (rv != 0)
                        outPacked[outLen++] = (ushort)((i << 4) | rv);
                }
                return outLen;
            }

            internal HomogeneousCheck ScoreRemainder(ReadOnlySpan<byte> reduced)
            {
                byte[] modP = table.ModP;
                int inv = anchor < 0 ? 0 : table.Inv[parent[anchor]];
                int ratio = anchor < 0 ? 0 : modP[reduced[anchor] * inv];
                int ns = 0, nm = 0;
                for (int i = 0; i < 4096; i++)
                {
                    byte pv = parent[i];
                    if (pv == 0)
                    {
                        if (reduced[i] != 0)
                            ns++;
                    }
                    else if (reduced[i] != modP[ratio * pv])
                    {
                        nm++;
                    }
                }
                return new(ns, nm, ns == 0 && nm == 0 && ratio == 0);
            }

            internal HomogeneousCheck Check(int[] residual, List<(int Cell, int Weight)[]>? cuts = null)
            {
                byte[] reducedArr = ArrayPool<byte>.Shared.Rent(4096);
                Span<byte> reduced = reducedArr.AsSpan(0, 4096);
                byte[] modP = table.ModP;
                ReduceToRemainder(residual, reduced);

                int inv = anchor < 0 ? 0 : table.Inv[parent[anchor]];
                int ratio = anchor < 0 ? 0 : modP[reduced[anchor] * inv];
                InlineBuf8<int> spillBuf = default;
                InlineBuf8<int> mismatchBuf = default;
                Span<int> spill = spillBuf;
                Span<int> mismatch = mismatchBuf;
                int ns = 0, nm = 0;
                for (int i = 0; i < 4096; i++)
                {
                    byte pv = parent[i];
                    if (pv == 0)
                    {
                        if (reduced[i] == 0)
                            continue;
                        if (ns < MaxFeedback)
                            spill[ns] = i;
                        ns++;
                    }
                    else if (reduced[i] != modP[ratio * pv])
                    {
                        if (nm < MaxFeedback)
                            mismatch[nm] = i;
                        nm++;
                    }
                }

                ArrayPool<byte>.Shared.Return(reducedArr);

                // Interleave both kinds so new support cannot crowd out violated old ratios.
                if (cuts != null)
                    for (int i = 0; i < Math.Max(ns, nm) && cuts.Count < MaxFeedback; i++)
                    {
                        if (i < nm)
                            cuts.Add(LiftGuard(mismatch[i], inv));
                        if (i < ns && cuts.Count < MaxFeedback)
                            cuts.Add(LiftGuard(spill[i], inv));
                    }
                return new(ns, nm, ns == 0 && nm == 0 && ratio == 0);
            }

            // Pull back e_i - (parent_i / parent_anchor) e_anchor through the pivot elimination.
            private (int Cell, int Weight)[] LiftGuard(int cell, int inv)
            {
                byte[] wArr = ArrayPool<byte>.Shared.Rent(4096);
                Span<byte> w = wArr.AsSpan(0, cell + 1);
                w.Clear();
                w[cell] = 1;
                if (parent[cell] != 0)
                    w[anchor] = (byte)Mod(-parent[cell] * inv, p);

                int[] offsets = rows.Offsets;
                int[] lengths = rows.Lengths;
                ushort[] sparse = rows.Sparse;
                byte[] dense = rows.Dense;
                int wCount = 1 + (parent[cell] != 0 && anchor != cell ? 1 : 0);
                for (int k = cell - 1; k >= 0; k--)
                {
                    int plen = lengths[k];
                    if (plen == 0)
                        continue;
                    int off = offsets[k];
                    int dot = 0;
                    if (plen > 0)
                    {
                        int vecStart = k & ~63;
                        int skip = (k - vecStart) + 1;
                        int lim = Math.Min(plen - skip, cell - k);
                        if (lim > 0)
                            dot = PrimeFieldSimd.DotBytesSmall(dense.AsSpan(off + skip, lim), w.Slice(k + 1, lim));
                    }
                    else
                    {
                        int count = -plen;
                        for (int j = 1; j < count; j++)
                        {
                            ushort pk = sparse[off + j];
                            int col = pk >> 4;
                            if (col > cell)
                                break;
                            byte wc = w[col];
                            if (wc != 0)
                                dot += (pk & 15) * wc;
                        }
                    }
                    int wk = PrimeFieldSimd.ModSmallPositive(dot, table);
                    if (wk != 0)
                    {
                        byte neg = (byte)(p - wk);
                        if (w[k] == 0)
                            wCount++;
                        w[k] = neg;
                    }
                }
                var guard = new (int Cell, int Weight)[wCount];
                int pos = 0;
                for (int i = 0; i <= cell; i++)
                    if (w[i] != 0)
                        guard[pos++] = (i, w[i]);
                ArrayPool<byte>.Shared.Return(wArr);
                return pos == wCount ? guard : guard[..pos];
            }
        }

        internal static HomogeneousQuotient ParentReduction(MultiWitnessProfile profile, int[] x, int[] residual,
            [CallerMemberName] string caller = "")
        {
            var slot = profile.Reduction ?? throw new InvalidOperationException("Expected a nonzero parent remainder.");
            var counters = CountersForJacobian(caller);
            if (!slot.TryGetTarget(out var cached))
            {
                // Serialize reconstruction only for this parent, including all truncated views of its witnesses.
                lock (slot)
                {
                    if (!slot.TryGetTarget(out cached))
                    {
                        Interlocked.Increment(ref counters.ReductionRebuilds);
                        BuildJacobianProfile(x, profile.P, profile.ContentHash, profile.Witnesses.Length, residual,
                            retainReduction: true, counters, profile, out var reduction);
                        return reduction ?? throw new InvalidOperationException("Expected a nonzero parent remainder.");
                    }
                }
            }
            Interlocked.Increment(ref counters.ReductionHits);
            return cached;
        }
    }
}
