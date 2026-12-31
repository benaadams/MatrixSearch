using System.Buffers;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Quotient-projected relaxed bilinear support feasibility result for a set S of (product, fixedAxis) slots:
        // tests whether R_0 in im J(x) + sum_{(t,f) in S} tau_f(L_f(x_t) x F_p^16 x F_p^16) by projecting each mode a
        // modulo U_a = span{L_a(x_t) : (t, a) in S}. When Compatible is false, Separator is an exact original-coordinate
        // witness w in F_p^4096 satisfying w^T J(x) = 0, w^T tau_f(L_f(x_t) x V x V) = 0 for all (t,f) in S, and w^T R_0 = 1.
        internal readonly record struct ProjectedSupportResult(
            bool Compatible,
            int DimensionsRemoved,
            int UnreachableCells,
            int ReducedNormalWeight,
            (int Cell, int Weight)[] Separator);

        internal readonly record struct ProjectionOp(int Axis, int Pivot, int[] NormalizedLeg);

        internal sealed class IncrementalProjectionState : IDisposable
        {
            internal readonly int P;
            internal readonly int N;
            internal readonly int[] ProjectedX;
            internal readonly int[] ProjectedResidual;
            internal readonly List<ProjectionOp> Ops;
            internal readonly ushort[] PivotMasks = new ushort[3];
            private readonly PrimeFieldSimd.SmallModTable table;

            internal IncrementalProjectionState(ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual)
            {
                if (!PrimeFieldSimd.IsSmallPrime(p))
                    throw new ArgumentException("Expected a small prime modulus in [2, 13].", nameof(p));
                P = p;
                N = baseX.Length / Width;
                table = PrimeFieldSimd.GetSmallTable(p);
                ProjectedX = ArrayPool<int>.Shared.Rent(baseX.Length);
                ProjectedResidual = ArrayPool<int>.Shared.Rent(4096);
                Ops = new List<ProjectionOp>(16);
                for (int i = 0; i < baseX.Length; i++)
                    ProjectedX[i] = Mod(baseX[i], p);
                for (int u = 0; u < 4096; u++)
                    ProjectedResidual[u] = Mod(residual[u], p);
            }

            internal int DimensionsRemoved => Ops.Count;

            public void Dispose()
            {
                ArrayPool<int>.Shared.Return(ProjectedX);
                ArrayPool<int>.Shared.Return(ProjectedResidual);
            }

            // Returns true iff L_fixedAxis(x_prod) is linearly independent of all already-added fixed legs on fixedAxis.
            internal bool HasIndependentFixedLeg(int prod, int fixedAxis)
            {
                int off = Width * prod + 16 * fixedAxis;
                for (int c = 0; c < 16; c++)
                    if (ProjectedX[off + c] != 0)
                        return true;
                return false;
            }

            // Appends slot (prod, fixedAxis) to U_{fixedAxis} and projects both factors and residual in O(R + 256).
            // Returns true iff the slot removed a genuinely new fixed-leg dimension.
            internal bool AddSlot(int prod, int fixedAxis)
            {
                int off = Width * prod + 16 * fixedAxis;
                int pivot = -1;
                for (int c = 0; c < 16; c++)
                {
                    if (ProjectedX[off + c] != 0)
                    {
                        pivot = c;
                        break;
                    }
                }
                if (pivot < 0)
                    return false;

                byte[] modP = table.ModP;
                int scale = table.Inv[ProjectedX[off + pivot]];
                int[] normLeg = new int[16];
                for (int c = 0; c < 16; c++)
                    normLeg[c] = modP[ProjectedX[off + c] * scale];

                var op = new ProjectionOp(fixedAxis, pivot, normLeg);
                Ops.Add(op);
                PivotMasks[fixedAxis] |= (ushort)(1 << pivot);

                int xLen = N * Width;
                for (int j = 16 * fixedAxis; j < xLen; j += Width)
                {
                    int pv = ProjectedX[j + pivot];
                    if (pv == 0)
                        continue;
                    int mul = P - pv;
                    for (int k = 0; k < 16; k++)
                    {
                        int nk = normLeg[k];
                        if (nk != 0)
                            ProjectedX[j + k] = modP[ProjectedX[j + k] + mul * nk];
                    }
                }

                ApplyTensorOp(ProjectedResidual, P, table, op, transpose: false);
                return true;
            }

            internal ProjectedSupportResult Evaluate(bool reachOnly)
            {
                int unreachable = CountProjectedUnreachable(out int firstUnreachableCell);
                if (unreachable > 0)
                {
                    int rw = table.Inv[ProjectedResidual[firstUnreachableCell]];
                    var sep = PullBackWitness([(firstUnreachableCell, rw)]);
                    return new(false, Ops.Count, unreachable, unreachable, sep);
                }
                if (reachOnly)
                    return new(true, Ops.Count, 0, 0, []);

                int normalWeight = ReduceProjectedJacobian(out var projWitness);
                if (normalWeight == 0 || projWitness.Length == 0)
                    return new(true, Ops.Count, 0, 0, []);

                var fullSep = PullBackWitness(projWitness);
                return new(false, Ops.Count, 0, normalWeight, fullSep);
            }

            private int CountProjectedUnreachable(out int firstCell)
            {
                InlineBuf48<ulong> masksBuf = default;
                Span<ulong> masks = masksBuf;
                int xLen = N * Width;
                for (int t = 0, baseT = 0; t < N && baseT < xLen; t++, baseT += Width)
                {
                    ulong bit = 1UL << t;
                    for (int h = 0; h < Width; h++)
                        if (ProjectedX[baseT + h] != 0)
                            masks[h] |= bit;
                }

                int misses = 0;
                firstCell = -1;
                for (int u = 0; u < 4096; u++)
                {
                    if (ProjectedResidual[u] == 0)
                        continue;
                    ulong a = masks[u >> 8];
                    ulong b = masks[16 + ((u >> 4) & 15)];
                    ulong c = masks[32 + (u & 15)];
                    if (((a & b) | (a & c) | (b & c)) == 0)
                    {
                        if (firstCell < 0)
                            firstCell = u;
                        misses++;
                    }
                }
                return misses;
            }

            // Eliminate Pi_S(R_0) against Pi_S(im J(x)) using pooled hybrid sparse/dense SIMD arenas,
            // skipping pivot coordinates in PivotMasks[a] where projected slices vanish identically.
            private int ReduceProjectedJacobian(out (int Cell, int Weight)[] sparsestProjectedWitness)
            {
                sparsestProjectedWitness = [];
                int rMin = 4096, rMax = -1;
                for (int u = 0; u < 4096; u++)
                {
                    if (ProjectedResidual[u] != 0)
                    {
                        if (u < rMin)
                            rMin = u;
                        rMax = u;
                    }
                }
                if (rMin > rMax)
                    return 0;

                byte[] modP = table.ModP;
                byte[] inv = table.Inv;
                int xLen = N * Width;
                byte[] xModArr = ArrayPool<byte>.Shared.Rent(xLen);
                Span<byte> xMod = xModArr.AsSpan(0, xLen);
                PrimeFieldSimd.NarrowCanonicalIntsToBytes(ProjectedX.AsSpan(0, xLen), xMod);

                int[] pivOffArr = ArrayPool<int>.Shared.Rent(4096);
                int[] pivLenArr = ArrayPool<int>.Shared.Rent(4096);
                byte[] workArr = ArrayPool<byte>.Shared.Rent(4096);
                byte[] rowTouchedArr = ArrayPool<byte>.Shared.Rent(4096);
                ushort[] sparseArena = ArrayPool<ushort>.Shared.Rent(65536);
                byte[] denseArena = ArrayPool<byte>.Shared.Rent(1 << 20);
                int sPos = 0, dPos = 0;

                Span<int> pivOff = pivOffArr.AsSpan(0, 4096);
                Span<int> pivLen = pivLenArr.AsSpan(0, 4096);
                Span<byte> work = workArr.AsSpan(0, 4096);
                Span<byte> rowTouched = rowTouchedArr.AsSpan(0, 4096);

                _ = BuildHybridJacobianBasis(
                    xMod, N, P, table, PivotMasks, pivOff, pivLen, rowTouched, work,
                    ref sparseArena, ref sPos, ref denseArena, ref dPos);

                ArrayPool<byte>.Shared.Return(xModArr);

                for (int u = rMin; u <= rMax; u++)
                    work[u] = (byte)ProjectedResidual[u];

                int normalWeight = 0;
                int chosenCell = -1;
                byte chosenVal = 0;
                bool chosenZeroRow = false;
                for (int cur = rMin; cur <= rMax; cur++)
                {
                    byte f = work[cur];
                    if (f == 0)
                        continue;
                    int plen = pivLen[cur];
                    if (plen == 0)
                    {
                        normalWeight++;
                        bool isZero = rowTouched[cur] == 0;
                        if (chosenCell < 0 || (isZero && !chosenZeroRow))
                        {
                            chosenCell = cur;
                            chosenVal = f;
                            chosenZeroRow = isZero;
                        }
                        continue;
                    }
                    int mult = P - f;
                    int off = pivOff[cur];
                    if (plen > 0)
                    {
                        int vecStart = cur & ~63;
                        PrimeFieldSimd.RowAddMulModSmall64(work.Slice(vecStart, plen), denseArena.AsSpan(off, plen), mult, table);
                        int lastCol = vecStart + plen - 1;
                        if (lastCol > rMax)
                            rMax = lastCol;
                    }
                    else
                    {
                        int count = -plen;
                        work[cur] = 0;
                        for (int rIdx = 1; rIdx < count; rIdx++)
                        {
                            ushort pk = sparseArena[off + rIdx];
                            int colCell = pk >> 4;
                            work[colCell] = modP[work[colCell] + mult * (pk & 15)];
                        }
                        int lastCol = sparseArena[off + count - 1] >> 4;
                        if (lastCol > rMax)
                            rMax = lastCol;
                    }
                }

                if (normalWeight > 0 && chosenCell >= 0)
                {
                    if (chosenZeroRow)
                        sparsestProjectedWitness = [(chosenCell, inv[chosenVal])];
                    else
                        sparsestProjectedWitness = BackSubstituteHybridWitness(
                            chosenCell, inv[chosenVal], P, table, pivOff, pivLen,
                            sparseArena.AsSpan(0, sPos), denseArena.AsSpan(0, dPos), work);
                }

                ArrayPool<byte>.Shared.Return(denseArena);
                ArrayPool<ushort>.Shared.Return(sparseArena);
                ArrayPool<byte>.Shared.Return(rowTouchedArr);
                ArrayPool<byte>.Shared.Return(workArr);
                ArrayPool<int>.Shared.Return(pivLenArr);
                ArrayPool<int>.Shared.Return(pivOffArr);
                return normalWeight;
            }

            private (int Cell, int Weight)[] PullBackWitness(ReadOnlySpan<(int Cell, int Weight)> projectedWitness)
            {
                int[] pulled = ArrayPool<int>.Shared.Rent(4096);
                Array.Clear(pulled, 0, 4096);
                for (int i = 0; i < projectedWitness.Length; i++)
                {
                    var (cell, weight) = projectedWitness[i];
                    pulled[cell] = Mod(weight, P);
                }
                for (int opIdx = Ops.Count - 1; opIdx >= 0; opIdx--)
                    ApplyTensorOp(pulled, P, table, Ops[opIdx], transpose: true);

                int count = 0;
                for (int u = 0; u < 4096; u++)
                    if (pulled[u] != 0)
                        count++;
                var result = new (int Cell, int Weight)[count];
                int pos = 0;
                for (int u = 0; u < 4096; u++)
                    if (pulled[u] != 0)
                        result[pos++] = (u, pulled[u]);
                ArrayPool<int>.Shared.Return(pulled);
                return result;
            }
        }

        private static void ApplyTensorOp(int[] z, int p, PrimeFieldSimd.SmallModTable table, ProjectionOp op, bool transpose)
        {
            byte[] modP = table.ModP;
            int a = op.Axis, pivot = op.Pivot;
            int[] l = op.NormalizedLeg;
            int shift = 8 - (a << 2), shB = 8 - (((a + 1) % 3) << 2), shC = 8 - (((a + 2) % 3) << 2);
            for (int b = 0; b < 16; b++)
            {
                int bPart = b << shB;
                for (int c = 0; c < 16; c++)
                {
                    int at = bPart | (c << shC);
                    int pos = at | (pivot << shift);
                    if (!transpose)
                    {
                        int zp = z[pos];
                        if (zp == 0)
                            continue;
                        int mul = p - zp;
                        for (int k = 0; k < 16; k++)
                        {
                            int lk = l[k];
                            if (lk != 0)
                            {
                                int j = at | (k << shift);
                                z[j] = modP[z[j] + mul * lk];
                            }
                        }
                    }
                    else
                    {
                        int dot = 0;
                        for (int k = 0; k < 16; k++)
                        {
                            int lk = l[k];
                            if (lk != 0)
                                dot += z[at | (k << shift)] * lk;
                        }
                        int rem = PrimeFieldSimd.ModSmallPositive(dot, table);
                        int val = z[pos] - rem;
                        z[pos] = val < 0 ? val + p : val;
                    }
                }
            }
        }

        internal static ProjectedSupportResult TestProjectedNonlinearSupport(
            ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual,
            ReadOnlySpan<(int Prod, int FixedAxis)> slots, bool reachOnly = false)
        {
            if (!PrimeFieldSimd.IsSmallPrime(p) || baseX.Length == 0 || baseX.Length % Width != 0 || residual.Length < 4096)
                return new(false, 0, 0, 0, []);
            using var state = new IncrementalProjectionState(baseX, p, residual);
            for (int i = 0; i < slots.Length; i++)
                state.AddSlot(slots[i].Prod, slots[i].FixedAxis);
            return state.Evaluate(reachOnly);
        }

        // Counts nonzero unlocked entries in the 16x16 mode-fixedAxis contraction matrix
        // C_{prod, fixedAxis}(w)_{j, l} = sum_{i=0..15} L_{fixedAxis}(x_prod)_i * w_{cell(fixedAxis: i, j, l)} (mod p).
        // By Theorem 1(3), if this contraction is identically zero, adding or swapping (prod, fixedAxis)
        // cannot eliminate the separator w even under arbitrary 16x16 two-leg updates and full Jacobian edits.
        internal static int CountUnlockedSeparatorContractions(
            ReadOnlySpan<int> baseX, int p, int prod, int fixedAxis,
            ReadOnlySpan<(int Cell, int Weight)> separator, ReadOnlySpan<bool> lockedCol48)
        {
            if (separator.Length == 0)
                return 0;
            int offF = Width * prod + 16 * fixedAxis;
            int a1 = (fixedAxis + 1) % 3, a2 = (fixedAxis + 2) % 3;
            int shF = 8 - 4 * fixedAxis, sh1 = 8 - 4 * a1, sh2 = 8 - 4 * a2;
            InlineBuf256<int> matBuf = default;
            Span<int> mat = matBuf;
            bool anyTouched = false;
            for (int wi = 0; wi < separator.Length; wi++)
            {
                var (cell, weight) = separator[wi];
                int cf = (cell >> shF) & 15;
                int fv = Mod(baseX[offF + cf], p);
                if (fv == 0)
                    continue;
                int c1 = (cell >> sh1) & 15, c2 = (cell >> sh2) & 15;
                if (lockedCol48.Length >= Width && (lockedCol48[16 * a1 + c1] || lockedCol48[16 * a2 + c2]))
                    continue;
                int idx = (c1 << 4) | c2;
                mat[idx] = (mat[idx] + weight * fv) % p;
                anyTouched = true;
            }
            if (!anyTouched)
                return 0;
            int nnz = 0;
            for (int idx = 0; idx < 256; idx++)
                if (mat[idx] != 0)
                    nnz++;
            return nnz;
        }

        // Exact original-coordinate verifier for a pulled-back projected separator w:
        // checks w^T R_0 != 0 (mod p), w^T J(x) == 0 (mod p), and w^T tau_f(L_f(x_t) x V x V) == 0 (mod p) for all (t, f) in slots.
        internal static bool VerifyProjectedSeparatorCertificate(
            ReadOnlySpan<int> baseX, int p, ReadOnlySpan<int> residual,
            ReadOnlySpan<(int Prod, int FixedAxis)> slots, ReadOnlySpan<(int Cell, int Weight)> separator)
        {
            if (separator.Length == 0 || p < 2 || baseX.Length == 0 || baseX.Length % Width != 0 || residual.Length < 4096)
                return false;
            int n = baseX.Length / Width;
            int dot = 0;
            int[] df = new int[baseX.Length];
            int[] dt = new int[256 * slots.Length];

            for (int wi = 0; wi < separator.Length; wi++)
            {
                var (cell, weight) = separator[wi];
                if ((uint)cell >= 4096)
                    return false;
                int w = Mod(weight, p);
                if (w == 0)
                    continue;
                dot = (dot + Mod(residual[cell], p) * w) % p;
                for (int a = 0; a < 3; a++)
                {
                    int b = (a + 1) % 3, c = (a + 2) % 3;
                    int i = (cell >> (8 - 4 * a)) & 15;
                    int j = (cell >> (8 - 4 * b)) & 15;
                    int l = (cell >> (8 - 4 * c)) & 15;
                    for (int t = 0; t < n; t++)
                    {
                        int u = t * Width;
                        int bv = Mod(baseX[u + 16 * b + j], p);
                        if (bv == 0)
                            continue;
                        int cv = Mod(baseX[u + 16 * c + l], p);
                        if (cv != 0)
                            df[u + 16 * a + i] = (df[u + 16 * a + i] + w * bv * cv) % p;
                    }
                    for (int s = 0; s < slots.Length; s++)
                    {
                        if (slots[s].FixedAxis != a)
                            continue;
                        int fv = Mod(baseX[slots[s].Prod * Width + 16 * a + i], p);
                        if (fv != 0)
                            dt[s * 256 + (j << 4) + l] = (dt[s * 256 + (j << 4) + l] + w * fv) % p;
                    }
                }
            }
            if (dot % p == 0)
                return false;
            for (int i = 0; i < df.Length; i++)
                if (df[i] % p != 0)
                    return false;
            for (int i = 0; i < dt.Length; i++)
                if (dt[i] % p != 0)
                    return false;
            return true;
        }
    }
}
