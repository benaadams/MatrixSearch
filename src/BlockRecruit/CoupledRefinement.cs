using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private struct CoupledStats
        {
            internal int Evaluated, Projected, Pairs, CompletePairs, RowsCleared;
            internal bool PairKept;
        }

        private sealed partial class NonlinearSystem
        {
            private readonly record struct CoupledEdit(int A, int B, int Alpha, int Beta,
                int Errors, int Cleared, UInt128 Projection)
            {
                internal bool BetterThan(in CoupledEdit other) =>
                    other.Alpha == 0 || Errors < other.Errors || (Errors == other.Errors && Cleared > other.Cleared);
            }

            private readonly record struct CoupledMove(CoupledEdit First, CoupledEdit Second, int Errors, int Cleared)
            {
                internal bool IsPair => Second.Alpha != 0;
            }

            private static void InsertMove(Span<CoupledMove> moves, ref int count, in CoupledMove move)
            {
                int pos = count;
                while (pos > 0 && (move.Errors < moves[pos - 1].Errors ||
                    (move.Errors == moves[pos - 1].Errors && move.Cleared > moves[pos - 1].Cleared)))
                    pos--;
                if (pos == moves.Length)
                    return;
                count = Math.Min(count + 1, moves.Length);
                for (int j = count - 1; j > pos; j--)
                    moves[j] = moves[j - 1];
                moves[pos] = move;
            }

            // Ordinary factors are already canonical. Large or signed inputs
            // take the general path outside the small reciprocal's proven range.
            private static int ReduceCoupled(int value, PrimeFieldSimd.SmallModTable table)
            {
                if ((uint)value < (uint)table.P)
                    return value;
                return (uint)value <= 18_000_000
                    ? PrimeFieldSimd.ModSmallPositive(value, table)
                    : ReduceGeneral(value, table.P);

                [MethodImpl(MethodImplOptions.NoInlining)]
                static int ReduceGeneral(int v, int p) => Mod(v, p);
            }

            // The fresh rows annihilate the helper Jacobian, but the parent's quiet rows may
            // see both linear terms as well as the mixed term. Reject spill before ranking.
            private static bool PreservesRows(PrimeFieldSimd.SmallModTable table, ReadOnlySpan<(int Cell, int Weight)[]> quiet, int[] x, int offA, int offB,
                int offF, int sa, int sb, int sf, int ca, int cb, int alpha, int beta)
            {
                foreach (var row in quiet)
                {
                    int dot = 0;
                    foreach (var (cell, weight) in row)
                    {
                        int a = (cell >> sa) & 15, b = (cell >> sb) & 15;
                        if (a != ca && b != cb)
                            continue;
                        int mixed = a == ca && b == cb ? alpha * beta : 0;
                        int delta = mixed + (a == ca ? alpha * x[offB + b] : 0) + (b == cb ? beta * x[offA + a] : 0);
                        dot += weight * x[offF + ((cell >> sf) & 15)] * delta;
                    }
                    if (ReduceCoupled(dot, table) != 0)
                        return false;
                }
                return true;
            }

            private static void CollectQuiet((int Cell, int Weight)[][] rows, int[] residual, PrimeFieldSimd.SmallModTable table,
                Span<(int Cell, int Weight)[]> quiet, ref int count)
            {
                foreach (var row in rows)
                {
                    int dot = 0;
                    foreach (var (cell, weight) in row)
                        dot += residual[cell] * weight;
                    if (ReduceCoupled(dot, table) == 0)
                        quiet[count++] = row;
                }
            }

            // For each fresh normalized witness, w.R' = 1 - alpha * beta * Q[a,b].
            // The final scan reuses the solver's first coupling row and the remaining
            // rented storage for 256 columns of at most 24 small-field coefficients.
            private int FindCoupledEdits(int[] x, int[] residual, ulong mask, MultiWitnessProfile fresh,
                MultiWitnessProfile parent, ReadOnlySpan<bool> locks, Span<CoupledMove> moves, ref CoupledStats stats)
            {
                int errors = residual.Length - residual.AsSpan().Count(0);
                int count = 0, nQuiet = 0, nReps = 0, rows = fresh.Witnesses.Length;
                InlineBuf48<(int Cell, int Weight)[]> quiet = default;
                var table = PrimeFieldSimd.GetSmallTable(p);
                CollectQuiet(parent.Witnesses, residual, table, quiet, ref nQuiet);
                CollectQuiet(parent.HomogeneousGuards ?? [], residual, table, quiet, ref nQuiet);
                InlineBuf32<CoupledEdit> reps = default;
                InlineBuf256<int> scoresA = default, scoresB = default;
                InlineBuf16<int> histogram = default;
                Span<byte> columns = MemoryMarshal.AsBytes(coupling.AsSpan(2 * k * 256))[..(256 * rows)];
                for (int sl = 0; sl < k; sl++)
                {
                    var (t, fixedAxis, _) = chosen[sl];
                    if ((mask & (1UL << t)) == 0)
                        continue;
                    int a = (fixedAxis + 1) % 3, b = (fixedAxis + 2) % 3;
                    int sa = 8 - 4 * a, sb = 8 - 4 * b, sf = 8 - 4 * fixedAxis;
                    int offA = Width * t + 16 * a, offB = Width * t + 16 * b, offF = Width * t + 16 * fixedAxis;
                    columns.Clear();
                    for (int j = 0; j < rows; j++)
                    {
                        int offset = SetCoupling(2 * sl, 0, fresh.Witnesses[j], locks);
                        for (int i = 0; i < 256; i++)
                            if (coupling[offset + i] != 0)
                                columns[i * rows + j] = (byte)coupling[offset + i];
                    }
                    int diffA = 0, diffB = 0;
                    for (int i = 0; i < 16; i++)
                    {
                        if (baseX[offA + i] != x[offA + i])
                            diffA++;
                        if (baseX[offB + i] != x[offB + i])
                            diffB++;
                        ScoreCoordinateValues(x, p, residual, offA + i, inv, scoresA[(16 * i)..(16 * i + p)]);
                        ScoreCoordinateValues(x, p, residual, offB + i, inv, scoresB[(16 * i)..(16 * i + p)]);
                    }

                    CoupledEdit cheapest = default, widest = default, pairFallback = default;
                    for (int i = 0; i < 256; i++)
                    {
                        ReadOnlySpan<byte> column = columns.Slice(i * rows, rows);
                        if (!column.ContainsAnyExcept((byte)0))
                            continue;
                        int ca = i >> 4, cb = i & 15, ia = offA + ca, ib = offB + cb;
                        int oldA = ReduceCoupled(x[ia], table), oldB = ReduceCoupled(x[ib], table);
                        // The two coordinate slices meet on one 16-cell line. H[v] counts
                        // entries on that line cleared by adding v times the fixed leg.
                        histogram[..].Clear();
                        int start = (ca << sa) | (cb << sb);
                        for (int h = 0; h < 16; h++)
                        {
                            int z = ReduceCoupled(x[offF + h], table);
                            if (z != 0)
                                histogram[table.MulMod[(residual[start | (h << sf)] << 4) | inv[z]]]++;
                        }
                        uint seen = 1;
                        foreach (byte q in column)
                        {
                            if ((seen & (1u << q)) != 0)
                                continue;
                            seen |= 1u << q;
                            stats.Evaluated += p - 1;
                            for (int alpha = 1; alpha < p; alpha++)
                            {
                                int beta = inv[table.MulMod[(alpha << 4) | q]];
                                int va = table.ModP[oldA + alpha], vb = table.ModP[oldB + beta];
                                int u = table.MulMod[(alpha << 4) | oldB], v = table.MulMod[(beta << 4) | oldA];
                                int both = table.ModP[u + v + inv[q]];
                                int next = errors + scoresA[16 * ca + va] + scoresB[16 * cb + vb]
                                    + histogram[u] + histogram[v] - histogram[0] - histogram[both];
                                if (next > errors + 1 ||
                                    (diffA == 1 && x[ia] != baseX[ia] && va == baseX[ia]) ||
                                    (diffB == 1 && x[ib] != baseX[ib] && vb == baseX[ib]) ||
                                    !PreservesRows(table, quiet[..nQuiet], x, offA, offB, offF, sa, sb, sf, ca, cb, alpha, beta))
                                    continue;

                                UInt128 projection = 0;
                                for (int j = 0; j < rows; j++)
                                    projection |= (UInt128)table.MulMod[(column[j] << 4) | inv[q]] << (4 * j);
                                var edit = new CoupledEdit(ia, ib, alpha, beta, next, column.Count(q), projection);
                                if (next > errors)
                                {
                                    if (edit.Cleared > pairFallback.Cleared)
                                        pairFallback = edit;
                                    continue;
                                }

                                stats.Projected++;
                                InsertMove(moves, ref count, new(edit, default, next, edit.Cleared));
                                if (edit.BetterThan(cheapest))
                                    cheapest = edit;
                                if (edit.Cleared > widest.Cleared ||
                                    (edit.Cleared == widest.Cleared && edit.Errors < widest.Errors))
                                    widest = edit;
                            }
                        }
                    }
                    if (cheapest.Alpha != 0)
                    {
                        reps[nReps++] = cheapest;
                        if (widest.Projection != cheapest.Projection)
                            reps[nReps++] = widest;
                    }
                    else if (pairFallback.Alpha != 0)
                    {
                        stats.Projected++;
                        reps[nReps++] = pairFallback;
                    }
                }
                AddCoupledPairs(x, residual, errors, rows, reps[..nReps], moves, ref count, ref stats);
                return count;
            }

            // A pair changes two distinct products, so its mixed terms add in each
            // witness row. Account for interference even on rows neither edit clears.
            private void AddCoupledPairs(int[] x, int[] residual, int errors, int rows,
                ReadOnlySpan<CoupledEdit> reps, Span<CoupledMove> moves, ref int count, ref CoupledStats stats)
            {
                for (int i = 0; i < reps.Length; i++)
                {
                    ref readonly var first = ref reps[i];
                    for (int j = 0; j < i; j++)
                    {
                        ref readonly var second = ref reps[j];
                        if (first.A / Width == second.A / Width)
                            continue;
                        stats.Pairs++;
                        int cleared = 0;
                        UInt128 u = first.Projection, v = second.Projection;
                        for (int row = 0; row < rows; row++, u >>= 4, v >>= 4)
                        {
                            int sum = (int)(u & 15) + (int)(v & 15);
                            if (sum == 1 || sum == p + 1)
                                cleared++;
                        }
                        if (cleared == rows)
                            stats.CompletePairs++;
                        if (cleared <= Math.Max(first.Cleared, second.Cleared))
                            continue;
                        int next = first.Errors + second.Errors - errors + PairOverlap(x, residual, first, second);
                        if (next <= errors)
                            InsertMove(moves, ref count, new(first, second, next, cleared));
                    }
                }
            }

            // The two support deltas are additive except on overlapping tensor cells.
            // Visit the two disjoint parts of the first edit's slices and correct the
            // score wherever the second edit also changes the product coefficient.
            private int PairOverlap(int[] x, int[] residual, in CoupledEdit first, in CoupledEdit second)
            {
                int a = first.A / 16 % 3, b = first.B / 16 % 3, f = 3 - a - b;
                int sa = 8 - 4 * a, sb = 8 - 4 * b, sf = 8 - 4 * f;
                int ca = first.A & 15, cb = first.B & 15;
                int start = first.A / Width * Width;
                var table = PrimeFieldSimd.GetSmallTable(p);
                int correction = 0;
                for (int h = 0; h < 16; h++)
                {
                    if (x[start + 16 * f + h] == 0)
                        continue;
                    for (int c = 0; c < 32; c++)
                    {
                        if (c == 16 + ca)
                            continue;
                        int cell = ((c < 16 ? ca : c - 16) << sa) | ((c < 16 ? c : cb) << sb) | (h << sf);
                        int dv = ChangeAt(table, x, cell, second);
                        if (dv == 0)
                            continue;
                        int du = ChangeAt(table, x, cell, first);
                        if (du == 0)
                            continue;
                        int r = residual[cell];
                        correction += (r == du ? 1 : 0) + (r == dv ? 1 : 0)
                            - (r == 0 ? 1 : 0) - (r == (du + dv >= p ? du + dv - p : du + dv) ? 1 : 0);
                    }
                }
                return correction;
            }

            private static int ChangeAt(PrimeFieldSimd.SmallModTable table, int[] x, int cell, in CoupledEdit edit)
            {
                int a = edit.A / 16 % 3, b = edit.B / 16 % 3;
                int i = (cell >> (8 - 4 * a)) & 15, j = (cell >> (8 - 4 * b)) & 15;
                int da = i == (edit.A & 15) ? edit.Alpha : 0;
                int db = j == (edit.B & 15) ? edit.Beta : 0;
                if ((da | db) == 0)
                    return 0;
                int f = 3 - a - b, start = edit.A / Width * Width;
                int d = da * x[start + 16 * b + j] + db * x[start + 16 * a + i] + da * db;
                return ReduceCoupled(d * x[start + 16 * f + ((cell >> (8 - 4 * f)) & 15)], table);
            }

            internal bool TryRefineCoupled(int[] x, int[] residual, ulong mask, MultiWitnessProfile fresh,
                MultiWitnessProfile parent, HomogeneousQuotient quotient, int[]? evalBasis,
                ReadOnlySpan<bool> locks, ReadOnlySpan<int> lockedBlocks, int[] invCells,
                in SubproblemSummary initSub, bool initClean, bool checkFullSub,
                int[] cand, int[] cRes, out int[] acceptedCand, out CoupledStats stats, out bool obstructed)
            {
                acceptedCand = cand;
                obstructed = true;
                stats = default;
                InlineBuf8<CoupledMove> edits = default;
                int count = FindCoupledEdits(x, residual, mask, fresh, parent, locks, edits, ref stats);
                if (count == 0)
                    return false;

                int baseErrors = residual.Length - residual.AsSpan().Count(0);
                CountOriginalInvisibleCoverage(x, p, residual, invCells, out int covered, out int exact);
                CountInvisibleAndColdFast(x, p, residual, out int invisible, out int cold);
                var check = quotient.Check(residual);
                int[] workCand = cand;
                int jacobianProbes = 0, maxClearedProbed = 0;
                bool pairProbed = false;
                for (int i = 0; i < count; i++)
                {
                    ref readonly var edit = ref edits[i];
                    if (jacobianProbes > 0 && edit.Cleared <= maxClearedProbed && (!edit.IsPair || pairProbed))
                        continue;

                    x.CopyTo(workCand, 0);
                    residual.CopyTo(cRes, 0);
                    ApplyDelta(workCand, cRes, edit.First.A, edit.First.Alpha);
                    ApplyDelta(workCand, cRes, edit.First.B, edit.First.Beta);
                    if (edit.IsPair)
                    {
                        ApplyDelta(workCand, cRes, edit.Second.A, edit.Second.Alpha);
                        ApplyDelta(workCand, cRes, edit.Second.B, edit.Second.Beta);
                    }
                    if (edit.Errors != cRes.Length - cRes.AsSpan().Count(0) ||
                        edit.Cleared != CountAnnihilatedWitnesses(fresh.Witnesses, cRes, p))
                        throw new InvalidOperationException("Coupled refinement prediction drift.");
                    if (!lockedBlocks.IsEmpty && !BlocksAreExact(workCand, p, lockedBlocks, cRes))
                        continue;
                    if (edit.Errors == 0)
                    {
                        acceptedCand = workCand;
                        stats.RowsCleared = edit.Cleared;
                        stats.PairKept = edit.IsPair;
                        obstructed = false;
                        return true;
                    }
                    CountOriginalInvisibleCoverage(workCand, p, cRes, invCells, out int nextCovered, out int nextExact);
                    if (nextCovered < covered || nextExact < exact ||
                        !PreservesCleared(parent.Witnesses, residual, cRes) ||
                        !PreservesCleared(parent.HomogeneousGuards ?? [], residual, cRes))
                        continue;
                    CountInvisibleAndColdFast(workCand, p, cRes, out int nextInvisible, out int nextCold);
                    if (nextCold > cold || nextInvisible > invisible)
                        continue;
                    var nextCheck = quotient.Check(cRes);
                    if ((check.LinearCompatible && !nextCheck.LinearCompatible) || nextCheck.Violations > check.Violations ||
                        !HelperCandidateValid(workCand, p, evalBasis, in initSub, initClean, checkFullSub))
                        continue;

                    // An annihilated old row need not reduce the new Jacobian obstruction.
                    // Probe up to three distinct guard-passing finalists (cheapest, wider cleared count,
                    // and first two-product pair), allocating fresh factor storage after any rejected probe
                    // so an array cached in ArrayWitnessCache is never mutated in place.
                    var next = GetJacobianObstructionWitness(workCand, p, cRes);
                    jacobianProbes++;
                    if (edit.Cleared > maxClearedProbed)
                        maxClearedProbed = edit.Cleared;
                    if (edit.IsPair)
                        pairProbed = true;
                    if (next.NormalWeight > fresh.NormalWeight ||
                        (next.NormalWeight == fresh.NormalWeight && edit.Errors == baseErrors))
                    {
                        if (jacobianProbes >= 3)
                            return false;
                        workCand = new int[x.Length];
                        continue;
                    }
                    acceptedCand = workCand;
                    stats.RowsCleared = edit.Cleared;
                    stats.PairKept = edit.IsPair;
                    obstructed = next.Obstructed;
                    return true;
                }
                return false;
            }

            private bool PreservesCleared((int Cell, int Weight)[][] rows, int[] residual, int[] candidate)
            {
                foreach (var row in rows)
                {
                    int before = 0, after = 0;
                    foreach (var (cell, weight) in row)
                    {
                        before += residual[cell] * weight;
                        after += candidate[cell] * weight;
                    }
                    if (before % p == 0 && after % p != 0)
                        return false;
                }
                return true;
            }
        }
    }
}
