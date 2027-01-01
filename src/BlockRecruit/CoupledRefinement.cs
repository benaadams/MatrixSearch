using System.Numerics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private sealed partial class NonlinearSystem
        {
            private readonly record struct CoupledEdit(int A, int B, int Alpha, int Beta, int Errors, int Cleared);

            // For a fresh witness w, w^T R = 1 and w^T J = 0. Only the mixed term survives:
            // w^T R' = 1 - alpha * beta * Q[a,b]. The fixed leg is unchanged from the
            // parent, so SetCoupling can reuse its contraction and exact-column locks.
            // This final scan may overwrite the trial solver's first coupling row.
            private int FindCoupledEdits(int[] x, int[] residual, ulong mask, MultiWitnessProfile fresh,
                ReadOnlySpan<bool> locks, int[] cand, int[] cRes, Span<CoupledEdit> edits, out int evaluated)
            {
                int errors = residual.Length - residual.AsSpan().Count(0);
                int limit = 24 / BitOperations.PopCount(mask);
                int count = 0;
                evaluated = 0;
                InlineBuf256<ushort> seen = default;
                for (int sl = 0; sl < k; sl++)
                {
                    var (t, fixedAxis, _) = chosen[sl];
                    if ((mask & (1UL << t)) == 0)
                        continue;
                    int offA = Width * t + 16 * ((fixedAxis + 1) % 3);
                    int offB = Width * t + 16 * ((fixedAxis + 2) % 3);
                    seen[..].Clear();
                    int remaining = limit;
                    foreach (var witness in fresh.Witnesses)
                    {
                        int offset = SetCoupling(2 * sl, 0, witness, locks);
                        ReadOnlySpan<int> row = coupling.AsSpan(offset, 256);
                        for (int i = 0; remaining > 0 && i < row.Length; i++)
                        {
                            int q = row[i];
                            if (q == 0 || (seen[i] & (1 << q)) != 0)
                                continue;
                            seen[i] |= (ushort)(1 << q);
                            remaining--;
                            int a = offA + (i >> 4), b = offB + (i & 15);
                            for (int alpha = 1; alpha < p; alpha++)
                            {
                                int beta = inv[alpha * q % p];
                                evaluated++;
                                MaterializeCoupled(x, residual, cand, cRes, a, b, alpha, beta);
                                int nextErrors = cRes.Length - cRes.AsSpan().Count(0);
                                if (nextErrors > errors ||
                                    baseX.AsSpan(offA, 16).SequenceEqual(cand.AsSpan(offA, 16)) ||
                                    baseX.AsSpan(offB, 16).SequenceEqual(cand.AsSpan(offB, 16)))
                                    continue;
                                int cleared = CountAnnihilatedWitnesses(fresh.Witnesses, cRes, p);
                                if (cleared == 0)
                                    continue;
                                int pos = count;
                                while (pos > 0 && (nextErrors < edits[pos - 1].Errors ||
                                    (nextErrors == edits[pos - 1].Errors && cleared > edits[pos - 1].Cleared)))
                                    pos--;
                                if (pos == edits.Length)
                                    continue;
                                count = Math.Min(count + 1, edits.Length);
                                for (int j = count - 1; j > pos; j--)
                                    edits[j] = edits[j - 1];
                                edits[pos] = new(a, b, alpha, beta, nextErrors, cleared);
                            }
                        }
                        if (remaining == 0)
                            break;
                    }
                }
                return count;
            }

            private void MaterializeCoupled(int[] x, int[] residual, int[] cand, int[] cRes,
                int a, int b, int alpha, int beta)
            {
                x.CopyTo(cand, 0);
                residual.CopyTo(cRes, 0);
                ApplyDelta(cand, cRes, a, alpha);
                ApplyDelta(cand, cRes, b, beta);
            }

            internal bool TryRefineCoupled(int[] x, int[] residual, ulong mask, MultiWitnessProfile fresh,
                MultiWitnessProfile parent, HomogeneousQuotient quotient, int[]? evalBasis,
                ReadOnlySpan<bool> locks, ReadOnlySpan<int> lockedBlocks, int[] invCells,
                in SubproblemSummary initSub, bool initClean, bool checkFullSub,
                int[] cand, int[] cRes, out int evaluated, out bool obstructed)
            {
                obstructed = true;
                InlineBuf8<CoupledEdit> edits = default;
                int count = FindCoupledEdits(x, residual, mask, fresh, locks, cand, cRes, edits, out evaluated);
                if (count == 0)
                    return false;

                CountOriginalInvisibleCoverage(x, p, residual, invCells, out int covered, out int exact);
                CountInvisibleAndColdFast(x, p, residual, out int invisible, out int cold);
                var check = quotient.Check(residual);
                for (int i = 0; i < count; i++)
                {
                    var edit = edits[i];
                    MaterializeCoupled(x, residual, cand, cRes, edit.A, edit.B, edit.Alpha, edit.Beta);
                    if (!lockedBlocks.IsEmpty && !BlocksAreExact(cand, p, lockedBlocks, cRes))
                        continue;
                    if (edit.Errors == 0)
                    {
                        obstructed = false;
                        return true;
                    }
                    CountOriginalInvisibleCoverage(cand, p, cRes, invCells, out int nextCovered, out int nextExact);
                    if (nextCovered < covered || nextExact < exact ||
                        !PreservesCleared(parent.Witnesses, residual, cRes) ||
                        !PreservesCleared(parent.HomogeneousGuards ?? [], residual, cRes))
                        continue;
                    CountInvisibleAndColdFast(cand, p, cRes, out int nextInvisible, out int nextCold);
                    if (nextCold > cold || nextInvisible > invisible)
                        continue;
                    var nextCheck = quotient.Check(cRes);
                    if ((check.LinearCompatible && !nextCheck.LinearCompatible) || nextCheck.Violations > check.Violations ||
                        !HelperCandidateValid(cand, p, evalBasis, in initSub, initClean, checkFullSub))
                        continue;

                    // An annihilated old row need not reduce the new Jacobian obstruction.
                    // Rebuild only for the first eligible finalist and never mutate its cached array.
                    var next = GetJacobianObstructionWitness(cand, p, cRes);
                    if (next.NormalWeight > fresh.NormalWeight ||
                        (next.NormalWeight == fresh.NormalWeight && edit.Errors == residual.Length - residual.AsSpan().Count(0)))
                        return false;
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
