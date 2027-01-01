using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal sealed partial class LiveScaled
    {
        // Signed bytes in the balanced residue interval, serialized as base64.
        public sealed record Elite(byte[] Data, int Errors, ulong Support, int Modulus)
        {
            public long Precision { get; init; }
            internal bool? Blank { get; set; }
            internal int[]? BlockedRows { get; set; }
        }
        private const int Capacity = 12;

        internal sealed class Batch(int count, int n)
        {
            internal readonly sbyte[] Data = new sbyte[count * n];
            internal readonly int[] Plan = new int[count], Scores = new int[count];
            internal int Cuts, Reused, Templates, CoupledIndex = -1, ParentScore;
        }

        private Batch? scratch;

        // One template can drive many independent GPU traversals. Never
        // serialize the temporary buffers or references into them.
        internal Batch Prepare(Lane lane, int rank, int idx, int count, int seed)
        {
            AddFamily();
            int n = rank * 48, q = 2 << idx;
            if (scratch == null || scratch.Plan.Length != count || scratch.Data.Length < count * n)
                scratch = new(count, 47 * 48);
            var batch = scratch;
            batch.CoupledIndex = -1;
            TrimBlank(lane, q);
            var rng = new Random(seed);
            var sources = bank[idx];
            int cuts = count * 3 / 4;
            int reuse = lane.Deleted.Count == 0 ? 0 : count / 2;
            batch.Cuts = cuts;
            batch.Reused = reuse;
            int used = 0;
            int parents = Math.Min(reuse, lane.Deleted.Count);
            for (int i = 0; i < parents; i++)
            {
                var member = lane.Deleted[i];
                if (member.Data.Length != n)
                    throw new InvalidDataException("Scaled deletion rank mismatch");
                MemoryMarshal.Cast<byte, sbyte>(member.Data.AsSpan()).CopyTo(batch.Data.AsSpan(n * used++, n));
            }
            // Leave the error-count leaders intact. Give their alternative
            // gauges, precision survivors and witness-directed repairs
            // independent templates before fanning out the retained rows.
            int firstDepth = used;
            foreach (var member in lane.Depths)
            {
                if (used + 2 >= reuse)
                    break;
                if (member.Data.Length != n)
                    throw new InvalidDataException("Scaled depth rank mismatch");
                MemoryMarshal.Cast<byte, sbyte>(member.Data.AsSpan()).CopyTo(batch.Data.AsSpan(n * used++, n));
            }
            int afterDepth = used, guidedIndex = -1;
            // Alternate with obstruction-guided starts. Leave space for
            // RepairDigit and give the new template one intact GPU row.
            if (used + 1 < reuse && reuse > 8 && lane.Turns % 4 == 2 &&
                CoupledTemplate(lane, q, rng, batch) is { } coupled)
            {
                for (int j = 0; j < n; j++)
                    batch.Data[n * used + j] = (sbyte)coupled[j];
                batch.CoupledIndex = guidedIndex = used++;
            }
            if (used + 1 < reuse && lane.Failed.Count != 0 && lane.Turns % 4 == 0)
            {
                var failure = lane.Failed[(int)(lane.Turns / 4 % lane.Failed.Count)];
                if (failure.Data.Length == n && failure.Modulus < 2 * q && GuidedTemplate(failure, q, rng, lane) is { } directed)
                {
                    for (int j = 0; j < n; j++)
                        batch.Data[n * used + j] = (sbyte)directed[j];
                    guidedIndex = used++;
                }
            }
            for (int i = 0; i < afterDepth && used + 1 < reuse; i++)
            {
                var row = batch.Data.AsSpan(n * used, n);
                batch.Data.AsSpan(n * i, n).CopyTo(row);
                int changed = Redistribute(row, q, rng);
                if (changed == 0)
                    continue;
                lane.Redistributed += changed;
                used++;
            }
            if (reuse > parents)
            {
                int index = (int)(lane.Turns % parents);
                var x = Array.ConvertAll(lane.Deleted[index].Data, b => (int)(sbyte)b);
                if (RepairDigit(x, q, (int)(lane.Turns / parents % 3), rng) is { } child)
                {
                    for (int j = 0; j < n; j++)
                        batch.Data[n * used + j] = (sbyte)child[j];
                    used++;
                    lane.Coordinated++;
                    if (Inspect(child, q, out _, out _) == 0)
                        Enqueue(lane, child, 2 * q, q);
                }
            }
            // Keep the count leader's intact traversal. Prefer a different
            // parent for repeated mutations when that leader is a blank slice.
            int favorite = 0;
            if (parents > 1 && BlankSlice(lane.Deleted[0], q))
                favorite = 1;
            for (int i = 0; i < reuse; i++)
            {
                bool precision = (((6 * i + 5) / cuts) & 1) != 0;
                batch.Plan[i] = i % 8 == 0 ? (i / 8) % used :
                    precision && firstDepth < afterDepth && i % 3 == 0 ? rng.Next(firstDepth, afterDepth) :
                    i % 4 == 0 ? favorite : i % 4 == 1 ? used - 1 : rng.Next(used);
            }
            // Rows divisible by eight enter CUDA without a perturbation.
            // Give the directed child a guaranteed intact traversal even
            // in small batches where random draws might omit it.
            if (guidedIndex >= 0 && reuse > 8)
                batch.Plan[8] = guidedIndex;

            int fresh = Math.Min(cuts - reuse, (count + 7) / 8);
            if (sources.Count == 0)
                lane.SquareStarts += cuts - reuse;
            for (int i = 0; i < fresh; i++)
            {
                var source = sources.Count == 0 ? (square[idx] ??= Square(2 << idx)) : sources[rng.Next(sources.Count)];
                var row = batch.Data.AsSpan(n * (used + i), n);
                Delete(row, rank, source, rng);
                if (i % 4 == 0)
                    lane.Redistributed += Redistribute(row, q, rng);
            }
            for (int i = reuse; i < cuts; i++)
                batch.Plan[i] = used + (i - reuse) % fresh;
            used += fresh;
            for (int i = cuts; i < count; i++)
            {
                batch.Plan[i] = used;
                var f = batch.Data.AsSpan(used++ * n, n);
                if (i % 3 != 0 || lane.Parent?.Length != n)
                    Start(f, rank, rng);
                else
                {
                    for (int j = 0; j < n; j++)
                        f[j] = (sbyte)lane.Parent[j];
                    int blocks = 1 + rng.Next(4);
                    for (int k = 0; k < blocks; k++)
                    {
                        int t = 2 * rng.Next(rank / 2), r = rank - t == 3 ? 3 : 2;
                        Start(f.Slice(t * 48, r * 48), r, rng);
                    }
                    if (i % 2 == 0)
                        lane.Redistributed += Redistribute(f, q, rng);
                }
            }
            batch.Templates = used;
            return batch;
        }

        // Sparse replay in the CPU trace layout. The same pass checks the
        // binary invariant, counts failures and identifies the next digit.
        internal static int Inspect(int[] x, int q, out ulong support, out int modulus)
            => Inspect(x, q, out support, out modulus, out _);

        internal static int Inspect(int[] x, int q, out ulong support, out int modulus, out long precision)
        {
            Span<int> r = stackalloc int[4096];
            r.Clear();
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        r[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = q;
            for (int t = 0; t < x.Length; t += 48)
                for (int a = 0; a < 16; a++)
                {
                    if (x[t + a] == 0)
                        continue;
                    for (int b = 0; b < 16; b++)
                    {
                        int ab = x[t + a] * x[t + 16 + b];
                        if (ab == 0)
                            continue;
                        for (int c = 0; c < 16; c++)
                            r[256 * a + 16 * b + c] -= ab * x[t + 32 + c];
                    }
                }
            int errors = 0, bits = 2 * q, fail4 = 0, fail8 = 0;
            support = 14695981039346656037UL;
            for (int h = 0; h < 4096; h++)
            {
                int v = r[h] & (2 * q - 1);
                if (v == 0)
                    continue;
                bits |= v;
                if ((v & 3) != 0)
                    fail4++;
                if ((v & 7) != 0)
                    fail8++;
                support = unchecked((support ^ (uint)h) * 1099511628211UL);
                errors++;
            }
            modulus = bits & -bits;
            precision = ((long)fail4 << 26) | ((long)fail8 << 13) | (uint)errors;
            if (modulus < 2)
                throw new InvalidDataException("Scaled binary invariant lost");
            return errors;
        }

        internal static bool TryInspect(
            ReadOnlySpan<int> x, int q, out int errors, out ulong support, out int modulus, out long precision)
        {
            errors = 4097;
            support = 0;
            modulus = 1;
            precision = 0;
            if (q is not (2 or 4 or 8) || x.Length == 0 || x.Length % 48 != 0)
                return false;

            Span<int> r = stackalloc int[4096];
            r.Clear();
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    for (int k = 0; k < 4; k++)
                        r[(4 * i + j) * 256 + (4 * j + k) * 16 + 4 * k + i] = q;
            for (int t = 0; t < x.Length; t += 48)
                for (int a = 0; a < 16; a++)
                {
                    if (x[t + a] == 0)
                        continue;
                    for (int b = 0; b < 16; b++)
                    {
                        int ab = x[t + a] * x[t + 16 + b];
                        if (ab == 0)
                            continue;
                        for (int c = 0; c < 16; c++)
                            r[256 * a + 16 * b + c] -= ab * x[t + 32 + c];
                    }
                }

            int err = 0, bits = 2 * q, fail4 = 0, fail8 = 0;
            ulong sup = 14695981039346656037UL;
            for (int h = 0; h < 4096; h++)
            {
                int v = r[h] & (2 * q - 1);
                if (v == 0)
                    continue;
                if ((v & 1) != 0)
                    return false;
                bits |= v;
                if ((v & 3) != 0)
                    fail4++;
                if ((v & 7) != 0)
                    fail8++;
                sup = unchecked((sup ^ (uint)h) * 1099511628211UL);
                err++;
            }
            modulus = bits & -bits;
            if (modulus < 2)
                return false;
            errors = err;
            support = sup;
            precision = ((long)fail4 << 26) | ((long)fail8 << 13) | (uint)err;
            return true;
        }

        // Admits a dyadic CRT bridge candidate for q * T_4 into the Rank-46 or Rank-47 LiveScaled population
        // when it preserves non-empty products and the binary parity invariant P(x) == 0 (mod 2).
        internal bool TryAdmitDyadicBridgeCandidate(int rank, int q, ReadOnlySpan<int> factors)
        {
            if (rank is not (46 or 47) || q is not (2 or 4 or 8))
                return false;
            int n = rank * 48;
            if (factors.Length != n)
                return false;

            int idx = q == 2 ? 0 : q == 4 ? 1 : 2;
            int m = 2 * q;
            int[] norm = new int[n];
            byte[] bytes = new byte[n];
            for (int i = 0; i < n; i++)
            {
                int v = factors[i] & (m - 1);
                if (v >= q)
                    v -= m;
                norm[i] = v;
                bytes[i] = (byte)(sbyte)v;
            }
            if (!HasProducts(norm) ||
                !TryInspect(norm, q, out int score, out ulong support, out int modOut, out long precision))
            {
                return false;
            }

            Lane lane = Lanes[(47 - rank) * 3 + idx];
            long beforeAdmissions = lane.Admissions;
            long beforeDepth = lane.DepthAdmissions;
            int beforePending = lane.Pending.Count;
            long beforeLiftable = lane.Liftable;
            RecordFrontier(lane, modOut, q, score);
            Retain(lane, new(bytes, score, support, modOut) { Precision = precision }, q);
            if (score < lane.DeletionBest)
            {
                if (lane.DeletionBest != 4097)
                    lane.Improvements++;
                lane.DeletionBest = score;
            }
            if (score == 0)
                Enqueue(lane, norm, 2 * q, q);
            return lane.Admissions > beforeAdmissions ||
                lane.DepthAdmissions > beforeDepth ||
                lane.Pending.Count > beforePending ||
                lane.Liftable > beforeLiftable;
        }

        // A blank slice accounts for all four errors only when these are
        // precisely its four missing target entries. Keep one representative
        // in each population, including when resuming a historical checkpoint.
        internal static bool BlankSlice(Elite member, int q)
        {
            if (member.Errors != 4 || member.Modulus != q)
                return false;
            if (member.Blank is bool known)
                return known;
            var r = Residual(Array.ConvertAll(member.Data, b => (int)(sbyte)b), q, 2 * q);
            int[] support = Enumerable.Range(0, 4096).Where(h => r[h] != 0).ToArray();
            bool blank = support.Length == 4 && support.All(h => r[h] == q &&
                (h >> 8 & 3) == (h >> 6 & 3) && (h >> 4 & 3) == (h >> 2 & 3) && (h >> 10) == (h & 3)) &&
                new[] { 0, 4, 8 }.Any(shift => support.All(h => ((h ^ support[0]) >> shift & 15) == 0));
            member.Blank = blank;
            return blank;
        }

        internal static void TrimBlank(Lane lane, int q)
        {
            foreach (var pool in new[] { lane.Deleted, lane.Depths })
            {
                bool seen = false;
                for (int i = 0; i < pool.Count; i++)
                {
                    if (!BlankSlice(pool[i], q))
                        continue;
                    if (seen)
                        pool.RemoveAt(i--);
                    seen = true;
                }
            }
        }

        private static void Retain(Lane lane, Elite child, int q)
        {
            bool blank = BlankSlice(child, q);
            if (!blank || !lane.Depths.Any(e => BlankSlice(e, q)))
                RetainDepth(lane, child, q);
            if (blank && lane.Deleted.Any(e => BlankSlice(e, q)))
                return;
            var pool = lane.Deleted;
            // Limit clones with the same residual support while allowing
            // different binary derivatives on the same set of defects.
            int same = 0, last = -1;
            for (int i = 0; i < pool.Count; i++)
            {
                if (pool[i].Support != child.Support)
                    continue;
                if (pool[i].Data.AsSpan().SequenceEqual(child.Data))
                    return;
                same++;
                last = i;
            }
            int victim = same >= 2 ? last : pool.Count == Capacity ? pool.Count - 1 : -1;
            if (victim >= 0)
            {
                var worst = pool[victim];
                if (child.Errors > worst.Errors || child.Errors == worst.Errors && child.Modulus < worst.Modulus)
                    return;
                pool.RemoveAt(victim);
            }
            int pos = pool.FindIndex(e => e.Errors > child.Errors || e.Errors == child.Errors && e.Modulus < child.Modulus);
            pool.Insert(pos < 0 ? pool.Count : pos, child);
            lane.Admissions++;
        }

        internal static (int[]? Proof, double Reward) Collect(Lane lane, int rank, int q, Batch batch, int seed)
        {
            int n = rank * 48;
            long records = lane.Breakthroughs;
            if (lane.ProgressVisits > 0)
                lane.ProgressVisits--;
            // Restore the baseline of a pre-frontier checkpoint.
            if (lane.FrontierBest == 4097)
                foreach (var entry in lane.Depths)
                    if (entry.Modulus == q)
                        lane.FrontierBest = Math.Min(lane.FrontierBest, entry.Errors);
            lane.Turns++;
            lane.Trials += batch.Plan.Length;
            lane.Deletions += batch.Cuts;
            lane.Templates += batch.Templates;
            lane.Reused += batch.Reused;
            for (int i = 1; i < 6; i += 2)
                lane.PrecisionStarts += (i + 1) * batch.Cuts / 6 - i * batch.Cuts / 6;
            for (int i = 0; i < batch.Scores.Length; i++)
            {
                int score = batch.Scores[i];
                if (score == 4097)
                    continue;
                bool cut = i < batch.Cuts;
                if (score > 0 && !cut && score >= lane.Best)
                    continue;
                var row = batch.Data.AsSpan(n * i, n);
                int[] values = new int[n];
                for (int k = 0; k < n; k++)
                    values[k] = row[k];
                lane.Replayed++;
                if (Inspect(values, q, out ulong support, out int m, out long precision) != score)
                    throw new InvalidDataException("Scaled CUDA replay mismatch");
                if (batch.CoupledIndex >= 0 && batch.Plan[i] == batch.CoupledIndex)
                {
                    lane.CoupledReadbacks++;
                    if (score < batch.ParentScore)
                        lane.CoupledDeviceGains++;
                }
                bool full = HasProducts(values);
                if (!full)
                {
                    if (score != 0)
                        continue;
                    values = values.Chunk(48).Where(HasProducts).SelectMany(t => t).ToArray();
                    if (values.Length == 0)
                        throw new InvalidDataException("Empty scaled sum");
                }
                if (cut)
                {
                    RecordFrontier(lane, m, q, score);
                    if (full)
                        Retain(lane, new(MemoryMarshal.AsBytes(row).ToArray(), score, support, m) { Precision = precision }, q);
                    if (score < lane.DeletionBest)
                    {
                        if (lane.DeletionBest != 4097)
                            lane.Improvements++;
                        lane.DeletionBest = score;
                    }
                }
                else if (score < lane.Best)
                {
                    if (lane.Best != 4097)
                        lane.Improvements++;
                    lane.Best = score;
                    if (full)
                        lane.Parent = values;
                }
                if (score == 0)
                    Enqueue(lane, values, 2 * q, q);
            }
            // Deep failures cannot be represented by a modulo-2q CUDA row.
            if (lane.Pending.Count == 0 && lane.DeepFailed.Count != 0 && lane.Turns % 32 == 4)
                RevisitDeep(lane, q, seed);
            // Spend one digit per visit. Occasionally try the full joint
            // Jacobian on a retained near miss as well.
            if (lane.Pending.Count == 0 && lane.Deleted.Count > 0 && lane.Turns % 8 == 0)
            {
                long turn = lane.Turns / 8 - 1;
                var parent = SelectParent(lane, turn, q);
                if (parent.Modulus < 2 * q)
                    Enqueue(lane, Array.ConvertAll(parent.Data, b => (int)(sbyte)b), parent.Modulus, q);
            }
            var proof = Advance(lane, q, seed);
            return (proof, 2.0 * (lane.Breakthroughs - records));
        }
    }
}
