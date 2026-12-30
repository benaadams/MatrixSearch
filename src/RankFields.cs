using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

internal static partial class RankGpu
{
    private static readonly int[] FieldPrimes = [2, 3, 5];

    internal sealed record FieldState
    {
        public ConstraintPool Repair { get; set; } = new();
        public int Modulus { get; init; }
        public int[]? Best { get; set; }
        public int Errors { get; set; } = 4097;
        public int? WarmErrors { get; set; }
        public int[]? Alternate { get; set; }
        public int AlternateErrors { get; set; } = 4097;
        public long PairMoves { get; set; }
        public long JointTrials { get; set; }
        public long JointWins { get; set; }
        public long Blocks { get; set; }
        public long BlockGain { get; set; }
        public long PairEscapes { get; set; }
        public long AlternateStarts { get; set; }
        public long Starts { get; set; }
        public long Matches { get; set; }
        public long Lifts { get; set; }
        public int HighestPower { get; set; }
    }

    internal static int Mod(long value, int p)
    {
        int residue = (int)(value % p);
        return residue < 0 ? residue + p : residue;
    }

    internal static int Reciprocal(int value, int p)
    {
        if (p > 1)
        {
            int t = 0, newT = 1, r = p, newR = Mod(value, p);
            while (newR != 0)
            {
                int q = r / newR;
                (t, newT) = (newT, t - q * newT);
                (r, newR) = (newR, r - q * newR);
            }
            if (r == 1)
                return t < 0 ? t + p : t;
        }
        throw new ArgumentException("No inverse in this field");
    }

    internal static bool HasProducts(int[] values)
    {
        for (int offset = 0; offset < values.Length; offset += 16)
            if (!values.AsSpan(offset, 16).ContainsAnyExcept(0))
                return false;
        return true;
    }

    private static readonly int[] FieldTarget4 = Formulas.Target(4);

    internal static int[] FieldResidual(int[] factors, int modulus)
    {
        int[] residual = GC.AllocateUninitializedArray<int>(4096);
        FieldResidual(factors, modulus, residual);
        return residual;
    }

    // Supply a separate output buffer when the residual need not outlive this calculation.
    internal static void FieldResidual(ReadOnlySpan<int> factors, int modulus, Span<int> residual)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(residual.Length, 4096);
        ArgumentOutOfRangeException.ThrowIfNotEqual(factors.Length % Width, 0, nameof(factors));
        ArgumentOutOfRangeException.ThrowIfLessThan(modulus, 2);
        FieldTarget4.CopyTo(residual);
        // With at most 64 canonical products this accumulates at most 64 * 255^3 in
        // each signed lane. Delay reduction until every product has been subtracted.
        if (modulus <= 256 && factors.Length <= 64 * Width &&
            !factors.ContainsAnyExceptInRange(0, modulus - 1))
        {
            Span<Vector512<int>> rows = MemoryMarshal.Cast<int, Vector512<int>>(residual);
            for (int t = 0; t < factors.Length; t += Width)
            {
                var term = factors.Slice(t, Width);
                var c = Vector512.Create(term[32..]);
                for (int i = 0; i < 16; i++)
                {
                    int a = term[i];
                    if (a == 0)
                        continue;
                    var plane = rows.Slice(16 * i, 16);
                    for (int j = 0; j < 16; j++)
                    {
                        int b = term[16 + j];
                        if (b != 0)
                            plane[j] -= c * (a * b);
                    }
                }
            }
            if (modulus <= 13 && Vector128.IsHardwareAccelerated)
            {
                ReduceSmallField(rows, modulus);
                return;
            }
            foreach (ref int value in residual)
            {
                if (value >= 0)
                    continue;
                int remainder = value % modulus;
                value = remainder < 0 ? remainder + modulus : remainder;
            }
            return;
        }

        // Signed coefficients and larger moduli require a reduction before
        // multiplying by the third factor, even with a 64-bit intermediate.
        for (int t = 0; t < factors.Length; t += Width)
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 16; j++)
                {
                    long ab = (long)factors[t + i] * factors[t + 16 + j] % modulus;
                    if (ab == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        int index = i * 256 + j * 16 + k;
                        residual[index] = Mod(residual[index] - ab * factors[t + 32 + k], modulus);
                    }
                }
    }

    // The unreduced value v satisfies 0 < p - v <= 13 + 64 * 12^3 < 2^17.
    // Bias the reciprocal strictly down, including for powers of two. Before
    // truncation the estimate is less than (p-v)/p by less than one. Thus
    // -p < v + q*p < p. Even the largest product, 110605 * 10082, fits in int.
    private static void ReduceSmallField(Span<Vector512<int>> rows, int p)
    {
        var modulus = Vector512.Create(p);
        var multiplier = Vector512.Create(((1 << 17) - 1) / p);
        foreach (ref var value in rows)
        {
            var q = ((modulus - value) * multiplier) >> 17;
            var r = value + q * modulus;
            value = r + ((r >> 31) & modulus);
        }
    }

    private static int CountNonzero(ReadOnlySpan<int> values) => values.Length - values.Count(0);

    internal static int CountFieldErrors(ReadOnlySpan<int> factors, int modulus)
    {
        Span<int> residual = stackalloc int[4096];
        FieldResidual(factors, modulus, residual);
        return CountNonzero(residual);
    }

    // Every affected equation votes for the unique increment that makes it zero.
    private static int FieldSweep(int[] values, int p, Random random, int[]? terms = null)
    {
        Span<int> residual = stackalloc int[4096];
        FieldResidual(values, p, residual);
        int[] order = terms == null ? Enumerable.Range(0, values.Length / 16).ToArray() :
            terms.SelectMany(term => Enumerable.Range(3 * term, 3)).ToArray();
        random.Shuffle(order);
        Span<int> addresses = stackalloc int[256], weights = stackalloc int[256], inverse = stackalloc int[p];
        Span<int> votes = stackalloc int[p];
        for (int i = 1; i < p; i++)
            inverse[i] = Reciprocal(i, p);
        foreach (int row in order)
        {
            int t = row / 3 * Width, leg = row % 3, active = 0, count = 0;
            int step = 1 << (8 - 4 * leg);
            for (int i = 0; i < 16; i++)
            {
                if (values[16 * row + i] != 0)
                    active++;
                for (int j = 0; j < 16; j++)
                {
                    int product = values[t + ((leg + 1) % 3) * 16 + i] * values[t + ((leg + 2) % 3) * 16 + j] % p;
                    if (product == 0)
                        continue;
                    addresses[count] = leg switch { 0 => 16 * i + j, 1 => 256 * j + i, _ => 256 * i + 16 * j };
                    weights[count++] = product;
                }
            }
            int first = random.Next(16);
            for (int offset = 0; offset < 16; offset++)
            {
                int coord = (first + offset) % 16, index = row * 16 + coord;
                int shift = coord * step;
                votes.Clear();
                for (int i = 0; i < count; i++)
                    votes[residual[shift + addresses[i]] * inverse[weights[i]] % p]++;
                int best = 0;
                for (int delta = 1; delta < p; delta++)
                {
                    if (active == 1 && values[index] + delta == p)
                        continue;
                    if (votes[delta] > votes[best])
                        best = delta;
                }
                if (best == 0)
                    continue;
                if (values[index] == 0)
                    active++;
                values[index] = (values[index] + best) % p;
                if (values[index] == 0)
                    active--;
                for (int i = 0; i < count; i++)
                {
                    int slot = shift + addresses[i];
                    residual[slot] = Mod(residual[slot] - best * weights[i], p);
                }
            }
        }
        return residual.Length - residual.Count(0);
    }

    private static int[]? FieldSeed(double[] source, int p)
    {
        int[] result = new int[source.Length];
        for (int i = 0; i < source.Length; i++)
        {
            int scaled = RoundFraction(source[i]);
            if (scaled / (double)Scale != source[i])
                return null;
            int denominator = Scale;
            while (denominator % p == 0 && scaled % p == 0)
            {
                denominator /= p;
                scaled /= p;
            }
            if (denominator % p == 0)
                return null;
            result[i] = Mod((long)scaled * Reciprocal(denominator % p, p), p);
        }
        return HasProducts(result) ? result : null;
    }

    // Replace one product by a rank-one interpolation through an unsatisfied equation.
    // Keep the replacement only when the full modular residual loses nonzero entries.
    private static int ReplaceFieldProduct(int[] values, int p, int errors, Random random)
    {
        int offset = random.Next(values.Length / Width) * Width;
        Span<int> original = stackalloc int[Width];
        values.AsSpan(offset, Width).CopyTo(original);
        Array.Clear(values, offset, Width);
        Span<int> residual = stackalloc int[4096];
        FieldResidual(values, p, residual);
        int pivot = -1, count = 0;
        for (int i = 0; i < residual.Length; i++)
            if (residual[i] != 0 && random.Next(++count) == 0)
                pivot = i;
        if (pivot >= 0)
        {
            int inv = Reciprocal(residual[pivot], p);
            for (int i = 0; i < 16; i++)
            {
                values[offset + i] = residual[(pivot & 255) | i << 8];
                values[offset + 16 + i] = residual[(pivot & 3855) | i << 4] * inv % p;
                values[offset + 32 + i] = residual[(pivot & 4080) | i] * inv % p;
            }
            FieldResidual(values, p, residual);
            int next = residual.Length - residual.Count(0);
            if (next < errors)
                return next;
        }
        original.CopyTo(values.AsSpan(offset));
        return errors;
    }

    private static void RandomLeg(int[] factors, int offset, int p, Random random)
    {
        Array.Clear(factors, offset, 16);
        int count = random.Next(1, 5);
        for (int i = 0; i < count; i++)
            factors[offset + random.Next(16)] = random.Next(1, p);
    }

    private static int[]? SearchField(FieldState state, int rank, int seed, double[]? source)
    {
        int p = state.Modulus;
        Random random = new(unchecked(seed + rank * 7877 + p * 463 + (int)state.Starts * 10657));
        int[] current = new int[rank * Width];
        if (state.Best != null && (state.Starts == 0 || state.Starts % 8 is 2 or 5 or 6))
        {
            bool alternate = state.Starts % 8 == 2 && state.Alternate != null;
            if (alternate)
                state.AlternateStarts++;
            (alternate ? state.Alternate! : state.Best).CopyTo(current, 0);
            int[] residual = FieldResidual(current, p);
            if (FieldPair(current, residual, p, random))
            {
                state.PairMoves++;
                int[] paired = FieldResidual(current, p);
                if (SingleFieldProduct(residual, p) && !SingleFieldProduct(paired, p))
                    state.PairEscapes++;
                KeepField(state, current, paired.Count(x => x != 0));
            }
            else if (residual.AsSpan().ContainsAnyExcept(0))
                RandomLeg(current, random.Next(rank * 3) * 16, p, random);
        }
        else if (state.Best != null && state.Starts % 4 != 0)
        {
            state.Best.CopyTo(current, 0);
            int changes = state.Starts % 8 == 3 ? 0 : random.Next(1, 9);
            for (int i = 0; i < changes; i++)
                RandomLeg(current, random.Next(rank * 3) * 16, p, random);
        }
        else
        {
            int[]? reduced = null;
            if (source != null && state.Starts % 8 == 0)
            {
                double[] truncated = new double[current.Length];
                DeleteTerms(source, truncated, state.Starts / 8);
                reduced = FieldSeed(truncated, p);
            }
            if (reduced != null)
                current = reduced;
            else
                for (int i = 0; i < current.Length; i += 16)
                    RandomLeg(current, i, p, random);
        }
        state.Starts++;
        if (state.Starts % 8 is 4 or 7 && state.Best != null && state.Errors > 0)
        {
            current = (int[])(state.Starts % 8 == 7 && state.Alternate != null ? state.Alternate : state.Best).Clone();
            JointFieldMove(current, state, random);
        }
        int errors = FieldSweep(current, p, random);
        if (errors > 0)
            errors = FieldBlock(current, p, random, state);
        for (int i = 0; i < 4 && errors > 0; i++)
            errors = ReplaceFieldProduct(current, p, errors, random);
        if (errors != 0)
            errors = FieldSweep(current, p, random);
        KeepField(state, current, errors);
        if (errors != 0)
        {
            int[]? repaired = RepairField(state, random);
            if (repaired == null)
                return null;
            current = repaired;
        }
        if (!HasProducts(current) || CountFieldErrors(current, p) != 0)
            return null;
        state.Matches++;
        int[]? solution = LiftField(current, p, out int power, state.Repair);
        state.HighestPower = Math.Max(state.HighestPower, power);
        if (solution != null)
            state.Lifts++;
        return solution;
    }

    private static bool ValidFields(FieldState[] fields, int rank)
    {
        if (!fields.Select(f => f.Modulus).SequenceEqual(FieldPrimes))
            return false;
        foreach (FieldState f in fields)
        {
            ConstraintPool pool = f.Repair;
            if (pool.Stale < 0 || pool.Propagations < 0 || pool.Replacements < 0 || pool.SingleTraps < 0 ||
                pool.Escapes < 0 || pool.Escapes > pool.SingleTraps || pool.LiftNodes < 0 ||
                pool.Searches < 0 || pool.Searches > f.Starts || pool.Branches < 0 || pool.Improvements < 0 ||
                pool.Matches < 0 || pool.Matches > f.Matches || pool.Unlocked < 0 || pool.Unlocked > rank ||
                pool.Errors < f.Errors || !Valid(pool.Best, pool.Errors, false))
                return false;
            if (f.JointTrials < 0 || f.JointWins < 0 || f.JointWins > f.JointTrials || f.JointTrials > f.Starts ||
                f.Starts < 0 || f.Matches < 0 || f.Lifts < 0 || f.Matches > f.Starts || f.Lifts > f.Matches)
                return false;
            if (f.Blocks < 0 || f.Blocks > f.Starts || f.BlockGain < 0 ||
                f.PairMoves < 0 || f.PairMoves > f.Starts || f.PairEscapes < 0 || f.PairEscapes > f.PairMoves ||
                f.AlternateStarts < 0 || f.AlternateStarts > f.Starts || f.WarmErrors is < 0 or > 4096 ||
                f.WarmErrors < f.Errors || f.AlternateErrors < f.Errors)
                return false;
            if (f.Best == null && (f.Starts != 0 || f.WarmErrors != null))
                return false;
            if (!Valid(f.Best, f.Errors, false) || !Valid(f.Alternate, f.AlternateErrors, true))
                return false;

            bool Valid(int[]? values, int errors, bool alternate)
            {
                if (values == null)
                    return errors == 4097;
                if (values.Length != rank * Width || values.Any(x => x < 0 || x >= f.Modulus) || !HasProducts(values))
                    return false;
                Span<int> residual = stackalloc int[4096];
                FieldResidual(values, f.Modulus, residual);
                return CountNonzero(residual) == errors && (!alternate || errors > 0 && !SingleFieldProduct(residual, f.Modulus));
            }
        }
        return true;
    }
}
