using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace MatrixMath;

// Coefficients occupy the first columns, followed by one or more right hand sides.
// Deltas and residual counts use the CUDA layout [side, column].
/// <summary>Solves augmented systems over a small prime field and scores all right hand sides.</summary>
public static class FieldSolver
{
    /// <summary>Flattened deltas in side-major order and the residual count per side.</summary>
    public sealed record Solution(int[] Delta, int[] Scores)
    {
        /// <summary>Total number of unsatisfied scalar equations.</summary>
        public int Errors => Scores.Sum();
    }

    // Exact Granlund-Montgomery divisibility check for odd p: |v| is divisible by p iff |v| * p^{-1} mod 2^32 <= floor((2^32 - 1) / p).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint OddInverseU32(uint odd)
    {
        uint inv = odd;
        inv = unchecked(inv * (2u - odd * inv));
        inv = unchecked(inv * (2u - odd * inv));
        inv = unchecked(inv * (2u - odd * inv));
        inv = unchecked(inv * (2u - odd * inv));
        return inv;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsNonZeroMod(int v, int p, uint oddInv, uint maxQuot)
    {
        if (p == 2)
            return (v & 1) != 0;
        uint av = v >= 0 ? (uint)v : unchecked((uint)(-v));
        return unchecked(av * oddInv) > maxQuot;
    }

    /// <summary>Counts unsatisfied equations on each side of the original system.</summary>
    public static int[] Score(PrimeField field, int[][] rows, int cols, int[] delta)
    {
        int sides = rows[0].Length - cols;
        int[] scores = new int[sides];
        int p = field.P;
        uint oddInv = (p & 1) != 0 ? OddInverseU32((uint)p) : 0u;
        uint maxQuot = p > 0 ? uint.MaxValue / (uint)p : 0u;
        ReadOnlySpan<int> dSpan = delta;

        if (Vector512.IsHardwareAccelerated && cols >= 16)
        {
            int vecLen = cols >> 4;
            int tailStart = vecLen << 4;
            for (int r = 0; r < rows.Length; r++)
            {
                ReadOnlySpan<int> row = rows[r];
                var vr = MemoryMarshal.Cast<int, Vector512<int>>(row)[..vecLen];
                int s = 0;
                for (; s + 3 < sides; s += 4)
                {
                    int o0 = s * cols, o1 = o0 + cols, o2 = o1 + cols, o3 = o2 + cols;
                    var d0 = MemoryMarshal.Cast<int, Vector512<int>>(dSpan.Slice(o0, cols))[..vecLen];
                    var d1 = MemoryMarshal.Cast<int, Vector512<int>>(dSpan.Slice(o1, cols))[..vecLen];
                    var d2 = MemoryMarshal.Cast<int, Vector512<int>>(dSpan.Slice(o2, cols))[..vecLen];
                    var d3 = MemoryMarshal.Cast<int, Vector512<int>>(dSpan.Slice(o3, cols))[..vecLen];
                    var p0 = Vector512<int>.Zero;
                    var p1 = Vector512<int>.Zero;
                    var p2 = Vector512<int>.Zero;
                    var p3 = Vector512<int>.Zero;
                    for (int j = 0; j < vecLen; j++)
                    {
                        var rv = vr[j];
                        p0 += rv * d0[j];
                        p1 += rv * d1[j];
                        p2 += rv * d2[j];
                        p3 += rv * d3[j];
                    }
                    int v0 = row[cols + s] - Vector512.Sum(p0);
                    int v1 = row[cols + s + 1] - Vector512.Sum(p1);
                    int v2 = row[cols + s + 2] - Vector512.Sum(p2);
                    int v3 = row[cols + s + 3] - Vector512.Sum(p3);
                    for (int j = tailStart; j < cols; j++)
                    {
                        int rv = row[j];
                        v0 -= rv * dSpan[o0 + j];
                        v1 -= rv * dSpan[o1 + j];
                        v2 -= rv * dSpan[o2 + j];
                        v3 -= rv * dSpan[o3 + j];
                    }
                    if (IsNonZeroMod(v0, p, oddInv, maxQuot))
                        scores[s]++;
                    if (IsNonZeroMod(v1, p, oddInv, maxQuot))
                        scores[s + 1]++;
                    if (IsNonZeroMod(v2, p, oddInv, maxQuot))
                        scores[s + 2]++;
                    if (IsNonZeroMod(v3, p, oddInv, maxQuot))
                        scores[s + 3]++;
                }
                for (; s < sides; s++)
                {
                    int off = s * cols;
                    var vd = MemoryMarshal.Cast<int, Vector512<int>>(dSpan.Slice(off, cols))[..vecLen];
                    var prod = Vector512<int>.Zero;
                    for (int j = 0; j < vecLen; j++)
                        prod += vr[j] * vd[j];
                    int v = row[cols + s] - Vector512.Sum(prod);
                    for (int j = tailStart; j < cols; j++)
                        v -= row[j] * dSpan[off + j];
                    if (IsNonZeroMod(v, p, oddInv, maxQuot))
                        scores[s]++;
                }
            }
            return scores;
        }

        if (Vector256.IsHardwareAccelerated && cols >= 8)
        {
            int vecLen = cols >> 3;
            int tailStart = vecLen << 3;
            for (int r = 0; r < rows.Length; r++)
            {
                ReadOnlySpan<int> row = rows[r];
                var vr = MemoryMarshal.Cast<int, Vector256<int>>(row)[..vecLen];
                int s = 0;
                for (; s + 3 < sides; s += 4)
                {
                    int o0 = s * cols, o1 = o0 + cols, o2 = o1 + cols, o3 = o2 + cols;
                    var d0 = MemoryMarshal.Cast<int, Vector256<int>>(dSpan.Slice(o0, cols))[..vecLen];
                    var d1 = MemoryMarshal.Cast<int, Vector256<int>>(dSpan.Slice(o1, cols))[..vecLen];
                    var d2 = MemoryMarshal.Cast<int, Vector256<int>>(dSpan.Slice(o2, cols))[..vecLen];
                    var d3 = MemoryMarshal.Cast<int, Vector256<int>>(dSpan.Slice(o3, cols))[..vecLen];
                    var p0 = Vector256<int>.Zero;
                    var p1 = Vector256<int>.Zero;
                    var p2 = Vector256<int>.Zero;
                    var p3 = Vector256<int>.Zero;
                    for (int j = 0; j < vecLen; j++)
                    {
                        var rv = vr[j];
                        p0 += rv * d0[j];
                        p1 += rv * d1[j];
                        p2 += rv * d2[j];
                        p3 += rv * d3[j];
                    }
                    int v0 = row[cols + s] - Vector256.Sum(p0);
                    int v1 = row[cols + s + 1] - Vector256.Sum(p1);
                    int v2 = row[cols + s + 2] - Vector256.Sum(p2);
                    int v3 = row[cols + s + 3] - Vector256.Sum(p3);
                    for (int j = tailStart; j < cols; j++)
                    {
                        int rv = row[j];
                        v0 -= rv * dSpan[o0 + j];
                        v1 -= rv * dSpan[o1 + j];
                        v2 -= rv * dSpan[o2 + j];
                        v3 -= rv * dSpan[o3 + j];
                    }
                    if (IsNonZeroMod(v0, p, oddInv, maxQuot))
                        scores[s]++;
                    if (IsNonZeroMod(v1, p, oddInv, maxQuot))
                        scores[s + 1]++;
                    if (IsNonZeroMod(v2, p, oddInv, maxQuot))
                        scores[s + 2]++;
                    if (IsNonZeroMod(v3, p, oddInv, maxQuot))
                        scores[s + 3]++;
                }
                for (; s < sides; s++)
                {
                    int off = s * cols;
                    var vd = MemoryMarshal.Cast<int, Vector256<int>>(dSpan.Slice(off, cols))[..vecLen];
                    var prod = Vector256<int>.Zero;
                    for (int j = 0; j < vecLen; j++)
                        prod += vr[j] * vd[j];
                    int v = row[cols + s] - Vector256.Sum(prod);
                    for (int j = tailStart; j < cols; j++)
                        v -= row[j] * dSpan[off + j];
                    if (IsNonZeroMod(v, p, oddInv, maxQuot))
                        scores[s]++;
                }
            }
            return scores;
        }

        if (Vector128.IsHardwareAccelerated && cols >= 4)
        {
            int vecLen = cols >> 2;
            int tailStart = vecLen << 2;
            for (int r = 0; r < rows.Length; r++)
            {
                ReadOnlySpan<int> row = rows[r];
                var vr = MemoryMarshal.Cast<int, Vector128<int>>(row)[..vecLen];
                for (int s = 0; s < sides; s++)
                {
                    int off = s * cols;
                    var vd = MemoryMarshal.Cast<int, Vector128<int>>(dSpan.Slice(off, cols))[..vecLen];
                    var prod = Vector128<int>.Zero;
                    for (int j = 0; j < vecLen; j++)
                        prod += vr[j] * vd[j];
                    int v = row[cols + s] - Vector128.Sum(prod);
                    for (int j = tailStart; j < cols; j++)
                        v -= row[j] * dSpan[off + j];
                    if (IsNonZeroMod(v, p, oddInv, maxQuot))
                        scores[s]++;
                }
            }
            return scores;
        }

        foreach (var row in rows)
            for (int s = 0; s < sides; s++)
            {
                int v = row[cols + s];
                int offset = s * cols;
                for (int j = 0; j < cols; j++)
                    v -= row[j] * dSpan[offset + j];
                if (IsNonZeroMod(v, p, oddInv, maxQuot))
                    scores[s]++;
            }
        return scores;
    }

    /// <summary>Solves a randomized independent subset with free variables zero, then scores the full system.</summary>
    public static Solution Solve(PrimeField field, int[][] rows, int cols, Random rng)
    {
        int sides = rows[0].Length - cols;
        var work = rows.Where(row => row.AsSpan(0, cols).ContainsAnyExcept(0)).Select(row => row.ToArray()).ToArray();
        rng.Shuffle(work);
        var pivots = field.Pivots(work, cols);
        int[] delta = new int[cols * sides];
        for (int j = 0; j < pivots.Length; j++)
            for (int s = 0; s < sides; s++)
                delta[s * cols + pivots[j]] = work[j][cols + s];
        return new(delta, Score(field, rows, cols, delta));
    }

    private static readonly Lazy<nint> Native = new(() =>
    {
        string library = OperatingSystem.IsWindows() ? "matrix_field.dll" : "libmatrix_field.so";
        string path = Path.GetFullPath(Path.Combine("bin", library));
        nint handle = NativeLibrary.Load(path);
        NativeLibrary.SetDllImportResolver(typeof(FieldSolver).Assembly,
            (name, _, _) => name == "matrix_field" ? handle : 0);
        return handle;
    });

    /// <summary>Returns up to eight distinct CUDA proposals in score order after CPU replay.</summary>
    public static unsafe List<Solution> Shortlist(PrimeField field, int[][] rows, int cols, int trials, Random rng)
    {
        if (rows.Length is < 1 or > 4096 || cols is < 1 or > 384 || trials is < 1 or > 131072 ||
            field.P is not (7 or 11 or 13))
            throw new ArgumentException("Unsupported CUDA dimensions or field");
        int sides = rows[0].Length - cols;
        if (sides is < 1 or > 16)
            throw new ArgumentException("Invalid augmented matrix");
        Span<int> offsets = stackalloc int[cols + 1];
        int[] terms = PackColumns(field, rows, cols, sides, offsets);
        if (terms.Length == 0)
            return [];
        int scoreCount = sides * trials;
        int deltaLength = cols * scoreCount;
        byte[] rhs = GC.AllocateUninitializedArray<byte>(sides * rows.Length);
        for (int s = 0; s < sides; s++)
            for (int i = 0; i < rows.Length; i++)
                rhs[s * rows.Length + i] = (byte)rows[i][cols + s];

        _ = Native.Value;
        int[] costs = ArrayPool<int>.Shared.Rent(scoreCount);
        byte[] deltas = ArrayPool<byte>.Shared.Rent(deltaLength);
        fixed (int* off = offsets, nz = terms, score = costs)
        fixed (byte* b = rhs, d = deltas)
        {
            int rc = FieldKernels.FieldModes(field.P, rows.Length, cols, sides, trials, 2, (uint)rng.NextInt64(1L << 32),
                off, nz, b, d, score, out _);
            if (rc != 0)
                throw new InvalidOperationException($"CUDA field modes returned {rc}");
        }
        var result = ReplayShortlist(field, rows, cols, deltas.AsSpan(0, deltaLength), costs.AsSpan(0, scoreCount));
        ArrayPool<byte>.Shared.Return(deltas);
        ArrayPool<int>.Shared.Return(costs);
        return result;
    }

    // The device reads the nonzero rows of each column in ascending row order.
    internal static int[] PackColumns(PrimeField field, int[][] rows, int cols, int sides, Span<int> offsets)
    {
        offsets.Clear();
        foreach (int[] row in rows)
        {
            if (row.Length != cols + sides || row.AsSpan().ContainsAnyExceptInRange(0, field.P - 1))
                throw new ArgumentException("Invalid augmented matrix");
            for (int j = 0; j < cols; j++)
                if (row[j] != 0)
                    offsets[j + 1]++;
        }
        for (int j = 0; j < cols; j++)
            offsets[j + 1] += offsets[j];
        if (offsets[cols] == 0)
            return [];

        Span<int> next = stackalloc int[cols];
        offsets[..cols].CopyTo(next);
        Span<int> packed = stackalloc int[field.P];
        for (int v = 1; v < packed.Length; v++)
            packed[v] = 16 * v + field.Inverse(v);
        int[] terms = GC.AllocateUninitializedArray<int>(offsets[cols]);
        for (int i = 0; i < rows.Length; i++)
        {
            int[] row = rows[i];
            for (int j = 0; j < cols; j++)
                if (row[j] != 0)
                    terms[next[j]++] = 256 * i + packed[row[j]];
        }
        return terms;
    }

    internal static List<Solution> ReplayShortlist(PrimeField field, int[][] rows, int cols,
        ReadOnlySpan<byte> deltas, ReadOnlySpan<int> costs)
    {
        int sides = rows[0].Length - cols, width = cols * sides;
        Span<(int Trial, int Cost)> best = stackalloc (int, int)[8];
        int count = 0;
        for (int k = 0; k < costs.Length / sides; k++)
        {
            int total = 0;
            foreach (int cost in costs.Slice(k * sides, sides))
                total += cost;
            if (count == best.Length && total >= best[^1].Cost)
                continue;

            // Compare packed deltas before expanding. An earlier equal-cost trial
            // wins every tie, including the tie at the eighth distinct result.
            var candidate = deltas.Slice(k * width, width);
            int match = 0;
            while (match < count && !candidate.SequenceEqual(deltas.Slice(best[match].Trial * width, width)))
                match++;
            if (match < count && best[match].Cost <= total)
                continue;

            // Replace a more expensive duplicate in place or evict the worst trial.
            int pos = Math.Min(match, best.Length - 1);
            while (pos > 0 && best[pos - 1].Cost > total)
            {
                best[pos] = best[pos - 1];
                pos--;
            }
            best[pos] = (k, total);
            if (match == count && count < best.Length)
                count++;
        }

        List<Solution> result = new(count);
        foreach (var (trial, _) in best[..count])
        {
            int[] delta = new int[width];
            var source = deltas.Slice(trial * width, width);
            for (int j = 0; j < source.Length; j++)
                delta[j] = source[j];
            var scores = Score(field, rows, cols, delta);
            if (!costs.Slice(trial * sides, sides).SequenceEqual(scores))
                throw new InvalidDataException("CUDA residual replay");
            result.Add(new(delta, scores));
        }
        return result;
    }
}
