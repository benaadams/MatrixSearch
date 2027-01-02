#:property PublishAot=false
#:property AllowUnsafeBlocks=true
using System.Runtime.InteropServices;

// dotnet run --file tools/CheckPrimeStationarity.cs -- bin/matrix_field.dll
// A padded row disables Prime classification without changing any even vote.
// Odd restarts sample from a different row range, so check their scores directly.
string library = Path.GetFullPath(args.Single());
NativeLibrary.SetDllImportResolver(typeof(Field).Assembly, (_, _, _) => NativeLibrary.Load(library));
const int trials = 257, keep = 32;
int[] primes = [7, 7, 11, 11, 13, 13, 7];
int[] rows = [256, 257, 256, 257, 256, 257, 4096];
int[] cols = [40, 40, 46, 46, 47, 47, 192];
int[] sides = [16, 16, 16, 16, 16, 16, 1];
int count = primes.Length;
int[] budgets = Enumerable.Repeat(trials, count).ToArray();
int[] passes = [1, 1, 2, 2, 1, 1, 2];
int[] keeps = Enumerable.Repeat(keep, count).ToArray();
uint[] seeds = [137, 137, 201, 201, 25, 25, 55];
var offsets = new List<int>();
var terms = new List<int>();
var rhs = new List<byte>();
int width = 0;
for (int s = 0; s < count; s++)
{
    int p = primes[s], start = terms.Count;
    width += cols[s] * sides[s];
    void Add(int row, int value)
    {
        int inv = Enumerable.Range(1, p - 1).Single(i => i * value % p == 1);
        terms.Add((row << 8) | (value << 4) | inv);
    }
    offsets.Add(0);
    for (int j = 0; j < cols[s]; j++)
    {
        // Include empty, short, two-warp-length and longer columns.
        if (j == 0)
        {
            Add(0, 2);
            Add(1, 3);
        }
        else if (j == 1)
            for (int r = 2; r < 5; r++) Add(r, 1);
        else if (j == 2)
            for (int r = 5; r < 71; r++) Add(r, 1);
        else if (j == 3)
            for (int r = 71; r < 104; r++) Add(r, 1);
        else if (j > 4)
            Add(100 + j, 1);
        offsets.Add(terms.Count - start);
    }
    for (int side = 0; side < sides[s]; side++)
    {
        byte[] fibre = new byte[rows[s]];
        // Zero RHS, zero-tied step, strict improvement, and a three-way tie.
        switch (side % 4)
        {
            case 1:
                // Two errors keep `to - from < 2 * errors` active on j = 0 (len = 2 < 4),
                // testing an unpruned zero-tied vote (`votes[0] == 1 == best`) inside the loop.
                fibre[0] = 2;
                fibre[4] = 1;
                break;
            case 2:
                fibre[0] = 2;
                fibre[1] = 3;
                Array.Fill(fibre, (byte)1, 5, 99);
                break;
            case 3: fibre[2] = 1; fibre[3] = 2; break;
        }
        rhs.AddRange(fibre);
    }
}
var raw = new byte[width * trials];
var compact = new byte[width * keep];
var counts = new int[sides.Sum()];
var scores = new int[counts.Length * trials];
var top = new int[counts.Length * keep];
unsafe
{
    fixed (int* p = primes, r = rows, c = cols, a = sides, n = budgets, b = passes, k = keeps,
        o = offsets.ToArray(), t = terms.ToArray(), fullScores = scores, best = top, kept = counts)
    fixed (uint* seed = seeds)
    fixed (byte* h = rhs.ToArray(), delta = raw, d = compact)
    {
        Check(Field.Raw(count, p, r, c, a, n, b, seed, o, t, h, delta, fullScores, out _) == 0, "raw launch");
        Check(Field.Top(count, p, r, c, a, n, b, k, seed, o, t, h, d, best, kept, out _) == 0, "top launch");
    }
}

int off = 0, term = 0, rhsStart = 0, vector = 0, sideStart = 0;
int stationary = 0, perturbed = 0, improving = 0;
for (int s = 0; s < count; s++)
{
    int n = cols[s], m = sides[s], p = primes[s];
    var residual = new int[rows[s]];
    for (int side = 0; side < m; side++)
    {
        int Score(int trial) => scores[sideStart * trials + trial * m + side];
        ReadOnlySpan<byte> Delta(int trial) => raw.AsSpan(vector * trials + (trial * m + side) * n, n);
        for (int trial = 0; trial < trials; trial++)
        {
            var delta = Delta(trial);
            for (int r = 0; r < residual.Length; r++)
                residual[r] = rhs[rhsStart + side * residual.Length + r];
            for (int j = 0; j < n; j++)
                for (int i = offsets[off + j]; i < offsets[off + j + 1]; i++)
                {
                    int h = terms[term + i];
                    residual[h >> 8] -= delta[j] * ((h >> 4) & 15);
                }
            Check(residual.Count(v => v % p != 0) == Score(trial), "raw score");
            if (rows[s] == 257)
                Check(residual[256] == 0, "padded tail");
            if (rows[s] != 256 || (trial & 1) != 0)
                continue;
            int paired = (trial + trials) * m + side;
            Check(Score(trial) == scores[sideStart * trials + paired] &&
                delta.SequenceEqual(raw.AsSpan(vector * trials + paired * n, n)), "padded control");
            bool changed = delta.ContainsAnyExcept((byte)0);
            if (side % 4 == 2)
            {
                if (trial == 0)
                {
                    Check(changed && Score(trial) == 0, "strict improving vote");
                    improving++;
                }
            }
            else if (trial % 3 != 2)
            {
                Check(!changed, "stationary trial changed");
                stationary++;
            }
            else if (changed) perturbed++;
        }

        var distinct = new List<int>();
        foreach (int trial in Enumerable.Range(0, trials).OrderBy(Score))
        {
            if (distinct.Any(prev => Delta(prev).SequenceEqual(Delta(trial)))) continue;
            int q = (sideStart + side) * keep + distinct.Count;
            int start = vector * keep + (side * keep + distinct.Count) * n;
            Check(top[q] == Score(trial) && Delta(trial).SequenceEqual(compact.AsSpan(start, n)), "compaction");
            distinct.Add(trial);
            if (distinct.Count == keep) break;
        }
        Check(distinct.Count == counts[sideStart + side], "count");
    }
    term += offsets[off + n];
    off += n + 1;
    rhsStart += rows[s] * m;
    vector += n * m;
    sideStart += m;
}
Check(stationary > 0 && perturbed > 0 && improving == 12, "missing trial class");
Console.WriteLine($"Validated {scores.Length} trials, {stationary} stationary, {perturbed} perturbed, {improving} improving fibres.");

static void Check(bool ok, string stage)
{
    if (!ok) throw new InvalidDataException(stage);
}

internal static unsafe partial class Field
{
    [LibraryImport("matrix_field", EntryPoint = "field_modes_batch")]
    internal static partial int Raw(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        uint* seeds, int* offsets, int* terms, byte* rhs, byte* delta, int* scores, out float time);

    [LibraryImport("matrix_field", EntryPoint = "field_modes_top")]
    internal static partial int Top(int count, int* primes, int* rows, int* cols, int* sides, int* trials, int* passes,
        int* keep, uint* seeds, int* offsets, int* terms, byte* rhs, byte* delta, int* scores, int* counts, out float time);
}
