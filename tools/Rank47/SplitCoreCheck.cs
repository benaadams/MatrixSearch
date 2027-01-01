#:property PublishAot=false
using System.Numerics;
using System.Text.Json;

// Verify the fixed-parent obstruction for six outside products and
// the seven- and eight-donor corollaries at rank 46.
// Run from repository root. The optional argument is a live checkpoint or fixture.
if (args.Length > 1)
    throw new ArgumentException("Expected an optional checkpoint or fixture path.");
const int P = 11, R = 46;
int[] axes = [0, 1, 2];
int[][] block = [[5, 7, 13, 15], [4, 6, 12, 14], [1, 3, 9, 11]];
int[][] off = block.Select(b => Enumerable.Range(0, 16).Except(b).ToArray()).ToArray();
using var stream = File.OpenRead(args.Length > 0 ? args[0] : "fixtures/checks/nonlinear-controls.json");
using var doc = JsonDocument.Parse(stream);
var parent = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes").EnumerateArray().Single(l =>
    l.GetProperty("Rank").GetInt32() == R && l.GetProperty("P").GetInt32() == P &&
    l.GetProperty("Origin").GetString() == "orbit/Split");
int[] x = parent.GetProperty("FeasibleBest").Deserialize<int[]>()!;
Check(x.Length == 48 * R && parent.GetProperty("BasisInv").GetArrayLength() == 0 &&
    x.All(c => c >= 0 && c < P), "parent format");
int[] terms = Enumerable.Range(0, R).ToArray();
int[][][] legs = terms.Select(t => axes.Select(a => x[(48 * t + 16 * a)..(48 * t + 16 * a + 16)]).ToArray()).ToArray();
int[][][] outside = terms.Select(t => axes.Select(a => off[a].Select(i => legs[t][a][i]).ToArray()).ToArray()).ToArray();
bool Hits(int t, int a) => block[a].Any(i => legs[t][a][i] != 0);
int[] active = terms.Where(t => axes.All(a => Hits(t, a))).ToArray();
int[] other = terms.Except(active).ToArray();
Check(active.SequenceEqual(new[] { 22, 29, 40, 41 }) &&
    active.All(t => axes.All(a => outside[t][a].All(c => c == 0))) &&
    other.All(t => axes.Count(a => Hits(t, a)) <= 1), "isolation");

// Check the target after removing the four actives on all 4096 cells.
int errors = 0;
for (int i = 0; i < 16; i++)
    for (int j = 0; j < 16; j++)
        for (int k = 0; k < 16; k++)
        {
            int target = i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 1 : 0;
            int local = block[0].Contains(i) && block[1].Contains(j) && block[2].Contains(k) ? target : 0;
            int value = target;
            foreach (int t in other)
                value -= legs[t][0][i] * legs[t][1][j] * legs[t][2][k];
            Check((value - local) % P == 0, "frozen core");
            foreach (int t in active)
                value -= legs[t][0][i] * legs[t][1][j] * legs[t][2][k];
            if (value % P != 0)
                errors++;
        }
Check(errors == 8, "parent residual");
foreach (int a in axes)
{
    var paired = new Basis(256, R);
    foreach (int t in terms)
        paired.Push((from u in legs[t][(a + 1) % 3] from v in legs[t][(a + 2) % 3] select u * v % P).ToArray());
    Check(paired.Count == R, "paired independence");
}
Console.WriteLine("F11 Split 46: 4096 cells checked, 8 errors, active {22,29,40,41}, paired ranks 46/46/46.");

// Any projection rank >4 already gives 7+5.
var testBasis = new Basis(12, 8);
var teams = new List<ulong>();
var fives = new List<ulong>();
var others = new List<ulong>();
long visited = Enumerate(6, 4, (mask, max) => (max <= 3 ? teams : others).Add(mask), fives);
Check(visited == Choose(42, 6) && teams.Count == 7 && others.Count == 1554 &&
    teams.Aggregate(0UL, (m, g) => m | g) == Mask(other), "six-set counts");
Check(fives.Count == 42 && fives.All(m => teams.Any(g => (m & g) == m)), "five-set classification");
Console.WriteLine($"Among {visited:N0} six-element sets, {teams.Count + others.Count} have projected ranks at most four and {teams.Count} at most three.");
Console.WriteLine($"All {fives.Count} five-element sets with projected ranks at most three lie inside the seven teams.");

// Reversible row bases allow counting entire pruned subtrees by the binomial formula.
long Enumerate(int size, int cap, Action<ulong, int> visit, List<ulong>? passingFives = null)
{
    var bases = axes.Select(a => new Basis(12, cap + 1)).ToArray();
    long count = 0;
    Grow(0, 0, 0);
    return count;

    void Grow(int start, int depth, ulong mask)
    {
        int max = Math.Max(bases[0].Count, Math.Max(bases[1].Count, bases[2].Count));
        if (depth == 5 && max <= 3)
            passingFives?.Add(mask);
        if (depth == size)
        {
            count++;
            visit(mask, max);
            return;
        }
        // A five-set can end at the final index, so also visit unextendible
        // prefixes when collecting the five-element subsets.
        int last = passingFives != null ? other.Length - 1 : other.Length - (size - depth);
        for (int k = start; k <= last; k++)
        {
            int t = other[k];
            int a = bases[0].Count, b = bases[1].Count, c = bases[2].Count;
            if (bases[0].Push(outside[t][0]) <= cap && bases[1].Push(outside[t][1]) <= cap &&
                bases[2].Push(outside[t][2]) <= cap)
                Grow(k + 1, depth + 1, mask | (1UL << t));
            else
                count += Choose(other.Length - 1 - k, size - 1 - depth);
            bases[0].Count = a;
            bases[1].Count = b;
            bases[2].Count = c;
        }
    }
}

foreach (ulong mask in teams)
{
    int[] g = Products(mask);
    Check(axes.All(a => OutsideRank(g, a) == 3), "team ranks");
    int donor = g.Single(t => Hits(t, 2));
    Check(!Hits(donor, 1) && outside[donor][1].Any(v => v != 0), "exceptional Y direction");
    var xs = Slices(g, 0);
    var ys = Slices(g, 1, Array.IndexOf(g, donor));
    // For Y contraction the remaining matrix indices are (Z, X).
    var xSupport = new Basis(16, 16);
    foreach (int[] slice in ys)
        for (int z = 0; z < 16; z++)
            xSupport.Push(slice.AsSpan(16 * z, 16));
    Check(xs.Length == 3 && ys.Length == 2 && xSupport.Count == 4, "quotient dimensions");
    int[] hist = Histogram(xs);
    Check(hist[2] == 23 && hist[4] == 110 && hist.Sum() == 133, "team slice ranks");
    Console.WriteLine($"Team [{string.Join(',', g)}], Z donor {donor}, quotient dimensions 3/2/4, X slices 23x2 + 110x4.");
}

int extensions = 0, transversal = 0, oneRankOne = 0;
foreach (ulong mask in others)
{
    int[] g = Products(mask);
    Check(axes.All(a => OutsideRank(g, a) == 4), "other ranks");
    ulong five = fives.FirstOrDefault(f => (mask & f) == f);
    if (five != 0)
    {
        // The extra product extends each off-block span from three to four.
        Check(axes.All(a => OutsideRank(Products(five), a) == 3), "extension ranks");
        extensions++;
        continue;
    }
    Check(teams.All(team => BitOperations.PopCount(team & mask) <= 1), "transversal");
    int z = axes.First(a => !g.Any(t => Hits(t, a)));
    int[] hist = Histogram(Slices(g, (z + 1) % 3));
    Check(hist[1] <= 1 && hist[0] == 0 && hist.Sum() == 1464, "transversal slice ranks");
    oneRankOne += hist[1];
    transversal++;
}
Check(extensions == 1512 && transversal == 42 && oneRankOne == 36, "remaining classification");
Console.WriteLine($"Among {extensions} extensions and {transversal} transversals, {oneRankOne} transversals have one rank-one slice and the rest none.");
Console.WriteLine("Verified the six-donor hypotheses.");

// A seven-set of projected ranks <=4 has every six-subset in this set.
// Generate it once, extending its sorted six-element prefix by a larger index.
var passingSixes = teams.Concat(others).ToHashSet();
int extendedTeams = 0, completeTransversals = 0;
foreach (ulong prefix in passingSixes)
{
    foreach (int t in other)
    {
        ulong bit = 1UL << t;
        if (bit <= prefix)
            continue;
        ulong mask = prefix | bit;
        bool allSixesPass = true;
        for (ulong tail = prefix; tail != 0; tail &= tail - 1)
        {
            if (passingSixes.Contains(mask ^ (1UL << BitOperations.TrailingZeroCount(tail))))
                continue;
            allSixesPass = false;
            break;
        }
        if (!allSixesPass)
            continue;
        int[] g = Products(mask);
        Check(axes.All(a => OutsideRank(g, a) == 4), "seven-set ranks");
        if (teams.Any(team => (mask & team) == team))
        {
            extendedTeams++;
            continue;
        }
        Check(teams.All(team => BitOperations.PopCount(mask & team) == 1), "complete transversal");
        int z = axes.First(a => !g.Any(t => Hits(t, a)));
        int[] hist = Histogram(Slices(g, (z + 1) % 3));
        Check(hist[2] == 144 && hist[4] == 1320 && hist.Sum() == 1464, "seven-set slice ranks");
        completeTransversals++;
    }
}
Check(extendedTeams == 252 && completeTransversals == 6, "seven-set classification");
Console.WriteLine($"Verified the seven-donor hypotheses for {extendedTeams} team extensions and {completeTransversals} transversals.");

// In two different modes, retract to the span of the block and seven donors.
// Kill the omitted donor in one mode and a replacement product in the other.
int singleWitness = 0, doubleWitness = 0;
long visitedEight = Enumerate(8, 5, (mask, _) =>
{
    int[] g = Products(mask);
    int[] ranks = axes.Select(a => OutsideRank(g, a)).ToArray();
    int witnesses = 0;
    foreach (int t in g)
    {
        int drops = 0;
        foreach (int a in axes)
            if (OutsideRank(g, a, t) < ranks[a])
                drops++;
        if (drops >= 2)
            witnesses++;
    }
    Check(witnesses is 1 or 2, "eight-set deletion");
    if (witnesses == 1)
        singleWitness++;
    else
        doubleWitness++;
});
Check(visitedEight == Choose(42, 8) && singleWitness == 210 && doubleWitness == 4410, "eight-set counts");
Console.WriteLine($"Among {visitedEight:N0} eight-element sets, {singleWitness + doubleWitness:N0} have projected ranks at most five.");
Console.WriteLine($"Of those, {singleWitness} have one donor whose removal lowers at least two ranks and {doubleWitness:N0} have two.");

int[] Products(ulong mask) => terms.Where(t => (mask & (1UL << t)) != 0).ToArray();
static ulong Mask(int[] g) => g.Aggregate(0UL, (m, t) => m | (1UL << t));

int OutsideRank(int[] g, int a, int omit = -1)
{
    testBasis.Count = 0;
    foreach (int t in g)
        if (t != omit)
            testBasis.Push(outside[t][a]);
    return testBasis.Count;
}

// Form a basis of the actual full paired-mode matrices obtained by
// contracting Q against functionals annihilating the block on mode a.
// Optionally annihilate one additional donor leg on that mode.
int[][] Slices(int[] g, int a, int kill = -1)
{
    var coefficients = new Basis(g.Length, g.Length);
    foreach (int i in off[a])
        coefficients.Push(g.Select(t => legs[t][a][i]).ToArray());
    int[][] rows = coefficients.Rows[..coefficients.Count];
    if (kill >= 0)
    {
        int[] pivot = rows.First(row => row[kill] != 0);
        int inv = Basis.Inverse[pivot[kill]];
        foreach (int[] row in rows)
        {
            if (ReferenceEquals(row, pivot))
                continue;
            int f = row[kill] * inv % P;
            for (int k = 0; k < g.Length; k++)
                row[k] = (row[k] + (P - f) * pivot[k]) % P;
        }
        rows = rows.Where(row => !ReferenceEquals(row, pivot)).ToArray();
        Check(rows.All(row => row[kill] == 0), "annihilator");
    }
    int[][] matrices = rows.Select(_ => new int[256]).ToArray();
    var independent = new Basis(256, rows.Length);
    for (int s = 0; s < rows.Length; s++)
    {
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
            {
                int sum = 0;
                for (int k = 0; k < g.Length; k++)
                    sum += rows[s][k] * legs[g[k]][(a + 1) % 3][i] * legs[g[k]][(a + 2) % 3][j];
                matrices[s][16 * i + j] = sum % P;
            }
        independent.Push(matrices[s]);
    }
    Check(independent.Count == matrices.Length, "slice independence");
    return matrices;
}

static int[] Histogram(int[][] slices)
{
    const int p = 11;
    int[] hist = new int[17];
    int[] matrix = new int[256];
    var basis = new Basis(16, 16);
    int q = 1;
    for (int lead = slices.Length - 1; lead >= 0; lead--, q *= p)
        for (int code = 0; code < q; code++)
        {
            slices[lead].CopyTo(matrix, 0);
            int tail = code;
            for (int k = lead + 1; k < slices.Length; k++, tail /= p)
            {
                int c = tail % p;
                if (c != 0)
                    for (int i = 0; i < 256; i++)
                        matrix[i] += c * slices[k][i];
            }
            for (int i = 0; i < 256; i++)
                matrix[i] %= p;
            basis.Count = 0;
            for (int i = 0; i < 16; i++)
                basis.Push(matrix.AsSpan(16 * i, 16));
            hist[basis.Count]++;
        }
    return hist;
}

static long Choose(int n, int k)
{
    long result = 1;
    for (int i = 1; i <= k; i++)
        result = result * (n - i + 1) / i;
    return result;
}

static void Check(bool condition, string message)
{
    if (!condition)
        throw new InvalidDataException(message);
}

sealed class Basis(int width, int capacity)
{
    const int P = 11;
    internal static readonly int[] Inverse = Enumerable.Range(0, P)
        .Select(x => x == 0 ? 0 : Enumerable.Range(1, P - 1).Single(v => x * v % P == 1)).ToArray();
    internal readonly int[][] Rows = Enumerable.Range(0, capacity).Select(_ => new int[width]).ToArray();
    readonly int[] pivot = new int[capacity];
    readonly int[] scratch = new int[width];
    public int Count;
    public int Push(ReadOnlySpan<int> source)
    {
        Span<int> row = scratch;
        source.CopyTo(row);
        for (int i = 0; i < Count; i++)
        {
            int f = row[pivot[i]];
            if (f == 0)
                continue;
            int[] b = Rows[i];
            for (int j = 0; j < width; j++)
                row[j] = (row[j] + (P - f) * b[j]) % P;
        }
        int q = row.IndexOfAnyExcept(0);
        if (q < 0)
            return Count;
        int inv = Inverse[row[q]];
        int[] dst = Rows[Count];
        for (int j = 0; j < width; j++)
            dst[j] = row[j] * inv % P;
        pivot[Count++] = q;
        return Count;
    }
}
