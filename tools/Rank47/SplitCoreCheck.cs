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

// Verify the nine-donor corollary at rank 46:
// 1. Direct exterior-rank exclusion of all 3,780 two-team (5 + 4) nine-donor sets.
// 2. Complete enumeration of all C(42, 9) = 445,891,810 nine-donor sets: 92,745 have
//    projected ranks <= 6, 82,780 reduce to the eight-donor bound by two-leg deletion
//    retraction, and all 9,965 drop-free nine-sets fail deterministic m in {3, 5}
//    Koszul exterior-rank bounds (2 * 13 = 26 and 6 * 13 = 78) on their concise Tucker core.
byte[] mod11 = Enumerable.Range(0, 256).Select(v => (byte)(v % P)).ToArray();
byte[] inv11 = Basis.Inverse.Select(v => (byte)v).ToArray();
byte[][][] outsideBytes = terms.Select(t => axes.Select(a => outside[t][a].Select(v => (byte)v).ToArray()).ToArray()).ToArray();
ulong activeMask = Mask(active);
int[] parentResidual = new int[4096];
for (int i = 0; i < 16; i++)
    for (int j = 0; j < 16; j++)
        for (int k = 0; k < 16; k++)
        {
            int target = i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 1 : 0;
            int val = target;
            foreach (int t in terms)
                val -= legs[t][0][i] * legs[t][1][j] * legs[t][2][k];
            val %= P;
            parentResidual[(i << 8) | (j << 4) | k] = val < 0 ? val + P : val;
        }

var ext3 = BuildExteriorBlocks(3, 1);
var ext5 = BuildExteriorBlocks(5, 2);

int fiveFourTotal = 0, fiveFourDropFail = 0, fiveFourDropFree = 0, fiveFourVand3 = 0, fiveFourVand5 = 0;
for (int i = 0; i < teams.Count; i++)
{
    int[] ti = Products(teams[i]);
    for (int omit1 = 0; omit1 < 6; omit1++)
    {
        ulong f5 = teams[i] ^ (1UL << ti[omit1]);
        for (int j = 0; j < teams.Count; j++)
        {
            if (j == i)
                continue;
            int[] tj = Products(teams[j]);
            for (int o2a = 0; o2a < 6; o2a++)
                for (int o2b = o2a + 1; o2b < 6; o2b++)
                {
                    ulong group = f5 | (teams[j] ^ (1UL << tj[o2a]) ^ (1UL << tj[o2b]));
                    fiveFourTotal++;
                    if (PassesDropFree(group, outsideBytes, inv11, mod11))
                        fiveFourDropFree++;
                    else
                        fiveFourDropFail++;
                    var (d0, d1, d2, core) = BuildConciseCore(activeMask | group, parentResidual, legs, inv11, mod11);
                    if (ExceedsVandermondeKoszul(core, d0, d1, d2, 13, 3, 2, ext3, 3, inv11, mod11))
                        fiveFourVand3++;
                    else if (ExceedsVandermondeKoszul(core, d0, d1, d2, 13, 5, 6, ext5, 10, inv11, mod11))
                        fiveFourVand5++;
                    else
                        throw new InvalidDataException("Unexpected surviving 5+4 nine-donor window");
                }
        }
    }
}
Check(fiveFourTotal == 3780 && fiveFourDropFail == 1008 && fiveFourDropFree == 2772 &&
    fiveFourVand3 == 3763 && fiveFourVand5 == 17, "five-plus-four Koszul exclusion");
Console.WriteLine($"All {fiveFourTotal:N0} two-team (5+4) nine-donor sets ({fiveFourDropFail:N0} drop-reducible, {fiveFourDropFree:N0} drop-free) excluded at k=13 ({fiveFourVand3:N0} by 3-slice Koszul, {fiveFourVand5} by 5-slice Koszul).");

int fiveFiveTotal = 0, fiveFiveFail = 0, fiveFiveSurviveDropFail = 0;
int sixFourTotal = 0, sixFourFail = 0, sixFourSurviveDropFail = 0;
int sixFiveTotal = 0, sixFiveFail = 0, sixSixTotal = 0, sixSixFail = 0;
for (int i = 0; i < teams.Count; i++)
{
    int[] ti = Products(teams[i]);
    for (int j = 0; j < teams.Count; j++)
    {
        if (j == i)
            continue;
        int[] tj = Products(teams[j]);
        if (i < j)
        {
            sixSixTotal++;
            var (d0, d1, d2, core66) = BuildConciseCore(activeMask | teams[i] | teams[j], parentResidual, legs, inv11, mod11);
            Check(d0 <= 10 && d1 <= 10 && d2 <= 10, "6+6 core dimension");
            if (ExceedsVandermondeKoszul(core66, d0, d1, d2, 16, 3, 2, ext3, 3, inv11, mod11) ||
                ExceedsVandermondeKoszul(core66, d0, d1, d2, 16, 5, 6, ext5, 10, inv11, mod11))
                sixSixFail++;

            for (int o1 = 0; o1 < 6; o1++)
                for (int o2 = 0; o2 < 6; o2++)
                {
                    fiveFiveTotal++;
                    ulong g55 = (teams[i] ^ (1UL << ti[o1])) | (teams[j] ^ (1UL << tj[o2]));
                    var (a0, a1, a2, core55) = BuildConciseCore(activeMask | g55, parentResidual, legs, inv11, mod11);
                    Check(a0 <= 10 && a1 <= 10 && a2 <= 10, "5+5 core dimension");
                    if (ExceedsVandermondeKoszul(core55, a0, a1, a2, 14, 3, 2, ext3, 3, inv11, mod11) ||
                        ExceedsVandermondeKoszul(core55, a0, a1, a2, 14, 5, 6, ext5, 10, inv11, mod11))
                        fiveFiveFail++;
                    else if (!PassesDropFree(g55, outsideBytes, inv11, mod11))
                        fiveFiveSurviveDropFail++;
                }
        }
        for (int o2 = 0; o2 < 6; o2++)
        {
            sixFiveTotal++;
            ulong g65 = teams[i] | (teams[j] ^ (1UL << tj[o2]));
            var (b0, b1, b2, core65) = BuildConciseCore(activeMask | g65, parentResidual, legs, inv11, mod11);
            Check(b0 <= 10 && b1 <= 10 && b2 <= 10, "6+5 core dimension");
            if (ExceedsVandermondeKoszul(core65, b0, b1, b2, 15, 3, 2, ext3, 3, inv11, mod11) ||
                ExceedsVandermondeKoszul(core65, b0, b1, b2, 15, 5, 6, ext5, 10, inv11, mod11))
                sixFiveFail++;
        }
        for (int o2a = 0; o2a < 6; o2a++)
            for (int o2b = o2a + 1; o2b < 6; o2b++)
            {
                sixFourTotal++;
                ulong g64 = teams[i] | (teams[j] ^ (1UL << tj[o2a]) ^ (1UL << tj[o2b]));
                var (c0, c1, c2, core64) = BuildConciseCore(activeMask | g64, parentResidual, legs, inv11, mod11);
                Check(c0 <= 10 && c1 <= 10 && c2 <= 10, "6+4 core dimension");
                if (ExceedsVandermondeKoszul(core64, c0, c1, c2, 14, 3, 2, ext3, 3, inv11, mod11) ||
                    ExceedsVandermondeKoszul(core64, c0, c1, c2, 14, 5, 6, ext5, 10, inv11, mod11))
                    sixFourFail++;
                else if (!PassesDropFree(g64, outsideBytes, inv11, mod11))
                    sixFourSurviveDropFail++;
            }
    }
}
Check(fiveFiveTotal == 756 && fiveFiveFail == 315 && fiveFiveSurviveDropFail == 0 &&
    sixFourTotal == 630 && sixFourFail == 312 && sixFourSurviveDropFail == 66 &&
    sixFiveTotal == 252 && sixFiveFail == 0 &&
    sixSixTotal == 21 && sixSixFail == 0, "wider two-team Koszul and deletion counts");
Console.WriteLine($"Wider two-team Vandermonde m in {{3,5}} counts: 5+5 {fiveFiveTotal - fiveFiveFail}/{fiveFiveTotal} survive ({fiveFiveFail} fail, {fiveFiveSurviveDropFail} surviving fail two-leg deletion), 6+4 {sixFourTotal - sixFourFail}/{sixFourTotal} survive ({sixFourFail} fail, {sixFourSurviveDropFail} surviving fail two-leg deletion -> {sixFourTotal - sixFourFail - sixFourSurviveDropFail} remain), 6+5 {sixFiveTotal - sixFiveFail}/{sixFiveTotal} survive, 6+6 {sixSixTotal - sixSixFail}/{sixSixTotal} survive.");

var topPairs = new List<(int K0, int K1)>();
for (int k0 = 0; k0 <= other.Length - 9; k0++)
    for (int k1 = k0 + 1; k1 <= other.Length - 8; k1++)
        topPairs.Add((k0, k1));

long totalVisitedNine = 0;
int totalRankSixNine = 0, totalDropNine = 0, totalVand3Nine = 0, totalVand5Nine = 0;
Parallel.ForEach(
    topPairs,
    () => (Visited: 0L, RankSix: 0, Drop: 0, Vand3: 0, Vand5: 0,
        Bases: new[] { new FastByteBasis(12, 8, inv11, mod11), new FastByteBasis(12, 8, inv11, mod11), new FastByteBasis(12, 8, inv11, mod11) }),
    (pair, _, local) =>
    {
        var b = local.Bases;
        b[0].Count = b[1].Count = b[2].Count = 0;
        int t0 = other[pair.K0], t1 = other[pair.K1];
        b[0].Push(outsideBytes[t0][0]);
        b[1].Push(outsideBytes[t0][1]);
        b[2].Push(outsideBytes[t0][2]);
        b[0].Push(outsideBytes[t1][0]);
        b[1].Push(outsideBytes[t1][1]);
        b[2].Push(outsideBytes[t1][2]);

        void GrowNine(int start, int depth, ulong mask)
        {
            if (depth == 9)
            {
                local.Visited++;
                local.RankSix++;
                if (!PassesDropFree(mask, outsideBytes, inv11, mod11))
                {
                    local.Drop++;
                    return;
                }
                var (d0, d1, d2, core) = BuildConciseCore(activeMask | mask, parentResidual, legs, inv11, mod11);
                if (ExceedsVandermondeKoszul(core, d0, d1, d2, 13, 3, 2, ext3, 3, inv11, mod11))
                    local.Vand3++;
                else if (ExceedsVandermondeKoszul(core, d0, d1, d2, 13, 5, 6, ext5, 10, inv11, mod11))
                    local.Vand5++;
                else
                    throw new InvalidDataException("Unexpected surviving nine-donor set");
                return;
            }
            int last = other.Length - (9 - depth);
            for (int k = start; k <= last; k++)
            {
                int t = other[k];
                int c0 = b[0].Count, c1 = b[1].Count, c2 = b[2].Count;
                if (b[0].Push(outsideBytes[t][0]) <= 6 &&
                    b[1].Push(outsideBytes[t][1]) <= 6 &&
                    b[2].Push(outsideBytes[t][2]) <= 6)
                {
                    GrowNine(k + 1, depth + 1, mask | (1UL << t));
                }
                else
                {
                    local.Visited += Choose(other.Length - 1 - k, 9 - 1 - depth);
                }
                b[0].Count = c0;
                b[1].Count = c1;
                b[2].Count = c2;
            }
        }

        GrowNine(pair.K1 + 1, 2, (1UL << t0) | (1UL << t1));
        return local;
    },
    local =>
    {
        Interlocked.Add(ref totalVisitedNine, local.Visited);
        Interlocked.Add(ref totalRankSixNine, local.RankSix);
        Interlocked.Add(ref totalDropNine, local.Drop);
        Interlocked.Add(ref totalVand3Nine, local.Vand3);
        Interlocked.Add(ref totalVand5Nine, local.Vand5);
    });

Check(totalVisitedNine == Choose(42, 9) &&
    totalRankSixNine == 92745 &&
    totalDropNine == 82780 &&
    totalVand3Nine == 9943 &&
    totalVand5Nine == 22, "nine-set corollary counts");
Console.WriteLine($"Among {totalVisitedNine:N0} nine-element sets, {totalRankSixNine:N0} have projected ranks at most six.");
Console.WriteLine($"Of those, {totalDropNine:N0} reduce to eight donors by two-leg deletion and all {totalVand3Nine + totalVand5Nine:N0} drop-free sets fail Koszul bounds ({totalVand3Nine:N0} at m=3, {totalVand5Nine} at m=5).");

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

static bool PassesDropFree(ulong group, byte[][][] outsideBytes, byte[] inv11, byte[] mod11)
{
    int count = BitOperations.PopCount(group);
    Span<int> g = stackalloc int[count];
    int n = 0;
    for (ulong bits = group; bits != 0; bits &= bits - 1)
        g[n++] = BitOperations.TrailingZeroCount(bits);
    Span<byte> mat = stackalloc byte[12 * count];
    Span<int> cols = stackalloc int[12];
    int dropMask = 0;
    for (int a = 0; a < 3; a++)
    {
        for (int r = 0; r < 12; r++)
            for (int c = 0; c < count; c++)
                mat[r * count + c] = outsideBytes[g[c]][a][r];
        int rk = 0;
        for (int c = 0; c < count && rk < 12; c++)
        {
            int piv = -1;
            for (int r = rk; r < 12; r++)
                if (mat[r * count + c] != 0)
                {
                    piv = r;
                    break;
                }
            if (piv < 0)
                continue;
            if (piv != rk)
                for (int j = c; j < count; j++)
                    (mat[rk * count + j], mat[piv * count + j]) = (mat[piv * count + j], mat[rk * count + j]);
            byte sc = inv11[mat[rk * count + c]];
            for (int j = c; j < count; j++)
                mat[rk * count + j] = mod11[mat[rk * count + j] * sc];
            for (int r = 0; r < 12; r++)
            {
                if (r == rk || mat[r * count + c] == 0)
                    continue;
                byte nf = (byte)(11 - mat[r * count + c]);
                for (int j = c; j < count; j++)
                    mat[r * count + j] = mod11[mat[r * count + j] + nf * mat[rk * count + j]];
            }
            cols[rk++] = c;
        }
        if (rk > 6)
            return false;
        for (int r = 0; r < rk; r++)
        {
            int zeros = 0;
            for (int c = 0; c < count; c++)
                if (mat[r * count + c] == 0)
                    zeros++;
            if (zeros != count - 1)
                continue;
            int bit = 1 << cols[r];
            if ((dropMask & bit) != 0)
                return false;
            dropMask |= bit;
        }
    }
    return true;
}

static (int D0, int D1, int D2, byte[] Core) BuildConciseCore(
    ulong windowMask, int[] parentRes, int[][][] legs, byte[] inv11, byte[] mod11)
{
    int[] goal = (int[])parentRes.Clone();
    for (ulong bits = windowMask; bits != 0; bits &= bits - 1)
    {
        int t = BitOperations.TrailingZeroCount(bits);
        for (int i = 0; i < 16; i++)
        {
            int xi = legs[t][0][i];
            if (xi == 0)
                continue;
            for (int j = 0; j < 16; j++)
            {
                int xj = legs[t][1][j];
                if (xj == 0)
                    continue;
                int ab = mod11[xi * xj];
                int baseRow = (i << 8) | (j << 4);
                for (int l = 0; l < 16; l++)
                    goal[baseRow + l] = mod11[goal[baseRow + l] + ab * legs[t][2][l]];
            }
        }
    }
    int[][] pivots = new int[3][];
    int[] dims = new int[3];
    byte[] work = new byte[256 * 16];
    Span<int> pivBuf = stackalloc int[16];
    for (int a = 0; a < 3; a++)
    {
        Array.Clear(work);
        for (int h = 0; h < 256; h++)
        {
            int h0 = h >> 4, h1 = h & 15;
            for (int i = 0; i < 16; i++)
            {
                int idx = a switch
                {
                    0 => (i << 8) | (h0 << 4) | h1,
                    1 => (h0 << 8) | (i << 4) | h1,
                    _ => (h0 << 8) | (h1 << 4) | i,
                };
                work[h * 16 + i] = (byte)goal[idx];
            }
        }
        int rk = 0;
        for (int c = 0; c < 16 && rk < 256; c++)
        {
            int piv = -1;
            for (int r = rk; r < 256; r++)
                if (work[r * 16 + c] != 0)
                {
                    piv = r;
                    break;
                }
            if (piv < 0)
                continue;
            if (piv != rk)
                for (int j = c; j < 16; j++)
                    (work[rk * 16 + j], work[piv * 16 + j]) = (work[piv * 16 + j], work[rk * 16 + j]);
            byte sc = inv11[work[rk * 16 + c]];
            for (int j = c; j < 16; j++)
                work[rk * 16 + j] = mod11[work[rk * 16 + j] * sc];
            for (int r = rk + 1; r < 256; r++)
            {
                byte f = work[r * 16 + c];
                if (f == 0)
                    continue;
                byte nf = (byte)(11 - f);
                for (int j = c; j < 16; j++)
                    work[r * 16 + j] = mod11[work[r * 16 + j] + nf * work[rk * 16 + j]];
            }
            pivBuf[rk++] = c;
        }
        dims[a] = rk;
        pivots[a] = pivBuf[..rk].ToArray();
    }
    int d0 = dims[0], d1 = dims[1], d2 = dims[2];
    byte[] core = new byte[d0 * d1 * d2];
    for (int i = 0; i < d0; i++)
        for (int j = 0; j < d1; j++)
            for (int l = 0; l < d2; l++)
                core[(i * d1 + j) * d2 + l] = (byte)goal[(pivots[0][i] << 8) | (pivots[1][j] << 4) | pivots[2][l]];
    return (d0, d1, d2, core);
}

static bool ExceedsVandermondeKoszul(
    byte[] core, int d0, int d1, int d2, int k, int m, int mult,
    (int Row, int Slice, int Col, bool Neg)[] blocks, int binom, byte[] inv11, byte[] mod11)
{
    int limit = mult * k;
    Span<byte> proj = stackalloc byte[m * 16];
    Span<int> slices = stackalloc int[m * 256];
    for (int a = 0; a < 3; a++)
    {
        int da = a == 0 ? d0 : (a == 1 ? d1 : d2);
        int db = a == 0 ? d1 : (a == 1 ? d2 : d0);
        int dc = a == 0 ? d2 : (a == 1 ? d0 : d1);
        if (da < m)
            continue;
        int rows = binom * db, cols = binom * dc;
        if (Math.Min(rows, cols) <= limit)
            continue;
        int slArea = db * dc;
        for (int shift = 0; shift < 3; shift++)
        {
            proj[..(m * da)].Clear();
            for (int s = 0; s < m; s++)
            {
                proj[s * da + s] = 1;
                int baseVal = 1 + ((s + shift) % 10);
                int pow = 1;
                for (int rem = m; rem < da; rem++)
                {
                    pow = pow * baseVal % 11;
                    proj[s * da + rem] = (byte)pow;
                }
            }
            slices[..(m * slArea)].Clear();
            for (int i0 = 0; i0 < d0; i0++)
                for (int i1 = 0; i1 < d1; i1++)
                {
                    int b01 = (i0 * d1 + i1) * d2;
                    for (int i2 = 0; i2 < d2; i2++)
                    {
                        byte val = core[b01 + i2];
                        if (val == 0)
                            continue;
                        int ca = a == 0 ? i0 : (a == 1 ? i1 : i2);
                        int cb = a == 0 ? i1 : (a == 1 ? i2 : i0);
                        int cc = a == 0 ? i2 : (a == 1 ? i0 : i1);
                        int bc = cb * dc + cc;
                        for (int s = 0; s < m; s++)
                        {
                            byte w = proj[s * da + ca];
                            if (w != 0)
                                slices[s * slArea + bc] += w * val;
                        }
                    }
                }
            for (int idx = 0; idx < m * slArea; idx++)
                slices[idx] %= 11;
            byte[] mat = new byte[rows * cols];
            foreach (var blk in blocks)
            {
                int slOff = blk.Slice * slArea;
                for (int r = 0; r < db; r++)
                {
                    int mr = blk.Row * db + r;
                    for (int c = 0; c < dc; c++)
                    {
                        int v = slices[slOff + r * dc + c];
                        if (v != 0)
                            mat[mr * cols + blk.Col * dc + c] = (byte)(blk.Neg ? 11 - v : v);
                    }
                }
            }
            if (MatrixRankMod11(mat, rows, cols, inv11, mod11) > limit)
                return true;
        }
    }
    return false;
}

static int MatrixRankMod11(byte[] mat, int rows, int cols, byte[] inv11, byte[] mod11)
{
    int rk = 0;
    for (int c = 0; c < cols && rk < rows; c++)
    {
        int piv = -1;
        for (int r = rk; r < rows; r++)
            if (mat[r * cols + c] != 0)
            {
                piv = r;
                break;
            }
        if (piv < 0)
            continue;
        if (piv != rk)
            for (int j = c; j < cols; j++)
                (mat[rk * cols + j], mat[piv * cols + j]) = (mat[piv * cols + j], mat[rk * cols + j]);
        byte sc = inv11[mat[rk * cols + c]];
        for (int j = c; j < cols; j++)
            mat[rk * cols + j] = mod11[mat[rk * cols + j] * sc];
        for (int r = rk + 1; r < rows; r++)
        {
            byte f = mat[r * cols + c];
            if (f == 0)
                continue;
            byte nf = (byte)(11 - f);
            for (int j = c; j < cols; j++)
                mat[r * cols + j] = mod11[mat[r * cols + j] + nf * mat[rk * cols + j]];
        }
        rk++;
    }
    return rk;
}

static (int Row, int Slice, int Col, bool Neg)[] BuildExteriorBlocks(int m, int q)
{
    int[] dom = Enumerable.Range(0, 1 << m).Where(mask => BitOperations.PopCount((uint)mask) == q).ToArray();
    int[] cod = Enumerable.Range(0, 1 << m).Where(mask => BitOperations.PopCount((uint)mask) == q + 1).ToArray();
    var list = new List<(int, int, int, bool)>(dom.Length * (m - q));
    for (int col = 0; col < dom.Length; col++)
    {
        int mask = dom[col];
        for (int s = 0; s < m; s++)
        {
            if ((mask & (1 << s)) != 0)
                continue;
            int row = Array.IndexOf(cod, mask | (1 << s));
            bool neg = (BitOperations.PopCount((uint)(mask & ((1 << s) - 1))) & 1) != 0;
            list.Add((row, s, col, neg));
        }
    }
    return [.. list];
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

sealed class FastByteBasis(int width, int capacity, byte[] inv11, byte[] mod11)
{
    readonly byte[] rows = new byte[capacity * width];
    readonly int[] pivots = new int[capacity];
    public int Count;

    public int Push(byte[] source)
    {
        Span<byte> v = stackalloc byte[width];
        source.AsSpan().CopyTo(v);
        for (int r = 0; r < Count; r++)
        {
            byte f = v[pivots[r]];
            if (f == 0)
                continue;
            byte nf = (byte)(11 - f);
            int bOff = r * width;
            for (int j = 0; j < width; j++)
                v[j] = mod11[v[j] + nf * rows[bOff + j]];
        }
        for (int j = 0; j < width; j++)
        {
            if (v[j] == 0)
                continue;
            if (Count < pivots.Length)
            {
                byte sc = inv11[v[j]];
                int dst = Count * width;
                for (int c = 0; c < width; c++)
                    rows[dst + c] = mod11[v[c] * sc];
                pivots[Count] = j;
            }
            return ++Count;
        }
        return Count;
    }
}
