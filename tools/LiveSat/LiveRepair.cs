using System.Diagnostics;
using System.Numerics;
using Google.OrTools.Sat;

internal static partial class LiveRepair
{
    internal static readonly int WorkerLimit = ComputeWorkerLimit(Environment.ProcessorCount,
        Environment.GetEnvironmentVariable("MATRIX_LIVE_SAT_WORKERS"));

    // Four persistent clients share the machine with GPU preparation, replay and polish.
    // Slice lanes run one solver thread each. Coupled solves reuse the same budget.
    internal static int ComputeWorkerLimit(int processors, string? setting)
    {
        int requested = int.TryParse(setting, out int n) && n is >= 1 and <= 4 ? n : processors / 16;
        return Math.Clamp(requested, 1, Math.Min(4, processors));
    }

    // Requests have three little-endian Int32s and one byte per coefficient.
    // Wire field -2 opts into an F2 reply followed by a byte count and
    // up to four verified low-bit vectors. Ordinary field codes retain the
    // fixed-size response for existing callers.
    internal static int Serve()
    {
        using var input = new BinaryReader(Console.OpenStandardInput());
        using var output = Console.OpenStandardOutput();
        var binary = new BinaryRepair();
        Span<byte> frame = stackalloc byte[47 * 48];
        try
        {
            while (true)
            {
                int wire = input.ReadInt32(), seed = input.ReadInt32(), budget = input.ReadInt32();
                if (wire is -10007 or -10011 or -10013)
                {
                    output.Write(LoopRepair.Solve(input, -wire - 10000, seed, budget));
                    output.Flush();
                    continue;
                }
                bool extended = wire == -2;
                bool cleanGuard = wire <= -30000;
                bool blockExplore = !cleanGuard && wire <= -20000;
                int p, rank;
                if (extended)
                {
                    p = 2;
                    rank = 47;
                }
                else if (cleanGuard)
                {
                    int code = -wire - 30000;
                    rank = code / 100;
                    p = code % 100;
                }
                else if (blockExplore)
                {
                    int code = -wire - 20000;
                    rank = code / 100;
                    p = code % 100;
                }
                else if (wire <= -100)
                {
                    rank = (-wire) / 100;
                    p = (-wire) % 100;
                }
                else if (wire < 0)
                {
                    rank = 46;
                    p = -wire;
                }
                else
                {
                    rank = 47;
                    p = wire;
                }
                if (rank is < 40 or > 47 || (p == 2 && (rank != 47 || blockExplore || cleanGuard)) || p is not (2 or 3 or 5 or 7 or 11 or 13) || budget <= 0)
                    throw new InvalidDataException("Invalid LiveSat request");
                var bytes = frame[..(rank * 48)];
                input.BaseStream.ReadExactly(bytes);
                var original = new int[bytes.Length];
                for (int i = 0; i < bytes.Length; i++)
                {
                    if (bytes[i] >= p)
                        throw new InvalidDataException("Invalid LiveSat request");
                    original[i] = bytes[i];
                }
                List<int[]> variants = [];
                var x = p == 2
                    ? binary.Search(original, Target, Residual(original, 2), new Random(seed), Stopwatch.StartNew(), budget, variants)
                    : SearchOdd(original, p, seed, budget, blockExplore, cleanGuard);
                WriteVector(output, x, bytes);
                if (extended)
                {
                    output.WriteByte(checked((byte)variants.Count));
                    foreach (var y in variants)
                        WriteVector(output, y, bytes);
                }
                output.Flush();
            }
        }
        catch (EndOfStreamException) { return 0; }
        catch (Exception e)
        {
            Console.Error.WriteLine(e);
            return 1;
        }
    }

    private static readonly int[] Target = Enumerable.Range(0, 4096).Select(u =>
        (u >> 8 & 3) == (u >> 6 & 3) && (u >> 4 & 3) == (u >> 2 & 3) && (u >> 10) == (u & 3) ? 1 : 0).ToArray();

    private static void WriteVector(Stream output, int[] values, Span<byte> frame)
    {
        if (values.Length != frame.Length)
            throw new InvalidDataException("Invalid LiveSat response length");
        for (int i = 0; i < values.Length; i++)
            frame[i] = checked((byte)values[i]);
        output.Write(frame);
    }

    internal static int[] Residual(int[] x, int p)
    {
        var d = new int[Target.Length];
        FillResidual(x, p, d);
        return d;
    }

    // Accumulate the nonzero A/B pairs of each product, then reduce each cell
    // once. Even 47 products of three F13 residues sum to at most 47 * 12^3.
    private static int FillResidual(int[] x, int p, int[] d)
    {
        Target.CopyTo(d, 0);
        for (int t = 0; t < x.Length; t += 48)
        {
            var third = x.AsSpan(t + 32, 16);
            for (int a = 0; a < 16; a++)
            {
                int left = x[t + a];
                if (left == 0)
                    continue;
                for (int b = 0; b < 16; b++)
                {
                    int pair = left * x[t + 16 + b];
                    if (pair == 0)
                        continue;
                    var row = d.AsSpan(256 * a + 16 * b, 16);
                    for (int c = 0; c < 16; c++)
                        row[c] -= pair * third[c];
                }
            }
        }
        int count = 0;
        for (int u = 0; u < d.Length; u++)
        {
            int value = d[u] % p;
            d[u] = value < 0 ? value + p : value;
            if (value != 0)
                count++;
        }
        return count;
    }

    private static int[] SearchOdd(int[] original, int p, int seed, int budget, bool blockExplore = false, bool cleanGuard = false)
    {
        var watch = Stopwatch.StartNew();
        var rng = new Random(seed);
        int[] current = original;
        var residual = new int[Target.Length];
        int score = FillResidual(current, p, residual);
        bool enforceClean = cleanGuard && score > 0 && p >= 7 && PreservesFourLawAndFeasible(current, p);
        int capacity = WorkerLimit;
        if (score is > 0 and <= 24 && p >= 3 && budget >= 400 && watch.ElapsedMilliseconds + 250 < budget)
        {
            int groupedSeed = rng.Next();
            if (TrySelectIsolatedGroupedTerms(current, residual, p, groupedSeed, out int[] groupedTerms))
            {
                int tuckerWorkers = Math.Min(capacity, budget >= 900 ? 4 : 2);
                long groupedLimit = Math.Min(budget, watch.ElapsedMilliseconds + Math.Min(650, budget / 3));
                var groupedExact = SolveTuckerCompressed(current, residual, p, groupedTerms, groupedSeed, watch,
                    groupedLimit, tuckerWorkers, out _, skipCompoundScreen: true);
                if (groupedExact != null)
                {
                    if (Audit.Check("live", groupedExact, p) != 0)
                        throw new InvalidDataException("Invalid grouped Tucker CP-SAT assignment");
                    return groupedExact;
                }
            }
        }
        if (blockExplore && score > 0 && p >= 3 && watch.ElapsedMilliseconds + 50 < budget)
        {
            int workers = Math.Min(capacity, budget >= 900 ? 4 : 2);
            long blockDeadline = Math.Min(budget, watch.ElapsedMilliseconds + Math.Max(700, (budget * 3) / 4));
            var recruited = SolveBlockRecruitment(current, residual, p, score, rng.Next(), watch, blockDeadline, workers, allowExploratoryErrorTradeoff: true);
            if (recruited != null)
            {
                var recRes = Residual(recruited, p);
                int recScore = recRes.Count(d => d != 0);
                if (Audit.Check("live", recruited, p) != recScore)
                    throw new InvalidDataException("Invalid block recruitment");
                if (recScore == 0 || recScore >= score)
                    return recruited;
                current = recruited;
                residual = recRes;
                score = recScore;
            }
        }
        if (score == 1 && budget > 15)
            return Plateau(current, residual, p, rng, watch, budget);
        if (!blockExplore && !enforceClean && score > 1 && budget >= 250)
        {
            // Basis.Change scores serially. Restore the chosen candidate's residual
            // before the slice workers start reading it.
            (current, score) = Basis.Change(current, score, rng, p, y => FillResidual(y, p, residual));
            if (FillResidual(current, p, residual) != score || Audit.Check("live", current, p) != score)
                throw new InvalidDataException("Invalid basis change");
        }
        if (score > 1 && watch.ElapsedMilliseconds + 20 < budget / 2)
        {
            int lanes = Math.Min(capacity, 3);
            var results = new (int[] Value, int[] Residual, int Score)[lanes];
            var seeds = Enumerable.Range(0, lanes).Select(_ => rng.Next()).ToArray();
            int done = 0;
            Parallel.For(0, lanes, lane =>
            {
                var random = new Random(seeds[lane]);
                var y = current;
                var d = residual;
                int count = score, axis = lane, sliceTurn = 0;
                int[] sliceWidths = [16, 20, 24];
                while (count > 1 && Volatile.Read(ref done) == 0 && watch.ElapsedMilliseconds + 15 < budget / 2)
                {
                    var cells = Enumerable.Range(0, d.Length).Where(u => d[u] != 0).ToArray();
                    random.Shuffle(cells);
                    int slice = axis * 16 + (cells[0] >> (8 - 4 * axis) & 15);
                    int width = Math.Min(y.Length / 48, sliceWidths[(sliceTurn + lane) % sliceWidths.Length]);
                    var patch = Window(y, d, p, cells[0], cells, width, random, slice,
                        useQuotient: (sliceTurn++ & 1) == 0);
                    axis = (axis + random.Next(1, 3)) % 3;
                    long limit = Math.Min(budget / 2, watch.ElapsedMilliseconds + 300);
                    var trial = Solve(patch, random.Next(), watch, limit, out _);
                    if (trial == null)
                        continue;
                    var next = Residual(trial, p);
                    int improved = next.Count(v => v != 0);
                    if (improved >= count)
                        throw new InvalidDataException("Invalid slice assignment");
                    if (enforceClean && improved > 0 && !PreservesFourLawAndFeasible(trial, p))
                        continue;
                    (y, d, count) = (trial, next, improved);
                    if (count <= 1)
                        Volatile.Write(ref done, 1);
                }
                results[lane] = (y, d, count);
            });
            (current, residual, score) = results.MinBy(r => r.Score);
            if (Audit.Check("live", current, p) != score)
                throw new InvalidDataException("Invalid slice result");
        }
        int[] coupledWidths = score <= 16 ? [20, 12, 24, 16] : [16, 20, 24, 12];
        for (int round = 0; score > 1 && watch.ElapsedMilliseconds + 15 < budget; round++)
        {
            var errors = Enumerable.Range(0, 4096).Where(u => residual[u] != 0).ToArray();
            rng.Shuffle(errors);
            int focus = errors[0];
            long remaining = budget - watch.ElapsedMilliseconds;
            int size = remaining >= 450
                ? coupledWidths[round % coupledWidths.Length]
                : (round & 1) == 0 ? 12 : 16;
            size = Math.Min(size, current.Length / 48);
            bool useQuotient = round % 3 != 2;
            var patch = Window(current, residual, p, focus, errors, size, rng, -1,
                useQuotient: useQuotient, escalateToCover: remaining >= 600);
            int workers = Math.Min(capacity, remaining >= 900 ? 4 : remaining >= 350 ? 2 : 1);
            long deadline = remaining >= 900
                ? Math.Min(budget, watch.ElapsedMilliseconds + Math.Max(550, remaining / 2))
                : budget;
            (patch, bool windowCompoundDead, _) = ScreenAndEscalateOddWindow(
                current, residual, p, score, focus, errors, patch, useQuotient,
                remaining, watch, deadline, rng);
            if (round == 0 && !blockExplore && p >= 7 && remaining >= 900)
            {
                var round0Scan = Scan216Blocks(current, residual, p);
                if (round0Scan.DeficientCount > 0 || round0Scan.SpanDeficientCount > 0)
                {
                    long blockLimit = Math.Min(deadline, watch.ElapsedMilliseconds + Math.Max(450, remaining / 3));
                    var blockStrict = SolveBlockRecruitment(current, residual, p, score, rng.Next(), watch, blockLimit, workers, allowExploratoryErrorTradeoff: false);
                    if (blockStrict != null)
                    {
                        var bNext = Residual(blockStrict, p);
                        int bCount = bNext.Count(d => d != 0);
                        if (bCount >= score || Audit.Check("live", blockStrict, p) != bCount)
                            throw new InvalidDataException("Invalid block CP-SAT assignment");
                        current = blockStrict;
                        residual = bNext;
                        score = bCount;
                        if (score <= 1)
                            break;
                        continue;
                    }
                }
            }
            if (!windowCompoundDead && patch.Terms.Length <= 13 && score <= 24 && deadline - watch.ElapsedMilliseconds >= 250)
            {
                long tuckerLimit = Math.Min(deadline, watch.ElapsedMilliseconds + Math.Min(450, (deadline - watch.ElapsedMilliseconds) / 2));
                var tuckerExact = SolveTuckerCompressed(current, residual, p, patch.Terms, rng.Next(), watch, tuckerLimit, workers);
                if (tuckerExact != null)
                {
                    if (Audit.Check("live", tuckerExact, p) != 0)
                        throw new InvalidDataException("Invalid Tucker CP-SAT assignment");
                    return tuckerExact;
                }
            }
            var candidate = Solve(patch, rng.Next(), watch, deadline, out _, workers);
            if (candidate == null)
                continue;
            var next = Residual(candidate, p);
            int count = next.Count(d => d != 0);
            if (count >= score || Audit.Check("live", candidate, p) != count)
                throw new InvalidDataException("Invalid CP-SAT assignment");
            if (enforceClean && count > 0 && !PreservesFourLawAndFeasible(candidate, p))
                continue;
            current = candidate;
            residual = next;
            score = count;
        }
        return current;
    }

    private static int[] Plateau(int[] x, int[] residual, int p, Random rng, Stopwatch watch, int budget)
    {
        var neighbors = Deletion.Neighbors(x, residual, p, rng);
        // Repeated deletions with identical incidence counts are poor seeds.
        // Keep a bounded coordinated and exact probe on the original parent.
        if (neighbors.Count == 0)
            budget = Math.Min(budget, Math.Max(200, budget / 4));
        // Prefer sparse neighborhoods without always visiting the same deletion.
        int[] best = neighbors.Take(4).MinBy(y => y.Count(v => v != 0)) ?? x;
        int[] current = best;
        int index = 0;
        for (int round = 0; watch.ElapsedMilliseconds + 20 < budget; round++)
        {
            int[] d = Residual(current, p);
            int focus = Array.FindIndex(d, v => v != 0);
            if (focus < 0 || d.Count(v => v != 0) != 1)
                throw new InvalidDataException("Invalid deletion");
            bool move = round % 2 == 0;
            var patch = Window(current, d, p, focus, [focus], rng.Next(8, 13), rng, -1, move);
            // Alternate coordinated changes that can relocate the error with
            // full trilinear solves requiring all 4096 equations to hold.
            long deadline = Math.Min(budget, watch.ElapsedMilliseconds + Math.Max(50, budget / (move ? 7 : 3)));
            var candidate = Solve(patch, rng.Next(), watch, deadline, out _);
            if (candidate != null)
            {
                int count = Audit.Check("live", candidate, p);
                if (count == 0)
                    return candidate;
                if (count != 1 || !move || Residual(candidate, p)[focus] != 0)
                    throw new InvalidDataException("Invalid plateau move");
                current = best = candidate;
            }
            else if (!move)
            {
                current = round % 6 == 1 || neighbors.Count == 0 ? x : neighbors[index++ % neighbors.Count];
            }
        }
        if (Audit.Check("live", best, p) != 1)
            throw new InvalidDataException("Invalid plateau result");
        return best;
    }

    internal sealed record Patch(Template Model, int[] Parent, int[] Terms, int Slice, int Score,
        bool[]? Editable, int Focus);

    private static int ModP(long v, int p)
    {
        int r = (int)(v % p);
        return r < 0 ? r + p : r;
    }

    private static int InvP(int v, int p)
    {
        if (p > 1)
        {
            int t = 0, newT = 1, r = p, newR = ModP(v, p);
            while (newR != 0)
            {
                int q = r / newR;
                (t, newT) = (newT, t - q * newT);
                (r, newR) = (newR, r - q * newR);
            }
            if (r == 1)
                return t < 0 ? t + p : t;
        }
        throw new InvalidDataException("No modular inverse");
    }

    private static int IndexMode(int mode, int i, int h) => mode switch
    {
        0 => (i << 8) | h,
        1 => ((h & 15) << 8) | (i << 4) | (h >> 4),
        _ => (h << 4) | i,
    };

    private readonly record struct ModeFlat(int[] Basis, int[] Pivots, int BasisCount, int[] Edited);

    private static bool TryInsertRow16(ReadOnlySpan<int> vec, int[] basis, int[] pivots, ref int count, int p, bool commit)
    {
        Span<int> w = stackalloc int[16];
        vec.CopyTo(w);
        for (int r = 0; r < count; r++)
        {
            int f = w[pivots[r]];
            if (f == 0)
                continue;
            int bOff = 16 * r;
            for (int c = 0; c < 16; c++)
                w[c] = ModP(w[c] - f * basis[bOff + c], p);
        }
        for (int c = 0; c < 16; c++)
        {
            if (w[c] == 0)
                continue;
            if (!commit)
                return true;
            int inv = InvP(w[c], p);
            int dst = 16 * count;
            for (int j = 0; j < 16; j++)
                basis[dst + j] = w[j] * inv % p;
            pivots[count++] = c;
            return true;
        }
        return false;
    }

    private static void ExtendModeFlat(ModeFlat mode, ulong available, int k, int p,
        HashSet<ulong> output, ref int statesUsed, int maxStates, ref bool exact)
    {
        if (!exact || mode.BasisCount > k || BitOperations.PopCount(available) < k)
            return;
        int[] workBasis = new int[16 * 16];
        int[] workPivots = new int[16];
        Array.Copy(mode.Basis, workBasis, 16 * mode.BasisCount);
        Array.Copy(mode.Pivots, workPivots, mode.BasisCount);
        int curDim = mode.BasisCount, localStates = statesUsed;
        bool localExact = exact;
        var seen = new HashSet<ulong>();

        void Visit()
        {
            if (!localExact)
                return;
            if (++localStates > maxStates)
            {
                localExact = false;
                return;
            }
            ulong inside = 0;
            for (ulong it = available; it != 0; it &= it - 1)
            {
                int idx = BitOperations.TrailingZeroCount(it);
                if (!TryInsertRow16(mode.Edited.AsSpan(16 * idx, 16), workBasis, workPivots, ref curDim, p, commit: false))
                    inside |= 1UL << idx;
            }
            if (!seen.Add(inside))
                return;
            if (inside == available || curDim == k)
            {
                if (BitOperations.PopCount(inside) >= k)
                    output.Add(inside);
                return;
            }
            for (ulong it = available & ~inside; it != 0; it &= it - 1)
            {
                int idx = BitOperations.TrailingZeroCount(it);
                if (!TryInsertRow16(mode.Edited.AsSpan(16 * idx, 16), workBasis, workPivots, ref curDim, p, commit: true))
                    continue;
                Visit();
                curDim--;
                if (!localExact)
                    return;
            }
        }
        Visit();
        statesUsed = localStates;
        exact = localExact;
    }

    // Select product offsets (48 * t) combining 3-orientation matrix-rank flats,
    // 3-mode paired-span quotient cocircuits (M_a mod T_a), and residual projections.
    private static int[] SelectQuotientTerms(int[] x, int[] residual, int p, int desiredSize,
        int focus, Random rng, bool escalateToCover)
    {
        int n = x.Length / 48;
        int width = Math.Clamp(desiredSize, 1, n);
        int[] touch = new int[n];
        int[] resProj = new int[n];
        for (int t = 0; t < n; t++)
        {
            int fMatch = Math.Sign(x[48 * t + (focus >> 8)]) +
                Math.Sign(x[48 * t + 16 + (focus >> 4 & 15)]) +
                Math.Sign(x[48 * t + 32 + (focus & 15)]);
            touch[t] = 4 * fMatch;
        }
        for (int u = 0; u < 4096; u++)
        {
            if (residual[u] == 0)
                continue;
            int u0 = u >> 8, u1 = u >> 4 & 15, u2 = u & 15;
            for (int t = 0; t < n; t++)
            {
                int m = (x[48 * t + u0] != 0 ? 1 : 0) +
                    (x[48 * t + 16 + u1] != 0 ? 1 : 0) +
                    (x[48 * t + 32 + u2] != 0 ? 1 : 0);
                if (m >= 2)
                    touch[t] += m == 3 ? 3 : 1;
            }
        }

        int inv4 = InvP(4 % p, p);
        int stride = n + 16;
        int[][] quotBase = [new int[256 * n], new int[256 * n], new int[256 * n]];
        int[] rkQByMode = new int[3];
        int[] needDrop = new int[3];
        int[] aug = new int[256 * stride];
        Span<int> supp = stackalloc int[4];
        var modes = new ModeFlat[3];
        bool allFullPaired = n <= 62;
        int threeModeBound = 1;

        for (int a = 0; a < 3; a++)
        {
            int b = (a + 1) % 3, c = (a + 2) % 3;
            var qm = quotBase[a];
            Array.Clear(aug);
            for (int t = 0; t < n; t++)
                for (int j = 0; j < 16; j++)
                {
                    int bj = x[48 * t + 16 * b + j];
                    if (bj == 0)
                        continue;
                    for (int k = 0; k < 16; k++)
                    {
                        int v = bj * x[48 * t + 16 * c + k] % p;
                        qm[(16 * j + k) * n + t] = v;
                        aug[(16 * j + k) * stride + t] = v;
                    }
                }
            for (int h = 0; h < 256; h++)
                for (int i = 0; i < 16; i++)
                    aug[h * stride + n + i] = residual[IndexMode(a, i, h)];

            for (int i = 0; i < 16; i++)
            {
                int sc = 0;
                for (int h = 0; h < 256; h++)
                    if (Target[IndexMode(a, i, h)] != 0)
                        supp[sc++] = h;
                for (int t = 0; t < n; t++)
                {
                    int dot = (qm[supp[0] * n + t] + qm[supp[1] * n + t] + qm[supp[2] * n + t] + qm[supp[3] * n + t]) * inv4 % p;
                    if (dot == 0)
                        continue;
                    for (int q = 0; q < 4; q++)
                        qm[supp[q] * n + t] = ModP(qm[supp[q] * n + t] - dot, p);
                }
            }

            int rkM = 0;
            int[] pivProd = new int[n];
            for (int col = 0; col < n && rkM < 256; col++)
            {
                int piv = rkM;
                while (piv < 256 && aug[piv * stride + col] == 0)
                    piv++;
                if (piv == 256)
                    continue;
                if (piv != rkM)
                    for (int j = col; j < stride; j++)
                        (aug[rkM * stride + j], aug[piv * stride + j]) = (aug[piv * stride + j], aug[rkM * stride + j]);
                int inv = InvP(aug[rkM * stride + col], p);
                for (int j = col; j < stride; j++)
                    aug[rkM * stride + j] = aug[rkM * stride + j] * inv % p;
                for (int i = 0; i < 256; i++)
                {
                    if (i == rkM || aug[i * stride + col] == 0)
                        continue;
                    int f = aug[i * stride + col];
                    for (int j = col; j < stride; j++)
                        aug[i * stride + j] = ModP(aug[i * stride + j] - f * aug[rkM * stride + j], p);
                }
                pivProd[rkM++] = col;
            }
            for (int r = 0; r < rkM; r++)
            {
                int nz = 0;
                for (int i = 0; i < 16; i++)
                    if (aug[r * stride + n + i] != 0)
                        nz++;
                if (nz > 0)
                    resProj[pivProd[r]] += nz;
            }
            if (rkM == n && allFullPaired)
            {
                int[] hBasis = new int[16 * 16];
                int[] hPivots = new int[16];
                int hCount = 0;
                for (int row = n; row < 256 && hCount < 16; row++)
                    TryInsertRow16(aug.AsSpan(row * stride + n, 16), hBasis, hPivots, ref hCount, p, commit: true);
                threeModeBound = Math.Max(threeModeBound, hCount);
                int[] edited = new int[n * 16];
                for (int row = 0; row < n; row++)
                    for (int j = 0; j < 16; j++)
                        edited[16 * row + j] = (aug[row * stride + n + j] + x[48 * row + 16 * a + j]) % p;
                modes[a] = new(hBasis, hPivots, hCount, edited);
            }
            else
                allFullPaired = false;

            int rkQ = 0;
            for (int col = 0; col < n && rkQ < 256; col++)
            {
                int piv = rkQ;
                while (piv < 256 && qm[piv * n + col] == 0)
                    piv++;
                if (piv == 256)
                    continue;
                if (piv != rkQ)
                    for (int j = col; j < n; j++)
                        (qm[rkQ * n + j], qm[piv * n + j]) = (qm[piv * n + j], qm[rkQ * n + j]);
                int inv = InvP(qm[rkQ * n + col], p);
                for (int j = col; j < n; j++)
                    qm[rkQ * n + j] = qm[rkQ * n + j] * inv % p;
                for (int i = rkQ + 1; i < 256; i++)
                {
                    int f = qm[i * n + col];
                    if (f == 0)
                        continue;
                    qm[i * n + col] = 0;
                    for (int j = col + 1; j < n; j++)
                        qm[i * n + j] = ModP(qm[i * n + j] - f * qm[rkQ * n + j], p);
                }
                rkQ++;
            }
            rkQByMode[a] = rkQ;
            needDrop[a] = Math.Max(0, rkQ - Math.Max(0, rkM - 16));
            threeModeBound = Math.Max(threeModeBound, Math.Max(0, 16 - (rkM - rkQ)));
        }

        List<ulong>? survivingFlats = null;
        if (allFullPaired)
        {
            Array.Sort(modes, (u, v) => v.BasisCount.CompareTo(u.BasisCount));
            while (threeModeBound < n)
            {
                bool exact = true;
                int statesUsed = 0;
                var sets = new HashSet<ulong> { (1UL << n) - 1 };
                for (int m = 0; m < 3; m++)
                {
                    var next = new HashSet<ulong>();
                    foreach (ulong avail in sets)
                    {
                        ExtendModeFlat(modes[m], avail, threeModeBound, p, next, ref statesUsed, 4096, ref exact);
                        if (!exact)
                            break;
                    }
                    sets = next;
                    if (!exact || sets.Count == 0)
                        break;
                }
                if (!exact)
                    break;
                if (sets.Count > 0)
                {
                    survivingFlats = [.. sets];
                    break;
                }
                threeModeBound++;
            }
        }

        int maxPermBase = 4;
        for (int t = 0; t < n; t++)
            maxPermBase = Math.Max(maxPermBase, 2 * resProj[t] + touch[t]);

        ulong bestCover = 0;
        int bestCoverSize = n + 1;
        int minCoverSeen = n + 1;
        int maxRkQ = Math.Max(1, Math.Max(rkQByMode[0], Math.Max(rkQByMode[1], rkQByMode[2])));
        int[] work = new int[maxRkQ * n];
        int[] perm = new int[n];
        Span<int> permKeys = stackalloc int[n];
        ulong[] cocircuits = new ulong[maxRkQ];
        bool[] usedRow = new bool[maxRkQ];
        int[] modeOrder = [0, 1, 2];
        Array.Sort(modeOrder, (u, v) => needDrop[v].CompareTo(needDrop[u]));

        for (int trial = 0; trial < 2; trial++)
        {
            int permJitter = trial == 0 ? Math.Max(12, maxPermBase / 2 + 1) : Math.Max(24, maxPermBase + 8);
            for (int t = 0; t < n; t++)
            {
                perm[t] = t;
                permKeys[t] = 2 * resProj[t] + touch[t] + rng.Next(permJitter);
            }
            for (int i = 1; i < n; i++)
            {
                int pt = perm[i], kt = permKeys[pt], j = i - 1;
                while (j >= 0 && permKeys[perm[j]] > kt)
                {
                    perm[j + 1] = perm[j];
                    j--;
                }
                perm[j + 1] = pt;
            }

            ulong cover = 0;
            foreach (int a in modeOrder)
            {
                int drop = needDrop[a];
                int rowsA = rkQByMode[a];
                if (drop == 0 || rowsA == 0)
                    continue;
                var qm = quotBase[a];
                for (int h = 0; h < rowsA; h++)
                    for (int col = 0; col < n; col++)
                        work[h * n + col] = qm[h * n + perm[col]];

                int rk = 0;
                for (int col = 0; col < n && rk < rowsA; col++)
                {
                    int piv = rk;
                    while (piv < rowsA && work[piv * n + col] == 0)
                        piv++;
                    if (piv == rowsA)
                        continue;
                    if (piv != rk)
                        for (int j = col; j < n; j++)
                            (work[rk * n + j], work[piv * n + j]) = (work[piv * n + j], work[rk * n + j]);
                    int inv = InvP(work[rk * n + col], p);
                    work[rk * n + col] = 1;
                    for (int j = col + 1; j < n; j++)
                        work[rk * n + j] = work[rk * n + j] * inv % p;
                    for (int i = 0; i < rowsA; i++)
                    {
                        if (i == rk || work[i * n + col] == 0)
                            continue;
                        int f = work[i * n + col];
                        work[i * n + col] = 0;
                        for (int j = col + 1; j < n; j++)
                            work[i * n + j] = ModP(work[i * n + j] - f * work[rk * n + j], p);
                    }
                    rk++;
                }

                Array.Clear(usedRow, 0, rk);
                for (int r = 0; r < rk; r++)
                {
                    ulong mask = 0;
                    for (int col = 0; col < n; col++)
                        if (work[r * n + col] != 0)
                            mask |= 1UL << perm[col];
                    cocircuits[r] = mask;
                }

                int rowJitter = Math.Max(16, maxPermBase / 2 + 1);
                for (int step = 0; step < drop && step < rk; step++)
                {
                    int bestRow = -1, bestAdd = int.MaxValue, bestWeight = int.MinValue;
                    for (int r = 0; r < rk; r++)
                    {
                        if (usedRow[r])
                            continue;
                        int add = BitOperations.PopCount(cocircuits[r] & ~cover);
                        int w = rng.Next(rowJitter);
                        for (ulong bits = cocircuits[r]; bits != 0; bits &= bits - 1)
                        {
                            int t = BitOperations.TrailingZeroCount(bits);
                            w += 4 * resProj[t] + touch[t];
                        }
                        if (add < bestAdd || (add == bestAdd && w > bestWeight))
                        {
                            bestAdd = add;
                            bestWeight = w;
                            bestRow = r;
                        }
                    }
                    if (bestRow < 0)
                        break;
                    usedRow[bestRow] = true;
                    cover |= cocircuits[bestRow];
                }
            }

            int sz = BitOperations.PopCount(cover);
            if (sz < minCoverSeen)
                minCoverSeen = sz;
            if (sz < bestCoverSize || (sz <= Math.Max(bestCoverSize + 1, width) && rng.Next(2) == 0))
            {
                bestCoverSize = sz;
                bestCover = cover;
            }
        }

        int requiredWidth = Math.Max(minCoverSeen <= n ? minCoverSeen : 0, threeModeBound);
        if (escalateToCover && requiredWidth > width)
            width = Math.Min(Math.Min(24, n), requiredWidth);

        ulong flatMask = survivingFlats is { Count: > 0 } ? survivingFlats[rng.Next(survivingFlats.Count)] : 0UL;
        int maxH = 32;
        for (int t = 0; t < n; t++)
            maxH = Math.Max(maxH, 48 * resProj[t] + 4 * touch[t]);
        int jitterSpan = Math.Max(112, (maxH * 3) / 4 + 24);
        return Enumerable.Range(0, n)
            .OrderByDescending(t => ((flatMask & (1UL << t)) != 0 ? 2_000_000 : 0) +
                ((bestCover & (1UL << t)) != 0 ? 1_000_000 : 0) +
                48 * resProj[t] + 4 * touch[t] + rng.Next(jitterSpan))
            .Take(width)
            .Select(t => 48 * t)
            .ToArray();
    }

    internal static Patch Window(int[] x, int[] residual, int p, int focus, int[] errors, int size, Random rng,
        int slice, bool move = false, bool useQuotient = false, bool escalateToCover = false)
    {
        int Match(int t, int u) => Math.Sign(x[t + (u >> 8)]) +
            Math.Sign(x[t + 16 + (u >> 4 & 15)]) + Math.Sign(x[t + 32 + (u & 15)]);
        int[] terms;
        if (useQuotient && !move)
        {
            terms = SelectQuotientTerms(x, residual, p, size, focus, rng, escalateToCover);
            size = terms.Length;
        }
        else
        {
            int[] order = Enumerable.Range(0, x.Length / 48).Select(t => t * 48).ToArray();
            rng.Shuffle(order);
            // Prefer products already covering two or three coordinates. Include
            // unrelated terms as well, especially for a single-cell deletion.
            terms = order.OrderByDescending(t => Match(t, focus) + rng.NextDouble() * 1.5)
                .Take(Math.Max(1, size - 2)).ToArray();
            terms = terms.Concat(order.Except(terms).Take(size - terms.Length)).ToArray();
        }
        int[] start = terms.SelectMany(t => x[t..(t + 48)]).ToArray();
        bool[] mask = Array.ConvertAll(start, v => v != 0);
        bool[]? editable = move ? new bool[start.Length] : null;
        void Open(int t, int u)
        {
            mask[t + (u >> 8)] = mask[t + 16 + (u >> 4 & 15)] = mask[t + 32 + (u & 15)] = true;
        }
        int secondaryTake = size >= 20 ? 8 : size >= 16 ? 12 : 16;
        for (int i = 0; i < size; i++)
        {
            if (slice >= 0)
            {
                Array.Clear(mask, 48 * i + slice / 16 * 16, 16);
                mask[48 * i + slice] = true;
                continue;
            }
            if (editable != null)
            {
                Open(48 * i, focus);
                // Couple neighboring products by opening a common support in
                // each leg, including both insertions and possible erasures.
                for (int leg = 0; leg < 3; leg++)
                {
                    int offset = 48 * i + leg * 16;
                    int partner = 48 * ((i ^ 1) % size) + leg * 16;
                    editable[offset + (focus >> (8 - 4 * leg) & 15)] = true;
                    int coordinate = rng.Next(16);
                    for (int k = 0; k < 16 && start[partner + coordinate] == 0; k++)
                        coordinate = (coordinate + 1) % 16;
                    mask[offset + coordinate] = editable[offset + coordinate] = true;
                    mask[partner + coordinate] = editable[partner + coordinate] = true;
                }
                continue;
            }
            if (size < 16 || i < 10 || Match(terms[i], focus) >= 2)
                Open(48 * i, focus);
            foreach (int u in errors.Skip(1).Take(secondaryTake))
                if (Match(terms[i], u) >= 2)
                    Open(48 * i, u);
            for (int leg = 0; leg < 3; leg++)
            {
                int legBase = i * 48 + leg * 16;
                int active = 0;
                for (int c = 0; c < 16; c++)
                    if (mask[legBase + c])
                        active++;
                int prob = size >= 20 ? 4 : size >= 16 ? 3 : 2;
                if ((size < 16 || active <= 2) && rng.Next(prob) == 0)
                    mask[legBase + rng.Next(16)] = true;
            }
        }
        if (slice < 0 && editable == null)
            EnsureWindowCovers216Blocks(x, terms, mask, Scan216Blocks(x, residual, p), rng);
        int[] target = (int[])residual.Clone();
        int score = 0;
        for (int u = 0; u < target.Length; u++)
        {
            if (slice >= 0 && (u >> (8 - 4 * (slice / 16)) & 15) != slice % 16)
            {
                target[u] = 0;
                continue;
            }
            if (target[u] != 0)
                score++;
            foreach (int t in terms)
                target[u] += x[t + (u >> 8)] * x[t + 16 + (u >> 4 & 15)] * x[t + 32 + (u & 15)];
            target[u] %= p;
        }
        return new(new Template("window", p, target, start, mask, true), x, terms, slice, score, editable, focus);
    }

    internal static int[]? Solve(Patch patch, int seed, Stopwatch watch, long deadline, out CpSolverStatus status, int workers = 1)
    {
        status = CpSolverStatus.Unknown;
        Template window = patch.Model;
        int p = window.P, radius = p / 2, score = patch.Score;
        var model = new CpModel();
        var vars = new IntVar[window.Start.Length];
        var changed = patch.Terms.Select(_ => new List<ILiteral>()).ToArray();
        var editable = patch.Editable;
        int Signed(int v) => v > radius ? v - p : v;
        foreach (int[] leg in window.Legs)
        {
            if (leg.Length == 0)
                return null;
            if (patch.Slice >= 0 && leg[0] % 48 != patch.Slice)
            {
                foreach (int i in leg)
                {
                    int fixedValue = window.Start[i];
                    vars[i] = model.NewConstant(fixedValue > radius ? fixedValue - p : fixedValue);
                }
                continue;
            }
            List<ILiteral> active = [];
            bool fixedNonzero = false;
            foreach (int i in leg)
            {
                int value = window.Start[i];
                if (editable != null && !editable[i])
                {
                    vars[i] = model.NewConstant(Signed(value));
                    fixedNonzero |= value != 0;
                    continue;
                }
                var present = model.NewBoolVar("");
                active.Add(present);
                var v = vars[i] = model.NewIntVar(-radius, radius, "");
                model.Add(v != 0).OnlyEnforceIf(present);
                model.Add(v == 0).OnlyEnforceIf(present.Not());
                model.AddHint(v, Signed(value));
                if (editable != null)
                    changed[i / 48].Add(value == 0 ? present : present.Not());
            }
            if (!fixedNonzero && (patch.Slice < 0 || !OtherNonzero(window.Start, leg[0])))
                model.AddBoolOr(active);
        }
        if (editable != null)
        {
            List<BoolVar> touched = [];
            foreach (var edits in changed)
            {
                var touch = model.NewBoolVar("");
                model.AddBoolOr(edits).OnlyEnforceIf(touch);
                touched.Add(touch);
            }
            model.Add(LinearExpr.Sum(touched) >= 2);
        }

        var rows = window.Cells();
        List<BoolVar> misses = [];
        int fixedErrors = 0;
        for (int u = 0; u < rows.Length; u++)
        {
            if (u % 64 == 0 && watch.ElapsedMilliseconds >= deadline)
                return null;
            var row = rows[u];
            int rhs = window.Target[u];
            if (row.Count == 0)
            {
                if (rhs != 0 && ++fixedErrors >= score)
                    return null;
                continue;
            }

            int max = radius * radius * radius;
            List<LinearExpr> products = [];
            int constant = 0;
            foreach (var (a, b, c) in row)
            {
                if (editable != null)
                {
                    int free = (editable[a] ? 1 : 0) + (editable[b] ? 1 : 0) + (editable[c] ? 1 : 0);
                    if (free == 0)
                    {
                        constant += Signed(window.Start[a]) * Signed(window.Start[b]) * Signed(window.Start[c]);
                        continue;
                    }
                    if (free == 1)
                    {
                        int i = editable[a] ? a : editable[b] ? b : c;
                        int j = i == a ? b : a, k = i == c ? b : c;
                        products.Add(Signed(window.Start[j]) * Signed(window.Start[k]) * vars[i]);
                        continue;
                    }
                }
                var product = model.NewIntVar(-max, max, "");
                model.AddMultiplicationEquality(product, [vars[a], vars[b], vars[c]]);
                products.Add(product);
            }
            rhs = ((rhs - constant) % p + p) % p;
            if (products.Count == 0 && rhs == 0)
                continue;
            int bound = (products.Count * max + p - 1) / p;
            var q = model.NewIntVar(-bound, bound, "");
            var equation = model.Add(LinearExpr.Sum(products) == rhs + p * q);
            if (score > 1 || editable != null && u != patch.Focus)
            {
                var miss = model.NewBoolVar("");
                equation.OnlyEnforceIf(miss.Not());
                misses.Add(miss);
            }
        }
        if (misses.Count != 0)
        {
            var errors = LinearExpr.Sum(misses);
            model.Add(errors <= (editable != null ? 1 : score - fixedErrors - 1));
            model.Minimize(errors);
        }

        long remaining = deadline - watch.ElapsedMilliseconds;
        if (remaining <= 0)
            return null;
        var solver = new CpSolver
        {
            StringParameters = FormattableString.Invariant(
                $"num_search_workers:{workers} random_seed:{seed} max_time_in_seconds:{remaining / 1000.0}")
        };
        status = solver.Solve(model);
        if (status == CpSolverStatus.ModelInvalid)
            throw new InvalidDataException(model.Validate());
        if (status is not (CpSolverStatus.Optimal or CpSolverStatus.Feasible))
            return null;
        int[] result = (int[])patch.Parent.Clone();
        foreach (int[] leg in window.Legs)
            foreach (int i in leg)
                result[patch.Terms[i / 48] + i % 48] = ((int)solver.Value(vars[i]) + p) % p;
        return result;
    }

    private static bool OtherNonzero(int[] x, int i)
    {
        int start = i / 16 * 16;
        for (int j = start; j < start + 16; j++)
            if (j != i && x[j] != 0)
                return true;
        return false;
    }
}
