using System.Diagnostics;
using Google.OrTools.Sat;

// An equation is u_owner(i)^T C_ij v_owner(j) = [i=j] (mod p).
// Stage 1 attempts a fast full hard-equality closure across all incident orbits.
// If infeasible or timed out, Stage 2 frees the two highest-error orbits, keeps
// every d_b x d_b diagonal block hard, and minimizes weighted off-diagonal
// violations strictly below the initial loop error count.
internal static class LoopRepair
{
    private sealed record Equation(int A, int B, bool Diagonal, int Target, int Offset, int Weight, bool Violated);

    internal static byte[] Solve(BinaryReader input, int p, int seed, int budget)
    {
        int n = input.ReadInt32();
        if (n is < 1 or > 64 || budget <= 0)
            throw new InvalidDataException("Invalid loop frame");
        byte[] owners = new byte[64], firsts = new byte[64], c = new byte[4096 * 16], initial = new byte[8 * n];
        input.BaseStream.ReadExactly(owners);
        input.BaseStream.ReadExactly(firsts);
        input.BaseStream.ReadExactly(c);
        input.BaseStream.ReadExactly(initial);
        if (owners.Any(x => x >= n) || firsts.Any(x => x >= 64) || c.Any(x => x >= p) || initial.Any(x => x >= p))
            throw new InvalidDataException("Invalid loop coefficients");
        var clock = Stopwatch.StartNew();
        var activeAll = new bool[n];
        var orbitErrors = new int[n];
        int initialErrors = 0;
        for (int h = 0; h < 4096; h++)
        {
            int a = owners[h / 64], b = owners[h % 64], value = 0;
            for (int k = 0; k < 16; k++)
                value += c[16 * h + k] * initial[8 * a + k / 4] * initial[8 * b + 4 + k % 4];
            if (value % p != (h % 65 == 0 ? 1 : 0))
            {
                activeAll[a] = activeAll[b] = true;
                orbitErrors[a]++;
                if (b != a)
                    orbitErrors[b]++;
                initialErrors++;
            }
        }
        if (initialErrors == 0)
            return initial;

        int stage1Limit = Math.Max(150, budget / 3);
        var exact = RunModel(n, p, seed, clock, Math.Min(budget, stage1Limit), owners, firsts, c, initial, activeAll, hardAll: true, initialErrors);
        if (exact != null)
            return exact;

        if (clock.ElapsedMilliseconds + 25 >= budget)
            return initial;
        var activeFocus = new bool[n];
        foreach (int b in Enumerable.Range(0, n).Where(i => orbitErrors[i] > 0)
            .OrderByDescending(i => orbitErrors[i]).Take(2))
            activeFocus[b] = true;
        var partial = RunModel(n, p, seed ^ 0x5bd1e995, clock, budget, owners, firsts, c, initial, activeFocus, hardAll: false, initialErrors);
        return partial ?? initial;
    }

    private static byte[]? RunModel(int n, int p, int seed, Stopwatch clock, long deadline,
        byte[] owners, byte[] firsts, byte[] c, byte[] initial, bool[] active, bool hardAll, int initialErrors)
    {
        var grouped = new Dictionary<(int, int, bool, int, string), int>();
        var list = new List<Equation>();
        int frozenErrors = 0;
        for (int h = 0; h < 4096; h++)
        {
            int row = h / 64, col = h % 64;
            int a = owners[row], b = owners[col];
            int target = h % 65 == 0 ? 1 : 0;
            int cur = 0;
            for (int k = 0; k < 16; k++)
                cur += c[16 * h + k] * initial[8 * a + k / 4] * initial[8 * b + 4 + k % 4];
            bool violated = cur % p != target;
            if (!active[a] && !active[b])
            {
                if (violated)
                {
                    if (hardAll)
                        return null;
                    frozenErrors++;
                }
                continue;
            }
            bool diag = hardAll || firsts[row] == firsts[col];
            var key = (a, b, diag, target, Convert.ToHexString(c.AsSpan(16 * h, 16)));
            if (grouped.TryGetValue(key, out int idx))
            {
                var prev = list[idx];
                list[idx] = prev with { Weight = prev.Weight + 1, Violated = prev.Violated || violated };
            }
            else
            {
                grouped[key] = list.Count;
                list.Add(new(a, b, diag, target, 16 * h, 1, violated));
            }
        }
        int allowedActiveErrors = initialErrors - frozenErrors - 1;
        if (!hardAll && allowedActiveErrors < 0)
            return null;

        var model = new CpModel();
        int radius = p / 2;
        int Signed(int x) => x > radius ? x - p : x;
        var vars = new IntVar[initial.Length];
        for (int i = 0; i < vars.Length; i++)
        {
            int val = Signed(initial[i]);
            vars[i] = active[i / 8] ? model.NewIntVar(-radius, radius, "") : model.NewConstant(val);
            if (active[i / 8])
                model.AddHint(vars[i], val);
        }

        var products = new Dictionary<(int, int), IntVar>();
        var misses = new List<BoolVar>();
        var weights = new List<int>();
        for (int e = 0; e < list.Count; e++)
        {
            if ((e & 31) == 0 && clock.ElapsedMilliseconds >= deadline)
                return null;
            var eq = list[e];
            var terms = new List<LinearExpr>();
            for (int k = 0; k < 16; k++)
            {
                int scale = Signed(c[eq.Offset + k]);
                if (scale == 0)
                    continue;
                int i = 8 * eq.A + k / 4, j = 8 * eq.B + 4 + k % 4;
                if (!active[eq.A])
                    terms.Add(scale * Signed(initial[i]) * vars[j]);
                else if (!active[eq.B])
                    terms.Add(scale * Signed(initial[j]) * vars[i]);
                else
                {
                    if (!products.TryGetValue((i, j), out var product))
                    {
                        product = model.NewIntVar(-radius * radius, radius * radius, "");
                        model.AddMultiplicationEquality(product, [vars[i], vars[j]]);
                        products[(i, j)] = product;
                    }
                    terms.Add(scale * product);
                }
            }
            if (terms.Count == 0)
            {
                if (eq.Target != 0)
                {
                    if (eq.Diagonal)
                        return null;
                    var constantMiss = model.NewBoolVar("");
                    model.Add(constantMiss == 1);
                    misses.Add(constantMiss);
                    weights.Add(eq.Weight);
                }
                continue;
            }
            int bound = (terms.Count * radius * radius * radius + p) / p;
            var q = model.NewIntVar(-bound, bound, "");
            var constraint = model.Add(LinearExpr.Sum(terms) == eq.Target + p * q);
            if (!eq.Diagonal)
            {
                var miss = model.NewBoolVar("");
                model.AddHint(miss, eq.Violated ? 1 : 0);
                constraint.OnlyEnforceIf(miss.Not());
                misses.Add(miss);
                weights.Add(eq.Weight);
            }
        }
        if (!hardAll)
        {
            if (misses.Count == 0)
                return null;
            var total = LinearExpr.WeightedSum(misses, weights);
            model.Add(total <= allowedActiveErrors);
            model.Minimize(total);
        }
        long remaining = deadline - clock.ElapsedMilliseconds;
        if (remaining <= 0)
            return null;
        var solver = new CpSolver
        {
            StringParameters = FormattableString.Invariant(
                $"num_search_workers:{Math.Min(2, LiveRepair.WorkerLimit)} random_seed:{seed} max_time_in_seconds:{remaining / 1000.0}")
        };
        var status = solver.Solve(model);
        if (status == CpSolverStatus.ModelInvalid)
            throw new InvalidDataException(model.Validate());
        if (status is not (CpSolverStatus.Optimal or CpSolverStatus.Feasible))
            return null;
        byte[] candidate = Array.ConvertAll(vars, v => (byte)((solver.Value(v) + p) % p));
        int afterErrors = 0;
        for (int h = 0; h < 4096; h++)
        {
            int row = h / 64, col = h % 64;
            int a = owners[row], b = owners[col], value = 0;
            for (int k = 0; k < 16; k++)
                value += c[16 * h + k] * candidate[8 * a + k / 4] * candidate[8 * b + 4 + k % 4];
            int target = h % 65 == 0 ? 1 : 0;
            if (value % p != target)
            {
                if (firsts[row] == firsts[col])
                    return null;
                afterErrors++;
            }
        }
        return hardAll ? (afterErrors == 0 ? candidate : null) : (afterErrors < initialErrors ? candidate : null);
    }
}
