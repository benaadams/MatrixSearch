internal static partial class RankGpu
{
    internal sealed partial class LiveModularOrbit
    {
        // A4 moves coordinates within a leg. S3 can also permute the
        // three legs. Each block still has one independent leg per solve.
        internal sealed class TiedPlan
        {
            private readonly int p;
            private readonly int[] starts;
            private readonly int[] blockStarts;
            private readonly int[][][] blocks;
            private readonly Func<int[], bool> eligible;

            internal TiedPlan(string name, int prime, int rank = 0)
            {
                p = prime;
                var field = Tables(name, p);
                int[] ids = (name, rank) switch
                {
                    ("A4", _) => [0, 0, 0, 1, 1, 1],
                    ("H8", 44) => [0, 0, 0, 0, 0, 1],
                    ("H8", 40) => new int[5],
                    ("H4", 40) => new int[10],
                    _ => new int[7],
                };
                blocks = ids.Select(id => field.Maps[id]).ToArray();
                starts = new int[ids.Length + 1];
                for (int i = 0; i < ids.Length; i++)
                    starts[i + 1] = starts[i] + blocks[i][0].Length;
                blockStarts = starts[..^1];
                eligible = Eligible;
            }

            internal bool Eligible(int[] x) =>
                LiveState.AxisMatrixRankSum(x, 0, p) >= 64 &&
                LiveState.AxisMatrixRankSum(x, 1, p) >= 64 &&
                LiveState.AxisMatrixRankSum(x, 2, p) >= 64;

            internal int[] Draw(Random rng)
            {
                int[] x = new int[starts[^1]];
                for (int attempt = 0; attempt < 64; attempt++)
                {
                    Array.Clear(x);
                    for (int b = 0; b < blocks.Length; b++)
                    {
                        int i = rng.Next(4), j = rng.Next(4), k = rng.Next(4);
                        foreach (int c in new[] { 4 * i + j, 16 + 4 * j + k, 32 + 4 * k + i })
                        {
                            Add(c, 1);
                            for (int count = 0; count < 1 + attempt / 12; count++)
                                Add(c / 16 * 16 + rng.Next(16), rng.Next(1, p));
                        }
                        void Add(int c, int v)
                        {
                            var column = blocks[b][c];
                            for (int a = 0; a < column.Length; a++)
                                x[starts[b] + a] = (x[starts[b] + a] + v * column[a]) % p;
                        }
                    }
                    if (HasProducts(x) && Eligible(x))
                        return x;
                }
                throw new InvalidDataException("Could not sample full matrix-rank sums");
            }

            internal (int[] X, int Errors, float Ms) Solve(int[] x, int seed, int trials)
            {
                var rng = new Random(seed);
                int[] axes = new int[blocks.Length];
                for (int i = 0; i < axes.Length; i++)
                    axes[i] = rng.Next(3);
                return JointStep(x, p, blockStarts, axes, null, seed, trials, blocks, eligible, maxDistinct: 256);
            }

            internal JointPrepared Prepare(int[] x, int seed, int trials, TiedColumnWorkspace? workspace = null)
            {
                var rng = new Random(seed);
                int[] axes = workspace is not null ? workspace.EnsureAxes(blocks.Length) : new int[blocks.Length];
                for (int i = 0; i < axes.Length; i++)
                    axes[i] = rng.Next(3);
                return PrepareJoint(x, p, blockStarts, axes, null, seed, trials, blocks, eligible, maxDistinct: 128, workspace: workspace);
            }
        }
    }

    internal sealed partial class LiveState
    {
        public List<PrimeLane> TiedLanes { get; set; } = [];
        public long TiedVisits { get; set; }
        internal (int[]? Hit, double Ms, double Reward) TiedStep(int seed, int trials = 512)
        {
            var lane = TiedLanes[(int)(TiedVisits++ % TiedLanes.Count)];
            var plan = new LiveModularOrbit.TiedPlan(lane.Origin, lane.P, lane.Rank);
            if (lane.Visits++ % 18 == 0 || lane.Current.Length != lane.Rank * Width)
            {
                lane.Current = plan.Draw(new Random(seed));
                lane.Reseeds++;
            }
            var (x, errors, ms) = plan.Solve(lane.Current, seed, trials);
            lane.KernelMs += ms;
            if (errors == 0)
                return (Lift(CompactHit(x), lane.P, 48), ms, 4);
            lane.Current = x;
            double reward = UpdateFeasibleChampions(lane, x, errors, out bool feasRecord);
            if (feasRecord && errors <= 160 && OfferOrbit(lane.P, "tied/" + lane.Origin, x, errors) is { } bridgedFeas)
                return (bridgedFeas, ms, 4);
            if (errors >= lane.Errors)
                return (null, ms, reward);
            reward = Math.Max(reward, lane.Errors == 4097 ? 0 : Math.Log((lane.Errors + 1.0) / (errors + 1)));
            lane.Errors = errors;
            lane.Best = x;
            lane.Gains++;
            if (errors <= 256 && OfferOrbit(lane.P, "tied/" + lane.Origin, x, errors) is { } bridged)
                return (bridged, ms, 4);
            return (null, ms, reward);
        }
    }
}
