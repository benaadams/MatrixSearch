internal static partial class RankGpu
{
    // The device reports one elapsed time for a mixed batch. Attribute its cost
    // evenly to the systems actually solved, including each rotated Joint pass.
    internal sealed class LowerRankBudget : System.Text.Json.Serialization.IJsonOnDeserialized
    {
        // Shares of the field budget for ranks 40 through 46. A focused campaign overrides them
        // with MATRIX_LOWER_WEIGHTS, for example "1,1,2,1,6,14,75" to send most visits to rank 46.
        private static readonly int[] DefaultWeights = [2, 5, 15, 5, 23, 22, 28];
        internal static readonly int[] Weights = ParseWeights();
        private static readonly long TotalWeight = Weights.Sum(w => (long)w);
        public double[] PrimeMs { get; set; } = new double[7];
        public double[] JointMs { get; set; } = new double[7];
        public double[] SymmetryMs { get; set; } = new double[7];
        public double FixedMs { get; set; }
        public long PrimeSlots { get; set; }

        internal double Spent(int i) => PrimeMs[i] + JointMs[i] + SymmetryMs[i] + (i == 6 ? FixedMs : 0);

        // Keep lifetime counters intact. A different target on resume must not turn hours
        // of already completed work into a deficit for the next few thousand waves.
        public sealed record BudgetStart(long Slots, double[] Prime, double[] Total);
        public BudgetStart? Start { get; set; }
        private readonly int[]? checkpointWeights;
        public int[] AppliedWeights { get => Weights; init => checkpointWeights = value; }

        void System.Text.Json.Serialization.IJsonOnDeserialized.OnDeserialized()
        {
            if (!Weights.AsSpan().SequenceEqual(checkpointWeights))
                Start = new(PrimeSlots, [.. PrimeMs], Enumerable.Range(0, 7).Select(Spent).ToArray());
        }

        private static int[] ParseWeights()
        {
            string? text = Environment.GetEnvironmentVariable("MATRIX_LOWER_WEIGHTS");
            if (string.IsNullOrWhiteSpace(text))
            {
                return DefaultWeights;
            }
            int[] weights = text.Split(',').Select(int.Parse).ToArray();
            if (weights.Length != 7 || weights.Any(weight => weight <= 0))
            {
                throw new ArgumentException("MATRIX_LOWER_WEIGHTS needs seven positive integers");
            }
            return weights;
        }

        internal int Choose(long turn, int available, ReadOnlySpan<int> planned, ReadOnlySpan<int> wave = default)
        {
            if (wave.IsEmpty)
                wave = planned;
            // Reserve a turn for each rank every 100 slots even if fixed work
            // alone exceeds its target. Unavailable ranks cannot take a slot.
            int position = (int)(turn % 100);
            if (position <= 84 && position % 14 == 0 && (available & (1 << (position / 14))) != 0)
                return 40 + position / 14;

            double lifetime = PrimeMs.Sum();
            double perSlot = lifetime / Math.Max(1, PrimeSlots);
            if (PrimeSlots - (Start?.Slots ?? 0) >= 100 && perSlot > 0)
            {
                int plannedTotal = 0;
                for (int i = 0; i < 7; i++)
                    plannedTotal += planned[i];
                double totalPrime = lifetime - (Start?.Prime.Sum() ?? 0) + perSlot * plannedTotal;
                // Prevent non-Prime engines (FixedMs, SymmetryMs, JointMs) from starving any rank
                // below 60% of its target share inside Prime itself (e.g. >= 16.8% for rank 46),
                // while capping per-wave catch-up to that rank's target wave share so historical
                // deficits on resumed checkpoints never monopolize an entire 16-slot wave.
                double underfedBest = double.PositiveInfinity;
                int underfedRank = -1;
                for (int i = 0; i < 7; i++)
                {
                    if ((available & (1 << i)) == 0)
                        continue;
                    if (wave[i] * TotalWeight >= Weights[i] * 16L)
                        continue;
                    double primeSpent = PrimeMs[i] - (Start?.Prime[i] ?? 0) + perSlot * planned[i];
                    if (primeSpent * TotalWeight >= 0.60 * Weights[i] * totalPrime)
                        continue;
                    double ratio = primeSpent / Weights[i];
                    if (ratio < underfedBest)
                    {
                        underfedBest = ratio;
                        underfedRank = i;
                    }
                }
                if (underfedRank >= 0)
                    return 40 + underfedRank;
            }

            double earliest = double.PositiveInfinity;
            int next = -1;
            for (int i = 0; i < 7; i++)
            {
                if ((available & (1 << i)) == 0)
                    continue;
                double time = (Spent(i) - (Start?.Total[i] ?? 0) + perSlot * planned[i]) / Weights[i];
                if (time >= earliest)
                    continue;
                earliest = time;
                next = i;
            }
            return next >= 0 ? 40 + next : throw new InvalidOperationException("No eligible lower rank");
        }

        internal object Summary()
        {
            double[] total = Enumerable.Range(0, 7).Select(Spent).ToArray();
            double ms = total.Sum();
            double sinceChange = ms - (Start?.Total.Sum() ?? 0);
            return new
            {
                firstRank = 40,
                targetPercent = Weights.Select(w => 100.0 * w / TotalWeight).ToArray(),
                budgetStartSlots = Start?.Slots ?? 0,
                budgetPercent = total.Select((t, i) => sinceChange > 0 ? 100 * (t - (Start?.Total[i] ?? 0)) / sinceChange : 0).ToArray(),
                PrimeSlots,
                PrimeMs,
                JointMs,
                SymmetryMs,
                FixedMs,
                totalMs = total,
                estimatedPercent = total.Select(t => ms > 0 ? 100 * t / ms : 0).ToArray()
            };
        }
    }

    internal sealed partial class LiveState
    {
        public LowerRankBudget LowerGpu { get; set; } = new();
    }

    internal sealed partial class LiveDefect
    {
        internal LowerRankBudget? LowerGpu { get; set; }
    }
}
