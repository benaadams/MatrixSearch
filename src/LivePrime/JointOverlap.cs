using System.Diagnostics;

internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        private static readonly bool DisableJointOverlap =
            Environment.GetEnvironmentVariable("MATRIX_DISABLE_JOINT_OVERLAP") == "1";

        public long JointOverlapPrimeWaves { get; set; }
        public double JointOverlapPrimeMs { get; set; }
        public double JointOverlapPrimeHostMs { get; set; }

        // The scheduler thread owns both queues. Never wait for preparation, refresh a plan,
        // commit a predecessor, or advance a lane shared with the running Joint batch here.
        internal bool CanOverlapJointReplay(ReadOnlySpan<PrimeLane> jointLanes)
        {
            if (!Skip47 || pendingPrime[1].Count >= LowerPrimePendingLimit ||
                !stagedPrime[1].TryPeek(out var next) || !next.Work.IsCompletedSuccessfully ||
                next.Plan.Rank != 46 || next.Plan.Trials != 2048 || Allocation.ReadyAlternative(9) != PrimeEngine)
                return false;

            var prepared = next.Work.GetAwaiter().GetResult();
            for (int i = 0; i < next.Plan.Slots.Length; i++)
            {
                var slot = next.Plan.Slots[i];
                if (PrimeInputIsStale(slot, prepared.Inputs[i], out _))
                    return false;
                foreach (var lane in jointLanes)
                    if (ReferenceEquals(slot.Lane, lane))
                        return false;
                foreach (var prior in pendingPrime[1])
                    foreach (var other in prior.Batch.Plan.Slots)
                        if (ReferenceEquals(slot.Lane, other.Lane))
                            return false;
            }
            return true;
        }

        internal void LaunchOverlappedPrime()
        {
            long start = Phases.Mark();
            var prepared = stagedPrime[1].Dequeue().Work.GetAwaiter().GetResult();
            // No new planning while replay is in progress. The regular end-of-round
            // prefetch sees this wave in the FIFO and reserves its lanes as usual.
            var launched = LaunchPrimeBatch(prepared, beforeLaunch: null);
            pendingPrime[1].Enqueue(launched);
            ChargeOverlappedPrime(launched.BatchMs, Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        }

        internal void ChargeOverlappedPrime(double kernelMs, double hostMs)
        {
            // FinishPrimeBatch credits lane GPU time and parks rewards at normal FIFO
            // collection or checkpoint drain. The launch owns only this device charge.
            Allocation.Charge(PrimeEngine, kernelMs, hostMs, reward: 0);
            Device[PrimeEngine * 2 + 1] += kernelMs;
            Batches[PrimeEngine * 2 + 1]++;
            Wall[PrimeEngine] += hostMs;
            Phases.StepElapsed(PrimeEngine, hostMs);
            JointOverlapPrimeWaves++;
            JointOverlapPrimeMs += kernelMs;
            JointOverlapPrimeHostMs += hostMs;
        }
    }
}
