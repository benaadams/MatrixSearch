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
        public long JointOverlapReplayFinished { get; set; }

        internal sealed class OverlapDecisions
        {
            public long CollectedBeforeJoint { get; set; }
            public long PendingFull { get; set; }
            public long NoPlan { get; set; }
            public long Preparing { get; set; }
            public long Incompatible { get; set; }
            public long OtherEngine { get; set; }
            public long Stale { get; set; }
            public long JointConflict { get; set; }
            public long PendingConflict { get; set; }
            public long Eligible { get; set; }
        }

        public OverlapDecisions JointOverlap { get; set; } = new();

        // Before Joint starts, free one place in a full queue without waiting.
        // Collect checks queued proofs next. Flush earned rewards and lift/proof
        // bonuses to Prime immediately so 8 s rebalances and early proof returns
        // never strand or misattribute Prime's work.
        internal double CollectReadyPrimeForJoint(int ceiling)
        {
            var pending = pendingPrime[1];
            if (!Skip47 || pending.Count < LowerPrimePendingLimit || !pending.Peek().Work.IsCompleted ||
                !stagedPrime[1].TryPeek(out var next) || !next.Work.IsCompletedSuccessfully ||
                Allocation.ReadyAlternative(9) != PrimeEngine)
                return 0;

            long collectStart = Phases.Mark();
            double commitBefore = PrimeCommitMs;
            long liftsBefore = Lifts;
            int verifiedBefore = CountEligibleVerifiedWorkerProofs(ceiling);
            try
            {
                FinishPrimeBatch(pending.Dequeue(), retainAllInQueue: true, ceiling);
                JointOverlap.CollectedBeforeJoint++;
                if (Lifts > liftsBefore)
                    pendingPrimeReward += 4;
                if (CountEligibleVerifiedWorkerProofs(ceiling) > verifiedBefore)
                    pendingPrimeReward += 10;
                return Stopwatch.GetElapsedTime(collectStart).TotalMilliseconds;
            }
            finally
            {
                double collectMs = Stopwatch.GetElapsedTime(collectStart).TotalMilliseconds;
                double innerCommitMs = PrimeCommitMs - commitBefore;
                Wall[PrimeEngine] += collectMs;
                Phases.Add(PrimeEngine, Phases.Commit, Math.Max(0, collectMs - innerCommitMs));
                FlushPendingPrimeReward();
            }
        }

        // The scheduler thread owns both queues. Never wait for preparation, refresh a plan,
        // commit a predecessor, or advance a lane shared with the running Joint batch here.
        internal bool CanOverlapJointReplay(ReadOnlySpan<PrimeLane> jointLanes)
        {
            var decisions = JointOverlap;
            if (!Skip47)
                return false;
            if (pendingPrime[1].Count >= LowerPrimePendingLimit)
            {
                decisions.PendingFull++;
                return false;
            }
            if (!stagedPrime[1].TryPeek(out var next))
            {
                decisions.NoPlan++;
                return false;
            }
            if (!next.Work.IsCompletedSuccessfully)
            {
                decisions.Preparing++;
                return false;
            }
            if (next.Plan.Rank != 46 || next.Plan.Trials != PrimeTrials)
            {
                decisions.Incompatible++;
                return false;
            }
            if (Allocation.ReadyAlternative(9) != PrimeEngine)
            {
                decisions.OtherEngine++;
                return false;
            }

            var prepared = next.Work.GetAwaiter().GetResult();
            for (int i = 0; i < next.Plan.Slots.Length; i++)
            {
                var slot = next.Plan.Slots[i];
                if (PrimeInputIsStale(slot, prepared.Inputs[i], out _))
                {
                    decisions.Stale++;
                    return false;
                }
                foreach (var lane in jointLanes)
                    if (ReferenceEquals(slot.Lane, lane))
                    {
                        decisions.JointConflict++;
                        return false;
                    }
                foreach (var prior in pendingPrime[1])
                    foreach (var other in prior.Batch.Plan.Slots)
                        if (ReferenceEquals(slot.Lane, other.Lane))
                        {
                            decisions.PendingConflict++;
                            return false;
                        }
            }
            decisions.Eligible++;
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
            // collection or checkpoint drain; claim any parked Prime reward here too so
            // an allocation-window rebalance inside Charge sees all completed Prime credit.
            Allocation.Charge(PrimeEngine, kernelMs, hostMs, reward: ClaimPendingPrimeReward());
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
