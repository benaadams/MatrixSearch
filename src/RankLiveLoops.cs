internal static partial class RankGpu
{
    internal sealed partial class LiveState
    {
        // CPU search is independent of the CUDA dispatch. Keep one bounded
        // work item and publish only complete batches on the scheduler thread.
        private sealed record LoopResult(int Index, LiveModularOrbit.LoopLane Lane, double Reward);
        private Task<LoopResult[]>? loopWork;
        internal void InjectFaultedLoopWorkForTest(Exception exception) =>
            loopWork = Task.FromException<LoopResult[]>(exception);
        internal void InjectCompletedLoopWorkForTest((int Index, LiveModularOrbit.LoopLane Lane, double Reward)[] items) =>
            loopWork = Task.FromResult(items.Select(static it => new LoopResult(it.Index, it.Lane, it.Reward)).ToArray());
        internal bool HasPendingLoopWorkForTest => loopWork != null;
        public long LoopBatches { get; set; }
        public long LoopBusy { get; set; }

        internal void StartLoops(int[] seeds)
        {
            if (loopWork != null)
            {
                LoopBusy++;
                return;
            }
            int[] pool = Skip47 && (LoopBatches & 3) != 0 && Loops.All(l => l.Visits > 0)
                ? Enumerable.Range(0, Loops.Count).Where(i => Loops[i].Rank >= 42).ToArray()
                : Enumerable.Range(0, Loops.Count).ToArray();
            if (pool.Length == 0)
                return;
            int count = Math.Min(seeds.Length, pool.Length);
            var ids = Enumerable.Range(0, count).Select(i => pool[(int)((LoopVisits + i) % pool.Length)]).ToArray();
            var copies = ids.Select(i => Loops[i].Snapshot()).ToArray();
            loopWork = Task.Run(() =>
            {
                var results = new LoopResult[count];
                for (int j = 0; j < count; j++)
                {
                    results[j] = new(ids[j], copies[j], AdvanceLoop(copies[j], seeds[j]));
                }
                return results;
            });
        }

        internal int[]? ApplyLoopSat(int index, int[] z, int[] sectors, int loopErrors, int[] expanded, int tensorErrors)
        {
            if ((uint)index >= (uint)Loops.Count)
                return null;
            var lane = Loops[index];
            int p = lane.P;
            bool fullSpans = LegRank(expanded, 0, p) == 16 && LegRank(expanded, 1, p) == 16 && LegRank(expanded, 2, p) == 16;
            if (fullSpans && tensorErrors < lane.SpanMinTensor)
                lane.SpanMinTensor = tensorErrors;
            bool fullFeasible = false;
            if (fullSpans && (tensorErrors < lane.FeasibleMinTensor ||
                tensorErrors == lane.FeasibleMinTensor && loopErrors < lane.FeasibleTensorBestLoop))
            {
                var pr = PairedRanks(expanded, p);
                fullFeasible = pr[0] == lane.Rank && pr[1] == lane.Rank && pr[2] == lane.Rank;
            }
            double tensorReward = 0, loopReward = 0;
            int[]? proof = null;
            if (fullFeasible)
            {
                bool strictFeasible = tensorErrors < lane.FeasibleMinTensor;
                if (strictFeasible && lane.FeasibleMinTensor < 4097)
                    tensorReward = Math.Log((lane.FeasibleMinTensor + 1.0) / (tensorErrors + 1));
                lane.FeasibleMinTensor = tensorErrors;
                lane.FeasibleTensorBest = expanded;
                lane.FeasibleTensorBestZ = z;
                lane.FeasibleTensorBestSectors = sectors;
                lane.FeasibleTensorBestLoop = loopErrors;
                if (strictFeasible && tensorErrors is > 0 and <= 512)
                    proof = OfferOrbit(p, "loop/" + lane.Name, expanded, tensorErrors);
            }
            if (tensorErrors < lane.MinTensor || tensorErrors == lane.MinTensor && loopErrors < lane.TensorBestLoop)
            {
                bool strict = tensorErrors < lane.MinTensor;
                if (strict && lane.MinTensor < 4097)
                    tensorReward = Math.Max(tensorReward, (fullFeasible ? 1.0 : fullSpans ? 0.5 : 0.25) * Math.Log((lane.MinTensor + 1.0) / (tensorErrors + 1)));
                lane.MinTensor = tensorErrors;
                lane.TensorBest = expanded;
                lane.TensorBestZ = z;
                lane.TensorBestSectors = sectors;
                lane.TensorBestLoop = loopErrors;
                if (strict)
                {
                    lane.TensorSatGains++;
                    if (proof == null && tensorErrors is > 0 and <= 512)
                        proof = OfferOrbit(p, "loop/" + lane.Name, expanded, tensorErrors);
                }
            }
            if (loopErrors < lane.Errors || loopErrors == lane.Errors && tensorErrors < lane.TensorErrors)
            {
                if (loopErrors < lane.Errors && lane.Errors < 4097)
                    loopReward = 0.05 * Math.Log((lane.Errors + 1.0) / (loopErrors + 1));
                lane.Errors = loopErrors;
                lane.TensorErrors = tensorErrors;
                lane.Best = expanded;
                lane.BestZ = z;
                lane.BestSectors = sectors;
                lane.Gains++;
                lane.LoopSatGains++;
            }
            double reward = tensorReward + loopReward;
            Allocation.Signal[8] += reward;
            Allocation.LifetimeReward[8] += reward;
            return proof;
        }

        internal int[]? CollectLoops(bool finish, bool queueHitsOnly = false, int ceiling = 48)
        {
            if (loopWork is not { } work || (!finish && !work.IsCompleted))
                return null;
            loopWork = null;
            var batch = work.GetAwaiter().GetResult();
            LoopBatches++;
            foreach (var result in batch)
            {
                LoopVisits++;
                var lane = result.Lane;
                var prior = Loops[result.Index];
                bool newFeasibleTensor = lane.FeasibleMinTensor is > 0 and <= 512 && lane.FeasibleMinTensor < prior.FeasibleMinTensor;
                bool newMinTensor = lane.MinTensor is > 0 and <= 512 && lane.MinTensor < prior.MinTensor;
                if (prior.FeasibleMinTensor < lane.FeasibleMinTensor ||
                    prior.FeasibleMinTensor == lane.FeasibleMinTensor && prior.FeasibleTensorBestZ.Length > 0 && prior.FeasibleTensorBestLoop < lane.FeasibleTensorBestLoop)
                {
                    lane.FeasibleMinTensor = prior.FeasibleMinTensor;
                    lane.FeasibleTensorBest = prior.FeasibleTensorBest;
                    lane.FeasibleTensorBestZ = prior.FeasibleTensorBestZ;
                    lane.FeasibleTensorBestSectors = prior.FeasibleTensorBestSectors;
                    lane.FeasibleTensorBestLoop = prior.FeasibleTensorBestLoop;
                }
                lane.SpanMinTensor = Math.Min(lane.SpanMinTensor, prior.SpanMinTensor);
                if (prior.MinTensor < lane.MinTensor ||
                    prior.MinTensor == lane.MinTensor && prior.TensorBestZ.Length > 0 && prior.TensorBestLoop < lane.TensorBestLoop)
                {
                    lane.MinTensor = prior.MinTensor;
                    lane.TensorBest = prior.TensorBest;
                    lane.TensorBestZ = prior.TensorBestZ;
                    lane.TensorBestSectors = prior.TensorBestSectors;
                    lane.TensorBestLoop = prior.TensorBestLoop;
                }
                if (prior.Errors < lane.Errors || prior.Errors == lane.Errors && prior.TensorErrors < lane.TensorErrors)
                {
                    lane.Errors = prior.Errors;
                    lane.TensorErrors = prior.TensorErrors;
                    lane.Best = prior.Best;
                    lane.BestZ = prior.BestZ;
                    lane.BestSectors = prior.BestSectors;
                }
                lane.LoopSatGains = Math.Max(lane.LoopSatGains, prior.LoopSatGains);
                lane.TensorSatGains = Math.Max(lane.TensorSatGains, prior.TensorSatGains);
                Loops[result.Index] = lane;
                if (lane.CurrentErrors == 0)
                {
                    // Queue every exact loop endpoint before attempting lifts so earlier faults or lifts never drop siblings.
                    QueueWorkerHit(lane.Plan!.Expand(lane.Current), lane.P);
                }
                else if (newFeasibleTensor)
                {
                    if (OfferOrbit(lane.P, "loop/" + lane.Name, lane.FeasibleTensorBest, lane.FeasibleMinTensor, queueHitsOnly: true, ceiling) is { } bridged)
                        QueueVerifiedProof(bridged);
                }
                else if (newMinTensor)
                {
                    if (OfferOrbit(lane.P, "loop/" + lane.Name, lane.TensorBest, lane.MinTensor, queueHitsOnly: true, ceiling) is { } bridged)
                        QueueVerifiedProof(bridged);
                }
                Allocation.Signal[8] += result.Reward;
                Allocation.LifetimeReward[8] += result.Reward;
            }
            return queueHitsOnly ? null : TakeWorkerProof(ceiling);
        }
    }
}
