internal static partial class RankGpu
{
    sealed partial class LiveState
    {
        // Only the offline paired replay supplies a trace. Normal search never
        // allocates an offer list or runs the incumbent through a second time.
        internal sealed class ShortlistTrace(bool useAlternate)
        {
            internal readonly bool UseAlternate = useAlternate;
            internal NonlinearScore Incumbent;
            internal NonlinearScore? Alternate;
            internal string PreparedOffer = "unchanged";
            internal readonly List<string> PassOffers = [];

            internal void Offer(bool fromGpuPass, string result)
            {
                if (fromGpuPass)
                    PassOffers.Add(result);
                else
                    PreparedOffer = result;
            }
        }
    }

    sealed partial class LiveDefect
    {
        internal sealed record ShortlistResult(int TrialErrors, int TrialViolations, bool SingleLeg,
            int HelperErrors, int HelperViolations, bool HelperObstructed, string PreparedOffer,
            int Passes, List<string> PassOffers, int FinalErrors, bool FinalObstructed, bool Retained, int[]? ExactHit);

        internal sealed record ShortlistPair(int Rank, int P, string Origin, int Seed, int Slot, long CutTurn,
            int ParentErrors, ShortlistResult Incumbent, ShortlistResult Alternate);

        // Run both arms from the same serialized lane. Preparation records recent
        // masks, so even the initial screen must run on a private lane.
        internal sealed class ShortlistReplay
        {
            private const int Trials = 4096;
            private readonly LiveDefect planner = new() { LowerRankRotation = true };
            private readonly LiveState.PrimeLane[] lanes;
            private readonly Random random;
            internal int Planned { get; private set; }
            internal int Tried { get; private set; }
            internal int Applied { get; private set; }

            internal ShortlistReplay(LiveState.PrimeLane[] checkpoint, int seed)
            {
                lanes = Array.ConvertAll(checkpoint, static lane => lane.CloneForReplay());
                random = new Random(seed);
            }

            internal IEnumerable<ShortlistPair> Run(int maxJobs, bool runCuda)
            {
                LiveState.DrainBackgroundExactFlats();
                bool prevSyncFlats = LiveState.SettleExactFlatsSynchronously;
                LiveState.SettleExactFlatsSynchronously = true;
                try
                {
                    while (maxJobs > 0)
                    {
                        var (requested, jobs) = planner.PlanJointJobsReadOnly(46, random.Next(), Math.Min(6, maxJobs), lanes);
                        maxJobs -= requested;
                        var progress = new JointProgress[jobs.Length];
                        for (int k = 0; k < jobs.Length; k++)
                        {
                            var job = jobs[k];
                            if (job.PrimeLane == null)
                                continue;
                            Planned++;
                            var selected = Prepare(job, k, job.PrimeLane, useAlternate: true);
                            var state = progress[k] = selected.Progress[0];
                            if (state.MultiNonlinearTried)
                                Tried++;
                            if (!state.MultiNonlinearApplied)
                                continue;
                            Applied++;
                            if (!state.MultiCoverage.ShortlistSwitched)
                                continue;

                            var original = Prepare(job, k, job.PrimeLane, useAlternate: false);
                            progress[k] = original.Progress[0];
                            var a = original.Progress[0].Shortlist!;
                            var b = state.Shortlist!;
                            if (!original.Progress[0].MultiNonlinearApplied || a.Incumbent != b.Incumbent ||
                                a.Alternate != b.Alternate || b.Alternate == null)
                                throw new InvalidDataException("Shortlist finalists changed on paired replay.");
                            yield return new(job.ParentRank, job.P, job.PrimeLane.Origin, job.Seed, k, job.CutTurn,
                                job.Parent.Errors, Execute(original, runCuda), Execute(selected, runCuda));
                        }
                        // Advance planning counters and width history along the incumbent arm.
                        // Neither arm can replace a parent used by a later pair.
                        planner.CommitJobSelections(new(46, requested, jobs, progress, [], [], []), lanes);
                    }
                }
                finally
                {
                    LiveState.SettleExactFlatsSynchronously = prevSyncFlats;
                }
            }

            private static PreparedJointBatch Prepare(PlannedJointJob job, int k, LiveState.PrimeLane sourceLane, bool useAlternate)
            {
                var lane = sourceLane.CloneForReplay();
                job = job with { PrimeLane = lane };
                var state = new JointProgress { Shortlist = new(useAlternate) };
                state.Alive = TryPrepareJointJob(job, k, ref state, out var window);
                return new(46, 1, [job], [state], [window], [0], []);
            }

            private static ShortlistResult Execute(PreparedJointBatch batch, bool runCuda)
            {
                ref var state = ref batch.Progress[0];
                ref var window = ref batch.ActiveStates[0];
                var trace = state.Shortlist!;
                var trial = trace.UseAlternate ? trace.Alternate!.Value : trace.Incumbent;
                if (!state.Alive || !window.Perturbed || state.BlockRecruitMode)
                    throw new InvalidDataException("Invalid nonlinear replay window.");
                var worker = new LiveDefect();
                window.Residual = new(window.P);
                state.BeforeCudaErrors = CountJointErrors(window.X, window.P, window.Residual);
                state.PrecomputedBeforeCudaErrors = true;
                int[]? hit = null;
                if (runCuda)
                {
                    var pass = PrepareJoint(window.X, window.P, window.Starts, window.Axes, null, window.Rng.Next(),
                        Trials, blocks: window.Blocks, accept: window.Accept, residual: window.Residual);
                    hit = worker.CommitAndExecuteJointBatch(batch with { Pass0Preps = [pass] }, Trials).Hit;
                }
                else
                {
                    worker.CommitJobSelections(batch, null);
                    worker.OfferPreparedCandidates(batch);
                }
                // Always check the returned factors, even outside the live
                // post-GPU obstruction screen. Include any exact closure.
                int[] final = hit ?? window.X;
                int[] residual = FieldResidual(final, window.P);
                int errors = residual.Length - residual.AsSpan().Count(0);
                if (hit != null && errors != 0)
                    throw new InvalidDataException("Shortlist replay returned an invalid field hit.");
                bool obstructed = LiveState.GetJacobianObstructionWitness(final, window.P, residual).Obstructed;
                return new(trial.Errors, trial.Check.Violations, state.MultiCoverage.EnforcedSingleLegHelpers,
                    state.BeforeCudaErrors, state.MultiCoverage.FullCheck.Violations, state.MultiNonlinearStillObstructed,
                    trace.PreparedOffer, (int)worker.JointSolves, trace.PassOffers, errors, obstructed, state.RetainedGain, hit);
            }
        }
    }
}
