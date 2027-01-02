using System.Collections.Concurrent;

internal static partial class RankGpu
{
    private sealed class JointHostBuffers
    {
        public int[] Primes = new int[16];
        public int[] Rows = new int[16];
        public int[] Cols = new int[16];
        public int[] Sides = new int[16];
        public int[] Trials = new int[16];
        public int[] Passes = new int[16];
        public int[] Keep = new int[16];
        public uint[] Seeds = new uint[16];
        public int[] ScoreStarts = new int[16];
        public int[] DeltaStarts = new int[16];
        public int[] AllOff = new int[8192];
        public int[] AllTerms = new int[131072];
        public byte[] AllRhs = new byte[16 * 4096];
        public int[] TopCounts = new int[16];
        public int[] TopScores = new int[16 * 256];
        public byte[] TopDelta = new byte[16 * 256 * 384];

        public static void Ensure<T>(ref T[] array, int needed)
        {
            if (array.Length >= needed)
                return;
            int next = Math.Max(needed, array.Length + (array.Length >> 1));
            array = new T[next];
        }
    }

    [ThreadStatic]
    private static JointHostBuffers? tlsJointBuffers;

    private static readonly ConcurrentQueue<JointHostBuffers> asyncJointBuffers = new();

    internal sealed class JointAsyncPending(int systemCount, float batchMs, (int[] X, int Errors, float Ms)[]? results = null)
    {
        internal readonly float BatchMs = batchMs;
        internal readonly (int[] X, int Errors, float Ms)[] Results = results ?? new (int[] X, int Errors, float Ms)[systemCount];
        internal double ProcessMs;
        internal Task Work = Task.CompletedTask;
    }

    internal static unsafe JointAsyncPending LaunchJointBatchAsync(JointPrepared[] systems, int engineForPhases,
        Action? beforeLaunch = null, (int[] X, int Errors, float Ms)[]? callerResults = null)
    {
        if (callerResults != null)
            ArgumentOutOfRangeException.ThrowIfLessThan(callerResults.Length, systems.Length, nameof(callerResults));
        Span<int> active = systems.Length <= 64 ? stackalloc int[systems.Length] : new int[systems.Length];
        int m = 0;
        int totalOff = 0, totalTerms = 0, totalRhs = 0, topScoresLen = 0, topDeltaLen = 0;
        var targetResults = callerResults ?? new (int[] X, int Errors, float Ms)[systems.Length];
        for (int s = 0; s < systems.Length; s++)
        {
            var sys = systems[s];
            if (sys.PackedTerms.IsEmpty)
            {
                targetResults[s] = (sys.X, sys.Rhs.Count(v => v != 0), 0);
                continue;
            }
            active[m++] = s;
            int keep = sys.ShortlistSize;
            totalOff += sys.Cols + 1;
            totalTerms += sys.PackedTerms.Length;
            totalRhs += 4096;
            topScoresLen += keep;
            topDeltaLen += sys.Cols * keep;
        }
        if (m == 0)
            return new JointAsyncPending(systems.Length, 0, targetResults);

        long packStart = Phases.Mark();
        if (!asyncJointBuffers.TryDequeue(out var buf))
            buf = new JointHostBuffers();
        bool handedOff = false;
        try
        {
            JointHostBuffers.Ensure(ref buf.Primes, m);
            JointHostBuffers.Ensure(ref buf.Rows, m);
            JointHostBuffers.Ensure(ref buf.Cols, m);
            JointHostBuffers.Ensure(ref buf.Sides, m);
            JointHostBuffers.Ensure(ref buf.Trials, m);
            JointHostBuffers.Ensure(ref buf.Passes, m);
            JointHostBuffers.Ensure(ref buf.Keep, m);
            JointHostBuffers.Ensure(ref buf.Seeds, m);
            JointHostBuffers.Ensure(ref buf.ScoreStarts, m);
            JointHostBuffers.Ensure(ref buf.DeltaStarts, m);
            JointHostBuffers.Ensure(ref buf.TopCounts, m);
            JointHostBuffers.Ensure(ref buf.AllOff, totalOff);
            JointHostBuffers.Ensure(ref buf.AllTerms, Math.Max(1, totalTerms));
            JointHostBuffers.Ensure(ref buf.AllRhs, totalRhs);
            JointHostBuffers.Ensure(ref buf.TopScores, topScoresLen);
            JointHostBuffers.Ensure(ref buf.TopDelta, topDeltaLen);

            int offCur = 0, termCur = 0, rhsCur = 0, scoreCur = 0, deltaCur = 0;
            for (int k = 0; k < m; k++)
            {
                var sys = systems[active[k]];
                int keep = sys.ShortlistSize;
                buf.Primes[k] = sys.P;
                buf.Rows[k] = 4096;
                buf.Cols[k] = sys.Cols;
                buf.Sides[k] = 1;
                buf.Trials[k] = sys.Trials;
                buf.Passes[k] = 2;
                buf.Keep[k] = keep;
                buf.Seeds[k] = sys.Seed;
                sys.Offsets.CopyTo(buf.AllOff, offCur);
                sys.PackedTerms.CopyTo(buf.AllTerms.AsSpan(termCur));
                sys.Rhs.CopyTo(buf.AllRhs, rhsCur);
                buf.ScoreStarts[k] = scoreCur;
                buf.DeltaStarts[k] = deltaCur;
                offCur += sys.Cols + 1;
                termCur += sys.PackedTerms.Length;
                rhsCur += 4096;
                scoreCur += keep;
                deltaCur += sys.Cols * keep;
            }

            Phases.Add(engineForPhases, Phases.Pack, packStart);
            long planStart = Phases.Mark();
            beforeLaunch?.Invoke();
            Phases.Add(engineForPhases, Phases.Plan, planStart);

            long gpuStart = Phases.Mark();
            float batchMs;
            fixed (int* pPrimes = buf.Primes, pRows = buf.Rows, pCols = buf.Cols, pSides = buf.Sides,
                   pTrials = buf.Trials, pPasses = buf.Passes, pKeep = buf.Keep)
            fixed (uint* pSeeds = buf.Seeds)
            fixed (int* pOff = buf.AllOff, pTerms = buf.AllTerms, pScores = buf.TopScores, pCounts = buf.TopCounts)
            fixed (byte* pRhs = buf.AllRhs, pDelta = buf.TopDelta)
            {
                int rc = MatrixMath.FieldKernels.FieldModesTop(m, pPrimes, pRows, pCols, pSides, pTrials, pPasses,
                    pKeep, pSeeds, pOff, pTerms, pRhs, pDelta, pScores, pCounts, out batchMs);
                if (rc != 0)
                    throw new InvalidOperationException($"CUDA joint batch solve failed ({rc})");
            }
            Phases.Add(engineForPhases, Phases.Gpu, gpuStart);

            var pending = new JointAsyncPending(systems.Length, batchMs, targetResults);
            int[] activeArr = active[..m].ToArray();
            float perMs = batchMs / m;
            long queued = Phases.Mark();
            pending.Work = Task.Run(() =>
            {
                if (engineForPhases == 9)
                    Phases.Named("joint.replayQueue", queued);
                long replayStart = Phases.Mark();
                try
                {
                    int[] keeps = buf.Keep;
                    int[] scoreStarts = buf.ScoreStarts;
                    int[] deltaStarts = buf.DeltaStarts;
                    int[] topCounts = buf.TopCounts;
                    int[] topScores = buf.TopScores;
                    byte[] topDelta = buf.TopDelta;
                    if (m == 1)
                    {
                        int idx = activeArr[0];
                        var sys = systems[idx];
                        var (y, err) = ReplayJointTop(sys, topDelta.AsSpan(0, sys.Cols * keeps[0]), topScores.AsSpan(0, keeps[0]), topCounts[0]);
                        pending.Results[idx] = (y, err, perMs);
                    }
                    else
                    {
                        Parallel.For(0, m, k =>
                        {
                            int idx = activeArr[k];
                            var sys = systems[idx];
                            int kp = keeps[k];
                            var (y, err) = ReplayJointTop(sys,
                                topDelta.AsSpan(deltaStarts[k], sys.Cols * kp),
                                topScores.AsSpan(scoreStarts[k], kp),
                                topCounts[k]);
                            pending.Results[idx] = (y, err, perMs);
                        });
                    }
                }
                finally
                {
                    pending.ProcessMs = System.Diagnostics.Stopwatch.GetElapsedTime(replayStart).TotalMilliseconds;
                    asyncJointBuffers.Enqueue(buf);
                    if (engineForPhases == 9)
                        Phases.Named("joint.replayAsync", replayStart);
                }
            });
            handedOff = true;
            return pending;
        }
        finally
        {
            if (!handedOff)
                asyncJointBuffers.Enqueue(buf);
        }
    }

    internal static (int[] X, int Errors, float Ms)[] JointBatchStep(JointPrepared[] systems, Action? beforeLaunch = null)
    {
        var results = new (int[] X, int Errors, float Ms)[systems.Length];
        JointBatchStep(systems, results, beforeLaunch);
        return results;
    }

    internal static unsafe void JointBatchStep(JointPrepared[] systems, (int[] X, int Errors, float Ms)[] results, Action? beforeLaunch = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(results.Length, systems.Length, nameof(results));
        Span<int> active = systems.Length <= 64 ? stackalloc int[systems.Length] : new int[systems.Length];
        int m = 0;
        int totalOff = 0, totalTerms = 0, totalRhs = 0, topScoresLen = 0, topDeltaLen = 0;
        for (int s = 0; s < systems.Length; s++)
        {
            var sys = systems[s];
            if (sys.PackedTerms.IsEmpty)
            {
                results[s] = (sys.X, sys.Rhs.Count(v => v != 0), 0);
                continue;
            }
            active[m++] = s;
            int keep = sys.ShortlistSize;
            totalOff += sys.Cols + 1;
            totalTerms += sys.PackedTerms.Length;
            totalRhs += 4096;
            topScoresLen += keep;
            topDeltaLen += sys.Cols * keep;
        }
        if (m == 0)
            return;

        long packStart = Phases.Mark();
        var buf = tlsJointBuffers ??= new JointHostBuffers();
        JointHostBuffers.Ensure(ref buf.Primes, m);
        JointHostBuffers.Ensure(ref buf.Rows, m);
        JointHostBuffers.Ensure(ref buf.Cols, m);
        JointHostBuffers.Ensure(ref buf.Sides, m);
        JointHostBuffers.Ensure(ref buf.Trials, m);
        JointHostBuffers.Ensure(ref buf.Passes, m);
        JointHostBuffers.Ensure(ref buf.Keep, m);
        JointHostBuffers.Ensure(ref buf.Seeds, m);
        JointHostBuffers.Ensure(ref buf.ScoreStarts, m);
        JointHostBuffers.Ensure(ref buf.DeltaStarts, m);
        JointHostBuffers.Ensure(ref buf.TopCounts, m);
        JointHostBuffers.Ensure(ref buf.AllOff, totalOff);
        JointHostBuffers.Ensure(ref buf.AllTerms, Math.Max(1, totalTerms));
        JointHostBuffers.Ensure(ref buf.AllRhs, totalRhs);
        JointHostBuffers.Ensure(ref buf.TopScores, topScoresLen);
        JointHostBuffers.Ensure(ref buf.TopDelta, topDeltaLen);

        int offCur = 0, termCur = 0, rhsCur = 0, scoreCur = 0, deltaCur = 0;
        for (int k = 0; k < m; k++)
        {
            var sys = systems[active[k]];
            int keep = sys.ShortlistSize;
            buf.Primes[k] = sys.P;
            buf.Rows[k] = 4096;
            buf.Cols[k] = sys.Cols;
            buf.Sides[k] = 1;
            buf.Trials[k] = sys.Trials;
            buf.Passes[k] = 2;
            buf.Keep[k] = keep;
            buf.Seeds[k] = sys.Seed;
            sys.Offsets.CopyTo(buf.AllOff, offCur);
            sys.PackedTerms.CopyTo(buf.AllTerms.AsSpan(termCur));
            sys.Rhs.CopyTo(buf.AllRhs, rhsCur);
            buf.ScoreStarts[k] = scoreCur;
            buf.DeltaStarts[k] = deltaCur;
            offCur += sys.Cols + 1;
            termCur += sys.PackedTerms.Length;
            rhsCur += 4096;
            scoreCur += keep;
            deltaCur += sys.Cols * keep;
        }

        Phases.Add(Phases.Pack, packStart);
        long planStart = Phases.Mark();
        beforeLaunch?.Invoke();
        Phases.Add(Phases.Plan, planStart);

        long gpuStart = Phases.Mark();
        float batchMs;
        fixed (int* pPrimes = buf.Primes, pRows = buf.Rows, pCols = buf.Cols, pSides = buf.Sides,
               pTrials = buf.Trials, pPasses = buf.Passes, pKeep = buf.Keep)
        fixed (uint* pSeeds = buf.Seeds)
        fixed (int* pOff = buf.AllOff, pTerms = buf.AllTerms, pScores = buf.TopScores, pCounts = buf.TopCounts)
        fixed (byte* pRhs = buf.AllRhs, pDelta = buf.TopDelta)
        {
            int rc = MatrixMath.FieldKernels.FieldModesTop(m, pPrimes, pRows, pCols, pSides, pTrials, pPasses,
                pKeep, pSeeds, pOff, pTerms, pRhs, pDelta, pScores, pCounts, out batchMs);
            if (rc != 0)
                throw new InvalidOperationException($"CUDA joint batch solve failed ({rc})");
        }
        Phases.Add(Phases.Gpu, gpuStart);
        long replayStart = Phases.Mark();
        float perMs = batchMs / m;
        int[] activeArr = active[..m].ToArray();
        int[] keeps = buf.Keep;
        int[] scoreStarts = buf.ScoreStarts;
        int[] deltaStarts = buf.DeltaStarts;
        int[] topCounts = buf.TopCounts;
        int[] topScores = buf.TopScores;
        byte[] topDelta = buf.TopDelta;
        if (m == 1)
        {
            int idx = activeArr[0];
            var sys = systems[idx];
            var (y, err) = ReplayJointTop(sys, topDelta.AsSpan(0, sys.Cols * keeps[0]), topScores.AsSpan(0, keeps[0]), topCounts[0]);
            results[idx] = (y, err, perMs);
        }
        else
        {
            Parallel.For(0, m, k =>
            {
                int idx = activeArr[k];
                var sys = systems[idx];
                int kp = keeps[k];
                var (y, err) = ReplayJointTop(sys,
                    topDelta.AsSpan(deltaStarts[k], sys.Cols * kp),
                    topScores.AsSpan(scoreStarts[k], kp),
                    topCounts[k]);
                results[idx] = (y, err, perMs);
            });
        }
        Phases.Add(Phases.Process, replayStart);
        return;
    }

    // One leg per distinct product or signed orbit. Holding the other
    // two fixed makes this an exact linear system even for mixed modes.
    // Each column collects all coincident images before reducing modulo p.
    private static (int[] X, int Errors, float Ms) JointStep(int[] x, int p, int[] starts,
        int[] axes, int[][]? images, int seed, int trials, int[]?[][]? blocks = null, Func<int[], bool>? accept = null,
        int maxDistinct = DefaultJointMaxDistinct) =>
        JointBatchStep([PrepareJoint(x, p, starts, axes, images, seed, trials, blocks, accept, maxDistinct)])[0];
}
