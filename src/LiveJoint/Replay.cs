using System.Runtime.InteropServices;

internal static partial class RankGpu
{
    internal static (int[] X, int Errors) ReplayJoint(JointPrepared prep, ReadOnlySpan<byte> delta, ReadOnlySpan<int> scores)
    {
        int n = prep.Cols, trials = prep.Trials;
        // Match CUDA compaction's (score, trial) order even across a tied cutoff.
        var order = new (int Score, int Trial)[trials];
        for (int i = 0; i < trials; i++)
            order[i] = (scores[i], i);
        Array.Sort(order);
        int[]? y = null;
        // Deduplicate raw proposals before applying the same limit as compacted replay.
        int maxDistinct = prep.ReplayLimit;
        Span<int> seenIdx = stackalloc int[maxDistinct];
        Span<int> seenScore = stackalloc int[maxDistinct];
        Span<ulong> seenHash = stackalloc ulong[maxDistinct];
        int distinctChecked = 0;
        foreach (var (sc, i) in order)
        {
            if (sc > prep.ScoreCeiling || distinctChecked >= maxDistinct)
                break;
            int baseOff = n * i;
            var slice = delta.Slice(baseOff, n);
            if (sc > 0 && prep.Accept != null)
            {
                ulong h = 14695981039346656037UL;
                var words = MemoryMarshal.Cast<byte, ulong>(slice);
                for (int w = 0; w < words.Length; w++)
                    h = unchecked((h ^ words[w]) * 1099511628211UL);
                for (int j = words.Length * 8; j < n; j++)
                    h = unchecked((h ^ slice[j]) * 1099511628211UL);
                bool dup = false;
                for (int s = distinctChecked - 1; s >= 0; s--)
                {
                    if (seenScore[s] != sc)
                        continue;
                    if (seenHash[s] == h && delta.Slice(n * seenIdx[s], n).SequenceEqual(slice))
                    {
                        dup = true;
                        break;
                    }
                }
                if (dup)
                    continue;
                seenScore[distinctChecked] = sc;
                seenHash[distinctChecked] = h;
                seenIdx[distinctChecked] = i;
                distinctChecked++;
            }
            y ??= new int[prep.X.Length];
            if (TryReplayJointDelta(prep, slice, sc, y))
                return FinishJointReplay(prep, distinctChecked, y, sc);
        }
        return FinishJointReplay(prep, distinctChecked);
    }

    internal static (int[] X, int Errors) ReplayJointTop(JointPrepared prep, ReadOnlySpan<byte> topDelta, ReadOnlySpan<int> topScores, int kept)
    {
        int n = prep.Cols;
        int[]? y = null;
        int maxDistinct = prep.ReplayLimit;
        int distinctChecked = 0;
        // CUDA has already sorted and deduplicated these finalists. The first
        // success wins, so only a rejected prefix can reach the remaining slots.
        for (int q = 0; q < kept; q++)
        {
            int sc = topScores[q];
            if (sc > prep.ScoreCeiling)
                break;
            if (sc > 0 && prep.Accept != null)
            {
                if (distinctChecked >= maxDistinct)
                    break;
                distinctChecked++;
            }
            var slice = topDelta.Slice(q * n, n);
            y ??= new int[prep.X.Length];
            if (TryReplayJointDelta(prep, slice, sc, y))
                return FinishJointReplay(prep, distinctChecked, y, sc);
        }
        return FinishJointReplay(prep, distinctChecked);
    }

    private static (int[] X, int Errors) FinishJointReplay(JointPrepared prep, int checkedCount,
        int[]? accepted = null, int score = 0)
    {
        // Each window owns its residual until the scheduler joins the replay workers.
        if (prep.Residual is { } residual)
            residual.ShortlistTail = prep.MaxDistinct == DefaultJointMaxDistinct && checkedCount > JointReplayPrefix
                ? (checkedCount - JointReplayPrefix, accepted != null) : default;
        return accepted != null ? (accepted, score) : (prep.X, prep.Rhs.Length - prep.Rhs.AsSpan().Count((byte)0));
    }

    private static bool TryReplayJointDelta(JointPrepared prep, ReadOnlySpan<byte> slice, int score, int[] y)
    {
        int p = prep.P;
        prep.X.CopyTo(y, 0);
        for (int j = 0; j < slice.Length; j++)
        {
            int v = slice[j];
            if (v == 0)
                continue;
            int start = prep.Starts[j / 16], col = prep.Axes[j / 16] * 16 + j % 16;
            int[]? image = (prep.Blocks?[j / 16] ?? prep.Images)?[col];
            if (image == null)
                y[start + col] = (y[start + col] + v) % p;
            else
                for (int u = 0; u < image.Length; u++)
                    y[start + u] = (y[start + u] + v * image[u]) % p;
        }
        if (score != 0 && (!HasProducts(y) || prep.Accept?.Invoke(y) == false))
            return false;
        // Even a zero score must be checked against the independently rebuilt tensor.
        int[] residual = prep.Residual?.Compute(y, p) ?? FieldResidual(y, p);
        if (residual.Length - residual.AsSpan().Count(0) != score)
            throw new InvalidDataException("Joint field replay");
        return true;
    }
}
