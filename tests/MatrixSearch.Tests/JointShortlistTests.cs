using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks guarded Joint replay against the raw and compacted finalist orders.</summary>
public sealed class JointShortlistTests
{
    /// <summary>Only exhaust the tied prefix when every earlier distinct finalist fails.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(24)]
    [InlineData(25)]
    [InlineData(48)]
    [InlineData(49)]
    public void FirstAcceptedDistinctTrialWins(int firstValid)
    {
        int calls = 0;
        var cache = new JointResidual(7);
        var prep = PrepareJoint(Parent(), 7, [0], [0], null, 1, 50,
            accept: _ => ++calls >= firstValid, scoreCeiling: 64, residual: cache);
        Assert.Equal(48, prep.ShortlistSize);
        byte[] delta = TiedDeltas(49);
        int[] scores = Enumerable.Repeat(64, 50).ToArray();
        int expectedCalls = Math.Min(firstValid, 48);
        var expectedTail = (Math.Max(0, expectedCalls - 24), firstValid is > 24 and <= 48);

        // Duplicate the first raw trial. It must not consume a guard check.
        byte[] raw = [.. delta.AsSpan(0, 16), .. delta];
        var full = ReplayJoint(prep, raw, scores);
        Assert.Equal(expectedCalls, calls);
        Assert.Equal(expectedTail, cache.ShortlistTail);
        calls = 0;
        var top = ReplayJointTop(prep, delta, scores, prep.ShortlistSize);
        Assert.Equal(expectedCalls, calls);
        Assert.Equal(expectedTail, cache.ShortlistTail);
        Assert.Equal(full.X, top.X);
        Assert.Equal(full.Errors, top.Errors);
        if (firstValid > 48)
        {
            Assert.Same(prep.X, top.X);
            Assert.Equal(63, top.Errors);
        }
        else
        {
            int[] expected = Parent();
            expected[1 + (firstValid - 1) / 6] = 1 + (firstValid - 1) % 6;
            Assert.Equal(expected, top.X);
            Assert.Equal(64, top.Errors);
        }
    }

    /// <summary>Honor short GPU results, a finite ceiling and per-pass counter resets.</summary>
    [Fact]
    public void OnlyReturnedInCeilingFinalistsCount()
    {
        var cache = new JointResidual(7);
        int calls = 0;
        var prep = PrepareJoint(Parent(), 7, [0], [0], null, 1, 48,
            accept: _ => ++calls > 25, scoreCeiling: 64, residual: cache);
        byte[] delta = TiedDeltas(48);
        int[] scores = Enumerable.Repeat(64, 48).ToArray();
        var result = ReplayJointTop(prep, delta, scores, 25);
        Assert.Same(prep.X, result.X);
        Assert.Equal(25, calls);
        Assert.Equal((1, false), cache.ShortlistTail);

        cache.PrepareRhs(prep.X, 7, null);
        Assert.Equal((0, false), cache.ShortlistTail);
        calls = 0;
        Array.Fill(scores, 65, 24, 24);
        result = ReplayJointTop(prep, delta, scores, 48);
        Assert.Same(prep.X, result.X);
        Assert.Equal(24, calls);
        Assert.Equal((0, false), cache.ShortlistTail);
    }

    /// <summary>Retain explicit guard caps and the signed and tied GPU output sizes.</summary>
    [Theory]
    [InlineData(2, 48)]
    [InlineData(24, 48)]
    [InlineData(128, 144)]
    [InlineData(256, 256)]
    public void ExplicitLimitsRemainIndependent(int limit, int keep)
    {
        var cache = new JointResidual(7);
        int calls = 0;
        var prep = PrepareJoint(Parent(), 7, [0], [0], null, 1, 512,
            accept: _ => ++calls == 50, maxDistinct: limit, residual: cache);
        Assert.Equal(keep, prep.ShortlistSize);
        int[] scores = Enumerable.Repeat(64, 50).ToArray();
        var result = ReplayJointTop(prep, TiedDeltas(50), scores, Math.Min(50, keep));
        Assert.Equal(Math.Min(limit, 50), calls);
        Assert.Equal(limit < 50 ? 63 : 64, result.Errors);
        Assert.Equal((0, false), cache.ShortlistTail);
    }

    /// <summary>A zero leg invalidates a tail candidate before its custom guard runs.</summary>
    [Fact]
    public void TailRejectsMissingProducts()
    {
        int calls = 0;
        var cache = new JointResidual(7);
        var prep = PrepareJoint(Parent(), 7, [0], [0], null, 1, 26,
            accept: _ => ++calls == 25, residual: cache);
        byte[] delta = TiedDeltas(26);
        delta.AsSpan(24 * 16, 16).Clear();
        delta[24 * 16] = 6;
        var result = ReplayJointTop(prep, delta, Enumerable.Repeat(64, 26).ToArray(), 26);
        Assert.Equal(25, calls);
        Assert.Equal((2, true), cache.ShortlistTail);
        Assert.Equal(2, result.X[5]);
    }

    /// <summary>Verify zero scores before the guard and recompute scores for accepted tail candidates.</summary>
    [Fact]
    public void InvalidScoresCannotBypassReplay()
    {
        int calls = 0;
        var prep = PrepareJoint(Parent(), 7, [0], [0], null, 1, 25, accept: _ => ++calls == 25);
        byte[] delta = TiedDeltas(25);
        int[] scores = Enumerable.Repeat(64, 25).ToArray();
        scores[^1] = 0;
        Assert.Throws<InvalidDataException>(() => ReplayJoint(prep, delta, scores));
        Assert.Equal(0, calls);
        scores[^1] = 65;
        Assert.Throws<InvalidDataException>(() => ReplayJointTop(prep, delta, scores, 25));
        Assert.Equal(25, calls);
    }

    /// <summary>Keep an unchanged continuation while offering the first changed, verified tie.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ChangedTiePreservesContinuation(bool compact)
    {
        int[] x = Parent();
        x[1] = 1;
        int calls = 0;
        var cache = new JointResidual(7);
        var prep = PrepareJoint(x, 7, [0], [0], null, 1, 5, accept: y =>
        {
            calls++;
            return y[1] != 2;
        }, residual: cache, collectChangedTie: true);
        byte[] delta = [.. new byte[16], .. TiedDeltas(3)];
        var result = compact
            ? ReplayJointTop(prep, delta, [64, 64, 64, 64], 4)
            : ReplayJoint(prep, [.. new byte[16], .. delta], [64, 64, 64, 64, 64]);
        Assert.Equal(3, calls);
        Assert.Equal(x, result.X);
        Assert.Equal(1, result.X[1]);
        Assert.Equal(64, result.Errors);
        Assert.Equal((0, false), cache.ShortlistTail);
        Assert.Equal(2, cache.ChangedTie?.Tried);
        int[] tie = Assert.IsType<int[]>(cache.ChangedTie?.Candidate);
        Assert.Equal(3, tie[1]);
        Assert.Equal(FieldResidual(tie, 7), cache.For(tie, 7));
        Assert.Null(cache.For(result.X, 7));
        Assert.Equal(prep.Rhs.ToArray(), cache.PrepareRhs(result.X, 7, null));
        Assert.Null(cache.ChangedTie);
    }

    /// <summary>Extra guard checks share the original limit and stop before a higher score.</summary>
    [Theory]
    [InlineData(false, 3, 64, 1)]
    [InlineData(true, 1, 64, 1)]
    [InlineData(true, 3, 65, 2)]
    [InlineData(true, 2, 64, 2)]
    public void ChangedTieHonorsGuardBudget(bool enabled, int limit, int lastScore, int expectedCalls)
    {
        int[] x = Parent();
        x[1] = 1;
        int calls = 0;
        var cache = new JointResidual(7);
        var prep = PrepareJoint(x, 7, [0], [0], null, 1, 3, accept: _ => ++calls != 2,
            maxDistinct: limit, residual: cache, collectChangedTie: enabled);
        byte[] delta = [.. new byte[16], .. TiedDeltas(2)];
        var result = ReplayJointTop(prep, delta, [64, 64, lastScore], 3);
        Assert.Equal(x, result.X);
        Assert.Equal(expectedCalls, calls);
        Assert.Equal(enabled, cache.ChangedTie.HasValue);
        Assert.Null(cache.ChangedTie?.Candidate);
    }

    /// <summary>Only an unchanged guarded winner with an archive destination starts a tie search.</summary>
    [Theory]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    [InlineData(false, true, true)]
    public void TieSearchRequiresAnEligibleWinner(bool guard, bool destination, bool unchanged)
    {
        int[] x = Parent();
        x[1] = 1;
        int calls = 0;
        var cache = new JointResidual(7);
        var prep = PrepareJoint(x, 7, [0], [0], null, 1, 2,
            accept: guard ? _ => ++calls > 0 : null, residual: destination ? cache : null, collectChangedTie: true);
        // Trial two has a deliberately bad score and must never be replayed.
        byte[] delta = new byte[32];
        if (!unchanged)
            delta[1] = 1;
        delta[17] = 6;
        var result = ReplayJointTop(prep, delta, [64, 64], 2);
        Assert.Equal(unchanged ? 1 : 2, result.X[1]);
        Assert.Equal(guard ? 1 : 0, calls);
        Assert.Null(cache.ChangedTie);
    }

    /// <summary>Recompute the residual of a changed tie before offering it.</summary>
    [Fact]
    public void ChangedTieRejectsInvalidScore()
    {
        var prep = PrepareJoint(Parent(), 7, [0], [0], null, 1, 2,
            accept: _ => true, residual: new(7), collectChangedTie: true);
        byte[] delta = [.. new byte[16], .. TiedDeltas(1)];
        Assert.Throws<InvalidDataException>(() => ReplayJointTop(prep, delta, [63, 63], 2));
    }

    // This product covers one of 64 target entries. Each delta adds a single
    // off-target entry without touching the covered one, so all trials tie at 64.
    private static int[] Parent()
    {
        var x = new int[48];
        x[0] = x[16] = x[32] = 1;
        return x;
    }

    private static byte[] TiedDeltas(int count)
    {
        var delta = new byte[16 * count];
        for (int i = 0; i < count; i++)
            delta[16 * i + 1 + i / 6] = (byte)(1 + i % 6);
        return delta;
    }
}
