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
