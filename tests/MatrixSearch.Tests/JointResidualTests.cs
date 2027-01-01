using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks slot-local Joint residual reuse through rotation and finalist replay.</summary>
public sealed class JointResidualTests
{
    /// <summary>Match fresh systems on accepted, rejected and empty passes, including sparse parent input.</summary>
    [Theory]
    [InlineData(2)]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void RotatedSystemsPreserveRhsColumnsAndFinalistOrder(int p)
    {
        var cache = new JointResidual(p);
        int[] x = Schoolbook(46);
        int[] residual = FieldResidual(x, p);
        int[] support = Enumerable.Range(0, residual.Length).Where(i => residual[i] != 0)
            .Select(i => (i << 8) | residual[i]).ToArray();
        byte[]? firstRhs = null;
        int[]? firstResidual = null;
        for (int pass = 0; pass < 4; pass++)
        {
            int axis = pass % 3;
            int[] axes = [axis, (axis + 1) % 3, (axis + 2) % 3];
            int[] starts = [0, 48, 96];
            int attempts = 0;
            bool Accept(int[] _) => ++attempts == 2 && pass != 1;
            var prepared = PrepareJoint(x, p, starts, axes, null, 7, 2, accept: Accept,
                knownSparseSupport: pass == 0 ? support : null, residual: cache);
            var reference = PrepareJoint(x, p, starts, axes, null, 7, 2);
            Assert.Equal(reference.Rhs, prepared.Rhs);
            Assert.Equal(reference.Offsets, prepared.Offsets);
            Assert.Equal(reference.Terms, prepared.Terms);
            firstRhs ??= prepared.Rhs;
            Assert.Same(firstRhs, prepared.Rhs);

            var delta = new byte[prepared.Cols * 2];
            delta[1] = 1;
            delta[prepared.Cols + 2 + pass] = 1;
            int[] expected = (int[])x.Clone();
            expected[axis * 16 + 2 + pass] = 1;
            int[] expectedResidual = FieldResidual(expected, p);
            int score = expectedResidual.Count(v => v != 0);
            var result = ReplayJointTop(prepared, delta, [score, score], pass == 3 ? 0 : 2);
            Assert.Equal(pass == 3 ? 0 : 2, attempts);
            if (pass is 1 or 3)
            {
                Assert.Same(x, result.X);
                Assert.Equal(residual.Count(v => v != 0), result.Errors);
            }
            else
            {
                Assert.Equal(expected, result.X);
                Assert.Equal(score, result.Errors);
                Assert.Null(cache.For(x, p));
                x = result.X;
                residual = expectedResidual;
            }
            int[] verified = Assert.IsType<int[]>(cache.For(x, p));
            Assert.Equal(residual, verified);
            firstResidual ??= verified;
            Assert.Same(firstResidual, verified);
        }
    }

    /// <summary>Reject invalid scores even when the initial candidate has a cached residual.</summary>
    [Fact]
    public void ExactReplayChecksTheTensorBeforeAcceptingZero()
    {
        const int p = 7;
        var cache = new JointResidual(p);
        int[] x = Schoolbook(64);
        x[2] = 1;
        cache.Compute(x, p);
        var prep = PrepareJoint(x, p, [0], [0], null, 3, 1, accept: _ => false, residual: cache);
        Assert.Throws<InvalidDataException>(() => ReplayJointTop(prep, new byte[16], [0], 1));
        var delta = new byte[16];
        delta[2] = p - 1;
        var result = ReplayJointTop(prep, delta, [0], 1);
        Assert.Equal(0, result.Errors);
        Assert.Equal(Schoolbook(64), result.X);
        Assert.Equal(new int[4096], cache.For(result.X, p));
    }

    /// <summary>A transformed candidate must use its own residual even with the same modulus.</summary>
    [Fact]
    public void BasisChangeCannotReuseTheRawResidual()
    {
        const int p = 7;
        int[] x = Schoolbook(46);
        var cache = new JointResidual(p);
        int[] raw = cache.Compute(x, p);
        int[] frame = LiveState.IdentityFrame48();
        frame[3] = 2;
        int[] transformed = LiveState.ApplyBasisFrame(x, frame, p);
        Assert.NotEqual(raw, FieldResidual(transformed, p));
        Assert.Null(cache.For(transformed, p));
        Assert.Null(cache.For(x, 11));
        var expected = PrepareJoint(transformed, p, [0], [0], null, 4, 1);
        var actual = PrepareJoint(transformed, p, [0], [0], null, 4, 1, residual: cache);
        Assert.Equal(expected.Rhs, actual.Rhs);
        Assert.Throws<ArgumentOutOfRangeException>(() => PrepareJoint(x, 11, [0], [0], null, 4, 1, residual: cache));
    }

    private static int[] Schoolbook(int rank)
    {
        int[] x = new int[rank * 48];
        for (int t = 0; t < rank; t++)
        {
            int i = t / 16, j = t / 4 % 4, k = t % 4;
            x[t * 48 + 4 * i + j] = x[t * 48 + 16 + 4 * j + k] = x[t * 48 + 32 + 4 * k + i] = 1;
        }
        return x;
    }
}
