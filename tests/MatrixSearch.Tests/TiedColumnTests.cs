using Xunit;
using ModularOrbit = RankGpu.LiveModularOrbit;

namespace MatrixSearch.Tests;

/// <summary>Checks packed GPU input on the CPU, including reuse across different orbit layouts.</summary>
public sealed class TiedColumnTests
{
    /// <summary>Each sparse tied column must reproduce a unit change to its representative.</summary>
    [Theory]
    [InlineData("A4", 45, 7)]
    [InlineData("H8", 44, 11)]
    [InlineData("SkewS3", 42, 13)]
    [InlineData("H8", 40, 7)]
    [InlineData("H4", 40, 11)]
    public void TiedBlocksMatchTensorDifferences(string name, int rank, int p)
    {
        var plan = new ModularOrbit.TiedPlan(name, p, rank);
        int[] x = plan.Draw(new Random(113 + rank));
        var workspace = new RankGpu.TiedColumnWorkspace();
        var actual = plan.Prepare(x, 42, 64, workspace);
        var standalone = plan.Prepare(x, 42, 64);

        Assert.Equal(standalone.Offsets, actual.Offsets);
        Assert.Equal(standalone.Rhs, actual.Rhs);
        Assert.True(actual.PackedTerms.SequenceEqual(standalone.Terms));
        CheckColumns(actual);
    }

    /// <summary>A shorter system in the same slot must exclude the stale tail and leave another slot intact.</summary>
    [Fact]
    public void ReuseAcrossSignedAndTiedSystemsKeepsSlotsIndependent()
    {
        const int p = 7;
        var first = new RankGpu.TiedColumnWorkspace();
        var second = new RankGpu.TiedColumnWorkspace();
        var plan = new ModularOrbit.TiedPlan("A4", p, 45);
        int[] x = plan.Draw(new Random(29));
        var tied = plan.Prepare(x, 113, 64, first);
        var expected = plan.Prepare(x, 113, 64);
        var concurrent = plan.Prepare(x, 113, 64, second);
        Assert.NotEmpty(tied.Terms);
        Assert.NotSame(tied.Terms, concurrent.Terms);
        Assert.NotSame(tied.Rhs, concurrent.Rhs);

        int[][] images = ModularOrbit.SignedColumns("H2", p);
        int[] signed = RankGpu.LiveState.SignedStart("H2", p, new Random(43));
        int[] starts = Enumerable.Range(0, signed.Length / images[0].Length).Select(i => i * images[0].Length).ToArray();
        int[] axes = starts.Select((_, i) => i % 3).ToArray();
        var next = RankGpu.PrepareJoint(signed, p, starts, axes, images, 121, 64, workspace: first);
        CheckColumns(next);

        var empty = plan.Prepare(new int[x.Length], 113, 64, first);
        Assert.Same(next.Terms, empty.Terms);
        Assert.Same(next.Rhs, empty.Rhs);
        Assert.True(empty.PackedTerms.IsEmpty);
        Assert.All(empty.Offsets, offset => Assert.Equal(0, offset));
        Assert.Equal(64, empty.Rhs.Count(v => v != 0));
        Assert.True(concurrent.PackedTerms.SequenceEqual(expected.Terms));
        Assert.Equal(expected.Rhs, concurrent.Rhs);
    }

    /// <summary>Unmapped and locked variables can share a system with nontrivial images.</summary>
    [Fact]
    public void TiedColumnsAllowDirectAndLockedCoordinates()
    {
        const int p = 7;
        int[] x = RankGpu.LiveState.SignedStart("H4", p, new Random(33));
        int[][] images = new int[48][];
        images[0] = [];
        images[1] = new int[2 * 48];
        images[1][1] = 1;
        images[1][48 + 2] = p - 1;
        var system = RankGpu.PrepareJoint(x, p, [0], [0], images, 124, 64);
        Assert.Equal(0, system.Offsets[1]);
        CheckColumns(system);
    }

    /// <summary>
    /// Four distinct rank-46 maps whose fourth axis plan overflows 64 unique product keys at the
    /// initial 256-key buffer boundary must stop deduplicating and fall back to the general emitter.
    /// </summary>
    [Fact]
    public void WideTiedMapsAtKeyBufferBoundaryFallbackCleanly()
    {
        const int p = 7;
        const int rank = 46;
        var rng = new Random(907);
        int[] x = new int[rank * 48];
        for (int t = 0; t < rank; t++)
            for (int m = 0; m < 3; m++)
                x[t * 48 + m * 16 + (t + m) % 16] = rng.Next(1, p);

        // First three maps fill 64 unique keys each (192 total); fourth map crosses 64 keys right at index 256.
        int[]?[][] blocks = new int[]?[4][];
        for (int slot = 0; slot < 4; slot++)
        {
            int[]?[] map = new int[]?[48];
            int keysPerMap = slot < 3 ? 64 : 70;
            for (int c = 0; c < 16; c++)
            {
                int[] img = new int[rank * 48];
                int startKey = c * 4;
                int endKey = slot == 3 && c == 15 ? keysPerMap : Math.Min(startKey + 4, keysPerMap);
                for (int k = startKey; k < endKey; k++)
                {
                    int prod = k % rank;
                    int leg = k / rank;
                    int coord = (k + slot) % 16;
                    img[prod * 48 + leg * 16 + coord] = (k % (p - 1)) + 1;
                }
                map[c] = img;
            }
            blocks[slot] = map;
        }

        int[] starts = [0, 0, 0, 0];
        int[] axes = [0, 0, 0, 0];
        var workspace = new RankGpu.TiedColumnWorkspace();
        var actual = RankGpu.PrepareJoint(x, p, starts, axes, null, 77, 64, blocks, workspace: workspace);
        var standalone = RankGpu.PrepareJoint(x, p, starts, axes, null, 77, 64, blocks);

        Assert.Equal(standalone.Offsets, actual.Offsets);
        Assert.Equal(standalone.Rhs, actual.Rhs);
        Assert.True(actual.PackedTerms.SequenceEqual(standalone.Terms));
        CheckColumns(actual);
    }

    private static void CheckColumns(RankGpu.JointPrepared system)
    {
        int p = system.P;
        int[] factors = new int[system.X.Length];
        Span<int> residual = stackalloc int[4096];
        int cursor = 0;
        var terms = system.PackedTerms;
        Assert.Equal(0, system.Offsets[0]);
        for (int col = 0; col < system.Cols; col++)
        {
            int slot = col / 16;
            int coordinate = 16 * system.Axes[slot] + col % 16;
            int[]? image = (system.Blocks?[slot] ?? system.Images)?[coordinate];
            var edit = factors.AsSpan(system.Starts[slot]);
            system.X.CopyTo(factors, 0);
            if (image == null)
                edit[coordinate] = (edit[coordinate] + 1) % p;
            else
                for (int k = 0; k < image.Length; k++)
                    edit[k] = (edit[k] + image[k]) % p;

            RankGpu.FieldResidual(factors, p, residual);
            for (int i = 0; i < residual.Length; i++)
            {
                int change = (system.Rhs[i] + p - residual[i]) % p;
                if (change == 0)
                    continue;
                int term = terms[cursor++];
                Assert.Equal((i << 4) | change, term >> 4);
                Assert.Equal(1, (term & 15) * change % p);
            }
            Assert.Equal(cursor, system.Offsets[col + 1]);
        }
        Assert.Equal(cursor, terms.Length);
    }
}
