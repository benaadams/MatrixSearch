using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Compares optimized field operations to scalar contraction.</summary>
public sealed class PrimeArithmeticTests
{
    /// <summary>Checks canonical, signed and large-modulus paths, including overflow limits.</summary>
    [Theory]
    [InlineData(0, 2, false)]
    [InlineData(39, 2, false)]
    [InlineData(40, 3, false)]
    [InlineData(44, 5, false)]
    [InlineData(40, 7, false)]
    [InlineData(40, 11, false)]
    [InlineData(46, 13, false)]
    [InlineData(64, 13, false)]
    [InlineData(30, 14, false)]
    [InlineData(64, 14, false)]
    [InlineData(30, 15, false)]
    [InlineData(64, 15, false)]
    [InlineData(64, 17, false)]
    [InlineData(64, 256, false)]
    [InlineData(65, 11, false)]
    [InlineData(47, 257, false)]
    [InlineData(44, 1_000_003, true)]
    public void ResidualMatchesScalarContraction(int rank, int modulus, bool signed)
    {
        var random = new Random(71);
        int[] factors = new int[48 * rank];
        for (int i = 0; i < factors.Length; i++)
        {
            factors[i] = rank == 64
                ? modulus - 1
                : random.Next(signed ? -modulus : 0, modulus);
        }
        var expected = ScalarResidual(factors, modulus);
        int[] destination = new int[4096];
        Array.Fill(destination, -1);
        RankGpu.FieldResidual(factors, modulus, destination);
        Assert.Equal(expected, destination);
        Assert.Equal(expected, RankGpu.FieldResidual(factors, modulus));
        Assert.Equal(expected.Count(v => v != 0), RankGpu.CountFieldErrors(factors, modulus));
    }

    /// <summary>Worst-case all-(p-1) products at moduli 13..15 must not overflow the 16-bit residual accumulator.</summary>
    [Theory]
    [InlineData(38, 13)]
    [InlineData(30, 14)]
    [InlineData(24, 15)]
    [InlineData(30, 15)]
    [InlineData(64, 15)]
    public void SmallModulusAllMaxCoefficientsDoNotOverflowResidualAccumulator(int rank, int modulus)
    {
        int[] factors = new int[48 * rank];
        Array.Fill(factors, modulus - 1);
        int[] expected = ScalarResidual(factors, modulus);
        int expectedErrors = expected.Count(v => v != 0);
        if (rank == 30 && modulus == 15)
            Assert.Equal(64, expectedErrors);

        int[] actual = RankGpu.FieldResidual(factors, modulus);
        Assert.Equal(expected, actual);
        Assert.Equal(expectedErrors, RankGpu.CountFieldErrors(factors, modulus));

        byte[] bytes = new byte[4096];
        RankGpu.FieldResidualBytes(factors, modulus, bytes);
        for (int i = 0; i < 4096; i++)
            Assert.Equal((byte)expected[i], bytes[i]);
    }

    /// <summary>Checks every fibre and each block gate on clean and damaged inputs.</summary>
    [Fact]
    public void ModePreparationAndBlockScreensAgreeWithIndependentScores()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "clean_lower40_45.json")));
        var lanes = doc.RootElement.GetProperty("Live").GetProperty("PrimeLanes");
        foreach (var lane in lanes.EnumerateArray())
        {
            int p = lane.GetProperty("P").GetInt32();
            var factors = lane.GetProperty("FeasibleBest").Deserialize<int[]>()!;
            var residual = ScalarResidual(factors, p);
            for (int axis = 0; axis < 3; axis++)
            {
                var mode = RankGpu.LiveState.PrepareModeSystem(factors, p, axis, 11, 32);
                int[] scores = new int[16];
                var expected = new byte[4096];
                for (int u = 0; u < residual.Length; u++)
                {
                    int i = (u >> (8 - 4 * axis)) & 15;
                    int j = (u >> (8 - 4 * ((axis + 1) % 3))) & 15;
                    int k = (u >> (8 - 4 * ((axis + 2) % 3))) & 15;
                    expected[256 * i + 16 * j + k] = (byte)residual[u];
                    if (residual[u] != 0)
                        scores[i]++;
                }
                Assert.Equal(expected, mode.Rhs);
                Assert.Equal(scores, mode.OrigFibreScore);
            }

            CheckBlockScreens(factors, p, residual);
            // Delete one whole row in one leg to force deficient blocks and co-loop covers.
            for (int t = 0; t < factors.Length; t += 48)
                Array.Clear(factors, t, 4);
            CheckBlockScreens(factors, p, ScalarResidual(factors, p));
        }
    }

    private static void CheckBlockScreens(int[] factors, int p, int[] residual)
    {
        int[] basis = RankGpu.LiveState.IdentityFrame48();
        basis[1] = 1;
        basis[23] = p - 1;
        var summary = RankGpu.LiveState.Evaluate216(factors, p, basis, residual);
        RankGpu.LiveState.Evaluate216FastGate(factors, p, basis, out int deficient, out int spanDeficient);
        Assert.Equal(summary.DeficientBlocks, deficient);
        Assert.Equal(summary.SpanDeficientBlocks, spanDeficient);

        // Include noncanonical representatives of zero in the dual-frame check.
        int[] shifted = Array.ConvertAll(factors, v => v - p);
        var reference = RankGpu.LiveState.Evaluate216(shifted, p, basis, residual);
        Assert.Equal(reference.CoLoopCovers, summary.CoLoopCovers);
        Assert.Equal(reference.DeficientBlockIds, summary.DeficientBlockIds);
        Assert.Equal(reference.DeficientActiveMasks, summary.DeficientActiveMasks);
        Assert.Equal(reference with
        {
            CoLoopCovers = summary.CoLoopCovers,
            DeficientBlockIds = summary.DeficientBlockIds,
            DeficientActiveMasks = summary.DeficientActiveMasks
        }, summary);
    }

    private static int[] ScalarResidual(int[] x, int p)
    {
        var result = new int[4096];
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++)
                for (int k = 0; k < 16; k++)
                {
                    long value = i % 4 == j / 4 && j % 4 == k / 4 && k % 4 == i / 4 ? 1 : 0;
                    for (int t = 0; t < x.Length; t += 48)
                        value = (value - (long)x[t + i] * x[t + 16 + j] % p * x[t + 32 + k]) % p;
                    result[256 * i + 16 * j + k] = (int)(value < 0 ? value + p : value);
                }
        return result;
    }
}
