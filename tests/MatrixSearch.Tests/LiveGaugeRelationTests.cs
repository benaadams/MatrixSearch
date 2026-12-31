using System.Numerics;
using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Tests rational reconstruction and the per-candidate work limit.</summary>
public sealed class LiveGaugeRelationTests
{
    /// <summary>Check accepted ratios near both ends of the denominator range and at the last vector lane.</summary>
    [Theory]
    [InlineData(1e-10)]
    [InlineData(1e-7)]
    public void AdmitsCommonDenominatorsAtTheToleranceBoundary(double tolerance)
    {
        var rng = new Random(1729);
        double[] ratios = new double[16];
        foreach (int q in new[] { 2, 3, 7, 16, 19, 31, 316, 2573, 65521, 65533, 65534, 65535, 65536 })
        {
            for (int i = 0; i < ratios.Length; i++)
            {
                double x = (double)rng.Next(1, q) / q;
                double y = i % 2 == 0 ? x + tolerance : x - tolerance;
                if (Math.Abs(x - y) > tolerance)
                    y = y > x ? Math.BitDecrement(y) : Math.BitIncrement(y);
                ratios[i] = i % 3 == 0 ? -y : y;
                Assert.True(Math.Abs(y - Math.Round(q * y) / q) <= tolerance);
            }
            Assert.True(LiveGauge.MayFitTogether(ratios, tolerance));
        }
    }

    /// <summary>Reject a proven miss without borrowing the next leg's reconstruction budget.</summary>
    [Fact]
    public void ExcludesIncompatibleRationalCoordinates()
    {
        // The common denominator 257 * 263 exceeds the bound. A different
        // fraction of height at most 65536 is at least 1 / (263 * 65536) away.
        double[] ratios = [0, 1, -1, 1d / 257, -1d / 257, 1d / 263];
        if (Vector.IsHardwareAccelerated)
            Assert.False(LiveGauge.MayFitTogether(ratios, 1e-10));
        Assert.True(LiveGauge.MayFitTogether(ratios, 1e-5));
        int budget = 2;
        Assert.Equal(0, LiveGauge.Height(ratios, 1e-10, ref budget));
        Assert.Equal(1, budget);
    }

    /// <summary>Later attempts may reuse the scratch buffers but must not overwrite inputs or previous hits.</summary>
    [Fact]
    public void OwnsSuccessfulRecoveryAcrossRejectedInputs()
    {
        using var stream = SolverTables.Embedded("RankOrbitSeeds.json");
        using var document = JsonDocument.Parse(stream);
        double[] x = document.RootElement.GetProperty("Sixteenths").EnumerateArray()
            .Select(c => c.GetInt32() / 16d).ToArray();
        var original = x.ToArray();
        int[] result = Assert.IsType<int[]>(LiveGauge.Recover(x));
        int[] snapshot = result.ToArray();
        var invalid = x.ToArray();
        invalid.AsSpan(16, 16).Clear();
        Assert.Null(LiveGauge.Recover(invalid));
        Assert.Equal(snapshot, LiveGauge.Recover(x));
        Assert.Equal(snapshot, result);
        Assert.Equal(original, x);
    }

    /// <summary>Fitting samples at most four values. Validation checks every coordinate.</summary>
    [Fact]
    public void DenominatorUsesTheFirstFourDistinctInteriorCoordinates()
    {
        const double tolerance = 1e-10;
        double[] ratios = [0, 1, -1, tolerance, 1 - tolerance, 1d / 17, -1d / 17, 1d / 17,
            1d / 19, 2d / 23, 3d / 17, 1d / 31];

        Assert.Equal(1, LiveGauge.Lattice(ratios[..5], tolerance));
        Assert.Equal(17, LiveGauge.Lattice(ratios[..8], tolerance));
        Assert.Equal(17 * 19, LiveGauge.Lattice(ratios[..9], tolerance));
        Assert.Equal(17 * 19 * 23, LiveGauge.Lattice(ratios, tolerance));

        // The last coordinate is outside the sample, but Height must still check it.
        int budget = 1;
        Assert.Equal(0, LiveGauge.Height(ratios, tolerance, ref budget));
        Assert.Equal(0, budget);
    }

    /// <summary>Reuse a successful denominator without spending a second budget entry.</summary>
    [Fact]
    public void FittedDenominatorConsumesOnlyOneAttempt()
    {
        double[] ratios = [1, .34493212852756405, .4145547773212692, .46835480934725426, .6487298000214645];
        int budget = 1;
        Assert.Equal(316, LiveGauge.Height(ratios, 1e-5, ref budget));
        Assert.Equal(0, budget);
        Assert.Equal(0, LiveGauge.Height(ratios, 1e-5, ref budget));
    }

    /// <summary>A convergent passing the exact division tolerance must not be rejected by multiplication rounding.</summary>
    [Fact]
    public void AcceptsConvergentAtExactDivisionToleranceBoundary()
    {
        double[] ratios = new double[16];
        ratios[0] = 1;
        ratios[1] = .2;
        ratios[2] = .4;
        ratios[3] = .6;
        ratios[4] = .8;
        ratios[5] = 64d / 545 + 1e-10;
        int budget = 48;
        Assert.Equal(545, LiveGauge.Height(ratios, 1e-10, ref budget));
    }
}
