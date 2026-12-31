using System.Text.Json;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Differential regression tests for replacement bounds over F_2 and ALS trajectory parity.</summary>
public sealed class LiveScheduleAndBoundsRegressionTests
{
    /// <summary>
    /// Over F_2, 4 is not invertible so the odd-prime target projection cannot run; calling
    /// MinReplacementBound must reject F_2 with ArgumentException instead of returning a spurious bound of 16.
    /// </summary>
    [Fact]
    public void ReplacementBoundRejectsBinaryFieldInsteadOfSpuriousSixteen()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/binary47.json")));
        var seeds = doc.RootElement.GetProperty("seeds");
        for (int s = 0; s < 5; s++)
        {
            int[] x = seeds[s].EnumerateArray().Select(v => v.GetInt32()).ToArray();
            Assert.Equal(0, CountFieldErrors(x, 2));
            x[0] ^= 1;
            Assert.True(CountFieldErrors(x, 2) > 0);
            Assert.Throws<ArgumentException>(() => RankGpu.LiveState.MinReplacementBound(x, 2));
        }
    }

    /// <summary>Odd small primes still use the fast replacement-bound projection and detect a single-product flip.</summary>
    [Theory]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(11)]
    [InlineData(13)]
    public void ReplacementBoundStillWorksForOddSmallPrimes(int p)
    {
        int[] x = LoadRank48Mod(p);
        Assert.Equal(0, CountFieldErrors(x, p));
        x[0] = (x[0] + 1) % p;
        Assert.Equal(1, RankGpu.LiveState.MinReplacementBound(x, p));
    }

    /// <summary>
    /// ALS must preserve exact IEEE-754 bit-for-bit trajectory equality against the reference reduction
    /// order across AVX-512, AVX2, 128-bit SIMD, and scalar runtimes.
    /// </summary>
    [Fact]
    public void AlsTrajectoryMatchesReferenceBitForBit()
    {
        double[] start = LoadFirst46ProductsAsDouble();
        const string schedule = "643766";

        double[] actualOne = LiveSchedule.ReplayAls(start, schedule, phases: 1, sweepsPerPhase: 1);
        double[] expectedOne = ReferenceAlsReplay(start, schedule, phases: 1, sweepsPerPhase: 1);
        AssertBitExact(expectedOne, actualOne);

        double[] actualFull = LiveSchedule.ReplayAls(start, schedule, phases: 6, sweepsPerPhase: 5);
        double[] expectedFull = ReferenceAlsReplay(start, schedule, phases: 6, sweepsPerPhase: 5);
        AssertBitExact(expectedFull, actualFull);
    }

    private static void AssertBitExact(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(
                BitConverter.DoubleToInt64Bits(expected[i]),
                BitConverter.DoubleToInt64Bits(actual[i]));
        }
    }

    // Exact reference implementation of main's ALS algorithm (Vector512.Sum tree order,
    // sequential Cholesky subtraction, non-FMA update and Add).
    private static double[] ReferenceAlsReplay(double[] start, string policy, int phases, int sweepsPerPhase)
    {
        (double Omega, double Prox, double Ridge)[] menu =
        [
            (1, 0, 0), (1.25, 0, 0), (1.5, 0, 0), (1.75, 0, 0),
            (1.6, .02, 0), (1.85, .1, 0), (1.4, 0, .003), (1.7, 0, .03)
        ];
        int rank = start.Length / 48;
        double[] x = [.. start];
        double[] lower = new double[rank * rank];
        double[] rhs = new double[16 * rank];

        static double RefDot(double[] a, int i, double[] b, int j)
        {
            double s0 = a[i] * b[j] + a[i + 8] * b[j + 8];
            double s1 = a[i + 1] * b[j + 1] + a[i + 9] * b[j + 9];
            double s2 = a[i + 2] * b[j + 2] + a[i + 10] * b[j + 10];
            double s3 = a[i + 3] * b[j + 3] + a[i + 11] * b[j + 11];
            double s4 = a[i + 4] * b[j + 4] + a[i + 12] * b[j + 12];
            double s5 = a[i + 5] * b[j + 5] + a[i + 13] * b[j + 13];
            double s6 = a[i + 6] * b[j + 6] + a[i + 14] * b[j + 14];
            double s7 = a[i + 7] * b[j + 7] + a[i + 15] * b[j + 15];
            return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
        }

        static void RefAdd(double[] y, int i, double scale, double[] src, int j)
        {
            for (int d = 0; d < 16; d++)
                y[i + d] += scale * src[j + d];
        }

        void Balance()
        {
            Span<double> lengths = stackalloc double[3];
            for (int p = 0; p < x.Length; p += 48)
            {
                double product = 1;
                for (int m = 0; m < 3; m++)
                {
                    int i = p + m * 16;
                    lengths[m] = Math.Sqrt(RefDot(x, i, x, i));
                    product *= lengths[m];
                }
                if (product < 1e-30)
                    continue;
                double common = Math.Cbrt(product);
                for (int m = 0; m < 3; m++)
                {
                    double scale = common / lengths[m];
                    int i = p + 16 * m;
                    for (int j = i; j < i + 16; j++)
                        x[j] *= scale;
                }
            }
        }

        bool Update(int a, int b, int c, (double Omega, double Prox, double Ridge) step)
        {
            for (int i = 0; i < rank; i++)
            {
                int p = i * 48, row = i * rank;
                for (int h = 0; h < 4; h++)
                    for (int k = 0; k < 4; k++)
                    {
                        double v = step.Prox * x[p + a + h * 4 + k];
                        for (int j = 0; j < 4; j++)
                            v += x[p + b + k * 4 + j] * x[p + c + j * 4 + h];
                        rhs[i * 16 + h * 4 + k] = v;
                    }

                for (int j = 0; j <= i; j++)
                {
                    double g = RefDot(x, p + b, x, j * 48 + b) * RefDot(x, p + c, x, j * 48 + c);
                    if (i == j)
                        g += step.Prox + step.Ridge + 1e-9;
                    for (int k = 0; k < j; k++)
                        g -= lower[row + k] * lower[j * rank + k];
                    if (i == j)
                    {
                        if (!(g > 0) || !double.IsFinite(g))
                            return false;
                        lower[row + i] = 1 / Math.Sqrt(g);
                        for (int d = i * 16; d < i * 16 + 16; d++)
                            rhs[d] *= lower[row + i];
                    }
                    else
                    {
                        lower[row + j] = g * lower[j * rank + j];
                        RefAdd(rhs, i * 16, -lower[row + j], rhs, j * 16);
                    }
                }
            }
            for (int i = rank - 1; i >= 0; i--)
            {
                for (int j = i + 1; j < rank; j++)
                    RefAdd(rhs, i * 16, -lower[j * rank + i], rhs, j * 16);
                for (int d = 0; d < 16; d++)
                {
                    rhs[i * 16 + d] *= lower[i * rank + i];
                    int k = i * 48 + a + d;
                    x[k] += step.Omega * (rhs[i * 16 + d] - x[k]);
                }
            }
            return true;
        }

        Balance();
        for (int phase = 0; phase < phases; phase++)
        {
            var step = menu[policy[phase] - '0'];
            for (int sweep = 0; sweep < sweepsPerPhase; sweep++)
            {
                for (int m = 0; m < 3; m++)
                    if (!Update(16 * m, 16 * ((m + 1) % 3), 16 * ((m + 2) % 3), step))
                        return x;
                Balance();
            }
        }
        return x;
    }

    private static string FindRepoPath(string relativePath)
    {
        for (string? dir = AppContext.BaseDirectory; dir != null; dir = Directory.GetParent(dir)?.FullName)
        {
            string candidate = Path.Combine(dir, relativePath);
            if (File.Exists(candidate))
                return candidate;
        }
        throw new FileNotFoundException($"Could not locate '{relativePath}' above '{AppContext.BaseDirectory}'.");
    }

    private static double[] LoadFirst46ProductsAsDouble()
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        return Enumerable.Range(0, 46).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRationalDouble(e.GetString()!)));
        }).ToArray();

        static double ParseRationalDouble(string s)
        {
            string[] parts = s.Split('/');
            double num = double.Parse(parts[0]);
            return parts.Length == 1 ? num : num / double.Parse(parts[1]);
        }
    }

    private static int[] LoadRank48Mod(int p)
    {
        using var doc = JsonDocument.Parse(File.ReadAllBytes(FindRepoPath("fixtures/rank48.json")));
        var terms = doc.RootElement.GetProperty("Terms");
        return Enumerable.Range(0, terms.GetArrayLength()).SelectMany(t =>
        {
            var term = terms[t];
            return term.GetProperty("U").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p))
                .Concat(term.GetProperty("V").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)))
                .Concat(term.GetProperty("W").EnumerateArray().Select(e => ParseRationalMod(e.GetString()!, p)));
        }).ToArray();

        static int ParseRationalMod(string s, int modulus)
        {
            string[] parts = s.Split('/');
            int num = Mod(int.Parse(parts[0]), modulus);
            if (parts.Length == 1)
                return num;
            int den = Mod(int.Parse(parts[1]), modulus);
            return num * Reciprocal(den, modulus) % modulus;
        }
    }
}
