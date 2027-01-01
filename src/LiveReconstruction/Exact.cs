using System.Globalization;
using System.Numerics;
using System.Text.Json;

internal static partial class LiveReconstruction
{
    // A + B sqrt(d). The field belongs to the call, so different workers
    // can verify different embeddings at the same time.
    private readonly record struct Pair(BigInteger A, BigInteger B)
    {
        internal Pair Times(Pair y, int d) => B.IsZero && y.B.IsZero
            ? new(A * y.A, 0)
            : new(A * y.A + d * B * y.B, A * y.B + B * y.A);
        internal Pair Scale(BigInteger n) => new(A * n, B * n);
    }

    private readonly record struct Number(Pair Value, BigInteger Den)
    {
        internal static Number Create(BigInteger a, BigInteger b, BigInteger den)
        {
            BigInteger g = BigInteger.GreatestCommonDivisor(den, BigInteger.GreatestCommonDivisor(a, b));
            return new(new(a / g, b / g), den / g);
        }

        internal Number Times(Number y, int d)
        {
            var z = Value.Times(y.Value, d);
            return Create(z.A, z.B, Den * y.Den);
        }

        internal Complex Approximate(Complex root) =>
            ((double)Value.A + (double)Value.B * root) / (double)Den;

        internal string Fraction(BigInteger numerator)
        {
            BigInteger g = BigInteger.GreatestCommonDivisor(numerator, Den);
            string n = (numerator / g).ToString(CultureInfo.InvariantCulture);
            return g == Den ? n : n + "/" + (Den / g).ToString(CultureInfo.InvariantCulture);
        }
    }

    private static BigInteger Lcm(BigInteger a, BigInteger b) =>
        a / BigInteger.GreatestCommonDivisor(a, b) * b;

    // The file is the proof. The returned doubles are only a numerical parent.
    internal static double[] ReadIdentity(byte[] bytes, int rank)
    {
        using var file = JsonDocument.Parse(bytes);
        var root = file.RootElement;
        var terms = root.GetProperty("Terms");
        if (root.GetProperty("Side").GetInt32() != 4 || terms.GetArrayLength() != rank ||
            root.TryGetProperty("Radicand", out _) || root.TryGetProperty("Kind", out _) ||
            root.TryGetProperty("Field", out var field) && field.GetString() != "Q")
            throw new InvalidDataException("Expected an ordinary rational 4x4 identity");
        var factors = new Number[rank * 48];
        int pos = 0;
        foreach (var term in terms.EnumerateArray())
            foreach (string name in new[] { "U", "V", "W" })
            {
                var vector = term.GetProperty(name);
                if (vector.GetArrayLength() != 16)
                    throw new InvalidDataException("Invalid formula vector");
                foreach (var entry in vector.EnumerateArray())
                {
                    string[] parts = entry.GetString()!.Split('/');
                    BigInteger d = 1;
                    if (parts.Length > 2 || !BigInteger.TryParse(parts[0], CultureInfo.InvariantCulture, out var n) ||
                        parts.Length == 2 && !BigInteger.TryParse(parts[1], CultureInfo.InvariantCulture, out d) || d.Sign <= 0)
                        throw new InvalidDataException("Invalid rational coefficient");
                    factors[pos++] = Number.Create(n, 0, d);
                }
            }
        if (!Exact(factors, 0))
            throw new InvalidDataException("Invalid exact identity");
        return Array.ConvertAll(factors, x => (double)x.Value.A / (double)x.Den);
    }

    internal static void ValidateCertificateJson(string json, out int rank, out bool rational, out string tag)
    {
        using var file = JsonDocument.Parse(json);
        var root = file.RootElement;
        if (root.ValueKind != JsonValueKind.Object || root.GetProperty("Side").GetInt32() != 4 ||
            root.TryGetProperty("Kind", out _))
        {
            throw new InvalidDataException("Invalid 4x4 certificate header");
        }
        rational = !root.TryGetProperty("Radicand", out var radEl);
        int d = 0;
        if (rational)
        {
            if (root.TryGetProperty("Field", out var fieldEl) && fieldEl.GetString() != "Q")
                throw new InvalidDataException("Rational certificate declared non-Q field");
            tag = "rational";
        }
        else
        {
            d = radEl.GetInt32();
            if (d is 0 or 1)
                throw new InvalidDataException("Invalid quadratic radicand");
            if (d > 1)
            {
                int rt = (int)Math.Round(Math.Sqrt(d));
                if ((long)rt * rt == d)
                    throw new InvalidDataException("Square quadratic radicand");
            }
            string expectedField = d == -1 ? "Q(i)" : FormattableString.Invariant($"Q(sqrt({d}))");
            if (root.TryGetProperty("Field", out var fieldEl) && fieldEl.GetString() != expectedField)
                throw new InvalidDataException("Quadratic certificate field mismatch");
            tag = "quadratic-" + d.ToString(CultureInfo.InvariantCulture);
        }

        var terms = root.GetProperty("Terms");
        rank = terms.GetArrayLength();
        if (rank is < 1 or > 256)
            throw new InvalidDataException("Invalid certificate rank");
        var factors = new Number[rank * 48];
        int pos = 0;
        foreach (var term in terms.EnumerateArray())
        {
            foreach (string name in new[] { "U", "V", "W" })
            {
                var vector = term.GetProperty(name);
                if (vector.GetArrayLength() != 16)
                    throw new InvalidDataException("Invalid certificate leg length");
                foreach (var entry in vector.EnumerateArray())
                {
                    if (rational)
                    {
                        var (num, den) = ParseFractionElement(entry);
                        factors[pos++] = Number.Create(num, 0, den);
                    }
                    else
                    {
                        if (entry.ValueKind != JsonValueKind.Array || entry.GetArrayLength() != 2)
                            throw new InvalidDataException("Quadratic certificate coefficient must be a pair");
                        var (na, da) = ParseFractionElement(entry[0]);
                        var (nb, db) = ParseFractionElement(entry[1]);
                        factors[pos++] = Number.Create(na * db, nb * da, da * db);
                    }
                }
            }
        }
        if (!Exact(factors, d))
            throw new InvalidDataException($"Invalid exact {tag} certificate identity");

        static (BigInteger Num, BigInteger Den) ParseFractionElement(JsonElement element)
        {
            if (element.ValueKind == JsonValueKind.Number)
            {
                if (!BigInteger.TryParse(element.GetRawText(), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var intVal))
                    throw new InvalidDataException("Invalid integer certificate coefficient");
                return (intVal, BigInteger.One);
            }
            if (element.ValueKind != JsonValueKind.String)
                throw new InvalidDataException("Invalid certificate coefficient token");
            string[] parts = (element.GetString() ?? throw new InvalidDataException("Null coefficient")).Split('/');
            BigInteger den = BigInteger.One;
            if (parts.Length is < 1 or > 2 ||
                !BigInteger.TryParse(parts[0], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out var num) ||
                (parts.Length == 2 && !BigInteger.TryParse(parts[1], NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out den)) ||
                den.Sign <= 0)
            {
                throw new InvalidDataException("Invalid rational certificate coefficient");
            }
            return (num, den);
        }
    }

    internal static void ValidateBorderCertificateJson(string json, out string? extractedJson)
    {
        using var doc = JsonDocument.Parse(json);
        if (doc.RootElement.ValueKind != JsonValueKind.Object || !doc.RootElement.TryGetProperty("Extraction", out var exact))
            throw new InvalidDataException("Invalid formal border certificate");
        if (exact.ValueKind == JsonValueKind.Object)
        {
            string raw = exact.GetRawText();
            ValidateCertificateJson(raw, out _, out _, out _);
            extractedJson = raw;
        }
        else
        {
            extractedJson = null;
        }
    }

    // Clear denominators one product at a time, then lift each product to
    // the common tensor denominator. W is the trace leg indexed by (k,i).
    private static bool Exact(Number[] f, int d)
    {
        var numerators = new Pair[f.Length];
        var divisors = new BigInteger[f.Length / 48];
        BigInteger common = 1;
        for (int t = 0; t < f.Length; t += 48)
        {
            BigInteger divisor = 1;
            for (int k = t; k < t + 48; k += 16)
            {
                BigInteger q = 1;
                bool nonzero = false;
                for (int i = k; i < k + 16; i++)
                {
                    if (f[i].Den.Sign <= 0 || d == 0 && !f[i].Value.B.IsZero)
                        return false;
                    nonzero |= f[i].Value != default;
                    q = Lcm(q, f[i].Den);
                }
                if (!nonzero)
                    return false;
                for (int i = k; i < k + 16; i++)
                    numerators[i] = f[i].Value.Scale(q / f[i].Den);
                divisor *= q;
            }
            divisors[t / 48] = divisor;
            common = Lcm(common, divisor);
        }

        // Reject bad approximations before expanding dense products with a
        // large common denominator. On the probe M[i,j] = 2^(4i+j) each
        // target term contributes 2^(5(i+j+k)). Passing still requires replay.
        Pair Probe(int offset)
        {
            BigInteger a = 0, b = 0;
            for (int j = 0; j < 16; j++)
            {
                a += numerators[offset + j].A << j;
                b += numerators[offset + j].B << j;
            }
            return new(a, b);
        }
        BigInteger real = 0, extension = 0;
        for (int t = 0; t < f.Length; t += 48)
        {
            Pair term = Probe(t).Times(Probe(t + 16), d).Times(Probe(t + 32), d).Scale(common / divisors[t / 48]);
            real += term.A;
            extension += term.B;
        }
        if (extension != 0 || real != common * BigInteger.Pow(1 + 32 + 1024 + 32768, 3))
            return false;

        var tensor = new Pair[4096];
        for (int t = 0; t < f.Length; t += 48)
        {
            BigInteger scale = common / divisors[t / 48];
            for (int a = 0; a < 16; a++)
            {
                if (numerators[t + a] == default)
                    continue;
                Pair u = numerators[t + a].Scale(scale);
                for (int b = 0; b < 16; b++)
                {
                    if (numerators[t + 16 + b] == default)
                        continue;
                    Pair uv = u.Times(numerators[t + 16 + b], d);
                    for (int c = 0; c < 16; c++)
                    {
                        Pair w = numerators[t + 32 + c];
                        if (w == default)
                            continue;
                        Pair add = uv.Times(w, d);
                        ref Pair sum = ref tensor[256 * a + 16 * b + c];
                        sum = new(sum.A + add.A, sum.B + add.B);
                    }
                }
            }
        }
        for (int i = 0; i < tensor.Length; i++)
        {
            int a = i >> 8, b = i >> 4 & 15, c = i & 15;
            bool one = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4;
            if (!tensor[i].B.IsZero || tensor[i].A != (one ? common : BigInteger.Zero))
                return false;
        }
        return true;
    }

    internal static string? RationalCertificate((int N, int D)[] f, string route) =>
        Certificate(Array.ConvertAll(f, x => Number.Create(x.N, 0, x.D)), 0, route);

    private static string? Certificate(Number[] f, int d, string route)
    {
        if (!Exact(f, d))
            return null;
        if (f.All(z => z.Value.B.IsZero))
            d = 0;
        string field = d switch
        {
            0 => "Q",
            -1 => "Q(i)",
            _ => FormattableString.Invariant($"Q(sqrt({d}))")
        };

        object Leg(int start)
        {
            if (d == 0)
                return Array.ConvertAll(f[start..(start + 16)], z => z.Fraction(z.Value.A));
            return Array.ConvertAll(f[start..(start + 16)], z => new[] { z.Fraction(z.Value.A), z.Fraction(z.Value.B) });
        }
        var terms = Enumerable.Range(0, f.Length / 48).Select(t => new
        {
            U = Leg(48 * t),
            V = Leg(48 * t + 16),
            W = Leg(48 * t + 32)
        }).ToArray();
        string origin = $"Exact reconstruction over {field} from {route}";
        return d == 0
            ? JsonSerializer.Serialize(new { Side = 4, Origin = origin, Field = field, Terms = terms })
            : JsonSerializer.Serialize(new { Side = 4, Origin = origin, Field = field, Radicand = d, Terms = terms });
    }
}
