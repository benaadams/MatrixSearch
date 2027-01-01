using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;

internal static class IndependentVerifier
{
    private readonly record struct BigFraction(BigInteger Num, BigInteger Den)
    {
        internal bool IsZero => Num.IsZero;

        internal static BigFraction Create(BigInteger num, BigInteger den)
        {
            if (den.IsZero)
                throw new InvalidDataException("Zero denominator in certificate fraction.");
            if (num.IsZero)
                return new(BigInteger.Zero, BigInteger.One);
            if (den.Sign < 0)
            {
                num = -num;
                den = -den;
            }
            BigInteger gcd = BigInteger.GreatestCommonDivisor(BigInteger.Abs(num), den);
            return gcd.IsOne ? new(num, den) : new(num / gcd, den / gcd);
        }

        internal static BigFraction Parse(JsonElement element)
        {
            if (element.ValueKind == JsonValueKind.Number)
            {
                string raw = element.GetRawText();
                if (!BigInteger.TryParse(raw, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out BigInteger integer))
                    throw new InvalidDataException($"Non-integer numeric coefficient '{raw}'.");
                return new(integer, BigInteger.One);
            }
            if (element.ValueKind != JsonValueKind.String)
                throw new InvalidDataException($"Unsupported coefficient JSON token '{element.ValueKind}'.");
            string text = (element.GetString() ?? throw new InvalidDataException("Null coefficient string.")).Trim();
            int slash = text.IndexOf('/');
            if (slash < 0)
            {
                if (!BigInteger.TryParse(text, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out BigInteger numOnly))
                    throw new InvalidDataException($"Invalid integer coefficient '{text}'.");
                return new(numOnly, BigInteger.One);
            }
            if (text.IndexOf('/', slash + 1) >= 0 ||
                !BigInteger.TryParse(text.AsSpan(0, slash), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out BigInteger p) ||
                !BigInteger.TryParse(text.AsSpan(slash + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out BigInteger q))
            {
                throw new InvalidDataException($"Invalid rational coefficient '{text}'.");
            }
            return Create(p, q);
        }
    }

    private sealed record RationalTerm(BigFraction[] U, BigFraction[] V, BigFraction[] W)
    {
        internal RationalTerm DeepCopy() => new((BigFraction[])U.Clone(), (BigFraction[])V.Clone(), (BigFraction[])W.Clone());
    }

    private static BigInteger Lcm(BigInteger a, BigInteger b) =>
        a.IsOne ? b : b.IsOne ? a : a / BigInteger.GreatestCommonDivisor(a, b) * b;

    private static BigInteger LegLcm(ReadOnlySpan<BigFraction> leg)
    {
        BigInteger lcm = BigInteger.One;
        for (int i = 0; i < leg.Length; i++)
        {
            if (!leg[i].IsZero && !leg[i].Den.IsOne)
                lcm = Lcm(lcm, leg[i].Den);
        }
        return lcm;
    }

    private static void CheckScheme(int side, ReadOnlySpan<RationalTerm> terms)
    {
        if (side is < 1 or > 64)
            throw new InvalidDataException($"Invalid matrix side {side}.");
        int dimension = checked(side * side);
        if (terms.Length == 0)
            throw new InvalidDataException($"Invalid {side}x{side} formula shape.");
        for (int t = 0; t < terms.Length; t++)
        {
            if (terms[t].U.Length != dimension || terms[t].V.Length != dimension || terms[t].W.Length != dimension)
                throw new InvalidDataException($"Invalid {side}x{side} formula shape.");
        }

        int rank = terms.Length;
        var uScaled = new BigInteger[rank][];
        var vScaled = new BigInteger[rank][];
        var wScaled = new BigInteger[rank][];
        var termDen = new BigInteger[rank];
        BigInteger globalDen = BigInteger.One;

        for (int t = 0; t < rank; t++)
        {
            var term = terms[t];
            BigInteger lu = LegLcm(term.U);
            BigInteger lv = LegLcm(term.V);
            BigInteger lw = LegLcm(term.W);
            var uInt = new BigInteger[dimension];
            var vInt = new BigInteger[dimension];
            var wInt = new BigInteger[dimension];
            for (int i = 0; i < dimension; i++)
            {
                uInt[i] = term.U[i].IsZero ? BigInteger.Zero : term.U[i].Num * (lu / term.U[i].Den);
                vInt[i] = term.V[i].IsZero ? BigInteger.Zero : term.V[i].Num * (lv / term.V[i].Den);
                wInt[i] = term.W[i].IsZero ? BigInteger.Zero : term.W[i].Num * (lw / term.W[i].Den);
            }
            uScaled[t] = uInt;
            vScaled[t] = vInt;
            wScaled[t] = wInt;
            BigInteger dt = lu * lv * lw;
            termDen[t] = dt;
            globalDen = Lcm(globalDen, dt);
        }

        var actual = new BigInteger[checked(dimension * dimension * dimension)];
        for (int t = 0; t < rank; t++)
        {
            BigInteger weight = globalDen / termDen[t];
            var uInt = uScaled[t];
            var vInt = vScaled[t];
            var wInt = wScaled[t];
            for (int left = 0; left < dimension; left++)
            {
                if (uInt[left].IsZero)
                    continue;
                BigInteger wu = weight * uInt[left];
                int leftBase = left * dimension;
                for (int right = 0; right < dimension; right++)
                {
                    if (vInt[right].IsZero)
                        continue;
                    BigInteger wuv = wu * vInt[right];
                    int pairBase = (leftBase + right) * dimension;
                    for (int output = 0; output < dimension; output++)
                    {
                        if (!wInt[output].IsZero)
                            actual[pairBase + output] += wuv * wInt[output];
                    }
                }
            }
        }

        for (int left = 0; left < dimension; left++)
        {
            for (int right = 0; right < dimension; right++)
            {
                int pairBase = (left * dimension + right) * dimension;
                for (int output = 0; output < dimension; output++)
                {
                    bool one = left % side == right / side && right % side == output / side && output % side == left / side;
                    BigInteger expected = one ? globalDen : BigInteger.Zero;
                    if (actual[pairBase + output] != expected)
                        throw new InvalidDataException($"Tensor coefficient mismatch at {left}, {right}, {output}.");
                }
            }
        }
    }

    private static bool TryCheckScheme(int side, ReadOnlySpan<RationalTerm> terms)
    {
        try
        {
            CheckScheme(side, terms);
            return true;
        }
        catch (InvalidDataException)
        {
            return false;
        }
    }

    private static BigFraction[] ParseLeg(JsonElement termEl, string legName, int? grid = null)
    {
        if (!termEl.TryGetProperty(legName, out JsonElement legEl) || legEl.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException($"Missing array leg '{legName}'.");
        var result = new BigFraction[legEl.GetArrayLength()];
        int idx = 0;
        foreach (JsonElement item in legEl.EnumerateArray())
        {
            if (grid is int g)
            {
                string raw = item.GetRawText();
                if (item.ValueKind != JsonValueKind.Number ||
                    !BigInteger.TryParse(raw, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out BigInteger num))
                {
                    throw new InvalidDataException($"Invalid grid integer '{raw}'.");
                }
                result[idx++] = BigFraction.Create(num, g);
            }
            else
            {
                result[idx++] = BigFraction.Parse(item);
            }
        }
        return result;
    }

    private static RationalTerm[] ParseTerms(JsonElement termsEl, int? grid = null)
    {
        if (termsEl.ValueKind != JsonValueKind.Array)
            throw new InvalidDataException("Expected Terms array.");
        var terms = new RationalTerm[termsEl.GetArrayLength()];
        int idx = 0;
        foreach (JsonElement termEl in termsEl.EnumerateArray())
            terms[idx++] = new RationalTerm(ParseLeg(termEl, "U", grid), ParseLeg(termEl, "V", grid), ParseLeg(termEl, "W", grid));
        return terms;
    }

    private static (int Side, RationalTerm[] Terms) ParseScheme(JsonElement schemeEl)
    {
        int side = schemeEl.GetProperty("Side").GetInt32();
        return (side, ParseTerms(schemeEl.GetProperty("Terms")));
    }

    internal static void VerifyDyadicGpu(string directory) => VerifyDyadicGpu(directory, null);

    // Read the staged bytes under their final manifest name. Leave the prior
    // identity untouched if any formula or the corruption check fails.
    internal static void VerifyAndPublishRational(string path) =>
        VerifyDyadicGpu(Path.GetDirectoryName(path)!, path);

    private static void VerifyDyadicGpu(string directory, string? stagedIdentity)
    {
        long started = Stopwatch.GetTimestamp();
        var hashes = new SortedDictionary<string, string>(StringComparer.Ordinal);
        int checkedCount = 0;
        RationalTerm[]? lastTerms = null;

        string[] paths = Directory.Exists(directory)
            ? Directory.GetFiles(directory, "*.json").Order(StringComparer.Ordinal).ToArray()
            : [];
        if (stagedIdentity != null && !paths.Contains(stagedIdentity, StringComparer.Ordinal))
            paths = [.. paths, stagedIdentity];
        foreach (string path in paths)
        {
            string name = Path.GetFileName(path);
            if (path != stagedIdentity && name is not ("initial.json" or "best.json" or "audit.json" or "best-witness.json" or "seed-witness.json") &&
                !name.StartsWith("improvement-", StringComparison.Ordinal))
            {
                continue;
            }

            byte[] data = File.ReadAllBytes(path == stagedIdentity ? path + ".tmp" : path);
            hashes[name] = Convert.ToHexStringLower(SHA256.HashData(data));
            using var doc = JsonDocument.Parse(data);
            JsonElement root = doc.RootElement;
            if (root.TryGetProperty("Grid", out JsonElement gridEl))
            {
                if (path == stagedIdentity)
                    throw new InvalidDataException("Expected an ordinary rational formula.");
                if (gridEl.GetInt32() != 512)
                    throw new InvalidDataException("Unsupported witness grid.");
                JsonElement bounds = root.GetProperty("Bounds");
                int maxTerms = bounds.GetProperty("MaximumTerms").GetInt32();
                int maxMagnitude = bounds.GetProperty("MaximumMagnitude").GetInt32();
                int maxDenominator = bounds.GetProperty("MaximumDenominator").GetInt32();
                if (maxMagnitude is < 1 or > 64 ||
                    maxTerms is < 1 or > 8192 ||
                    maxDenominator is < 1 or > DyadicRules.Grid ||
                    (maxDenominator & (maxDenominator - 1)) != 0)
                {
                    throw new InvalidDataException("Witness bounds are out of range.");
                }
                foreach (string field in new[] { "Initial", "Candidate" })
                {
                    RationalTerm[] terms = ParseTerms(root.GetProperty(field), grid: 512);
                    if (terms.Length > maxTerms)
                        throw new InvalidDataException("Witness endpoint violates MaximumTerms.");
                    foreach (RationalTerm term in terms)
                    {
                        CheckWitnessLegBounds(term.U, maxMagnitude, maxDenominator);
                        CheckWitnessLegBounds(term.V, maxMagnitude, maxDenominator);
                        CheckWitnessLegBounds(term.W, maxMagnitude, maxDenominator);
                    }
                    CheckScheme(4, terms);
                    lastTerms = terms;
                    checkedCount++;
                }
            }
            else
            {
                if (root.GetProperty("Side").GetInt32() != 4)
                    throw new InvalidDataException("Unsupported side.");
                RationalTerm[] terms = ParseTerms(root.GetProperty("Terms"));
                CheckScheme(4, terms);
                lastTerms = terms;
                checkedCount++;
            }
        }

        if (checkedCount == 0 || lastTerms == null)
            throw new InvalidDataException("No formulas to verify.");

        RationalTerm[] corrupted = Array.ConvertAll(lastTerms, static t => t.DeepCopy());
        RationalTerm chosen = corrupted.FirstOrDefault(static t =>
            t.U.Any(static f => !f.IsZero) && t.V.Any(static f => !f.IsZero) && t.W.Any(static f => !f.IsZero))
            ?? throw new InvalidDataException("Verified formula contains no active rank-1 product.");
        int coord = Array.FindIndex(chosen.U, static f => !f.IsZero);
        chosen.U[coord] = BigFraction.Create(chosen.U[coord].Num + chosen.U[coord].Den, chosen.U[coord].Den);
        if (TryCheckScheme(4, corrupted))
            throw new InvalidDataException("Corruption was not rejected.");

        double seconds = Stopwatch.GetElapsedTime(started).TotalSeconds;
        var result = new
        {
            verified = true,
            formulasChecked = checkedCount,
            corruptionRejected = true,
            sha256 = hashes,
            seconds,
            scope = "Independent BigInteger rational endpoint identities and witness endpoint bounds; deterministic path replay uses dyadic-gpu-replay"
        };
        string target = Path.Combine(directory, "independent-verification.json");
        string temporary = target + ".tmp";
        File.WriteAllText(temporary, JsonSerializer.Serialize(result, Program.Json));
        if (stagedIdentity != null)
            File.Move(stagedIdentity + ".tmp", stagedIdentity, overwrite: true);
        File.Move(temporary, target, overwrite: true);
        Console.WriteLine($"Independent Fraction verification passed: {checkedCount} formulas; corrupted coefficient rejected");

        static void CheckWitnessLegBounds(ReadOnlySpan<BigFraction> leg, BigInteger maxMagnitude, BigInteger maxDenominator)
        {
            for (int i = 0; i < leg.Length; i++)
            {
                if (BigInteger.Abs(leg[i].Num) > maxMagnitude * leg[i].Den || !(maxDenominator % leg[i].Den).IsZero)
                    throw new InvalidDataException("Witness endpoint violates bounds.");
            }
        }
    }

    internal static bool VerifyStructural(string directory)
    {
        try
        {
            long started = Stopwatch.GetTimestamp();
            string fullDir = Path.GetFullPath(directory);
            byte[] seedsBytes = File.ReadAllBytes(Path.Combine(fullDir, "seeds.json"));
            byte[] checkpointBytes = File.ReadAllBytes(Path.Combine(fullDir, "checkpoint.json"));
            using var seedsDoc = JsonDocument.Parse(seedsBytes);
            using var checkpointDoc = JsonDocument.Parse(checkpointBytes);
            JsonElement checkpoint = checkpointDoc.RootElement;
            string bankHash = checkpoint.GetProperty("BankHash").GetString() ?? "";
            if (!Convert.ToHexString(SHA256.HashData(seedsBytes)).Equals(bankHash, StringComparison.OrdinalIgnoreCase))
                return false;

            var counts = new Dictionary<string, int>(StringComparer.Ordinal);
            int seedCount = 0;
            (int Side, RationalTerm[] Terms)? firstSeedScheme = null;
            foreach (JsonElement seedEl in seedsDoc.RootElement.EnumerateArray())
            {
                var parsed = ParseScheme(seedEl.GetProperty("Scheme"));
                CheckScheme(parsed.Side, parsed.Terms);
                firstSeedScheme ??= parsed;
                seedCount++;
            }
            counts["seeds"] = seedCount;

            foreach (var (key, prop) in new[] { ("local_best", "LocalBest"), ("raw_best", "RawBest"), ("schedule_best", "ScheduleBest") })
            {
                int n = 0;
                foreach (JsonElement schemeEl in checkpoint.GetProperty(prop).EnumerateArray())
                {
                    var (side, terms) = ParseScheme(schemeEl);
                    CheckScheme(side, terms);
                    n++;
                }
                counts[key] = n;
            }

            string[] improvements = Directory.GetFiles(fullDir, "improvement-*.json").Order(StringComparer.Ordinal).ToArray();
            foreach (string path in improvements)
            {
                using var eventDoc = JsonDocument.Parse(File.ReadAllBytes(path));
                foreach (string prop in new[] { "initial", "candidate" })
                {
                    var (side, terms) = ParseScheme(eventDoc.RootElement.GetProperty(prop));
                    CheckScheme(side, terms);
                }
            }
            counts["improvements"] = improvements.Length;

            if (firstSeedScheme is not { } sample || sample.Terms.Length == 0)
                return false;
            RationalTerm[] truncated = sample.Terms.Length == 1 ? [] : sample.Terms[..^1];
            if (truncated.Length > 0 && TryCheckScheme(sample.Side, truncated))
                return false;

            var result = new
            {
                verified = true,
                counts,
                corrupted_product_rejected = true,
                seconds = Stopwatch.GetElapsedTime(started).TotalSeconds,
                scope = "Every required and zero tensor coefficient over BigInteger rationals; finite formulas only",
                seed_sha256 = bankHash,
                checkpoint_sha256 = Convert.ToHexStringLower(SHA256.HashData(checkpointBytes))
            };
            string json = JsonSerializer.Serialize(result, Program.Json) + "\n";
            string tempPath = Path.Combine(fullDir, "independent-verification.tmp");
            File.WriteAllText(tempPath, json);
            File.Move(tempPath, Path.Combine(fullDir, "independent-verification.json"), overwrite: true);
            Console.WriteLine(JsonSerializer.Serialize(result));
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or InvalidDataException or InvalidOperationException or FormatException or OverflowException or KeyNotFoundException or ArgumentException)
        {
            return false;
        }
    }

    private static Process Start(string script, bool capture, ReadOnlySpan<string> arguments)
    {
        var info = new ProcessStartInfo(OperatingSystem.IsWindows() ? "python" : "python3")
        {
            UseShellExecute = false,
            RedirectStandardOutput = capture,
            RedirectStandardError = capture,
            CreateNoWindow = capture
        };
        info.ArgumentList.Add("-I");
        info.ArgumentList.Add("-B");
        info.ArgumentList.Add(script);
        foreach (string argument in arguments)
            info.ArgumentList.Add(argument);
        return Process.Start(info) ?? throw new InvalidOperationException($"Could not start {script}.");
    }

    internal static void Run(string script, params ReadOnlySpan<string> arguments)
    {
        using Process process = Start(script, capture: true, arguments);
        // Drain both pipes concurrently. Either one can exceed the pipe capacity.
        Task<string> output = process.StandardOutput.ReadToEndAsync();
        Task<string> error = process.StandardError.ReadToEndAsync();
        process.WaitForExit();
        string result = output.GetAwaiter().GetResult();
        string message = error.GetAwaiter().GetResult();
        if (process.ExitCode != 0)
            throw new InvalidOperationException($"{script} exited with code {process.ExitCode}. {message.Trim()}");
        Console.WriteLine(result.Trim());
    }
}
