using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks exact polynomial replay and publication of restored formal certificates.</summary>
[Collection("LiveStateWorkers")]
public sealed class FormalCertificateTests
{
    private static JsonObject CreateCertificate(int degree, bool withTail = true)
    {
        var source = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "fixtures", "rank48.json"));
        double[] factors = LiveReconstruction.ReadIdentity(source, 48);
        int stride = 48 * (degree + 1);
        var coefficients = new double[48 * stride];
        for (int t = 0; t < 48; t++)
        {
            // Multiply W by epsilon^degree, leaving the two input factors constant.
            Array.Copy(factors, 48 * t, coefficients, stride * t, 32);
            Array.Copy(factors, 48 * t + 32, coefficients, stride * t + 48 * degree + 32, 16);
        }
        // An extra input coefficient contributes only above the target order.
        if (withTail)
            coefficients[48] = 0.125;
        string? json = LiveBorder.Certificate(LiveBorder.Replay(coefficients, degree));
        Assert.NotNull(json);
        return JsonNode.Parse(json)!.AsObject();
    }

    /// <summary>The finite evaluation, polynomial identity and label must each pass validation.</summary>
    [Fact]
    public void ValidExtractionStillRequiresAValidFormalIdentityAndLabel()
    {
        var root = CreateCertificate(2, withTail: false);
        string valid = root.ToJsonString();
        string? extracted = LiveReconstruction.ValidateBorderCertificateJson(valid, "family-48-2");
        Assert.NotNull(extracted);
        Assert.Equal(root["Extraction"]!.ToJsonString(), extracted);
        Assert.Throws<InvalidDataException>(() => LiveReconstruction.ValidateBorderCertificateJson(valid, "family-48-1"));
        root["Terms"]![0]!["W"]![0]![0] = "1";
        Assert.Throws<InvalidDataException>(() => LiveReconstruction.ValidateBorderCertificateJson(root.ToJsonString(), "family-48-2"));
    }

    /// <summary>Every order through the target detects a change of 10^-400.</summary>
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public void ReplayChecksEveryPoleAndTargetOrderExactly(int degree)
    {
        var root = CreateCertificate(degree);
        Assert.Equal((48, degree), LiveBorder.ValidateCertificateJson(JsonSerializer.SerializeToElement(root)));

        // The second term has constant inputs, so each change affects just one order.
        var powers = root["Terms"]![1]!["W"]!;
        for (int k = 0; k <= degree; k++)
        {
            string old = powers[k]![0]!.GetValue<string>();
            powers[k]![0] = "1/1" + new string('0', 400);
            Assert.Throws<InvalidDataException>(() => LiveBorder.ValidateCertificateJson(JsonSerializer.SerializeToElement(root)));
            powers[k]![0] = old;
        }
    }

    /// <summary>The reader checks the field, degree, leg dimensions and coefficient format.</summary>
    [Fact]
    public void ReplayRejectsInvalidHeadersAndMalformedPolynomials()
    {
        var valid = CreateCertificate(1);
        Reject(root => root["Side"] = 3);
        Reject(root => root["Kind"] = "Ordinary");
        Reject(root => root["Field"] = "Q(i)");
        Reject(root => root["Degree"] = 4);
        Reject(root => root["TargetOrder"] = 2);
        Reject(root => root["Terms"]![0]!["V"]!.AsArray().RemoveAt(1));
        Reject(root => root["Terms"]![0]!["U"]![0]!.AsArray().RemoveAt(15));
        Reject(root => root["Terms"]![0]!["W"]![1]![0] = "1/0");
        Reject(root =>
        {
            // A zero product leaves the identity unchanged but inflates the reported rank.
            var terms = root["Terms"]!.AsArray();
            var extra = terms[0]!.DeepClone();
            extra["W"]![1] = extra["W"]![0]!.DeepClone();
            terms.Add(extra);
        });

        void Reject(Action<JsonObject> corrupt)
        {
            var root = valid.DeepClone().AsObject();
            corrupt(root);
            Assert.Throws<InvalidDataException>(() => LiveBorder.ValidateCertificateJson(JsonSerializer.SerializeToElement(root)));
        }
    }

    /// <summary>Pending checkpoint entries must validate before they can replace a published proof.</summary>
    [Fact]
    public void RestoredPendingProofCannotReplaceAValidFormalCertificateWithCorruptData()
    {
        string directory = Directory.CreateTempSubdirectory("ms-formal-").FullName;
        try
        {
            const string label = "border-48-1";
            var root = CreateCertificate(1);
            Assert.Null(root["Extraction"]);
            string valid = root.ToJsonString();
            using var state = new LiveState { directory = directory };
            state.QueuePendingCertificate(valid, label);
            state.FlushPendingCertificates();
            string path = state.BorderProofs[label];
            Assert.Equal(valid, File.ReadAllText(path));

            root["Terms"]![0]!["W"]![1]![0] = "1";
            state.QueuePendingCertificate(root.ToJsonString(), label);
            using var restored = state.Freeze();
            restored.directory = directory;
            Assert.Throws<InvalidDataException>(() => restored.FlushPendingCertificates());
            Assert.Empty(restored.PendingCertificates);
            Assert.Equal(valid, File.ReadAllText(path));

            root = JsonNode.Parse(valid)!.AsObject();
            root["Extraction"] = false;
            restored.QueuePendingCertificate(root.ToJsonString(), label);
            Assert.Throws<InvalidDataException>(() => restored.FlushPendingCertificates());
            Assert.Equal(valid, File.ReadAllText(path));

            restored.QueuePendingCertificate(valid, "border-47-1");
            Assert.Throws<InvalidDataException>(() => restored.FlushPendingCertificates());
            Assert.DoesNotContain("border-47-1", restored.BorderProofs.Keys);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
