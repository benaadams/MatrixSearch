using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;
using static RankGpu;

namespace MatrixSearch.Tests;

/// <summary>Checks the files and checkpoint a resumed live search actually reads.</summary>
[Collection("LiveStateWorkers")]
public sealed class CertificateRecoveryTests
{
    private static string Control => File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "fixtures", "rank48.json"));

    /// <summary>Integer tokens in an ordinary identity survive publication and promotion.</summary>
    [Fact]
    public void PublishedIntegerCoefficientsRestoreWithTheSameFactors()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            var root = JsonNode.Parse(Control)!;
            var expected = LiveReconstruction.ReadIdentity(JsonSerializer.SerializeToUtf8Bytes(root), 48);
            root["Terms"]![0]!["U"]![0] = 0;
            using var state = new LiveState { directory = folder.FullName };
            state.QueuePendingCertificate(root.ToJsonString());
            state.FlushPendingCertificates();
            Assert.Equal(48, state.Certificates["rational"]);
            Assert.Equal(expected, RestoreIdentity(folder.FullName, saved: null, highestRank: 48));

            string path = ResearchPath(folder.FullName, 48);
            string manifest = Path.Combine(Path.GetDirectoryName(path)!, "independent-verification.json");
            using var report = JsonDocument.Parse(File.ReadAllBytes(manifest));
            Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path))),
                report.RootElement.GetProperty("sha256").GetProperty(Path.GetFileName(path)).GetString());
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>Neither malformed metadata nor an independent check failure may replace a verified file.</summary>
    [Fact]
    public void ValidateBeforeReplacingThePublishedIdentityAndManifest()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = ResearchPath(folder.FullName, 48);
            string directory = Path.GetDirectoryName(path)!;
            Directory.CreateDirectory(directory);
            string original = Control;
            File.WriteAllText(path, original);
            IndependentVerifier.VerifyDyadicGpu(directory);
            string manifest = Path.Combine(directory, "independent-verification.json");
            string report = File.ReadAllText(manifest);

            using var state = new LiveState { directory = folder.FullName };
            var root = JsonNode.Parse(original)!;
            root["Grid"] = 512;
            state.QueuePendingCertificate(root.ToJsonString());
            Assert.Throws<InvalidDataException>(() => state.FlushPendingCertificates());
            Assert.Empty(state.PendingCertificates);
            Assert.Single(state.RejectedCertificates);
            Assert.Equal(original, File.ReadAllText(path));
            Assert.Equal(report, File.ReadAllText(manifest));

            // A failure elsewhere in the verification directory is retryable.
            root.AsObject().Remove("Grid");
            root["Origin"] = "Replacement";
            string replacement = root.ToJsonString();
            string other = Path.Combine(directory, "audit.json");
            File.WriteAllText(other, """{"Side":3}""");
            state.QueuePendingCertificate(replacement);
            Assert.Throws<InvalidDataException>(() => state.FlushPendingCertificates());
            Assert.Equal(original, File.ReadAllText(path));
            Assert.Equal(report, File.ReadAllText(manifest));
            Assert.Equal(replacement, Assert.Single(state.PendingCertificates).Json);
            Assert.Empty(state.Certificates);
            File.Delete(other);
            state.FlushPendingCertificates();
            Assert.Equal(replacement, File.ReadAllText(path));
            Assert.Empty(state.PendingCertificates);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>The first resume reports a bad certificate. The next resume skips the quarantined entry.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData("border-48-1")]
    public void RejectedLastEntryStaysOutOfTheQueueAfterRestart(string? label)
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new Options(17, 4, 1, PortfolioRanks, null, Portfolio: true);
            using var state = new LiveState { Seeded = true, LabSeeded = true, CatalogSeeded = true };
            state.Allocation.Exclude47();
            state.QueuePendingCertificate("""{"Extraction":null}""", label);
            var rejected = Assert.Single(state.PendingCertificates);
            var cp = new Checkpoint(options, 0, Array.ConvertAll(PortfolioRanks, static _ => Array.Empty<Candidate>()), 0, Live: state);
            Program.SaveCheckpoint(path, cp);
            var request = new RunArguments(options, folder.FullName, true, true, true, false, 0, 0, 5, null, [], []);
            Assert.Throws<InvalidDataException>(Resume);
            CheckQuarantine();
            Resume();
            CheckQuarantine();

            void Resume()
            {
                var checkpoint = LoadCheckpoint(path, out bool fallback);
                Assert.False(fallback);
                using var live = checkpoint.Live!;
                live.SuppressNewBackgroundCpuForTest = true;
                ExecuteSearchRunForTest(request, checkpoint, path);
            }

            void CheckQuarantine()
            {
                using var live = LoadCheckpoint(path, out bool fallback).Live!;
                Assert.False(fallback);
                Assert.Empty(live.PendingCertificates);
                Assert.Equal(rejected, Assert.Single(live.RejectedCertificates));
            }
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }
}
