using System.Security.Cryptography;
using System.Text.Json;
using Xunit;

namespace MatrixSearch.Tests;

/// <summary>Verifies checkpoint capture, publication and fallback on a temporary filesystem.</summary>
[Collection("LiveStateWorkers")]
public sealed class CheckpointTests
{
    /// <summary>The digest covers the original bytes including the preamble, spaces and final newline.</summary>
    [Fact]
    public void ReplayPreservesInputDigest()
    {
        string path = Path.GetTempFileName();
        try
        {
            byte[] raw = [0xef, 0xbb, 0xbf, .. "[ 7, 11, 13 ]\r\n"u8];
            File.WriteAllBytes(path, raw);
            Assert.Equal([7, 11, 13], FileInput.ReadJson<int[]>(path, out string digest));
            Assert.Equal(Convert.ToHexString(SHA256.HashData(raw)), digest);
            Assert.Equal(digest, FileInput.Sha256(path));
            File.WriteAllText(path, "null");
            Assert.Throws<InvalidDataException>(() => FileInput.ReadJson<int[]>(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>Only the search that owns a stop file should stop at the next boundary.</summary>
    [Fact]
    public void StopFileIsLocalToOneCampaign()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "stop");
            using var live = new SearchStop(path);
            using var other = new SearchStop();
            Assert.False(live.IsRequested);
            File.WriteAllText(path, "stop");
            Assert.True(live.IsRequested);
            Assert.False(other.IsRequested);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>Oversized JSON tokens and shorter rewrites must round-trip without stale bytes.</summary>
    [Fact]
    public void LiveSnapshotsMatchTheSerializerAsTheyGrowAndShrink()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            using var live = new RankGpu.LiveState();
            using var writer = new RankGpu.CheckpointWriter(path, 0);
            int round = 0;
            foreach (int length in new[] { 10, 65536, 190001, 5 })
            {
                // Use escaped characters so the encoded token can span several chunks.
                var options = new RankGpu.Options(7, 16, 32, [46], new string('\u03b1', length), Portfolio: true);
                var state = new RankGpu.Checkpoint(options, ++round, [[]], round, Live: live);
                writer.Save(state, final: true);
                Assert.Equal(round, writer.Saved);
                Assert.True(File.ReadAllBytes(path).AsSpan().SequenceEqual(JsonSerializer.SerializeToUtf8Bytes(state)));
            }
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>Strict checkpoint serialization fails before rotating either valid copy.</summary>
    [Fact]
    public void NonfiniteLiveMetricsCannotReplaceAValidCheckpoint()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new RankGpu.Options(7, 16, 32, [46], null, Portfolio: true);
            using var solver = new RankGpu.LiveState();
            using var writer = new RankGpu.CheckpointWriter(path, 0);
            var state = new RankGpu.Checkpoint(options, 1, [[]], 0, Live: solver);
            writer.Save(state, final: true);
            writer.Save(state with { Rounds = 2 }, final: true);
            solver.Device[0] = double.NaN;
            Assert.Throws<ArgumentException>(() => writer.Save(state with { Rounds = 3 }, final: true));
            Assert.Equal(2, writer.Saved);
            var latest = RankGpu.LoadCheckpoint(path, out bool fallback);
            using var current = latest.Live;
            Assert.False(fallback);
            Assert.Equal(2, latest.Rounds);
            var backup = RankGpu.LoadCheckpoint(Path.ChangeExtension(path, "previous.json"), out fallback);
            using var previous = backup.Live;
            Assert.False(fallback);
            Assert.Equal(1, backup.Rounds);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>A pending fingerprint belongs to the same durable prefix as its counter.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SaveCommitsArchiveBeforeCapturingItsMark(bool live)
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new RankGpu.Options(7, 0, 0, [46], null, Explore: true);
            using var solver = live ? new RankGpu.LiveState() : null;
            RankGpu.Progress[] history = [new()];
            using (var index = new RankGpu.StartIndex(folder.FullName, null, options.Ranks, history))
            using (var writer = new RankGpu.CheckpointWriter(path, 0))
            {
                Assert.True(index.Insert(46, 123));
                history[0].Archived++;
                var state = new RankGpu.Checkpoint(options, 1, [[]], 1, history, Archive: index.Mark, Live: solver);
                writer.Save(state, final: true);
            }

            var saved = RankGpu.LoadCheckpoint(path, out bool fallback);
            using var restored = saved.Live;
            Assert.False(fallback);
            Assert.Equal(1, saved.Archive!.Rows);
            using var resumed = new RankGpu.StartIndex(folder.FullName, saved.Archive, options.Ranks, saved.History!);
            Assert.False(resumed.Insert(46, 123));
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>Detached checkpoints keep the supplied reference to an external archive.</summary>
    [Fact]
    public void DetachedHistoryPreservesArchiveMark()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new RankGpu.Options(7, 0, 0, [46], null, Explore: true);
            var mark = new RankGpu.ArchiveMark("external", 17);
            var state = new RankGpu.Checkpoint(options, 1, [[]], 1, [new() { Archived = 17 }], Archive: mark);
            using var writer = new RankGpu.CheckpointWriter(path, 0);
            writer.Save(state, final: true);
            Assert.Equal(mark, RankGpu.LoadCheckpoint(path, out _).Archive);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>Discarding a speculative joint batch must not change the persisted window statistics.</summary>
    [Fact]
    public void DiscardedJointPrefetchDoesNotPublishWindowScreens()
    {
        // The first 46 products of schoolbook multiplication leave 18 uncovered monomials.
        int[] factors = new int[46 * 48];
        for (int t = 0; t < 46; t++)
        {
            int i = t / 16, j = t / 4 % 4, k = t % 4;
            factors[t * 48 + 4 * i + j] = factors[t * 48 + 16 + 4 * j + k] = factors[t * 48 + 32 + 4 * k + i] = 1;
        }
        var lane = new RankGpu.LiveState.PrimeLane { P = 7, Rank = 46, FeasibleBest = factors, FeasibleErrors = 18 };
        var defect = new RankGpu.LiveDefect();
        lane.RecordWindowScreen(1, firstExcluded: true, foundViable: false);
        defect.StageJointBatch(0, 46, 37, 1, 1, [lane]);
        defect.DrainStagedJoint();

        Assert.Equal(new[] { 0, 1, 0, 0 }, lane.WidthTested);
        Assert.Equal(new[] { 0, 1, 0, 0 }, lane.WidthExcluded);
        Assert.Equal(0, lane.JointVisits);
    }

    /// <summary>Capture must isolate in-flight data. A final save always publishes the latest state.</summary>
    [Fact]
    public void LiveCheckpointCapturesMutableStateAndRecoversPreviousRound()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new RankGpu.Options(7, 0, 0, [46], null, Portfolio: true);
            using var live = new RankGpu.LiveState { Visits = [0, 19] };
            var state = new RankGpu.Checkpoint(options, 81, [[]], 4, Live: live);

            using (var writer = new RankGpu.CheckpointWriter(path, 80))
            {
                writer.Save(state);
                live.Visits[1]++;
                // This optional save falls inside the live interval.
                writer.Save(state with { Rounds = 82, Seconds = 5 });
                live.Visits[1]++;
                writer.Save(state with { Rounds = 83, Seconds = 6 }, final: true);
                Assert.Equal(83, writer.Saved);
            }

            var latest = RankGpu.LoadCheckpoint(path, out bool fallback);
            using var current = latest.Live;
            Assert.False(fallback);
            Assert.Equal(83, latest.Rounds);
            Assert.Equal(21, current!.Visits[1]);
            Assert.False(File.Exists(path + ".tmp"));

            File.WriteAllText(path, "{");
            var recovered = RankGpu.LoadCheckpoint(path, out fallback);
            using var previous = recovered.Live;
            Assert.True(fallback);
            Assert.Equal(81, recovered.Rounds);
            Assert.Equal(19, previous!.Visits[1]);
            Assert.Single(folder.GetFiles("*.damaged"));
            using var file = File.OpenRead(path);
            using var doc = JsonDocument.Parse(file);
            Assert.Equal(81, doc.RootElement.GetProperty("Rounds").GetInt32());
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>A failed publish must surface to the caller and leave the saved round unchanged.</summary>
    [Fact]
    public void FailedPublishDoesNotAdvanceSavedRound()
    {
        var folder = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(folder.FullName, "checkpoint.json");
            var options = new RankGpu.Options(7, 0, 0, [46], null);
            var state = new RankGpu.Checkpoint(options, 34, [[]], 9);
            var writer = new RankGpu.CheckpointWriter(path, 33);
            // A regular file cannot contain the output file.
            string invalid = Path.Combine(folder.FullName, "file");
            File.WriteAllText(invalid, "occupied");
            using (writer)
                writer.Save(state, final: true);
            Assert.True(File.Exists(path));

            var blocked = new RankGpu.CheckpointWriter(Path.Combine(invalid, "child.json"), 33);
            blocked.Save(state);
            Assert.ThrowsAny<IOException>(blocked.Dispose);
            Assert.Equal(33, blocked.Saved);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }
}
