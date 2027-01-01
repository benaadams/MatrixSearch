using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.Data.Sqlite;
using Xunit;
using static RankGpu;
using static RankGpu.LiveQuotient;

namespace MatrixSearch.Tests;

/// <summary>Checks beam worker failures and the transaction boundary for graph exits.</summary>
public sealed class BeamRetryTests
{
    /// <summary>Retries a blocked writer or an aborted checkpoint and publishes each exit once.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task DrainRetriesCompletedSliceOnceAfterSqliteFailure(bool lockBeforeWrite)
    {
        var folder = Directory.CreateTempSubdirectory("ms-beam-");
        try
        {
            using var graph = new LiveQuotient();
            graph.Initialize([]);
            graph.Open(folder.FullName);
            SeedBeam(graph);
            Queue<LiveWalk.Hit> pending = [];
            graph.BeamTick(BeamInterval, false, pending);
            graph.BeamTick(BeamInterval, true, pending);
            Assert.Equal(4, graph.beam!.Depth);

            const int round = 2 * BeamInterval;
            graph.BeamTick(round, false, pending);
            var worker = graph.beamTask!;
            var result = await worker;
            Assert.Equal(4, result.Exits.Length);
            int nodes = graph.Nodes.Count;
            long observations = graph.Observations;
            long archived = graph.Archived[47];
            if (lockBeforeWrite)
            {
                graph.db!.DefaultTimeout = 1;
                using var other = new SqliteConnection(graph.db.ConnectionString);
                other.Open();
                using var writer = other.BeginTransaction();
                var error = Assert.Throws<SqliteException>(() => graph.BeamTick(round, true, pending));
                Assert.Equal(5, error.SqliteErrorCode);
                writer.Rollback();
            }
            else
            {
                using var fail = graph.Query("""
                    CREATE TEMP TRIGGER fail_checkpoint BEFORE INSERT ON beam_checkpoint
                    BEGIN SELECT RAISE(ABORT, 'checkpoint failure'); END
                    """);
                fail.ExecuteNonQuery();
                var error = Assert.Throws<SqliteException>(() => graph.BeamTick(round, true, pending));
                Assert.Contains("checkpoint failure", error.Message);
                using var drop = graph.Query("DROP TRIGGER fail_checkpoint");
                drop.ExecuteNonQuery();
            }

            Assert.Same(worker, graph.beamTask);
            Assert.Equal(4, graph.beam.Depth);
            Assert.Equal(nodes, graph.Nodes.Count);
            Assert.Equal(archived, graph.Archived[47]);
            Assert.Equal(observations, graph.Observations);
            Assert.Empty(pending);
            Assert.Equal(0, graph.Scalar("SELECT count(*) FROM beam_paths"));

            var saved = graph.BeamTick(round, true, pending);
            Assert.Null(graph.beamTask);
            Assert.Equal(default, graph.BeamTick(round, true, pending));
            Assert.Equal(4, pending.Count);
            Assert.All(pending, hit => Verify(hit.Factors));
            Assert.Equal(observations + 4, graph.Observations);
            Assert.Equal(archived + 4, graph.Archived[47]);
            Assert.Equal(8, saved.Reward);
            Assert.Equal(4, graph.Scalar("SELECT count(*) FROM beam_paths p JOIN vertices v ON v.id=p.b AND v.r=47"));
            graph.OpenBeam();
            Assert.Equal(8, graph.beam.Depth);
            Assert.Equal(4, graph.beam.Witnesses);
            Assert.Equal(4, graph.beam.Endpoints);
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    /// <summary>A failed worker has no completed slice to retry during shutdown.</summary>
    [Fact]
    public void DrainReportsWorkerFailureOnce()
    {
        var folder = Directory.CreateTempSubdirectory("ms-beam-");
        try
        {
            using var graph = new LiveQuotient();
            graph.Initialize([]);
            graph.Open(folder.FullName);
            var failure = new InvalidDataException("Invalid beam replay");
            graph.beamTask = Task.FromException<BeamResult>(failure);
            Assert.Same(failure, Assert.Throws<InvalidDataException>(() => graph.BeamTick(0, true, [])));
            Assert.Null(graph.beamTask);
            Assert.Equal(default, graph.BeamTick(0, true, []));
        }
        finally
        {
            folder.Delete(recursive: true);
        }
    }

    private static void SeedBeam(LiveQuotient graph)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "proofs", "binary-circuit-3-4.json");
        using var doc = JsonDocument.Parse(File.ReadAllBytes(path));
        var root = doc.RootElement.GetProperty("Vertex172").Deserialize<ulong[]>()!;
        Array.Sort(root);
        graph.InitializeWide();
        graph.Observe(-1, RankBinary.Expand(root.Reverse().ToArray()), false);
        ulong[] masks = Enumerable.Range(0, 3).SelectMany(a =>
            ExactSupports.Find(root, a).Select(m => m | ((ulong)a << 48))).Order().ToArray();
        using var insert = graph.Query("INSERT INTO exact_roots VALUES($p0,$p1,0,$p2)",
            graph.resolved, masks.Length, MemoryMarshal.AsBytes(masks.AsSpan()).ToArray());
        insert.ExecuteNonQuery();
    }
}
