using System.Buffers;
using System.Text.Json;

internal static partial class RankGpu
{
    internal sealed partial class Progress
    {
        // Candidate coefficients, field leaders and pair orders are immutable once published.
        // Clone the objects whose counters, collections or references the next batch mutates.
        internal Progress Snapshot()
        {
            Progress copy = (Progress)MemberwiseClone();
            copy.CurveArchive = CurveArchive.Select(e => e with { Next = (long[])e.Next.Clone() }).ToList();
            copy.CurveKeys = [];
            copy.CurveQueues = NewCurveQueues();
            copy.Sparse = Sparse with { };
            copy.Cyclic = Cyclic with { };
            copy.Dense = Dense with { };
            copy.Dyadic = Dyadic with { };
            copy.Blocks = Blocks with { };
            copy.Merged = Merged with { };
            copy.Jacobian = Jacobian with { };
            copy.Secondary = Secondary with { };
            copy.Fields = Fields.Select(f => f with { Repair = f.Repair with { } }).ToArray();
            copy.Tiers = Tiers.Select(t => t with { Jacobian = t.Jacobian with { } }).ToArray();
            copy.Arms = Arms.Select(a => a with { }).ToArray();
            copy.Parents = Parents.Select(p => p with { }).ToList();
            copy.Tested = new(Tested);
            copy.Index = null;
            return copy;
        }
    }

    internal sealed class CheckpointWriter(string path, int initialRound) : IDisposable
    {
        private Task _pending = Task.CompletedTask;
        private SnapshotBuffer? _liveSnapshot;
        private int _queued = initialRound;
        private int _saved = initialRound;
        private double _lastTime;

        public int Saved => Volatile.Read(ref _saved);

        public void Save(Checkpoint state, bool final = false)
        {
            if (!final && !_pending.IsCompleted)
                return;
            Exception? priorPendingFault = DrainPendingTask();
            if (!final && priorPendingFault != null)
                System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(priorPendingFault).Throw();

            // Always include the final CPU proof and cursor, even within a save interval.
            if (!final && !Due(state))
                return;
            // A pending insertion has already incremented Progress.Archived. Capture
            // the matching SQLite row count only once the transaction is durable.
            if (state.History is [{ Index: { } index }, ..])
            {
                index.Commit();
                state = state with { Archive = index.Mark };
            }
            _pending = QueueSnapshot(state, final);
            _queued = state.Rounds;
            _lastTime = state.Seconds;
            if (final)
            {
                Exception? finalWriteFault = DrainPendingTask();
                if (finalWriteFault != null && priorPendingFault != null)
                    throw new AggregateException(priorPendingFault, finalWriteFault);
                if (finalWriteFault != null)
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(finalWriteFault).Throw();
            }
        }

        private Exception? DrainPendingTask()
        {
            var task = _pending;
            _pending = Task.CompletedTask;
            try
            {
                task.GetAwaiter().GetResult();
                return null;
            }
            catch (Exception ex)
            {
                return ex;
            }
        }

        private bool Due(Checkpoint state)
        {
            double elapsed = state.Seconds - _lastTime;
            if (state.Live != null)
                return _lastTime <= 0 || elapsed >= 45;
            return elapsed >= 5 || (state.History?[0].Core == null && state.Rounds - _queued >= 8);
        }

        private Task QueueSnapshot(Checkpoint state, bool final)
        {
            string? backup = state.Options.Portfolio ? Previous(path) : null;
            int round = state.Rounds;
            if (state.Live is { } live)
            {
                // Commit any pending CUDA batch, harvest completed CPU polish/transfer items immediately,
                // and wait for remaining background CPU queues only on final shutdown saves. If a background
                // worker faulted, still persist the snapshot (including any verified proofs in PendingWorkerHits
                // and committed Attempted keys) durably to disk before propagating the original exception.
                Exception? workerFault = null;
                try
                {
                    live.CollectPrimeWorkers(finish: true, drainBackgroundCpu: final);
                }
                catch (Exception ex)
                {
                    workerFault = ex;
                }
                var buffer = _liveSnapshot ??= new SnapshotBuffer();
                buffer.Capture(state);
                var writeTask = Task.Run(() =>
                {
                    Program.SaveCheckpoint(path, buffer.WriteTo, backup);
                    Volatile.Write(ref _saved, round);
                });
                if (workerFault != null)
                {
                    try
                    {
                        writeTask.GetAwaiter().GetResult();
                        _queued = state.Rounds;
                        _lastTime = state.Seconds;
                    }
                    catch (Exception writeFault)
                    {
                        throw new AggregateException(workerFault, writeFault);
                    }
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(workerFault).Throw();
                }
                return writeTask;
            }

            // Non-live populations can share immutable factor arrays. Keep serialization
            // on the background thread and capture only the mutable search counters.
            var budget = state.Schedule;
            var frozen = state with
            {
                Elites = state.Elites.ToArray(),
                History = state.History?.Select(h => h.Snapshot()).ToArray(),
                Schedule = budget == null ? null : new Budget
                {
                    Milliseconds = budget.Milliseconds.ToArray(),
                    Targets = budget.Targets.ToArray(),
                    Batches = budget.Batches.ToArray()
                }
            };
            return Task.Run(() =>
            {
                Program.SaveCheckpoint(path, frozen, backup);
                Volatile.Write(ref _saved, round);
            });
        }

        public void Dispose()
        {
            try
            {
                if (DrainPendingTask() is { } unobservedFault)
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(unobservedFault).Throw();
            }
            finally
            {
                _liveSnapshot = null;
            }
        }

        // A live checkpoint can exceed 40 MiB. Write JSON into reusable chunks
        // so growth never requires a second copy of the existing snapshot.
        private sealed class SnapshotBuffer : IBufferWriter<byte>
        {
            private const int ChunkSize = 256 * 1024;
            private readonly List<byte[]> _chunks = [];
            private readonly List<ReadOnlyMemory<byte>> _written = [];

            internal void Capture(Checkpoint state)
            {
                _written.Clear();
                // JsonSerializer owns the token sequence, as in its Stream overload.
                using var json = new Utf8JsonWriter(this, new JsonWriterOptions { SkipValidation = true });
                JsonSerializer.Serialize(json, state);
            }

            internal void WriteTo(Stream stream)
            {
                foreach (var chunk in _written)
                    stream.Write(chunk.Span);
            }

            public Memory<byte> GetMemory(int sizeHint = 0)
            {
                int index = _written.Count;
                if (index == _chunks.Count)
                    _chunks.Add(GC.AllocateUninitializedArray<byte>(Math.Max(ChunkSize, sizeHint)));
                else if (_chunks[index].Length < sizeHint)
                    _chunks[index] = GC.AllocateUninitializedArray<byte>(sizeHint);
                return _chunks[index];
            }

            public Span<byte> GetSpan(int sizeHint = 0) => GetMemory(sizeHint).Span;

            public void Advance(int count)
            {
                if (count != 0)
                    _written.Add(_chunks[_written.Count].AsMemory(0, count));
            }
        }
    }
}
