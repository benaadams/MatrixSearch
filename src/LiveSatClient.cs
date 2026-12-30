using System.Buffers.Binary;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

internal sealed class LiveSatClient(string? workerPath = null) : IDisposable
{
    private const int Length = 47 * 48;
    private readonly Lock gate = new();
    private Process? child;
    private TimeSpan retiredCpu, lastCpu;
    private SafeFileHandle? job;
    private bool disposed, busy;
    private int[][] variants = [];

    private TimeSpan ChildCpu()
    {
        if (child == null)
            return TimeSpan.Zero;
        try
        { lastCpu = child.TotalProcessorTime; }
        catch (Exception e) when (e is InvalidOperationException or Win32Exception or NotSupportedException)
        {
            // Keep the last observation if the OS has already reaped the worker.
        }
        return lastCpu;
    }

    internal int WorkerId
    {
        get { lock (gate) return child?.Id ?? -1; }
    }

    internal TimeSpan CpuTime
    {
        get { lock (gate) return retiredCpu + ChildCpu(); }
    }

    // Drain once after Repair, before starting another request on this client.
    internal int[][] TakeBinaryVariants()
    {
        lock (gate)
        {
            if (busy)
                throw new InvalidOperationException("LiveSat request still running");
            var result = variants;
            variants = [];
            return result;
        }
    }

    // One caller owns the pipes until the entire reply has been checked.
    internal int[] Repair(int[] original, int p, int seed, int milliseconds, byte[]? loop = null,
        bool blockExplore = false, bool cleanGuard = false)
    {
        if (p is not (2 or 3 or 5 or 7 or 11 or 13))
            throw new ArgumentOutOfRangeException(nameof(p));
        if (milliseconds <= 0)
            throw new ArgumentOutOfRangeException(nameof(milliseconds));
        int rank = original.Length / 48;
        bool useBlockExplore = blockExplore && loop == null && p is 7 or 11 or 13;
        bool useCleanGuard = cleanGuard && !useBlockExplore && loop == null && p is 7 or 11 or 13;
        bool invalid = loop == null
            ? original.Length % 48 != 0 || rank is < 40 or > 47 || (p == 2 && rank != 47)
            : p is not (7 or 11 or 13) || original.Length % 8 != 0 || original.Length is < 8 or > 512 || loop.Length != 128 + 4096 * 16;
        if (invalid || original.AsSpan().ContainsAnyExceptInRange(0, p - 1))
            throw new ArgumentException("Expected canonical residues for a supported rank", nameof(original));

        lock (gate)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            if (busy)
                throw new InvalidOperationException("LiveSat is already processing a request");
            variants = [];
            busy = true;
        }

        try
        {
            Task<(int[] Values, int[][] Variants)> reply;
            lock (gate)
            {
                ObjectDisposedException.ThrowIf(disposed, this);
                if (child is null || child.HasExited)
                    Start();
                Stream input = child!.StandardInput.BaseStream, output = child.StandardOutput.BaseStream;
                // Sync pipe writes can block too. Keep both directions under the same deadline.
                reply = Task.Run(() => Exchange(input, output, original, p, seed, milliseconds, loop, useBlockExplore, useCleanGuard));
            }
            // A synchronous timed wait also works when all pool threads are busy.
            int wait = (int)Math.Min(int.MaxValue, milliseconds + 1500L);
            try
            {
                if (!reply.Wait(wait))
                    throw new TimeoutException($"LiveSat exceeded {wait} ms");
            }
            catch (AggregateException e)
            {
                throw new IOException("LiveSat pipe exchange failed", e.GetBaseException());
            }
            var (result, extra) = reply.Result;
            if (!ReferenceEquals(result, original))
            {
                int modulus = p == 2 ? 4 : p;
                int maxErrors = loop == null && p != 2 ? Errors(original, p) : 0;
                if (useBlockExplore)
                    maxErrors = Math.Max(maxErrors, 64 + 10 * (47 - rank));
                if (result.AsSpan().ContainsAnyExceptInRange(0, modulus - 1) ||
                    (useBlockExplore && HasEmptyLeg(result)) ||
                    (loop == null && Errors(result, modulus) > maxErrors))
                    throw new IOException("LiveSat returned an invalid repair");
            }
            foreach (var y in extra)
                if (y.AsSpan().ContainsAnyExceptInRange(0, 1) || y.AsSpan().SequenceEqual(original) ||
                    HasEmptyLeg(y) || Errors(y, 2) != 0)
                    throw new IOException("LiveSat returned an invalid binary variant");
            lock (gate)
                variants = extra;
            return result;
        }
        catch (Exception e)
        {
            lock (gate)
                Stop();
            if (e is Win32Exception or InvalidOperationException)
                throw new IOException("LiveSat worker unavailable", e);
            throw;
        }
        finally
        {
            lock (gate)
                busy = false;
        }
    }

    private static bool HasEmptyLeg(int[] values)
    {
        for (int i = 0; i < values.Length; i += 16)
            if (!values.AsSpan(i, 16).ContainsAnyExcept(0))
                return true;
        return false;
    }

    // Ordinary requests fit in a single pipe write. Send the larger loop matrix
    // directly and reuse the small frame buffer to receive all reply vectors.
    internal static (int[] Values, int[][] Variants) Exchange(Stream input, Stream output, int[] original, int p,
        int seed, int milliseconds, byte[]? loop, bool blockExplore = false, bool cleanGuard = false)
    {
        int rank = original.Length / 48;
        int wire = (rank, p) switch
        {
            _ when loop != null => -(10000 + p),
            _ when cleanGuard => -(30000 + 100 * rank + p),
            _ when blockExplore => -(20000 + 100 * rank + p),
            (_, 2) => -2,
            (47, <= 7) => p,
            (46, <= 7) => -p,
            _ => -(100 * rank + p)
        };
        Span<byte> frame = stackalloc byte[12 + Length];
        BinaryPrimitives.WriteInt32LittleEndian(frame, wire);
        BinaryPrimitives.WriteInt32LittleEndian(frame[4..], seed);
        BinaryPrimitives.WriteInt32LittleEndian(frame[8..], milliseconds);
        if (loop != null)
        {
            BinaryPrimitives.WriteInt32LittleEndian(frame[12..], original.Length / 8);
            input.Write(frame[..16]);
            input.Write(loop);
        }
        var values = frame.Slice(12, original.Length);
        for (int i = 0; i < original.Length; i++)
            values[i] = (byte)original[i];
        input.Write(loop == null ? frame[..(12 + values.Length)] : values);
        input.Flush();

        output.ReadExactly(values);
        int[] result = original;
        for (int i = 0; i < values.Length; i++)
        {
            if (values[i] == original[i])
                continue;
            result = Expand(values);
            break;
        }
        int count = p == 2 ? output.ReadByte() : 0;
        if ((uint)count > 4)
            throw new IOException("Invalid LiveSat variant count");
        if (count == 0)
            return (result, []);
        int[][] extra = new int[count][];
        for (int i = 0; i < count; i++)
        {
            output.ReadExactly(values);
            extra[i] = Expand(values);
        }
        return (result, extra);

        static int[] Expand(ReadOnlySpan<byte> bytes)
        {
            var vector = new int[bytes.Length];
            for (int i = 0; i < bytes.Length; i++)
                vector[i] = bytes[i];
            return vector;
        }
    }

    private static int Errors(int[] x, int modulus)
    {
        int errors = 0;
        for (int a = 0; a < 16; a++)
            for (int b = 0; b < 16; b++)
                for (int c = 0; c < 16; c++)
                {
                    int d = a % 4 == b / 4 && b % 4 == c / 4 && c % 4 == a / 4 ? 1 : 0;
                    for (int t = 0; t < x.Length; t += 48)
                        d -= x[t + a] * x[t + 16 + b] * x[t + 32 + c];
                    if (d % modulus != 0)
                        errors++;
                }
        return errors;
    }

    private void Start()
    {
        Stop();
        // Build.cs writes the apphost of the current host beside its native solver libraries.
        bool windows = OperatingSystem.IsWindows();
        string executable = windows ? "LiveSat.exe" : "LiveSat";
        string rid = windows ? "win-x64" : $"linux-{RuntimeInformation.OSArchitecture.ToString().ToLowerInvariant()}";
        string exe = workerPath ?? Path.Combine(AppContext.BaseDirectory, "LiveSat", executable);
        if (workerPath == null)
        {
            NativeArtifacts.TryEnsureLiveSat();
            if (!File.Exists(exe))
                exe = Path.GetFullPath(Path.Combine("tools", "LiveSat", "bin", rid, executable));
        }
        if (!File.Exists(exe))
            throw new FileNotFoundException("Build LiveSat first", exe);

        // The worker waits for its first frame until assigned. Closing the only job
        // handle also terminates a native solve if the search process dies abruptly.
        // Linux has no job objects; there the worker exits on the closed pipe before
        // its next request.
        if (windows)
        {
            job = CreateJobObjectW(0, 0);
            var limits = new ExtendedLimits { LimitFlags = 0x2000 }; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if (job.IsInvalid || !SetInformationJobObject(job, 9, ref limits, Marshal.SizeOf<ExtendedLimits>()))
                throw new Win32Exception();
        }
        var start = new ProcessStartInfo(exe, "--worker")
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true
        };
        // dotnet-trace launch mode resumes the parent only. An inherited
        // suspend request would exhaust the worker deadline before Main.
        if (start.Environment.TryGetValue("DOTNET_DiagnosticPorts", out string? ports) && ports != null)
            start.Environment["DOTNET_DiagnosticPorts"] = ports.Replace(",suspend", ",nosuspend", StringComparison.OrdinalIgnoreCase);
        start.Environment.Remove("DOTNET_DefaultDiagnosticPortSuspend");
        child = Process.Start(start) ?? throw new IOException("LiveSat did not start");
        if (job != null && !AssignProcessToJobObject(job, child.SafeHandle))
            throw new Win32Exception();
        RankGpu.TryLowerBackgroundPriority(child);
    }

    private void Stop()
    {
        job?.Dispose();
        job = null;
        if (child is null)
            return;
        try
        {
            // On Linux the idle worker is blocked waiting for its next frame.
            // Give it EOF before waiting, otherwise every shutdown needs a kill.
            if (!busy && !OperatingSystem.IsWindows())
                child.StandardInput.BaseStream.Dispose();
            if (!child.WaitForExit(250))
            {
                child.Kill();
                child.WaitForExit(500);
            }
        }
        catch (InvalidOperationException) { } // Exited between wait and kill.
        finally
        {
            retiredCpu += ChildCpu();
            lastCpu = TimeSpan.Zero;
            child.StandardInput.BaseStream.Dispose();
            child.StandardOutput.Dispose();
            child.Dispose();
            child = null;
        }
    }

    public void Dispose()
    {
        lock (gate)
        {
            disposed = true;
            Stop();
        }
    }

    // Win-x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION. All other fields are zero.
    [StructLayout(LayoutKind.Explicit, Size = 144)]
    private struct ExtendedLimits
    {
        [FieldOffset(16)] internal uint LimitFlags;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern SafeFileHandle CreateJobObjectW(nint attributes, nint name);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetInformationJobObject(SafeFileHandle job, int infoClass, ref ExtendedLimits limits, int size);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool AssignProcessToJobObject(SafeFileHandle job, SafeProcessHandle process);
}
