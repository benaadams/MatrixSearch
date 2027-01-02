# Building and running MatrixSearch

## Build and test

Run the [C# build app](../Build.cs) from the repository root with the .NET 11 SDK. [global.json](../global.json) selects the latest installed patch in the 11.0.1xx band, starting at 11.0.100. The [shared build settings](../Directory.Build.props) select .NET 11, C# 15, nullable reference types and implicit usings for all projects. The [central package list](../Directory.Packages.props) pins direct dependency versions. Each project declares only the packages it uses.

```sh
dotnet run --file Build.cs
```

Projects and [solutions](../Directory.Solution.props) default to Release. Each project writes to its own `bin/` directory. Launch MatrixSearch with `dotnet bin/MatrixSearch.dll`. An explicit `dotnet build MatrixSearch.csproj -c Debug` writes to `bin/Debug/`. The local check projects select the host runtime and keep their executables in `bin/`. The SAT worker project also has a runtime-specific build directory, such as `tools/LiveSat/bin/win-x64/`.

The command builds MatrixSearch and the [research libraries](../tools/Rank47/Corrections/README.md#c-research-tools) in Release mode, and on Windows and Linux the SAT worker and 15 CUDA libraries. On macOS the build ends after the managed projects. The CPU tools and certificate checks need no GPU.

On Windows the build restores the locked LiveSat dependencies and compiles 15 CUDA libraries. Install the Visual Studio C++ x64 tools and the CUDA toolkit. The tested combination is Visual Studio 2022, CUDA 13.4 and an NVIDIA GPU with compute capability 12.0. The build uses `vswhere` or `VCToolsInstallDir` for MSVC and looks for `nvcc` using `CUDACXX`, `CUDA_PATH` and then `PATH`. Set `MATRIX_PTXAS_VERBOSE=1` for assembler diagnostics.

On Linux the build restores the locked LiveSat dependencies for `linux-x64` or `linux-arm64` and compiles the same libraries with `nvcc`, the system GCC and cuBLAS. Install the CUDA toolkit (13.4 tested) with `nvcc` on `PATH`, or set `CUDA_HOME` or `CUDACXX`. The libraries are written as `bin/libmatrix_*.so`, which the runtime resolves beside `MatrixSearch.dll`. The GPU architecture is read from `nvidia-smi`; without a visible driver the build uses `sm_120`. The [Linux CUDA image](../docker/linux-cuda.Dockerfile) combines `nvidia/cuda:13.4.3-devel-ubuntu24.04` with the .NET 11 SDK for x64 and arm64 hosts.

```sh
docker build -t matrixsearch -f docker/linux-cuda.Dockerfile docker
docker run --rm --gpus all -v "$PWD:/src" -w /src matrixsearch dotnet run --file Build.cs
docker run --rm --gpus all -v "$PWD:/src" -w /src matrixsearch dotnet bin/MatrixSearch.dll benchmark --smoke
```

- For a build without CUDA, run `dotnet run --file Build.cs -- --managed-only`.
- `Build.cs` caches SHA-256 input stamps in `bin/LiveSat/.build-stamp` and `bin/.cuda-stamp`, skipping `LiveSat` and any CUDA module whose `.cu` source, transitively included `.cuh`/`.h` headers, architecture and compiler flags have not changed. Append `-- --rebuild` to force a clean native recompile, or `-- --native-only` to build only missing or outdated `LiveSat` and CUDA modules without recompiling `MatrixSearch.dll`.
- When launched from a source checkout, GPU commands and `LiveSatClient` automatically run `Build.cs` (`--native-only` or `--live-sat-only`) before the first batch if any required `matrix_*` module or `LiveSat` worker is missing or out of date. Set `MATRIX_SKIP_AUTO_BUILD=1` to disable automatic native rebuilds.
- To select a different GPU architecture, append `-- --arch sm_90` to the build command, replacing `sm_90` with your target.
- The build runs up to four CUDA compilers concurrently, allowing one per logical CPU and 2 GiB of memory. Set `MATRIX_CUDA_JOBS=1` for serial compilation or choose a different positive limit.
- To build the [discovery experiments](../tools/Discovery/README.md#cuda-commands) separately, run `dotnet run --file Build.cs -- --discovery`.

Run `dotnet bin/MatrixSearch.dll --help` for the command list and `dotnet bin/MatrixSearch.dll rank-gpu --help` for search options. Use the repository root as the working directory so the solver can find the reference inputs under `fixtures/`.

Keep `bin/tables/` beside `MatrixSearch.dll`. The solver verifies each of the seven external tables against its expected SHA-256 digest on first use. On Windows and Linux, `Build.cs` publishes the matching SAT worker in `bin/LiveSat/`. Copy the whole build directory when moving the application to another machine with the same OS and architecture. A standalone `dotnet publish MatrixSearch.csproj` includes the managed application, tables and both license files. Use `Build.cs` to include the SAT worker and native CUDA libraries.

### Managed checks and benchmarks

Build the solution from the repository root to compile the application, CPU benchmarks, xUnit tests and check projects. The check projects reference the production assembly. The [Windows and Linux workflow](../.github/workflows/ci.yml) runs the managed tests with hardware intrinsics enabled and disabled, then exercises solver and certificate checks on CPU.

```sh
dotnet run --file Build.cs -- --managed-only
dotnet build MatrixSearch.slnx -c Release -warnaserror -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
dotnet test tests/MatrixSearch.Tests -c Release --no-build
dotnet tools/ChecksDefect/bin/ChecksDefect.dll --lower-cpu
dotnet tools/ChecksQuotient/bin/ChecksQuotient.dll --allocation
dotnet run --project tools/ChecksSat -c Release --no-build
```

Build the standalone [rank experiments](../tools/Rank47/Rank47.slnx) or [discovery tools](../tools/Discovery/Discovery.slnx) with `dotnet build tools/Rank47/Rank47.slnx` or `dotnet build tools/Discovery/Discovery.slnx`. Some experiment commands require local archives or native libraries. CI builds both solutions on Windows and Linux. The Linux job also checks C# formatting and compiles each file-based app with the code style analyzers enabled.

Set `DOTNET_EnableHWIntrinsic=0` in the test process environment to exercise the scalar paths. Clear it before benchmarking the native instruction set.

The [BenchmarkDotNet suite](../benchmarks/MatrixSearch.Benchmarks/) measures field residuals, feasibility checks, partial ancestor matches, repair preparation, symmetry packing, QR refinement, rational reconstruction and Tucker-core / exact-flat / Koszul / height screening. Run it in Release mode on an idle machine. The short job provides a quick check. Omit `--job short` for a longer measurement. Compare the runtime, instruction set, elapsed time and allocated bytes per operation in `BenchmarkDotNet.Artifacts/results/`.

```sh
dotnet run --project benchmarks/MatrixSearch.Benchmarks -c Release -- --filter '*' --job short
```

The short job measured these per-operation costs on a Ryzen 9 9950X running .NET 11.0.1 on Windows x64 with AVX-512. The first six benchmarks use 46 products modulo 7. The residual benchmark writes into an existing buffer. The local checks reuse that residual. The ancestor benchmark restores the original basis and checks both frames.

| Operation | Mean | Standard deviation | Managed allocation |
|---|---:|---:|---:|
| Evaluate 4,096 residual entries | 0.84 µs | 0.01 µs | 0 B |
| Check global feasibility | 4.50 µs | 0.16 µs | 0 B |
| Match partial ancestors | 1.25 µs | 0.03 µs | 0 B |
| Check 216 local restrictions | 16.6 µs | 0.35 µs | 0 B |
| Prepare 16 fibres | 2.67 µs | 0.09 µs | 6,712 B |
| Absorb and refill a dependent column | 35.7 µs | 1.52 µs | 8,856 B |
| Open three paired-rank repair steps at rank 44 | 65.54 ms | 0.374 ms | 200.7 KiB |
| Prepare, replay and score three rotated Joint passes at rank 44 | 9.25 µs | 0.66 µs | 75.8 KiB |
| Build rank-46 Jacobian witnesses without retaining a reduction | 2.16 ms | 0.10 ms | 39.82 KiB |
| Repair a rank-46 parent modulo 7 with a single coupled edit and cached Jacobian profiles | 15.54 ms | 1.08 ms | 297.21 KiB |
| Repair a rank-46 parent modulo 11 with a two-product edit and cached Jacobian profiles | 21.54 ms | 0.53 ms | 327.24 KiB |

Run `dotnet run --project benchmarks/MatrixSearch.Benchmarks -c Release -- --filter '*JointReplayBenchmarks*' '*JacobianBenchmarks*' '*CoupledRefinementBenchmarks*' --job short` to reproduce the final four rows. Each mean uses three measured iterations after three warmups. Input sparsity, CPU instruction support and system load affect these costs.

The [paired-rank benchmark](../benchmarks/MatrixSearch.Benchmarks/PairedDeficitBenchmarks.cs) starts with a rank-44 formula modulo 7, clears three coordinates and checks that all 216 blocks still pass activity and span. It measures three opening steps without polishing. To reproduce that row, run `dotnet run --project benchmarks/MatrixSearch.Benchmarks -c Release -- --filter '*PairedDeficitBenchmarks*' --job short`.

To profile a live search, read `pid` from its `status.json` and attach `dotnet-trace` to that process. The trace covers the managed search process. Each SAT worker has its own process and request deadline. When a profiler launches the search, the worker starts without waiting for the parent's diagnostic port to resume it.

```powershell
$searchId = (Get-Content -Raw results/live-new/status.json | ConvertFrom-Json).pid
dotnet-trace collect --process-id $searchId --profile dotnet-sampled-thread-time,gc-verbose --duration 00:00:01:00
```

### CPU proof checks

See the [theorem catalog](theorems/README.md) for public verification commands, separate audit results and archive requirements. The standalone `.NET 11` CPU verifiers run directly from the repository root without Python or CUDA:

```sh
dotnet run --file tools/CheckMath.cs
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --file tools/Rank47/Corrections/ProjectedSupportCheck.cs
dotnet run --file tools/Rank47/Corrections/WittJetAndHeightCheck.cs
```

The [dyadic proof replay](dyadic-search.md#commands) requires two prepared endpoint inputs.

### GPU test

The rank, certificate, dyadic and structural verifiers run in-process in `.NET 11` C# using exact `BigInteger` rational arithmetic ([`src/IndependentVerifier.cs`](../src/IndependentVerifier.cs)), requiring no Python installation ([`dyadic_gpu_verify.py`](../dyadic_gpu_verify.py) and [`replay.py`](../replay.py) remain available as optional external cross-checks). The default control is the [exact 48-product formula](../fixtures/rank48.json). On Linux run `dotnet bin/MatrixSearch.dll rank-gpu-test` from the repository root.

```powershell
$app = 'bin/MatrixSearch.dll'
dotnet $app rank-gpu-test
```

The test checks CPU and CUDA scores, recovers a damaged 48-product control, rejects corrupted coefficients and exercises archive recovery and checkpoint migration. It writes test results under `results/rank-gpu-test/`. The [live route tests](rank-search.md#live-route-tests) cover the production search components, equivalence checks, graph recovery and adaptive scheduling.

## Run the GPU search

For the integrated search, run from the repository root. The release build compiles the CUDA kernels, the search executable and the SAT worker. Keep the three pinned repositories in `upstream/` available. On a fresh checkout use `git submodule update --init --recursive`. A fresh checkout includes the mathematical inputs. The search creates large SQLite files and checkpoints under the chosen output directory. Keep these local and allow for growth during a long run.

```powershell
$app = 'bin/MatrixSearch.exe'
& $app rank-campaign --live --days 1 --output results/live-new
```

To give a stopped or completed exploratory portfolio a new duration, add `--resume` and use the directory containing `checkpoint.json` and its matching `starts.sqlite`. To preserve the deadline after an orderly stop, remove the stop marker and specify `--resume --keep-deadline` without a duration. After a crash use `--recover`. The [live status fields](rank-search.md#status-and-verification) distinguish discrete work from numerical starts. Directories matching `results/live-*/` are working data outside the committed research snapshot.

Use a new or empty output directory. These commands start a short run and then continue it for one additional round. Use `--minutes 15` in place of `--rounds 1` for a timed run.

```powershell
$app = 'bin/MatrixSearch.dll'
dotnet $app rank-gpu --rank portfolio --core --rounds 1 --output results/smoke
dotnet $app rank-gpu --resume --rounds 1 --output results/smoke
```

The default `rank-gpu` portfolio targets 47 down to 40 products. It uses seed `20261213`, 1,024 walks and 256 sweeps by default. Individual search methods can use different batch sizes. The solver combines numerical refinement, compression, transfers between ranks and modular repairs. After verifying an improvement, the portfolio focuses on the next lower rank until it reaches 40.

| Option | Behavior |
|---|---|
| `--live` | Runs the [live scheduler](rank-search.md#scheduling-and-recovery) with its own batch sizes (automatically lowering worker and `LiveSat` process priority to `BelowNormal` while keeping the CUDA dispatch thread one step above the worker pool unless `MATRIX_NORMAL_PRIORITY=1` is set). Requires the exploratory portfolio. Use a separate directory for `--core` or dedicated symmetry trials. |
| `--skip-47` | Restricts a live campaign to ranks 40–46 and saves the restriction. Copy a stopped campaign first to retain an unrestricted branch. On resume, `Prime` uses the saved GPU time estimates and limits catch-up per batch. See [scheduling and recovery](rank-search.md#scheduling-and-recovery) for rank targets and worker checkpoint handling. |
| `--core` | Adds the [15-product residual search](rank-search.md#fifteen-product-core-search) and related full-formula experiments to the exploratory portfolio. One route fixes 32 products and tries to replace the remaining 16 with 15. |
| `--rank 47` or `--rank 45-47` | Selects specific targets instead of the portfolio. Omit `--core`. The solver also accepts 48 as a control. |
| `--explore off` | Disables the exploratory strategies for a comparison run. Omit `--core` because it requires exploration. |
| `--source none` | Omits the default source formula. The separate `rank-gpu-blind` benchmark targets 48 from random starts. |
| `--parents PATH` and `--warm-start PATH` | Import checkpoint candidates for deletion or for the same ranks, respectively, when starting a run. |
| `--resume` | Restores settings, populations, rank timing estimates and counters. Pending modular worker results enter the lift path before the first round. Supply the same output directory and a new duration or round limit. |
| `--inject PATH` | Imports additional candidates at matching ranks during resume. You can repeat `--parents`, `--warm-start` or `--inject` to read multiple checkpoints. |

For a supervised run, choose a separate output directory.

```powershell
dotnet bin/MatrixSearch.dll rank-campaign --core --days 3 --output results/three-days
```

The supervisor stores the deadline and worker state in `campaign.json`. It retries failed workers up to its failure limit. Use `--recover` for a pending campaign, or `--resume --keep-deadline` for a stopped or failed campaign with time remaining. The optional `--on-logon` flag registers Windows sign-in recovery. See [supervised runs](rank-search.md#supervised-multi-day-runs) for the recovery commands.

To request a stop, create a file named `stop` in the run directory. Remove it before resuming. Copy a stopped run as a complete directory. Keep `checkpoint.json`, `checkpoint.previous.json` when available, `starts.sqlite`, `source.json` when present, and `records/` together. On resume, the worker can recover from the previous checkpoint if the current file is missing or damaged.

### Interpret the output

Live search uses four persistent SAT clients. Each client budgets one worker per 16 visible logical CPUs, rounded down to a minimum of one and a maximum of four. Set `MATRIX_LIVE_SAT_WORKERS` to 1, 2, 3 or 4 before launch to select a per-client limit. The solver can use fewer workers for short requests. This setting leaves process affinity unchanged.

For `--live --skip-47`, the worker reads these trial multipliers at startup and on resume. Each accepts `1`, `2` or `4`. A blank value leaves that setting unset.

| Variable | Trial count | Default without overrides |
| --- | --- | --- |
| `MATRIX_LOWER_PRIME_TRIAL_SCALE` | 2,048 × multiplier per Prime fibre | 2,048 |
| `MATRIX_LOWER_JOINT_TRIAL_SCALE` | 4,096 × multiplier per Joint system per pass | 8,192 |

`MATRIX_LOWER_TRIAL_SCALE` supplies a shared multiplier for either engine without an explicit setting. For example, setting it to `2` and setting `MATRIX_LOWER_PRIME_TRIAL_SCALE=1` gives 2,048 and 8,192 trials. Runs including rank 47 use 2,048 and 4,096. Signed orbit batches have separate fixed budgets.

The Prime trial totals include stationary even trials whose score and zero delta the kernel can write directly. After a CUDA build on Windows, run `dotnet run --file tools/CheckPrimeStationarity.cs -- bin/matrix_field.dll` to compare those trials with padded controls and check the raw scores and compacted results. On Linux pass `bin/libmatrix_field.so`.

For ordinary Joint passes, `JointShortlistTailSystems` counts systems that needed more than 24 guarded replays to select the continuation. `JointShortlistTailTried` counts the extra proposals and `JointShortlistTailAccepted` counts passes recovered from that group. On the first pass of any guarded Prime lane window, `JointUnchangedPass0Starts` (`JointUnchangedRecruitStarts` on recruitment windows) counts accepted unchanged inputs, `JointChangedTieTried` counts additional tied finalists checked and `JointChangedTieOffered` counts changed alternatives submitted to the archive. `JointChangedTieRetained` counts offers that set a record. These extra checks share the 48-proposal limit and leave the continuation counters unchanged.

`JointEightDonorTried` and `JointEightDonorGains` count 12-slot grouped windows and those that update an archive. `JointNineDonorTried` and `JointNineDonorGains` give the corresponding counts for 13 slots. For two-product edits, compare `JointMultiCoupledPairKept` before CUDA with `JointMultiCoupledPairUnobstructed` after refreshing the Jacobian and `JointMultiCoupledPairRetained` after archive selection. The [Joint search description](rank-search.md) explains the projection and guard checks.

In `status.json`, `live.scheduler.fieldTrials` reports `primePerFibre`, `jointPerSystem` and the worker totals `primeTrialsRun` and `jointTrialsRun`. Each Prime lane has 16 fibres. Joint skips systems with no terms. Divide the totals by `live.usage.elapsedSeconds` for trial rates. These counters reset on worker startup. Multiple trials can yield the same proposal, so compare retained improvements per hour and parent jobs per second as well.

In a `--live --skip-47` run, the scheduler can launch a ready Prime wave during Joint replay. Set `MATRIX_DISABLE_JOINT_OVERLAP=1` to disable this scheduling option. Compare separate copies of the same stopped checkpoint and subtract the starting cumulative counters. Record worker and SAT CPU seconds, kernel time, `live.scheduler.JointOverlapPrimeWaves`, retained archive gains and SAT outcomes alongside rounds per second. Overlapped Prime waves increase the batch count within a round. Check `live.scheduler.JointOverlap` for queue pressure, preparation delays, engine priority, stale inputs and lane conflicts. When comparing CPU limits, fix `MATRIX_LIVE_SAT_WORKERS` first. Then test the automatic budget with the same checkpoint and affinity. The [rank budget](rank-search.md) targets 15% of timed GPU work at rank 42 and 23% at rank 44 by default.

- `status.json` reports `bestNumerical`, `boundedCandidates` and `normCandidates`. Relative error is the Frobenius norm of the tensor residual divided by 8. For a bounded candidate, each term’s three maximum absolute factor entries have a product greater than zero and at most 64. The separate norm limits constrain the sum of the product norms divided by 8. A large ratio can indicate cancellation. For ranks 45 and higher, `geometry` reports alignment between pairs of factors and opposition between whole products.
- `coreSearch.free47.cuts` tracks the ternary search. The [selection rule](../src/RankCutArchive.cs) keeps up to nine low-error profiles and gives two of three exploratory slots priority to candidates missing the fewest independent target slices across the three orientations. A lower defect score alone does not certify a solution.
- A proposed improvement is written to `improvement-<rank>.json`. Check `independent-verification.json` and the matching formula hash before reporting a result. A small residual, a modular identity or a limiting family with growing coefficients cannot certify an exact rational formula.
- If the live worker rejects an invalid pending certificate, it reports the error and saves the entry in `Live.RejectedCertificates` in `checkpoint.json`. Inspect the entry there and the count in `status.json` under `live.research.RejectedCertificates`. Resume normally after the checkpoint is saved. The worker retries publication failures from `Live.PendingCertificates` and skips quarantined entries.

The [GPU search guide](rank-search.md) covers the solver, symmetry trials, compression, cancellation controls and checkpoint formats. For the parameterized rank-48 identity, see the [rational coefficients](../fixtures/laurent48.json) and [symbolic verification](../README.md#exact-48-product-family).

### Paired shortlist replay

Run this diagnostic on a saved lower-rank checkpoint after building the solution and CUDA libraries.

```sh
dotnet tools/ChecksDefect/bin/ChecksDefect.dll --shortlist-pairs results/lower/checkpoint.json 8 4096 20270101
```

The three optional numbers specify the desired pair count, maximum planned jobs and seed. The defaults are 8, 4,096 and 20270101. Add `--cpu` to stop after the helpers, coupled refinement and the prepared archive offer. GPU replay uses a fixed 4,096 trials per system per pass, independent of live worker settings. Make the CUDA libraries in `bin` available on the library search path.

The diagnostic takes switched jobs from a frozen set of parents. It replays both candidates with the same job seed and separate copies of the lane. It writes JSON with pre-helper and final errors, obstruction checks, offer outcomes and archive gains. The checkpoint stays unchanged. The job limit can yield fewer pairs than requested.

## Related experiments

| Guide | Purpose |
|---|---|
| [Rank-48 symmetry search](orbit-search.md) | `orbit-search` fits a 48-product formula from random coefficients under a fixed group action. `orbit-benchmark` compares FP32 execution with a 49-product control and cuBLAS. |
| [Bounded construction search](structural-search.md) | `structural` explores compositions and embedded subproducts, then checks the rational identities. |
| [Dyadic search](dyadic-search.md) | `dyadic-gpu` explores exact scaled-integer splits, merges and flips. The 68,455-move replay uses a known rank-48 target. `dyadic-gpu-recovery` tests local recovery separately. |

### Replay the integer formulas and shifted-chain certificates

After generating the local results in the next section, the independent replay checks the upstream certificate report, baseline fixtures, saved family specifications and integer formulas, including a deliberately corrupted sign. It requires the local `upstream/finite-extraction/supplement-shifted-chains/` directory. The generated multiplier test compares 3,000 products with a `BigInteger` implementation.

```powershell
python -I -B replay.py --all-improvements
dotnet bin/MatrixSearch.dll generated-test
```

### Run the certificate and integer searches

Run the following workflow after building. It uses the local `upstream/` sources and shares fixed paths under `results/`. Use a separate working copy to preserve any prior local runs. The `formulas` and `generate` commands also write generated C# source. Rebuild before testing generated code.

```powershell
New-Item -ItemType Directory -Path results -Force | Out-Null
python -I -B verify.py --baseline --output results/baselines.json
dotnet bin/MatrixSearch.dll test
dotnet bin/MatrixSearch.dll formulas
dotnet build
dotnet bin/MatrixSearch.dll generated-test
dotnet bin/MatrixSearch.dll order-dp
dotnet bin/MatrixSearch.dll recurrence
dotnet bin/MatrixSearch.dll search --minutes 45
dotnet bin/MatrixSearch.dll flips --minutes 15
dotnet bin/MatrixSearch.dll generate
dotnet build
dotnet bin/MatrixSearch.dll generated-test
dotnet bin/MatrixSearch.dll benchmark
python -I -B replay.py --all-improvements
dotnet bin/MatrixSearch.dll report
```

The `search` and `flips` commands use seed `20261211` for a fresh run. The duration applies to each invocation. Resume them from their respective checkpoints with the following commands.

```powershell
dotnet bin/MatrixSearch.dll search --resume --minutes 10
dotnet bin/MatrixSearch.dll flips --resume --minutes 10
```

Use `dotnet bin/MatrixSearch.dll replay-flip results/flip-improvement-1.json` to replay the first flip witness if your search saved one. Ctrl+C or a stop file (`results/stop-family` for `search`, `results/stop-flips` for `flips`) requests a stop at a batch boundary. Remove the stop file before resuming. The family checkpoint stores the random state, iteration count, beam, screened frontier and timing counters. The flip checkpoint stores the next seed, counters and verified winners.

## Shifted-chain certificates

The `search` command looks for finite certificates in the [shifted-chain construction](https://github.com/SECQUOIA/finite-extraction-matrix-multiplication/blob/db13b629728ea5b3606b27959ceec93596557313/README.md). It uses floating-point scores to choose candidates and the upstream rational-interval checker to certify them. The counts `rStar` and `mStar` refer to batches of copies in that construction. The separate `rank-gpu` command targets the product count for a single 4×4 multiplication.

Forward arities consist of a repeated arity `D`, an ordered variable sequence, and the ramp `(3j,3j-1)` for descending `j`. The initial grid uses `D=4`, `t=1`, `R=2..18`, sequence lengths `0..3`, variable arities `2..16`, `L=1180..1260` in steps of five, and `N=28336`. Regression counters are 61,472 paths, 1,045,024 settings, 2,084 incoming pairs, 13,872 histogram/ramp groups, and 235,824 grouped scores. See the saved grid measurements for the counts.

For equal histograms, the exact final `s` determines order dependence. Partial-chain pruning uses componentwise dominance of both coordinates. The order dynamic program retains a frontier for each remaining multiset and carries a compact order witness. It uses exact affine bounds to compare completed chains and exact recurrence when those bounds overlap.

For a repeated arity `D`, write `x=3c-1`, `y=3r-1`. A transition satisfies `(x,y) -> (y,((D+2)x+y+3e)/D)` with integer `0<=e<D`. The implementation computes an exact prefix and uses powers of the integer matrix `[[0,D],[D+2,1]]` divided by `D^L` to enclose the remainder. Equal prefix pairs share the same exact continuation. All narrowing operations in the small-state dynamic program are checked.

Expanded exploration uses thresholds `2.26`, `2.255`, `2.2525`, variable lengths through eight, variable arities through 32, and a beam of 96 distinct structures per threshold. Mutations refine `L` and `N` at unit resolution and change order, length and ramp. Random restarts use `scale=.01/(target-2.25)`, `D` from `max(2,floor(3*sqrt(scale)))` through `floor(8*sqrt(scale))`, `L` in `[floor(700*scale),floor(3000*scale))`, `R` in `[2,40)`, and `N` in `[floor(14000*scale),floor(60000*scale))`. Mutated widths are clamped to `1,000..500,000`, ramps to `2..64`, and repeated-run lengths are at least ten. At batch indices divisible by 16, the solver runs order optimization if the sequence has more than three variable arities.

The screen uses cached multinomial-mode logarithms and binary-searches the least feasible `k`. The logarithmic approximations and beam pruning are heuristic. The screened frontier contains unverified candidates. Its iteration marker identifies the coverage of the retained history. The verified frontier contains independently certified checkpoint winners. Coefficient-generation cost and seed-size bounds are separate from copy-count scoring.

### Certified costs

The saved certificates include factored counts, digit counts, outward logarithm intervals and a conservative seed-size bound. The summary lists the following bounds for the supplied specifications.

| Threshold | Certified Phi upper bound | Decimal digits of rStar | Decimal digits of mStar |
|---|---:|---:|---:|
| 2.26 | 2.259999990565 | 205,419,474,324 | 175,651,575,970 |
| 2.255 | 2.254999942815 | 6,533,305,929,138 | 5,922,905,953,224 |
| 2.2525 | 2.252499994427 | 198,169,926,332,746 | 186,531,438,383,799 |

For the family screen, batches smaller than 2,048 use the CPU. Larger batches use CUDA with reusable pinned staging buffers. The dispatch measurements give median CPU and pinned CUDA end-to-end times of 46.63 ms and 1.99 ms for 235,824 scores. For 512 scores, the medians are 0.11 ms and 0.19 ms. These timings exclude preprocessing and certification.

The interpolation experiment tests a conservative enclosure of the two-stage support. It gives no saving over `139 × 67 = 9,313`. The actual composed support, the complete extraction identity and an overhead bound for unbounded depth remain open. The certificate search uses no interpolation discount.

## Integer formulas and performance

The 2×2 regression recovers two seven-product formulas by searching signed cyclic orbits. For the 3×3 and 4×4 integer formulas, the verifier uses the `tr(ABZ)` convention. The coefficient `W[k,i]` contributes to the output entry `C[i,k]`. The `flips` command runs 256 walks of 1,024 steps per batch. It tests signed changes in the ternary or wider integer encoding and keeps schedule improvements separately from raw addition counts.

The generated C# multipliers use `Int64`. Callers must keep intermediate values in range. The table counts binary additions and subtractions in the generated schedules.

| Multiplier | Products | Additions and subtractions |
|---|---:|---:|
| [2×2](../src/GeneratedRankSeven.cs) | 7 | 18 |
| [3×3](../src/GeneratedSide3.cs) | 23 | 60 |
| [4×4](../src/GeneratedSide4.cs) | 49 | 175 |

The 4×4 integer schedule and the 48-product rational family use different coefficients. The integer schedule file identifies the formula used by `generate` for each of sides 3 and 4.

### FP32 multiplication benchmark

The multiplication benchmark tests sizes 255, 256, 257, 1,024 and 4,096 with random, sparse, identity and cancellation-heavy FP32 inputs. Methods include cuBLAS pedantic FP32, explicitly enabled TF32, conventional CUDA tiles of 16 and 32, one and two Strassen levels, fused Strassen packing, and verified 3×3/4×4 formulas. The recursive formula benchmarks use cuBLAS pedantic FP32 for their leaf products. Three warm-ups precede 15 timed repetitions. A full FP64 product of the same FP32 inputs supplies the error reference.

The strict comparison requires `max_abs_error / (n * max_abs(A) * max_abs(B)) <= 1e-6`. The relaxed threshold is `1e-4`. The output-relative comparison requires both the strict bound and relative Frobenius error at most `1e-5`. This matters for cancellation-heavy inputs where a small input-scaled error can still be large compared with the output.

The saved benchmark includes the following medians for random 4,096×4,096 inputs. Device-resident times include packing, padding, products and recombination where applicable. Host-to-host times include transfers and output initialization. The summary groups the results by accuracy threshold.

| Method | Device-resident | Host-to-host | Relative Frobenius error |
|---|---:|---:|---:|
| cuBLAS pedantic FP32 | 1.914 ms | 14.327 ms | 5.75 × 10⁻⁷ |
| Fused one-level Strassen | 1.981 ms | 13.864 ms | 1.62 × 10⁻⁶ |
| cuBLAS TF32 | 0.835 ms | 13.928 ms | 2.61 × 10⁻⁴ |

### Additional checks and benchmarks

```powershell
dotnet bin/MatrixSearch.dll orderbench
dotnet bin/MatrixSearch.dll scorebench
dotnet bin/MatrixSearch.dll cpu-flips
dotnet bin/MatrixSearch.dll benchmark --smoke
dotnet run --file tools/InterpolationCheck.cs
dotnet run --file tools/Rank47/Landscape.cs
dotnet build -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
dotnet format style MatrixSearch.csproj --diagnostics IDE0005 --verify-no-changes --no-restore
```

### Kernel replay

Set `MATRIX_FIELD_CAPTURE=<directory>` during a live search to record the first 32 `field_modes_batch` calls, `MATRIX_DEFECT_CAPTURE=<directory>` to record the first 32 `discover_defect3` calls, or `MATRIX_WALK_CAPTURE=<directory>` to record the first 400 `discover_walk_capture` calls, then replay them against a built library. The replay reports the CUDA event time of each call and a hash of its outputs, so two builds of the library can be compared for identical results.

```sh
MATRIX_FIELD_CAPTURE=results/field-capture dotnet bin/MatrixSearch.dll rank-gpu --resume --live --minutes 1 --output results/live-check
dotnet run --file tools/KernelReplay.cs -- field results/field-capture --library bin
MATRIX_DEFECT_CAPTURE=results/defect-capture dotnet bin/MatrixSearch.dll rank-gpu --resume --live --minutes 1 --output results/live-check
dotnet run --file tools/KernelReplay.cs -- defect results/defect-capture --library bin
MATRIX_WALK_CAPTURE=results/walk-capture dotnet bin/MatrixSearch.dll rank-gpu --resume --live --minutes 1 --output results/live-check
dotnet run --file tools/KernelReplay.cs -- walk results/walk-capture --library bin --iterations 3
```

Pass `--only field-003` to time one batch and `--dump results/replay` to write its raw outputs. A walk segment continues from device state left by the earlier segments of its thread, so the walk replay runs each thread's recorded sequence in order, once per iteration on a fresh thread, and hashes only what a call determines: the packed states, the per-walk statistics, the sampled walk IDs with the hit list sorted, and the counters. The snapshot winners and first-return positions depend on which walk gets there first and stay out of the hash.

## Sources

- [Shifted-chain manuscript and supplement](https://github.com/SECQUOIA/finite-extraction-matrix-multiplication), revision `db13b629728ea5b3606b27959ceec93596557313`.
- [Public rational schemes](https://github.com/dronperminov/FastMatrixMultiplication), revision `17eeaf7e60843ce7e0b75cb7a839fb4373759cc3`.
- [Ternary flip-graph reference](https://github.com/dronperminov/ternary_flip_graph), revision `1ab814b34a592ee8fd4a7dac1ac174c1d8baca69`.
- [GPU flip-graph paper](https://arxiv.org/abs/2609.17533) and [artifact](https://zenodo.org/records/23043062). Its measurements concern GF(2) arithmetic.
- [Characteristic-zero rank-40 lower bound](https://github.com/NicholasWierenga/matmul-rank-4x4-lower-40) and [Lean 4 rank-41 lower-bound certificate](https://github.com/Myles-Li/matmul-4x4-rank-41) for $\langle 4, 4, 4 \rangle$.
- [Lean 4 Witt-jet, height-bound and valued degeneration formalizations](https://github.com/constantterm/gln) (`constantterm/gln`).
