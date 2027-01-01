# Dyadic rules and reachability

## Scope

For direct coefficient recovery with a published symmetry constraint, see [Rank-48 symmetry search](orbit-search.md). The dyadic walks and recovery fixtures below use different search spaces.

The CPU reference and CUDA dyadic engines support fractional coefficients and reversible identity-preserving transformations. A target-informed certificate connects the imported rank-49 4×4 formula to the published rational rank-48 formula. Every move, every intermediate bound and both full tensor identities are checked independently. CUDA replay matches every consumed and produced coefficient against the CPU path. This establishes reachability under the implemented rules. The random search remains heuristic and has no guaranteed discovery time.

The `dyadic-gpu` command runs parallel fractional walks in `matrix_dyadic.dll`. Each walk has up to 8,192 temporary term slots. The separate `structural` CUDA search uses integer coefficients, 64 term slots and at most two temporary extra terms; its storage cannot replay this certificate.

## Exact representation and rules

Each factor coefficient is an integer numerator over 512. Bounds independently limit the reduced denominator, coefficient magnitude and temporary term slots. General bounds are denominator 512, magnitude 64 and 8,192 slots on both backends. CUDA stores signed 32-bit coefficients, evaluates products and divisions in signed 64-bit integers, and restricts rational move parameters to signed 32-bit magnitude. Nonrepresentable results are rejected rather than rounded. The known rank-48 endpoint uses coefficients from `0, ±1, ±1/2, ±1/4, ±1/8`.

The rules are:

- Split one factor into two arbitrary grid vectors whose sum equals the original, keeping the other factors fixed. This can introduce fractions directly.
- Merge two terms sharing the other two factors by adding their remaining factors.
- Rescale two factors reciprocally by an exact rational ratio, provided both resulting vectors satisfy the coefficient bounds. Ratios need not themselves be dyadic: for example, rescaling a `3/8` coordinate by `8/3` can leave both factors dyadic.
- Apply a weighted flip to terms sharing a factor. With shared `u`, replace `(u,v1,w1), (u,v2,w2)` by `(u,v1+t*v2,w1), (u,v2,w2-t*w1)`. The two extra tensor terms cancel exactly.
- Insert or remove a term with an identically zero factor. Inverse splits can turn such a zero term into a cancelling pair.

Each rule has an inverse. Legal temporary increases in rank, coefficient magnitude and addition count are allowed within the declared bounds. Incumbent scores select saved winners, but do not reject legal walk transitions. Permutation of terms is represented by multiset equality.

## Constructive coverage

Consider any two exact 4×4 formulas with at most 56 terms each, coefficients on the eighth grid, and coefficient magnitude at most one. The implemented rules connect them within the general bounds above:

1. Split every factor into coordinate vectors, expanding each term into elementary coordinate tensors.
2. Rescale each elementary term so its first two factors are unit coordinate vectors. Transfer their scalar coefficients into the third factor. Products of three eighth-grid coefficients lie on the 1/512 grid.
3. Merge matching coordinate tensors and remove zero terms. Exact tensor equality leaves the same 64-term schoolbook formula for both endpoints.
4. Reverse the second endpoint's expansion to connect the first endpoint to it.

Accumulate elementary tensors as they are produced. There are at most 4,096 accumulator coordinates, at most 56 unprocessed original terms, and fewer than 48 pending split pieces in depth-first expansion. These fit within 8,192 slots. Each accumulated coefficient is a partial sum of at most 56 products of magnitude at most one, so magnitude 64 suffices. Forward and reversed paths obey the same bounds.

This is a constructive connectivity argument for that endpoint class, not an exhaustive enumeration by the random proposal generator. The bounds matter: an endpoint inside a small coefficient alphabet does not imply that every connecting path stays inside that alphabet or a 64-slot buffer. The argument establishes no practical rediscovery-time bound and no rank-47 solution.

## Rank-48 certificate

The reproducible witness has 68,455 moves, peaks at 3,750 term slots, and uses coefficient magnitude at most 3/2 with reduced denominators at most eight. Its declared replay limits are 4,096 slots, magnitude two and denominator eight. A narrower path may exist; these measurements are not lower bounds on intermediate requirements.

The construction reads the known target to produce the path. It is a reachability audit, not blind rediscovery. `dyadic_verify.py` independently checks the complete initial and target tensors with `Fraction`, every local tensor delta with exact integer arithmetic, rule legality, multiset consumption and all intermediate bounds. It also rejects a corrupted move. The certificate is approximately 28 MB.

The target is pinned to PLinOpt revision `d327daa9454dbfb103cd9de816c9d9cca3808442`. The [replay code](../src/DyadicReachability.cs) checks the local coefficient files against the hashes supplied in the local provenance manifest. The original algorithm is described by [Dumas, Pernet and Sedoglavic](https://arxiv.org/abs/2506.13242); the coefficient files are in [PLinOpt](https://github.com/jgdumas/plinopt/tree/d327daa9454dbfb103cd9de816c9d9cca3808442/data).

## Commands

Run from the repository root. The replay reads two inputs under the ignored `results/` directory. A fresh clone requires preparation.

1. **49-product start.** The first side-four, length-49 entry of `results/imported-schemes.json` comes from `upstream/schemes/schemes/known/alpha_tensor/4x4x4_m49_ZT.json`. With the schemes submodule initialized and the managed build complete, `dotnet bin/MatrixSearch.dll formulas` creates this file. Run that step in a disposable checkout if needed because [the generator](../src/Formulas.cs) also rewrites generated C# sources.
2. **48-product target.** Place the three original `.sms` files from the [pinned PLinOpt data directory](https://github.com/jgdumas/plinopt/tree/d327daa9454dbfb103cd9de816c9d9cca3808442/data) in `results/dyadic-reference/` without converting line endings. That directory also needs `provenance.json`. Its `files` array must include the three filenames and uppercase SHA-256 digests. The verifier reads the following fields.

```json
{
  "files": [
    {"name":"4x4x4_48_rational_L.sms","sha256":"8EBA3256D1012FE794B90C2A1FCEAD5CCC0DB966CC388C2A51609845406B8617"},
    {"name":"4x4x4_48_rational_R.sms","sha256":"4BC68B6DD3C8125AA59EBB7DE706A54520876CFABCC83A4F5DC84EBFD60C1FE5"},
    {"name":"4x4x4_48_rational_P.sms","sha256":"F67FAA68030D6AC4E625E800800F60FE74722188B7189B86B34B34D8A4833F1D"}
  ]
}
```

The [CPU certificate instructions](theorems/binary-quotient-connectivity-and-2adic-obstructions.md#verification) use the managed build only. With the inputs prepared, the full sequence including GPU experiments is

```powershell
dotnet run --file Build.cs
dotnet bin/MatrixSearch.dll dyadic-test
dotnet bin/MatrixSearch.dll dyadic-reachability
python -I -B dyadic_verify.py results/dyadic-reachability
dotnet bin/MatrixSearch.dll dyadic-search --steps 512 --seed 20261211 --output results/dyadic-trial
python -I -B dyadic_verify.py results/dyadic-trial
dotnet bin/MatrixSearch.dll dyadic-gpu-test
python -I -B dyadic_gpu_verify.py results/dyadic-gpu-test
dotnet bin/MatrixSearch.dll dyadic-gpu-bench
dotnet bin/MatrixSearch.dll dyadic-gpu --minutes 15 --output results/dyadic-gpu-trial
dotnet bin/MatrixSearch.dll dyadic-gpu-replay results/dyadic-gpu-trial/best-witness.json
python -I -B dyadic_gpu_verify.py results/dyadic-gpu-trial
```

`dyadic-reachability` regenerates its certificate and report in `results/dyadic-reachability`. `dyadic-search` requires a fresh output directory, accepts 0 through 100,000 proposals, and records an accepted-move certificate, an exact-verified best formula and status. It starts from the integer rank-49 formula without using the rank-48 target. Ctrl+C stops at a proposal boundary; resume is not implemented. The CPU implementation is a correctness reference, not a throughput replacement for CUDA.

The proposal policy mixes weighted flips, reciprocal scales, factor splits, matching-factor merges and occasional zero-term insertion. Most proposals use small parameters; occasional full-range split vectors provide broader exploration. A finite seeded random walk is not a complete traversal of the bounded state graph.

The existing integer run and its winners remain separate. The imported rank-48 target is not counted as a discovery or as a measured faster GPU multiplier.

## CUDA search and validation

The default CUDA run starts from the integer rank-49 formula without reading the rank-48 target. It launches 4,096 independent walks with 1,024 steps per batch. Each walk has storage for 4,096 slots, magnitude two and denominator eight, sufficient for the known certificate. These defaults are narrower than the general connectivity bounds; select `--capacity 8192 --magnitude 64 --denominator 512` for those bounds. Each legal proposed transition is accepted even if its rank or coefficient count worsens. The incumbent score prioritizes nonzero rank and then nonzero coefficient count; it estimates neither optimized additions nor runtime.

`--policy mixed` is the default. Guided walks try ratios that cancel an existing coefficient, normalize a factor's first nonzero coefficient through reciprocal scaling, prefer matching-factor merges, and scan for zero terms. Four groups restrict split/insert proposals to their own best rank plus 0, 1, 2 or 4 slots. A stalled guided walk restores its cached best state every 2,048, 4,096 or 8,192 steps, depending on its group, and keeps its RNG moving. Restores consume a search step and are counted separately from rule proposals. These limits apply to proposal selection; the exact rule engine retains its full declared bounds.

Mixed mode assigns one in every 32 walks to the unrestricted exploratory policy, without local restores or a small rank ceiling. `--policy guided` applies guidance to every walk; `--policy explore` applies the unrestricted proposal generator to every walk. The mixed allocation keeps broad exploration available while most walks remain close to low-rank formulas. It provides no completeness or rediscovery guarantee.

`--policy bridge` assigns one thread to each of up to 64 slots. Each block scans every unordered pair for shared factors, prioritizes zero removal and merges, and samples pairs for weighted flips. When no pair shares a factor, a walk with room to grow splits one term using another term's factor. It tries a flip with that partner on the next step, even across batch boundaries. Walks can also split while flips remain available. Each split and flip must independently satisfy the exact rule checks.

For each selected pair, bridge evaluates both orientations and the six ratios ±1/2, ±1 and ±2. It favors zero factors, prospective merges and new factor matches, with a penalty for immediately reversing the previous flip. Factor hashes estimate which merges a flip would enable. The rule engine checks coefficient equality and bounds when it attempts the merge. Bridge allows one, two or four extra slots above the walk's best rank, up to the smaller of 64 and the configured capacity. Stalled walks restore their best formula at intervals of 64, 128, 256 or 512 steps. Bridge omits reciprocal scaling and zero insertion. Its bounded local search cannot follow the full reachability certificate.

`--policy bridge-tabu` applies the same move rules and filters split and flip alternatives before selection. Each walk hashes its current formula by summing 64-bit term hashes, so reordering terms preserves the fingerprint. The GPU updates the fingerprint for each candidate using only the changed terms. A matching nonzero fingerprint in that walk's cache excludes the alternative. Merges, zero removal and restores remain available.

Each walk keeps a direct-mapped cache of 1,024 fingerprints across batches and local restores. The cache costs 8 KiB per walk or 64 MiB for 8,192 walks. Starting a new episode clears it. Colliding indices evict older entries and a full hash collision can exclude a distinct formula. Rescaled formulas can have different hashes. Walks share no history and prior runs retain only selected formulas and replay witnesses. Changing `--seed` varies the walks without guaranteeing disjoint coverage. Exact verification still applies to every saved improvement.

`skippedCandidates` counts matching alternatives, including multiple alternatives within one step. It can exceed the step count. To measure repeats independently, `dyadic-gpu-test` compares sorted multisets of exact terms in each fixed trace and records `exactWithinTraceRepeats` in `results/dyadic-gpu-test/report.json`. The denominator counts accepted split and flip outcomes. The comparison includes all earlier states of the same trace.

`--policy portfolio` separates the workloads in time so large exploratory walks do not delay every guided batch. Each default ten-minute cycle runs guided batches for nine minutes and unrestricted exploratory batches for one minute. Policy switches start fresh episodes. `--portfolio-period-seconds` changes the cycle length; the guided/exploratory split stays 90%/10%. Boundaries are checked between batches, so the actual split can differ by a batch duration. Status records time and steps for each policy.

One 64-thread block operates each walk. The full state and factor hashes remain on the GPU between batches. Hashes accelerate partner selection; exact coefficient equality remains mandatory. Search and forced replay use the same rule function. Kernel launches contain at most 64 search steps to limit individual kernel duration on Windows. The four best walk incumbents return to the host. Every potential retained improvement receives a complete `BigInteger` tensor check, as does one current walk every eight batches. Audit number `a`, starting at zero, samples `(seed + 104729*a) mod walks`. This prime stride visits each walk index once per cycle across episode boundaries. The audit index has no effect on the walk RNG or winner selection.

`--walks` accepts 1–8,192, `--steps` accepts 1–8,192, and `--restart-batches` defaults to 128. The default episode gives each walk 131,072 steps. Three of four episodes start from the best exact-verified formula; every fourth starts from the original integer formula. Each saved witness includes its actual episode parent and policy. The product of steps and restart batches is limited to 1,048,576. `--batches` and `--minutes` independently bound the run. `--seed` selects reproducible episodes. The finite RNG, parameter sampling and restarts do not exhaust the bounded state graph; admitting the certificate's intermediate states does not ensure random rediscovery.

`--start-witness <path>` replays a saved CUDA witness and uses its verified candidate as the initial seed. The command saves that witness as `seed-witness.json` and records its hash and starting rank. Every fourth episode then returns to this supplied seed. Warm-starting from a known formula is recorded explicitly; its rank is not counted as a discovery in the new run. This option preserves an incumbent across fresh experiments without resuming the old device-state population.

The command requires a fresh output directory and writes settings, source/binary hashes, exact formula exports, deterministic improvement witnesses and live `status.json`. Status includes accepted counts for each of the six rules, rank-reducing moves, guided/full peak slots, current mean rank, walks at their own best rank, walks at capacity, local restores, GPU event time and checked wall throughput. The `proposals` field counts all search steps, including restores; `moveProposals` excludes restores. Time to the first score improvement and score improvements per GPU-hour are recorded separately from proposal throughput. A score improvement can reduce coefficient count without reducing rank.

Ctrl+C or a file named `stop` inside that run directory stops at the next batch boundary. Device-state resume is not implemented. On Windows the process prevents idle system sleep during the run without keeping the display on; it clears that request on exit. The run replays its best witness on CUDA and independently checks saved endpoints in C# over exact `BigInteger` rationals ([`src/IndependentVerifier.cs`](../src/IndependentVerifier.cs)) before reporting completion. Standalone `dyadic_gpu_verify.py` remains available as an optional external cross-check of endpoint identities and bounds, not the move path; `dyadic-gpu-replay` regenerates the deterministic search, including local restores, using the recorded seed, walk index, policy and step count with the matching implementation.

`dyadic-gpu-test` exercises all six primitives and inverses, invalid-move rejection without state mutation, CPU/CUDA acceptance and ordered-state agreement under all five device policies, local restores, batch continuation across restore and split/flip boundaries, nonzero-step witness replay, and the complete 68,455-move rank-48 certificate. The certificate test needs 3,750 slots and compares every move's operands and results. Its output in `results/dyadic-gpu-test` is a known-target replay.

## Blind search and local recovery

Run a short blind trial from the integer seed with a fresh output directory. To use a prior blind candidate, append `--start-witness <path>`. For a matched trial, use `--policy guided` with another output directory and keep the seed, starting witness and time budget fixed.

```powershell
dotnet bin/MatrixSearch.dll dyadic-gpu --policy bridge --capacity 64 --walks 8192 --steps 512 --minutes 0.5 --output results/dyadic-bridge-trial
dotnet bin/MatrixSearch.dll dyadic-gpu --policy bridge-tabu --capacity 64 --walks 8192 --steps 512 --minutes 15 --seed 312121509 --start-witness results/dyadic-gpu-four-hours-20261211-152856/best-witness.json --output results/dyadic-bridge-tabu-trial
```

Use `bestRank` to track the multiplication count. The `rankReductions` counter includes moves that undo temporary increases. Accepted flips can revisit the same formula. Neither counter measures distinct formulas or predicts the probability of finding rank 48.

The recovery benchmark generates 96 rank-49 inputs by splitting a term of the published rank-48 formula, applying one or two flips and shuffling the terms. It rejects inputs with zero terms or an immediately mergeable pair. Each policy gets 128 walks of 64 steps per input with the same seeds. A trial succeeds if at least one walk reaches rank 48 or lower. The benchmark checks and replays each batch winner. The report records each recovered rank and GPU time. Files named `improvement-*` in this benchmark directory contain all trial winners, including those still at rank 49.

```powershell
dotnet bin/MatrixSearch.dll dyadic-gpu-recovery
python -I -B dyadic_gpu_verify.py results/dyadic-gpu-recovery-20261213
```

These inputs have short known paths back to rank 48. The benchmark measures local recovery only. Keep its witnesses separate from blind search seeds.

## CUDA costs

Device state uses approximately `walks × (capacity × 216 + initialRank × 192)` bytes, plus small state and selection buffers. The default 4,096 walks and 4,096 slots use about 3.41 GiB. Partner scans grow with current term count, so short initial-state benchmarks overestimate sustained throughput once walks fill their buffers.

`dyadic-gpu-bench` measures 256-step fresh exploratory walks with one warm-up and four trials, including exact checks of returned formulas in wall time. Results and allocation estimates are saved in `results/dyadic-gpu-benchmarks.json`. Measure sustained behavior across at least one restart with:

```powershell
dotnet bin/MatrixSearch.dll dyadic-gpu --walks 4096 --steps 1024 --batches 160 --output results/dyadic-gpu-sustained
dotnet bin/MatrixSearch.dll dyadic-gpu --policy portfolio --portfolio-period-seconds 1200 --walks 8192 --minutes 240 --output results/dyadic-gpu-four-hours
```

Read `status.json` for end-to-end throughput and per-rule acceptance. Proposal counts include rejected moves and provide no discovery-rate guarantee. These search costs are separate from the runtime of executing a matrix multiplication formula.
