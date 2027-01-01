# Bounded construction search

## Objective

Search combinations of exact building blocks, check their complete rational tensor identities, and retain lower-rank or lower-addition formulas. A finite formula is useful evidence. A family approaching exponent 2.25 additionally requires a parameterized identity and an arithmetic-cost bound valid at arbitrary depth.

## Work tracking

| Work item | Status | Acceptance criterion |
|---|---|---|
| Finite construction grammar | Validated | Heterogeneous compositions and embedded subproducts match every tensor coefficient |
| Symmetry reduction | Validated | Sign, ordering and six leg symmetries preserve identities and canonical keys |
| GPU candidate batches | Validated; run status in `results/structural/main/status.json` | Seed coverage, walk counters, exact audits and atomic checkpoints recorded |
| Independent verification | Validated through [`IndependentVerifier.cs`](../src/IndependentVerifier.cs) | All seed, retained and winning coefficients checked over exact `BigInteger` rationals (with `structural_verify.py` as an optional cross-check) |
| Fractional CPU rules and reachability | Validated; [rules and certificate](dyadic-search.md) | Reversible fractional moves and exact bounded rank-49 to rank-48 path |
| Fractional GPU backend | Validated; `dyadic-gpu` | Exact scaled arithmetic, up to 8,192 slots, CPU differential tests and complete rank-48 certificate replay |
| Symmetry-constrained coefficient search | [`orbit-search`](orbit-search.md) | Random starts, two orbits totaling 48 products, exact rational verification and fused CUDA benchmark |
| Direct tensor fitting | [`rank-gpu`](rank-search.md) | GPU batches at 34–48 products, progressive reduction, rational recovery and independent verification |
| Actual two-stage interpolation support | Open | Construct the composed coordinate maps, including auxiliary copies and negative Laurent degrees |
| Joint extraction search | Pending actual support | Rational extraction identity preserves the complete map and reduces fully charged overhead |
| Unbounded-depth construction | Open | Prove the rule, generation cost and recombination bound for arbitrary depth |
| Hardware comparison | Pending new verified winners | Generate execution code and benchmark under the same precision and error constraints |

The active GPU batches explore finite formula compositions. They do not test a conjectural joint-interpolation discount. The existing support-enclosure experiment remains separate from an actual composed-map derivation.

The dyadic CPU reference and `dyadic-gpu` engine are separate from these integer CUDA batches. Their target-informed certificate establishes reachability of the published rational rank-48 formula under expanded rules, while blind random search has no guaranteed discovery time. See [Dyadic rules and reachability](dyadic-search.md) for the constructive coverage argument, intermediate bounds, CUDA validation and commands.

## Candidate grammar

- Choose either recovered rank-seven 2×2 formula for the outer product and independently for each of its seven inner products: 256 rank-49 4×4 constructions.
- Use the classical eight-product 2×2 outer formula, with either rank-seven formula independently in each inner product: 256 rank-56 constructions.
- Replace one 2×2×2 subcube of the classical 3×3 tensor with either rank-seven formula: 54 rank-26 constructions.
- Include the saved imported and verified reference formulas for comparison.

Normalize factor signs, sort terms, and canonicalize cyclic leg rotations and transpose/reflection. These operations remove some equivalent formulas; arbitrary changes of basis remain outside this quotient. Verify every retained seed over exact integers. `seed-coverage.json` records raw and distinct counts.

The saved seed inputs produce 574 raw entries and 113 distinct verified seeds: 48 rank-49 compositions, 48 rank-56 compositions, 11 rank-26 embeddings, and six reference formulas. The smoke run exercises both coefficient encodings, all seed families, checkpoint resume and independent corruption rejection.

Each CUDA launch defaults to 65,536 independent walks of 1,024 steps using the warp-per-walk rational flip kernel. `--walks` accepts multiples of four from 4 through 65,536. The walk allows support growth, coefficients bounded by one or three, and at most two temporary extra terms. Three of every four batches traverse the seed bank in order; the fourth refines a seeded local incumbent. Term permutations vary the register assignment deterministically. Walk exploration and schedule sampling are heuristic.

The GPU selects the four lowest raw-score walks, breaking ties by walk index, and one seeded sample per batch. Only these five formulas, their indices and the aggregate legal-move count return to the host: 7,708 bytes per batch. Candidate buffers use approximately 97 MiB at 65,536 walks. Four CPU workers by default analyze the returned candidates; `--workers` controls that limit. Schedule analysis skips candidates whose rank exceeds the incumbent schedule winner. The exact checker accumulates sparse term products with `BigInteger` and compares every tensor coefficient, including required zeros.

Every seeded sample and every potentially retained improvement receives a complete exact tensor audit. Potential improvements also pass small-integer execution checks. Rank and common-subexpression schedule winners are tracked separately. No floating-point or modular result alone is accepted as proof. Larger batches test more walks from the same parent while retaining at most five host candidates. They reduce the audited fraction and parent-refresh frequency per proposal; proposal throughput alone does not establish better discovery rates.

The host overlaps analysis with the next GPU batch when that batch uses an immutable seed-bank entry. Incumbent-dependent refinement batches wait for current analysis. `--no-pipeline` disables overlap. Only one native batch runs at a time. Checkpoints count consumed batches; an unused prefetched batch is joined and discarded on stopping, without advancing the saved RNG or seed-bank position.

## Commands and artifacts

Build and validate before launching:

```powershell
dotnet run --file Build.cs
dotnet bin/MatrixSearch.dll structural-test
dotnet bin/MatrixSearch.dll flip-parallel-bench
dotnet bin/MatrixSearch.dll structural --batches 4 --output results/structural/smoke
dotnet bin/MatrixSearch.dll structural --minutes 15 --walks 65536 --workers 4 --output results/structural/main
```

Existing output directories require `--resume`. `--minutes` grants additional time to that invocation; preparation and final independent replay have separately observable wall time. `--batches` limits additional batches. A file named `stop` inside the run directory requests a checkpoint and independent verification at the next batch boundary. Remove it before resuming.

```powershell
dotnet bin/MatrixSearch.dll structural --resume --minutes 15 --output results/structural/main
python -I -B structural_verify.py results/structural/main
dotnet bin/MatrixSearch.dll replay-flip results/structural/main/improvement-000001.json
Get-Content results/structural/main/status.json
```

Each run owns its seed bank, settings and source hashes, checkpoint, status, exact winners, improvement witnesses and independent verification report. Existing family and multiplication results are preserved. A per-directory lock prevents concurrent writers. Status distinguishes running, verifying, completed, stopped and failed independent verification. Independent `BigInteger` rational verification runs automatically in C# when the bounded search stops.

Invocation manifests record batch size, worker count, pipeline setting and source hashes, including when resuming an older checkpoint with new settings. Status records the current configuration, invocation batch latency, GPU time and host-analysis wall time. `verificationSeconds` sums worker durations, which can overlap; it is not a wall-time fraction. Final status includes independent verification time, whereas the verified checkpoint stops timing before that replay.

## Throughput measurement

On the RTX PRO 6000 Blackwell, a 512-batch run at 65,536 walks and four CPU workers processed 34.36 billion proposals in 11.22 seconds, approximately 3.06 billion proposals/second, including host analysis and checkpointing but excluding seed preparation and final independent replay. GPU event time was 10.50 seconds. All 113 seeds were visited. This is a short run, not a sustained discovery-rate estimate. Reproduce with a fresh output directory:

```powershell
dotnet bin/MatrixSearch.dll structural --batches 512 --walks 65536 --workers 4 --output results/structural/throughput-check
```

`flip-parallel-bench` checks compacted selection against full GPU output for both encodings, including the maximum batch size, then measures several batch sizes with warmups and repeated trials. It saves `results/parallel-flip-benchmarks.json`. These fixed-parent microbenchmarks include host checks but disable GPU/CPU overlap; whole-search measurements include varying parents and the configured pipeline.

## Correctness and discovery limits

Full tensor equality proves each saved finite formula. Random execution tests exercise its implementation. Neither test proves an asymptotic family or establishes global optimality. Lower addition counts are candidates for hardware measurements; they do not imply faster GPU multiplication. Joint interpolation remains the mathematical priority once the exact composed support is available.
