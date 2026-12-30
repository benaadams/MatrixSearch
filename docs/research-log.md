# Search campaigns

The runs below used different budgets, starting populations and objectives. A start may revisit a previous point. Finite-field identities require a separate lift to obtain a rational formula. None of these campaigns produced an exact rational formula with fewer than 48 products.

The [verification guide](../tools/Rank47/README.md) gives the arithmetic checks. The [core proofs](../proofs/) include the reference formulas and verification code. The full campaign directories, checkpoints and optional replay archives are local working data.

## Four hours on lower ranks

On 28 December 2026, `ef4bdbbe` resumed a copy of the 30-minute `b065733c` checkpoint with [`--skip-47`](rank-search.md#scheduling-and-recovery). The worker advanced from round 711,051 to 2,149,664. **No modular hit or rational formula was found.** Mean GPU utilization was 72.3%. Rank-47 counters, stored prime candidates and walk state were unchanged.

Each of ranks 40, 42, 44, 45 and 46 received 1,281,696 field refinement visits and 66,852 joint parent selections from the prime lanes. Each of ranks 41 and 43 received 320,424 and 16,713 respectively. Rank 42 had received no joint selections in the preceding run. These are differences between checkpoints. The regular defect pool still served rank 46, so these counts describe only part of the GPU budget.

### What the errors measure

The table compares the lowest error counts under the global structure checks. These require three 16-dimensional leg spans, full paired-column ranks and three matrix-rank sums of at least 64. A coefficient error is a mismatch anywhere in the 4,096-entry tensor over the indicated field. The last three columns describe the **same final candidate** in its search basis. An exact block agrees with the target on all 64 coefficients of a coordinate restriction.

| Products | Before imports | Final | Field and source | Wrong target terms | Other errors | Exact blocks out of 216 |
|---:|---:|---:|---|---:|---:|---:|
| 46 | 8 | 8 | F7 Split | 4 | 4 | 131 |
| 45 | 22 | 20 | F7 Split | 19 | 1 | 20 |
| 44 | 41 | 23 | F7 H8 loop | 22 | 1 | 10 |
| 43 | 62 | 28 | F13 Skew | 22 | 6 | 4 |
| 42 | 67 | 27 | F11 SplitS3 | 25 | 2 | 1 |
| 41 | — | 40 | F13 SplitS3 | 25 | 15 | 0 |
| 40 | 41 | 25 | F7 SplitS3 | 25 | 0 | 0 |

Rank 41 had no starting lane. The source labels describe ancestry. Later updates can break symmetry. The starting checkpoint predates the wider seed imports. For example, rank 43 was already at 37 errors by the first sample, 28 seconds into the run. The comparison includes both imports and subsequent search.

The [cross-flattening error floor](theorems/partial-61-monomial-identities-and-signed-orbit-obstructions.md#2-cross-flattening-matrix-rank-residual-error-floor-and-quotient-window-feasibility) explains several plateaus. At rank 40, all 25 errors were missing target terms. The minimum cross-flattening rank was 39, giving a floor of $64-39=25$ errors for that score. Any improvement requires increasing the minimum cross-flattening rank. At ranks 44 and 45 the leaders were one error above their respective floors of 22 and 19. These floors change when the factors change.

### Active products and exact blocks

The [216 restrictions](theorems/subtensor-2x2x2-deficits-and-frozen-core-obstruction.md) test whether at least seven products remain active on every coordinate block. To audit a block, restrict all three legs of each product and drop the product if any leg vanishes. In each mode, form a matrix with one column per remaining vectorized $2\times2$ leg. An exact block must have column rank four in every mode because each target unfolding has rank four. Directly summing the restricted products also gives an independent count of exact blocks.

The local replay covered `FeasibleBest`, `BlockBest`, `CrossBest`, `RepairBest` and Pareto records at ranks 40–46. It deduplicated identical factor arrays by field and by the arrays in both the working and restored bases. Of 1,073 distinct retained candidates, **20 passed the active-product count in both bases. All 20 failed the local span test on at least one block.** These counts concern saved records only.

| Products | Fewest errors with full activity | Field and source | Blocks failing span | Exact blocks |
|---:|---:|---|---:|---:|
| 46 | 28 | F11 Skew | 10 | 89 |
| 45 | 69 | F7 SkewS3 | 70 | 4 |
| 44 | 44 | F7 H8 loop | 76 | 28 |
| 43 | 67 | F13 Skew | 70 | 1 |

The table uses the working basis and the saved `BlockBest` record in a tie. At rank 44, the 44-error candidate had at least eight active products in every block. In the restored basis it had 112 errors, 34 blocks failing span and six exact blocks. At rank 46, the eight-error candidate computed 131 blocks exactly but had fewer than seven active products in 11 others. A separate F7 Split candidate had all three cross-flattening ranks equal to 64 and all 64 target coefficients correct, yet still had 35 off-target errors and one block with only four active products.

The rank-46 F7 Split lane received 52,101 refinement visits and 183 joint selections. Its four named structural records stayed byte-for-byte identical. The eight-error and 35-error candidates share the same 42 inactive products on $I=J=\{0,2\}$, $K=\{1,3\}$. Only four products are active there. Of the others, 21 have one nonzero restricted leg and 21 have none. Recruiting the three additional products needed for coverage requires opening at least two legs on each. This repeats the [frozen-core obstruction](theorems/subtensor-2x2x2-deficits-and-frozen-core-obstruction.md) on these specific parents.

### Next repair experiments

1. Track local span failures and exact blocks alongside activity on shortlisted candidates. Compare candidates in both bases. A useful test at rank 44 is whether a repair can restore a missing direction without breaking blocks that were already exact.
2. Vary parent choice independently of the [joint recruitment schedule](../src/LiveJoint/Planning.cs). In `ef4bdbbe`, recruitment requires `jv % 3 == 1`, while the [parent selector](../src/LivePrime/Lanes.cs) uses `jv % 6`. Only slots 1 and 4 qualify. With distinct block and Pareto entries present, these slots select the block entry and a Pareto entry. Other parents participate only through overlap or fallback. Record attempts and retained gains per parent type.
3. Select exact repair widths from the actual parent. The three-mode replacement screen returned lower bounds of 13–16 changed products for all 763 distinct retained candidates at ranks 40–45. A 12-product window can still be used for incremental improvement. At rank 46 the minimum bound was six. A lower bound gives no guarantee that a window of that size can solve the residual.
4. Compare the current lifetime visit counts with recent-window counts inside each rank. The rank quotas held, but rank 43 sent 16,712 of 16,713 prime joint selections to a single F13 Skew lane. At rank 46, the F7 Split lane competed with newly eligible lanes that started with zero joint visits. Log the number of eligible alternatives before interpreting a concentration of work.

Of 141,877 windows intended for exact repair, 24,501 passed screening and 117,376 fell back to exploratory work. Of 112,853 recruitment attempts, 459 recorded a gain. The next comparison should use matched parents and count improvements retained per GPU-second. The earlier 30-minute campaign used a different rank mix and seed pool.

The local directories are `results/live-20261228-b065733c-30m` and `results/live-20261228-lower-4h`. For replay, use the final checkpoint and the lane's `BasisInv`, then compare both frames as in [`Evaluate216`](../src/Subproblems/Evaluation.cs). Historical data remains outside Git.

## One-hour continuation on four-law lower-rank checks

On 28 December 2026, `3bf26eff` resumed a copy of the post-PR #5 pilot from round 2,197,934 to 2,490,644 (`292,710` rounds, `61.0%` mean GPU utilization, `4,861` CP-SAT solves with `0` failures, `0` rank-47 dispatches). **No exact modular or rational formula was found.** Ranks 40, 42, 44, 45 and 46 each received `287,761`–`287,762` prime visits and `13,610` joint selections; ranks 41 and 43 received `71,940` prime visits and `3,402`–`3,403` joint selections. Rank 45 improved its minimum feasible residual from $20$ to $19$ errors (meeting its cross-flattening floor $64 - 45 = 19$), maximum exact $\langle 2, 2, 2 \rangle$ blocks rose at six of seven ranks (`165` to `179` at rank 46, `33` to `50` at rank 44, `27` to `36` at rank 42), and rank-46 candidates passing all four local checks (`0 / 0 / 0 / 0`) grew from $4$ to $7$ (reaching $62$ errors).

Post-run CPU auditing of all $1,513$ distinct retained lower-rank records established three structural bottlenecks addressed in [secant normal-bundle quadratic bilinearity and support covers](theorems/multi-product-quadratic-obstruction-and-support-covers.md):

1. Every one of the $1,513$ retained records satisfied an explicit first-order left-null witness $w^{\mathsf{T}} J(P) = 0$, $w^{\mathsf{T}}(T_4 - P) = 1$, and minimum-error records at ranks $40$ through $45$ contained $16$ to $24$ zero-Jacobian-row residual entries requiring $\kappa_2(P) \in [3, 6]$ simultaneous two-leg products in one update.
2. Of $7,262$ exact repair windows, $1,959$ passed preliminary flat screening while $0$ passed single-pass editable-leg viability because low-error parents entering `exactMode` had restricted blocks with $|A_b^{(3)}(P)| + |A_b^{(2)}(P)| < 7$ (a $0 \times 0$ zero-Jacobian saddle broken by $2 \times 2$ donor pre-seeding).
3. Below rank 46, simultaneous four-criterion optimization produced explicit finite-field controls passing all four local $\langle 2, 2, 2 \rangle$ checks (`0 / 0 / 0 / 0`) at **every rank** $40 \le R \le 45$ ([`fixtures/field/clean_lower40_45.json`](../fixtures/field/clean_lower40_45.json), $94$ to $152$ errors), motivating the separately budgeted `CleanBest` / `CleanAlt` archive up to $112 + 12(47 - R)$ errors.

### Quotient-projected supports, multi-frame shears, and cross-prime transfer

Subsequent `--skip-47` lower-rank continuations and matched CPU audits tested the protected four-law (`0 / 0 / 0 / 0`) archive, quotient-projected nonlinear slot selection, multi-frame basis invariance, and cross-prime transfer:

- **One-hour `d1ffa47a` and 15-minute `3c9f24f1` lower-rank runs (28–29 December 2026):** `d1ffa47a` completed `203,065` rounds (`1,327,968` prime visits across all `166` lower-rank lanes, `4,737` CP-SAT solves, `50.9%` mean GPU utilization, `0` exact hits), expanding distinct dual-frame four-law candidates from `143` to `243` and lowering four-law residuals to `133, 129, 76, 105, 76, 60, 39` at ranks `40`–`46`. (A separate 30-minute experimental $\mathbb{F}_ 2$ search at ranks `39` and `40` tested `51.95B` GPU trials at `87%` utilization with `0` exact hits, reaching `12` and `11` raw errors / `19` and `16` globally feasible errors, both missing a complete $\langle 2, 2, 2 \rangle$ block with $\ge 13$-product local replacement bounds.) Continuing for 15 minutes on `3c9f24f1` (`68,429` rounds at `75.8 rounds/s`, `67.0%` GPU utilization after startup) expanded four-law records to `284` and lowered four-law errors to `124` at rank 41 and `87` at rank 43, while CPU replay showed that `509 / 509` sampled nonlinear slot selections failed even the relaxed $16 \times 16$ bilinear + full-Jacobian equation and `282 / 284` four-law records failed local $\langle 2, 2, 2 \rangle$ conciseness under an eight-shear basis panel ([`projected-bilinear-obstruction-and-multi-frame-shears.md`](theorems/projected-bilinear-obstruction-and-multi-frame-shears.md)).
- **Thirty-minute `23680eaa` lower-rank run (29 December 2026):** Adding quotient-projected $16 \times 16$ separator-contraction slot reselection, `CleanStructBest` retention, `ShearPanel8` scoring, escalating 4–8× multi-frame CPU clean polish, and window-aware sparse $L_0$ coordinate-descent fallback completed `154,140` rounds (`2,836,769` to `2,990,909`) at `85.5 rounds/s` (`60.1%` overall / `63.6%` post-startup GPU utilization, `2,375` CP-SAT solves with `1,216` gains and `0` failures, `0` exact hits). Contraction-guided reselection upgraded `9,098 / 14,320` (`63.5%`, up from `25.5%` initial) multi-product nonlinear repairs to relaxed-bilinear-compatible supports, sparse $L_0$ window fallback produced `34` error-reducing updates (`0` consistent linear LU closures), and multi-frame CPU polish yielded `264 / 1,085` (`24.3%`) retained clean archive gains. Rank 42 lowered its global `FullFeasible` minimum from `27` to **`26` errors**, dual-frame four-law records grew from `284` to **`346`** (`R41: 124` to `122`, `R43: 87` to `83`, `R44: 76` to **`69`** with `8` target holes and `16 / 216` exact blocks), ranks 44 and 45 attained **`0 / 8` `ShearPanel8` failures**, and `CleanStructBest` preserved all-64-target-exact (`0` target holes) four-law records at ranks 40 (`133` errors), 42 (`126` errors, `44 / 216` exact blocks), 43 (`101` errors, `51 / 216` exact blocks), and 46 (`48` errors, `114 / 216` exact blocks).
- **Witt-jet lifting, 2-torus projective height preferences, cross-prime `WeightedSamples` transfer, and fractional Puiseux audit (`0a91bec6`):** Matched CPU controls on the `23680eaa` 30-minute archive verified that balanced residue height as a $\Delta P \equiv 0$ 2-torus gauge normalization and equal-score tie-breaker increased clean polish improvements from `5` to **`13` records (`2.6×`)** and total errors dropped from `7` to **`20` (`2.86×`)** (`-11.2%` balanced height), while single-shot three-leg projective `WeightedSamples` transfer across $\{7, 11, 13\}$ preserved all four local $\langle 2, 2, 2 \rangle$ laws on **`36 / 42` (`85.7%`)** global `(Rank, P)` leader transfers and improved **`8 / 21`** global `(Rank, P)` four-law minima (including `(R46, F13): 73` to **`43`**, `(R44, F11): 105` to **`77`**, `(R43, F11): 115` to **`100`**, `(R40, F7): 138` to **`133`**, and `(R40, F13): 143` to **`133`**; see [`witt-jet-lifting-projective-height-and-valued-degenerations.md`](theorems/witt-jet-lifting-projective-height-and-valued-degenerations.md)).

## Five-day GPU campaign

The run ended on 18 December 2026 after 35,312,357 rounds and 22,275,502,063 starts, including restarts and controls. No candidate passed verification at a lower product count.

| Target products | Final relative error | Final relative error with coefficient limits |
|---:|---:|---:|
| 47 | 0.3169683% | 0.5074916% |
| 46 | 0.4447339% | 0.9124099% |
| 45 | 1.1167903% | 2.2018438% |

These are numerical fits from the final checkpoint. The pre-restart log recorded a lower rank-47 error of 0.2662084%. Recovery restored an earlier set of coefficients.

## Continuations

| Run | Finding | Further details |
|---|---|---|
| [Lab starts](../tools/Rank47/README.md#live-search-results) | Numerical leaders improved along a known border construction. The norm constraint matters when comparing residuals. | [Lab curve](../tools/Rank47/Lab/curve/) |
| Coplanar walks, 30 minutes | Wider dependency detection found circuits of up to 33 products. All nine new binary formulas failed the fixed-digit lift modulo four. | [41 obstructions](../tools/Rank47/README.md#coplanar-continuation) |
| [Field search, two hours](../tools/Rank47/README.md#two-hour-field-run) | The 19 retained candidates over the field of seven elements reduced to nine distinct formulas after normalizing scales and product order. | [62 obstructions](../tools/Rank47/README.md#two-hour-field-run) |
| [Diversity search, one hour](../tools/Rank47/README.md#one-hour-diversity-run) | Distinct two-error candidates could still share 46 of 47 products. This led to checking product overlap during selection. | [Candidate comparisons](../tools/ChecksDefect/DiversityControls.cs) |
| [Screened search, one hour](../tools/Rank47/README.md#one-hour-screened-run) | Four integer formulas recovered 61 required monomials without introducing any off-target terms. The remaining three monomials prevent full multiplication. | [Partial identities](../fixtures/partial.json) |

The screened run finished at round 39,966,705. [Subsequent work](../tools/Rank47/README.md#search-after-the-screened-run) examines the geometry of the rank-48 family, explores symmetric decompositions at lower ranks and tests coupled repairs.

## Exact verdicts on drop sets and joint windows

On 29 December 2026 the [exact re-decomposition of a drop set](theorems/exact-flat-redecomposition-by-kruskal-pencils.md) was applied to the drop sets that pass the replacement-bound screens of the 72 retained rank-46 lanes (19–56 errors) of the `23680eaa` checkpoint, and then run inside the joint window preparation. Of 157,296 sampled drop sets at the bound, 139,107 were proven dead, 16,343 were reported singular and 1,846 were undecided; none was live. A dead verdict took about 0.5 ms, a singular one about 2.6 ms and an undecided one about 0.07 ms. **No modular hit or rational formula was found.** A prototype that also declared a set dead when it found no such contraction counted 36,722 of 37,148 as dead; over a small field that conclusion does not hold, and the figures here come from the corrected routine.

The sets that a plain random draw over $\mathbb{F}_ p$ could not settle are not the hyperplane covers that a small field allows. In the initial extension probe, each contraction without an `x` of full rank over $\mathbb{F}_ p$ was run again over an extension with at least 25 elements, where a form of degree at most 16 cannot vanish everywhere (Lemma 1 of the theorem note): of 63,038 such runs, none found a contraction, missing a nonzero determinant with probability below $10^{-39}$. Of 400 sets from this class examined for a degree-one polynomial kernel vector field, 42 had one, 327 had none, and 30 had no second mode span of that dimension to contract. Testing Wong's second shrunk-subspace sequence ($\dim \sum_i G_i F < \dim F$, Proposition 3 of the theorem note) across 660 drop sets with $k^{\ast} = k$ on `cf240ee0` (Ranks 42–46) showed why: all `93 / 93` singular pencils encountered were certified deterministically over $\mathbb{F}_ p$ itself (`17 / 93` with `(2, 1)` degree-one blocks and `76 / 93` with higher-dimensional `(3, 2)` through `(14, 13)` shrunk blocks), turning those singular pencils into exact `dead` proofs (`FlatExactShrunk`) without needing probabilistic pruning in `MinRepairBound`, while leaving `singular` (`FlatExactSingularVerdicts`, `FlatWindowSingular`) strictly diagnostic for uncertified spaces without a shrunk subspace. The 1,846 drop sets that remain undecided have a single mode span of the largest dimension (1,843) or a largest dimension below the drop size (3).

In an eight-minute resume of that checkpoint with the window check, 2,031 joint windows of at most 16 products were settled: 1,764 dead, 15 singular, 252 undecided, none live. The single-leg passes still produced 21 retained gains on the dead windows, so those windows keep running; 5,292 passes on proven-dead windows closed none. The bound path ran 1,327 times at 2.7 µs per call without a subset left to settle or to drop, and throughput matched the two previous eight-minute resumes with the GPU shared with four other searches. The undecided share is the limit of the method: windows whose legs are dependent in two modes lie outside the regime. Windows of more than 16 products are not checked, since a mode span has at most 16 dimensions and such a window is never dead. `live.scheduler` reports `FlatExact*` (with `FlatExactShrunk` for deterministic shrunk-subspace/bivariate singularity proofs, `FlatExactExtended` and `FlatExactSingular` for runs over an extension, and `FlatExactSingularVerdicts` for diagnostic uncertified singular sets), `FlatWindow*` and `JointDeadFlat*`.

## Research controls

The [live portfolio](rank-search.md#live-portfolio) keeps rank-47 and rank-46 populations. Its nine GPU engines include signed symmetry searches at ranks 46 and 44, independent field starts at ranks 44–47, exact walks from [rational rank-48 deformations](../tools/Rank47/README.md#higher-orders-and-exact-paths), joint defect repairs, numerical optimization and [scaled-target repair](../src/LiveScaled.cs). The worker distributes elapsed batch time using measured outcomes and adjusts targets every eight seconds of CUDA work. CPU tasks enumerate local graph paths, check dependencies, fit degree-one through degree-three polynomials, repair modular windows and try rational and quadratic reconstruction. Use `live.scheduler.adaptive` for current shares, `live.scheduler.leaders` for matched norm limits and `live.research` for separate reconstruction and polynomial results.

The [quotient graph](rank-search.md#binary-quotient-graph) groups binary formulas related by changes of basis, trace symmetries and product permutations. The original formula and [47 binary exchanges](../fixtures/binary47.json) form five classes under these operations. All five fail the first lifting condition. The worker keeps a persistent archive in `quotient.sqlite`, searches for directed connections between classes and sends obstructed representatives to repair windows. Keep the database with the checkpoint. A binary identity alone leaves the rational question open.

The [live circuit search](../src/LiveWideCircuits.cs) enumerates every non-singleton support whose binary pair sum has rank one for each completed rank-48 parent. It records tested pivots and explores short exchanges and [paths up to 32 steps](../src/LiveCircuitBeamSearch.cs) through ranks 48–52. It reserves starts for [roots with no known exit](../src/LiveCircuitBeamQueue.cs), tests two to four coordinated exchanges and compares [mixed block starts](../src/LiveWalkBlocks.cs) against matched controls on CUDA. The [walk scheduler](../src/LiveWalkSources.cs) allocates structural starts by rank and measures novel descents per GPU second. Inspect `live.walk.quotient.neighborhood.CircuitStatus.wide` for coverage and `live.walk.quotient.NewEndpoints` for new reduced classes. Different paths can end in the same class.

The [trajectory portfolio](../src/RankLivePortfolio.cs) maintains up to 24 numerical paths per rank. It follows nearby norm targets, takes [pseudo-arclength steps](../src/LiveArc.cs) that can reverse norm direction, and tests [transitions between paths](../src/LiveCrossing.cs). [CUDA corrections](../native/trajectory.cu) handle continuation, projected descent and groups of cancelling products. Read `live.research.trajectories` for the intermediate norm records and GPU results. The [branch analysis](../src/LiveBranch.cs) tests held-out predictions, looks for groups of 8–32 cancelling products and solves Laurent coefficient equations with individual pole orders. The [Jacobian search](../src/LiveNullEscape.cs) looks for simultaneous decreases in norm and residual. Inspect `live.research.branches` for the fitted trajectories and GPU polishing outcomes. The [cross-cap analysis](../src/LiveFamily.cs) runs separately. A formal border certificate establishes a limiting construction. An ordinary formula requires exact verification at finite coefficients.

The scheduler follows two anchors for six visits each per 15 selections and reserves three selections for other paths. Check `RepeatedSteps` and `DeepestArc` to see how far continuation has progressed. The [worker measurements](rank-search.md#status-and-verification) under `live.usage` report CPU use by the search and SAT processes alongside CUDA kernel time for the same interval.

The [analytical reconstruction](rank-search.md#analytical-reconstruction) fits all 4,096 residual coefficients across five same-origin norm limits. It prioritizes rank 47, tests Laurent expansions against the exact order equations and searches for complementary errors without increasing the product count. The beam search also samples structurally different rank-48 roots with no recorded return to the five reference classes. See the [offline checks](../tools/ChecksExpansion/Program.cs) to export a fitted residual and polynomial coefficients without starting a campaign.

The [class 3–4 certificate](../proofs/binary-circuit-3-4.json) gives a path through rank-48 vertex 172 with 47 splits, 86 flips and 47 merges. The path reaches at most 62 products. The checker also constructs elementary paths for all 20 ordered pairs of the five reference classes, using at most 63 products. All five endpoints remain obstructed modulo four. Run `dotnet run --project tools/ChecksCircuit` to verify the moves and the two endpoint classes.

## Restricted families

The [research guide](../Matrix-search-eliminations.md) explains each exclusion and its assumptions. The full witness archives for these historical computations are kept locally.

| Question | Verified result |
|---|---|
| Can one unrestricted product complete 46 products that each retain two factor directions from a single reference product? | All 1,128 pairs of omitted reference labels are excluded. |
| What if two products are unrestricted and the other 45 follow the same rule? | 128 of 17,296 omitted triples are excluded. |
| Can a triangular splitting with 26 fixed products reach 47? | 999,694 of 1,000,000 tested parameter tuples are excluded. The remaining 306 are unresolved. |
| Can two of the reference formula’s four 12-product blocks be compressed together? | Each of the six block pairs has rank exactly 24 over characteristic zero. |

These counts describe different, potentially overlapping families. Adding them would not give a count of distinct algorithms.
