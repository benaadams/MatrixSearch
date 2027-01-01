# Rank-47 results and handoff

The [core proofs and verifiers](../../proofs/) run from a fresh checkout. See [managed checks and benchmarks](../../docs/running.md#managed-checks-and-benchmarks) for the CPU tests, and [status and verification](../../docs/rank-search.md#status-and-verification) for live checkpoint requirements. References to ZIP archives and campaign directories below document historical runs and require local copies.

Run `dotnet run --file tools/Rank47/SplitCoreCheck.cs` to verify the [Split core retention bounds](../../docs/theorems/split-core.md) over $\mathbb{F}_ {11}$ on the tracked 46-product fixture. Append `-- path/to/checkpoint.json` to check the same hypotheses on a saved parent.

In a live `--skip-47` campaign, `live.scheduler.lowerGpu` reports estimated GPU milliseconds for ranks 40–46, including mixed symmetry and repair batches. `Prime` counts staged, launching and pending work when balancing the [rank targets](../../docs/rank-search.md#scheduling-and-recovery). Only the current batch counts toward its catch-up cap. Compare changes over the same checkpoint interval when measuring rates. The CPU-only `dotnet run --project tools/ChecksDefect -- --worker-results` control checks delivery of exact modular endpoints across a checkpoint.

**The 4 × 4 matrix multiplication tensor has border rank at most 47 over the rationals.** The [cyclic integer certificate](ExactBorder/border47.json) and a [second integer reconstruction](Geometry/exact.json) both pass coefficient verification. These are upper bounds. We do not claim minimality, novelty or inequivalence of the two certificates. Ordinary rank at most 47 remains open in this repository. The [48-product family](../../proofs/Family48/Family.md) is the ordinary-rank baseline.

## Verify the result

The live worker replays the rational polynomial coefficients of each pending formal certificate through its declared target order before writing to `certificates/formal`. Only an independently verified ordinary rational identity can advance the rank search. For rejected entries and restart instructions, see [Interpret the output](../../docs/running.md#interpret-the-output).

For ordinary-rank searches at ranks 40–46, see the [lower-rank scheduler](../../docs/rank-search.md#scheduling-and-recovery) and the [local $\langle 2, 2, 2 \rangle$ conciseness and paired-rank bounds](../../docs/theorems/local-2x2x2-conciseness-paired-rank-and-partition-floors.md). The live option `--skip-47` excludes rank 47 from a campaign without claiming an obstruction or a solution. Run `dotnet run --project tools/ChecksDefect -- --lower` to check seed imports, lower-rank GPU tied symmetry lanes, local span/co-loop recruitment, adaptive exact repair widths, recent-window parent rotation and checkpoint recovery.

From this directory with .NET 11, the following command verifies both original certificates and the [reduced correction](Corrections/reduced.json) on CPU. No numerical library, search data or GPU is needed. A successful limit verification returns exit code 0.

```powershell
dotnet run --project Certificate -- ExactBorder/border47.json Geometry/exact.json Corrections/reduced.json
```

The [independent verifier](Certificate/README.md) reads consecutive triples of length-16 rows. It computes all Laurent coefficients with arbitrary-precision integers and compares direct multiplication with the expansion at eleven dyadic parameters. The supplied certificates contain only small integers. The [cyclic generator](ExactBorder/Program.cs) also performs checked integer arithmetic. Regenerate and check it from this directory with

```powershell
Push-Location ExactBorder
dotnet run
Pop-Location
dotnet run --project Certificate -- --self-test
dotnet run --project Certificate -- ExactBorder/border47.json
```

## Proof

Use the trilinear form tr(ABC). Row-major index 4i+j represents matrix coordinate (i,j). Let T have ones at (4i+j,4j+k,4k+i) and zeros elsewhere. A triple (a,b,c) stands for a ⊗ b ⊗ c. Its bilinear implementation multiplies ⟨a,A⟩ by ⟨b,B⟩ and writes the result to output (i,k) with weight c[4k+i]. Write F for the sum over triples. The letters below denote the arrays in the JSON file.

The certificate specifies a polynomial tensor using 33 + 9 + 5 products over ℚ(t).

```text
P(t) = F(X + tY + t²W) + t F(M + tD) + t² F(S).
```

The outer scalar t or t² can be absorbed into one leg of each term. Let J(X,Y) and Q(X,Y) be the linear and quadratic coefficients in F(X+tY). The conditions for a degeneration of order two are

```text
degree 0    F(X)                             = 0
degree 1    J(X,Y) + F(M)                    = 0
degree 2    J(X,W) + Q(X,Y) + J(M,D) + F(S) = T.
```

1. In the cyclic construction the 33 leading terms expand to 84 signed units occupying 42 positions, with one plus and one minus at each. The graph joining cancelling terms is connected. For fixed leading triples their dependence is unique up to common scale.
2. The nine middle products are three cyclic copies of one group. Write eᵢ for coordinate vector i. One group sums to (e₆+e₇) ⊗ e₃ ⊗ (e₁₃−e₉) + e₁₂ ⊗ e₂ ⊗ e₉. This is exactly cancelled by changing leg 0 of leading term 18 by e₉−e₁₃ and leg 2 of term 24 by −e₂, and rotating the changes for the other groups. Terms and legs are zero-based. Each affected product changes one leg, hence Q(X,Y) = 0.
3. The remaining equation is linear in W,D. Cyclic symmetry gives 14 representative products with 48 unknowns each. Integral elimination has 410 pivots in 672 columns and returns 69 nonzero representative coefficients with magnitude at most 3. The full arrays have 207 nonzero correction entries. Substitution into all 4,096 coordinates verifies the constant equation, independent of the elimination method.

Thus t⁻²P(t) tends coefficientwise to T. This proves the bound, including over ℝ and ℂ. The integral polynomial identity through degree two can also be reduced modulo any prime as a formal degeneration.

[Exact output](ExactBorder/verified.txt) gives 45, 225, 0 and 174 nonzero residual entries at Laurent powers 1 through 4. At zero-based tensor coordinate (2,3,12), the residual of the cyclic formula is exactly −t. No finite nonzero t gives an ordinary algorithm in that formula. Coefficient extraction and interpolation have additional arithmetic costs.

## Higher-order corrections

The [exact correction search](Corrections/README.md) varies W and D over all 262 cyclic free dimensions. The new [ternary formula](Corrections/reduced.json) preserves X, Y, M and S. The table counts nonzero coordinates in P(t) − t²T before dividing by t².

| Formula | Degree 3 | Degree 4 | Degree 5 | Degree 6 |
|---|---:|---:|---:|---:|
| Original cyclic | 45 | 225 | 0 | 174 |
| Reduced | 24 | 96 | 0 | 0 |

With these fixed X, Y, M and S, **24 is the minimum degree-three support** even when the rotations vary independently across all 786 free dimensions. The degree-four minimum of 96 applies only to the narrower search described in [Corrections](Corrections/README.md). If degree six vanishes, two coordinates of the residual differ by −t⁴, ruling out every nonzero specialization in that case.

Allowing Y and all higher leg coefficients to vary gives a 47-product example with zero degree-three error. A [power-series check](Corrections/lift.py) shows that the same starting X, M and S cannot also cancel degree four. These results concern this particular construction. They give no general lower bound on ordinary rank.

The [two-parameter check](Corrections/circuit.py) extends the obstruction to every nonzero P,Q in the [circuit](Circuit/README.md) with the Geometry pivot embeddings and the same M,S. The [first-order calculation](Corrections/first.py) extends the original 99 directions to 102 by taking three sums of omitted coordinates. With the 786 independent corrections this gives **888 parameters** preserving the first three coefficients. The [CPU experiments](Corrections/README.md#finite-parameter-probe) lowered the numerical residual at t = 1/8. Ordinary rank 47 remains open.

## Live repair controls

The [live scheduler](../../docs/rank-search.md) checks each single-coordinate opening edit against the 54 affected blocks. Nonlinear selection compares a second candidate against the full parent constraints. Compare `JointMultiShortlistSwitched` with `JointMultiShortlistRetained` to measure how often the selection updates an archive.

The default GPU budget gives rank 44 23% of timed work and rank 42 15%. Each SAT client uses one worker per 16 logical CPUs, rounded down and clamped to 1 through 4. Set `MATRIX_LIVE_SAT_WORKERS` to override that limit. For `--skip-47`, Prime defaults to 2,048 trials per fibre and Joint to 8,192 per system per pass. Set `MATRIX_LOWER_PRIME_TRIAL_SCALE` and `MATRIX_LOWER_JOINT_TRIAL_SCALE` to 1, 2 or 4 times the base counts of 2,048 and 4,096. `MATRIX_LOWER_TRIAL_SCALE` sets both unless overridden per engine. The Prime kernel skips provably stationary unperturbed even trials while preserving all outputs. Ordinary Joint replay checks up to 48 distinct proposals. Recruitment can offer a changed first-pass tie to the archive while retaining the original continuation. The [search guide](../../docs/rank-search.md) describes 12-slot and 13-slot recruitment on isolated rank-46 parents and simultaneous edits to two products guided by fresh Jacobian witnesses. `MATRIX_DISABLE_JOINT_OVERLAP=1` disables Prime dispatch during Joint replay. The [running guide](../../docs/running.md#interpret-the-output) describes the timing and search counters.

Run `dotnet tools/ChecksDefect/bin/ChecksDefect.dll --shortlist-pairs results/lower/checkpoint.json 8 4096 20270101` to [compare both repair choices](../../docs/running.md#paired-shortlist-replay) against copies of each selected lane. Add `--cpu` for the prepared offer alone.

## Live search results

On 26 December 2026, revision `1395d404` ran the live rank-47 and rank-46 portfolio for 30 minutes on a copy of the stopped checkpoint. It advanced from round 39,342,833 to 39,385,817. The worker recorded 6,668,288 walks, 241,180,672 modular repair proposals and zero new modular hits. Both unrestricted numerical records held. No ordinary formula or new border certificate was found.

| Rank | Norm cap | Initial relative error | Final relative error | Relative reduction |
| ---: | ---: | ---: | ---: | ---: |
| 47 | 1,536 | 0.303435% | 0.272709% | 10.13% |
| 47 | 3,072 | 0.145377% | 0.143230% | 1.48% |
| 47 | 4,096 | 0.107182% | 0.106932% | 0.23% |
| 46 | 4,096 | 0.887974% | 0.830844% | 6.43% |

The repair replay archive (`Matrix-rank47-scaled-repairs.zip`) contains the final retained deletion pools, verification code, instructions and expected results. At each scale q the target is qT modulo 2q. For each of the 36 retained rank-47 parents a row combination annihilates every derivative and pairs nontrivially with the residual. Changing at most one factor of each product gives exactly the linearized change, so those edits cannot repair these parents.

The six closest parents each miss one complete four-term output dot product. For each seven-product subset, the replacements must sum to those seven old products plus the residual. Matrix flattenings excluded all but 142 of the 377,348,994 subsets across the six parents. Projected skew block matrices excluded the remaining 142. A smaller repair could leave some of the seven products unchanged. Thus **each of these six parents needs at least eight changed products**. This gives no general lower bound on ordinary rank.

### CPU replay after the search changes

All three [Lab starts](../../docs/rank-search.md#rank-47-lab-starts) won their matched caps when replayed against the saved population. The [4,096 point](Lab/curve/trial-4096.json) has 0.089886% relative error, 15.94% below the final live result at that cap. All 4,096 coefficients still have nonzero residuals in exact replay of the stored floating-point factors.

The [coupled repair check](../../docs/rank-search.md#live-route-tests) tried 32 deterministic starts per eligible parent. It produced 574 proposals in 1,152 rank-47 attempts, including proposals for all six four-error parents. Each corrected its selected coefficient. None reduced its parent's total error count. At rank 46, eight of 570 proposals reduced their parent's error count in 960 attempts. No proposal solved the full modular target. These figures measure CPU preparation. The following run measured these starts.

### Lab continuation and new checks

Revision `b473d256` completed a second 30-minute run on 26 December, from round 39,385,817 to 39,428,213. At rank 47 the relative errors at caps 2,048 and 3,072 fell by 11.32% and 15.95% during the run. At 4,096 the import accounted for almost the entire improvement. The final relative error there was 0.089886%. Among 784 rank-47 coupled attempts, 412 generated templates and two improved their parents before CUDA. Neither q = 4 nor q = 8 recorded a gain. No new liftable scaled sum emerged.

The following checks use the revised algorithms after that run. They have no live campaign budget.

- The [coplanar walk](../../src/LiveWalkCoplanar.cs) found 150 reductions in 100 walks of 64 steps. At 54 products up to 18 original products had changed. All 42 returns to 48 recovered exact rational identities. After rescaling factors within products and ignoring product order, every return matched the starting formula modulo 2³¹−1. No 47-product identity emerged.
- On the final retained rank-47 pools, the [relaxed two-plane repair](../../src/LiveScaledCoupled.cs) improved 22 of 288 attempts at q = 4 and 29 of 352 at q = 8. The best still had four errors. The best repair of the two 4T modulo 16 starts reduced the error count modulo 32 from 132 to 104. Doubling the first leg to target 8T gave 105 errors modulo 64 at best. Both experiments preserved every lower digit.
- The [new algebraic searches](Corrections/README.md#leading-spaces-and-finite-fields) tested leading subspaces, nonlinear specialization and independent symmetric sums. The closest sampled finite-field sums had 46 erroneous coefficients. These counts use different fields and objectives from the scaled search.

See the [walk and repair checks](../../docs/rank-search.md#live-route-tests) for the commands. These CUDA controls exercise planted dependencies. The next run measured the detector in live walks.

### Coplanar continuation

Revision `185e17c3` ran the rank-47 and rank-46 portfolio for 30 minutes on 26 December 2026, starting from a copy of the Lab checkpoint. It completed 35,859 rounds, from 39,428,213 to 39,464,072. The worker exited cleanly with all rounds saved. **No ordinary rank-47 formula or new border certificate was found.**

| Rank 47 norm cap | Initial relative error | Final relative error | Relative reduction |
|---:|---:|---:|---:|
| 1,536 | 0.272693% | 0.247723% | 9.16% |
| 2,048 | 0.201448% | 0.199230% | 1.10% |
| 4,096 | 0.089886% | 0.089886% | 0% |

The best point at 1,536 descended from the 4,096 Lab start through regularized GPU L-BFGS. Its achieved norm was 1,528.66. The unrestricted leaders at both ranks held. Exact dyadic replay of all 32 final numerical leaders found nonzero residuals at all 4,096 entries in each.

- **Walks.** The detector removed 3,050,864 products in 193,593,344 dependency checks across 5,947,392 walks. The largest circuit grew from 10 to 33 products. Removals per 1,000 checks rose from 5.27 to 15.76, while walk count fell by 5.71% across the two runs. The adaptive schedules differed. The CPU shadow walks applied 983 bridges in 276 samples with 90 product reductions and no returns to 48. The binary archive still has five rank-47 classes. The nine additional binary representations all have obstructions modulo four.
- **Coupled repairs.** At rank 47, 684 attempts produced 465 templates. Before CUDA, 35 improved their own parents, up from two in 784 attempts in the Lab run. Only three rows derived from these templates reached the device shortlist. One beat its original parent. The best retained error counts stayed at 7, 4 and 4 for scales 2, 4 and 8. The imported seeds reached their expected precision, with 104 and 105 errors at best on the next digit. No lift succeeded.

The replay archive (`Matrix-rank47-coplanar-run.zip`) includes the measured counters, the six numerical points in the table and fixed-digit obstruction witnesses. Extract it and run `python verify.py` with Python 3.10 or later. The verifier checks the nine binary sums and all 32 rank-47 deletion parents already correct modulo their scale. The four other parents were at lower precision. Each obstruction applies only while the corresponding lower digits remain fixed.

## Follow-up controls after 5ed455d3

These isolated tests leave the live campaign at round 39,464,072. The [field experiments](Corrections/README.md#field-controls) now preserve the three factor dimensions and the three paired-column ranks. All 64 first-order support masks received trials over F₇, F₁₁ and F₁₃. The best sparse point over F₁₁ had 44 errors, including 26 missed target entries. The field archive (`Matrix-rank47-field-controls.zip`) includes that point, 17 other leaders, per-mask logs and a Python replay. No finite-field identity emerged.

The [coupled chart](Corrections/README.md#coupled-leading-spaces) released Y, M, W, D, S and all three frame maps. At both starting points all tangent motions of the leading spaces lie in the target stabilizer action. At finite amplitude, 11 of 128 refits of the reduced formula passed exact replay with all three spaces changed. No ordinary identity or new equivalence class was established.

### Walks and local uniqueness

[Exact checks on the rational rank-48 source](Corrections/islands.py) locate 16 dependent triples on U forming a partition. All pairs on each leg are independent and neither V nor W has a dependent triple. The U planes are in direct sum for every union of two or three triples. All 120 two-triple unions and 224 of the 560 three-triple unions have full column rank on V or W.

For example, when W is full, its contraction space is the span of the paired U,V products. A rank-one element in that space can use at most one product in each U plane. Indeed, the three V factors inside that plane are independent and any two U factors are independent. Projection to a single plane preserves the rank-at-most-one property. Using products from two planes would require their V vectors to be proportional, which the pair check excludes. Thus the original product lines are the only rank-one lines in this span. Flattening on W forces the full term count and any minimal decomposition recovers those lines and the corresponding W factors.

For the remaining **336** three-triple unions, the differential has rank 414 modulo 101. This certifies a rational minor of rank 414. The two scaling freedoms per product already give an upper bound of 9 × 46 = 414. After removing scaling there is no infinitesimal motion at the original decomposition. This local check leaves other isolated decompositions open. It supplies no 24-product minimum for a general rank-preserving change.

[Coplanar excursions](../../src/LiveWalkCoplanar.cs) now allow reuse of changed terms and reserve the last four steps for descent. In 100 walks of 64 steps, 6,387 verified updates produced 233 drops and 69 returns. Every return still matched the original formula up to product order and scaling. Another 100 eight-step walks gave 47 drops and two returns.

The F₇ route now supports basis changes, early snapshots, defect scoring, and feedback in both directions. In [the cadence test](../../tools/ChecksWalk/Capture.cs), each period used five launches of 4,097 walks × 1,024 steps from the same rank-48 source, after warmup. On the RTX PRO 6000 the isolated results were

| Full-width period | Median kernel ms | Products removed | Removals per GPU ms |
|---:|---:|---:|---:|
| 4,096 | 12.36 | 53 | 0.86 |
| 256 | 14.72 | 607 | 8.17 |
| 128 | 18.05 | 1,313 | 14.59 |
| 64 | 25.88 | 2,511 | 19.15 |

The two-hour experiment used the 64-step period for F₇ and three of 16 scheduled walk batches. The other primes retain their previous cadence. No benchmark walk reached 47. Many removals undo earlier splits. The benchmark establishes throughput on this source, with no evidence yet of better discovery rates.

### Modular repairs

[Matched GPU replays](../../tools/ChecksScaled/CoupledChecks.cs) used 1,024 rows per batch and the 32 saved deletion parents from the coplanar archive. The original shortlist selected no coupled descendants in these trials. A reserved twelfth slot returned all 92 templates while preserving every prior winner. Eight beat their own parent. The best counts by scale were 8, 4 and 4.

[Reopening bit 1](../../src/LiveScaledImport.cs) gave changed lower-digit branches for both signs and scales. All recovered the required tensor precision before the next lift. The best reopened errors were 105 modulo 32 for 4T and 104 modulo 64 for 8T. The corresponding earlier branches gave 104 and 105. All six branches per scale hit verified fixed-digit obstructions. See the [test commands](../../docs/rank-search.md#live-route-tests).

## Two-hour field run

Revision `b9258da5` resumed a copy of the coplanar checkpoint on 26 December 2026 at 20:55:04 UTC. The 120-minute run finished saving at 22:55:07 UTC. Rounds 39,464,073 through 39,645,131 gave **181,059 completed rounds**, including 103,237 at rank 47. The worker exited successfully with the checkpoint at the final round. No lift succeeded and no ordinary rank-47 identity was verified.

### Numerical results

| Rank-47 norm cap | Before | After | Relative improvement |
|---:|---:|---:|---:|
| 256 | 1.531893% | 1.474701% | 3.73% |
| 768 | 0.513578% | 0.512093% | 0.29% |
| 1,024 | 0.411452% | 0.374150% | 9.07% |
| 1,536 | 0.247723% | 0.245497% | 0.90% |
| 2,048 | 0.199230% | 0.182377% | 8.46% |
| 4,096 | 0.089886% | 0.089886% | 0.00% |

At caps 1,024 and 2,048 the winning lineages both switched to the [Lab trial at 4,096](Lab/curve/trial-4096.json). At the higher cap the final norm was 2,047.999730. Multiplying the norm by relative error gives 3.73508, consistent with the existing degeneration. All 32 final numerical leaders checked across both ranks still had 4,096 nonzero residual entries in exact dyadic arithmetic.

### Walks and lifting

- The worker ran **17,104,896 walks**. It found 18 additional binary rank-47 sums and no new rank-47 quotient class. The five archived classes remained. Each new representation has a mod-4 obstruction at fixed binary factors. The witnesses use 402 to 686 tensor entries.
- The largest detected dependency rose from 33 to 38 products. There were 15,836,937 removals in 1,723,334,652 checks. Compared with the preceding run, removals per 1,000 walks rose from 513 to 926, while removals per 1,000 checks fell from 15.76 to 9.19. Removals per GPU millisecond rose from 18.06 to 19.26 across the walk engine. Some removals undo splits. The 26 coplanar returns yielded no rank-47 hit.
- F₇ accounted for 3,211,264 walks, 18.8% of all walks and 49.3% of recorded walk kernel time. No F₇ walk reached 47. The rank-47 defect worker received 996 F₇ samples and tested 150,781,952 proposals. All eight retained two-error candidates have rank-one residuals. The four three-error candidates have residual flattening ranks (2, 1, 2). For each of the 19 retained candidates, appending the residual fibres to the paired-product span increases its dimension on every mode. Changing a single factor matrix cannot solve any of these candidates. A coupled change remains open.
- At rank 47, 3,059 coupled attempts produced 2,020 templates. There were 150 improvements before CUDA and 175 rows beating the parent among 2,022 readbacks. Multiple descendants of one template can survive. The best retained counts stayed at 7, 4 and 4 for scales 2, 4 and 8. Both signs reopened at both higher scales. Each of the 36 retained deletion parents and the eight retained deeper branches has a fixed-digit obstruction.

The two-hour run used one period and cannot separate the cost of the cadence from the changed starting populations. The follow-up below uses matched sources.

### Replay the run

For an optional local replay, extract `Matrix-rank47-field-run.zip` and run `python -B verify.py` with Python 3.10 or newer. It checks all ten capped rank-47 leaders before and after, all 19 retained rank-47 F₇ candidates and 62 parity witnesses. The archive also includes the round counters, progress samples and GPU telemetry. The local continuation state is in `results/live-20261226-field-2h`. Preserve its checkpoint and both SQLite databases together.

## Follow-up to the field run

[Replaying the 19 F₇ finalists](../../tools/ChecksDefect/FieldControls.cs) after making the first two legs monic, absorbing their scales in the third leg and sorting the 47 products leaves **nine** distinct formulas. The eight two-error rows have one common representative. The four three-error rows have another, sharing 46 products with the first.

| Residual support size | Rank of J | Rank of [J, r] |
|---:|---:|---:|
| 2 | 2,125 | 2,126 |
| 3 | 2,127 | 2,128 |

Here J is the full 4,096 × 2,256 derivative over F₇ and r is target minus current tensor. For each parent the replay verifies a left-null vector against all columns and a nonzero pairing with r. Changing at most one leg per term makes the tensor increment exactly linear, even if different terms use different legs. No such single step can solve either parent. Coupled edits and sequences through other parents remain open.

The initial [repair](../../src/LiveDefectNonlinear.cs) in revision `42203974` changed two or three legs on a term, cleared a selected linear obstruction over F₇ and tried a linear correction on 16 other terms. The planted test recovers a damaged 64-product identity. On the two archived parents, 48 of 96 trial edits cleared the selected equation. Neither parent yielded an identity. The worker retains one finalist per signed residual support and gives structurally different parents extra mutation opportunities. A thin residual still qualifies for window repair. It no longer earns the best coupled-error reward.

A four-batch replay on an in-memory copy of the last checkpoint exercised all four independent F₇ seeds. It generated 2,044 mutations from those starts, ran 32 repair windows including four on the imported formulas and left 24 distinct finalists. The [scaled replay](../../src/LiveScaledRevisit.cs) tried 16 reopenings each at q = 4 and q = 8. Neither kernel sampling nor the targeted fibre solver cleared a complete saved bundle in those trials. The planted fibre and nonlinear controls pass. Clearing individual obstructions remains a weaker test than a successful lift.

The one-hour [schedule](../../docs/rank-search.md) started walks and defects at 35% and 27% of charged time, with polishing and variable projection at 12% each. These are starting allocations. All ten saved numerical leaders fit a heuristic based on the 33 + 9 + 5 weight pattern. Alternate donors and random starts now receive a quarter of the constrained and variable-projection samples. The classifier does not establish uniqueness.

F₇ completions already included fresh neighbors in the previous code. The new cap of one completion visit per four prevents offers from taking every rank-48 batch. Matched triplets compare 64, 128 and 256 steps between wide probes. Small replay controls verified the same launch randomness across checkpoint reloads. None of the isolated cadence controls reached rank 47. The short controls cannot establish that the new schedule improves the long-run discovery rate.

Run the following checks from the repository root after building. The first uses the committed archives. The optional last check reads a local copy of the two-hour checkpoint in memory and leaves its databases closed.

```powershell
dotnet run --project tools/ChecksDefect -- --field
dotnet build tools/ChecksWalk
dotnet run --project tools/ChecksWalk -- --cadence
dotnet run --project tools/ChecksDefect -- --resume-field results/live-20261226-field-2h/checkpoint.json
```

## One-hour diversity run

Revision `42203974` resumed a copy of the two-hour checkpoint on 27 December 2026 at 07:16:44 UTC. The one-hour budget ended at 08:16:44 UTC. The worker exited successfully after saving round 39,761,123 at 08:16:46 UTC. It completed **115,992 rounds**, including 65,893 at rank 47 and 50,099 at rank 46. No ordinary rank-47 identity was verified. The original checkpoint is unchanged.

### What the search learned

**The eight best coupled F₇ candidates all replace the same product.** All 24 final archive entries were distinct after product reordering and factor rescaling. The leader missed one tensor entry and had a rank-one residual. Of the 20 entries with two errors, ten had rank-one residuals, two had a rank-one flattening and eight had ranks (2, 2, 2). Each of those eight shared the same 46 products with the leader. The same pattern held for all 13, 12 and 10 qualifying entries in the snapshots near 15, 30 and 45 minutes respectively. The comparison uses the leader of each snapshot.

Every final candidate with at most two errors had a residual outside its full Jacobian image. For the eight coupled candidates the rank rose from 2,129 to 2,130 after appending the residual. This rules out a direct correction changing only one leg per term on these particular parents. A useful next experiment is to reserve archive and repair slots by the set of products changed from the leader. The current overlap filter diversifies some donor choices while many archive slots can still represent changes to a single term.

The F₇ worker tested 182,280,192 rank-47 proposals, including 11,369,116 independent-start mutations. It ran 178,008 windows, including 22,251 on the independent starts. The F₇ SAT client completed 3,158 requests. Of 66,768 nonlinear trial edits, 33,401 cleared the selected witness. Eighteen solver calls yielded sideways or uphill candidates and none improved the parent error count. These counts motivate testing several independent witnesses per edit.

### Matched wide probes

The last complete comparison in `progress.json` is at round 39,757,636. Each period had 13 matched batches. The partial fourteenth triplet is excluded here. Each batch counts distinct sampled rank-48 returns outside its own starting set.

| Period in steps | Sampled parents | Kernel seconds | Parents per GPU second |
|---:|---:|---:|---:|
| 64 | 70 | 24.80 | 2.82 |
| 128 | 67 | 16.75 | 4.00 |
| 256 | 65 | 13.60 | 4.78 |

The scheduler selected 256 steps. This supplied 69% more sampled parents per kernel second than 64 steps. No matched walk reached rank 47. The F₇ rank-48 routes ran 68 fresh, 53 pooled and 41 completion batches, compared with 0, 2 and 129 in the two-hour experiment.

### Verification and numerical results

- Across 21,266,432 walks the worker found 32 more binary rank-47 representations. The quotient archive still contains five rank-47 classes. Each new representation has a fixed-factor mod-4 obstruction with a witness of 281–720 entries.
- The best scaled deletion counts stayed at 7, 4 and 4 for q = 2, 4 and 8. The 36 final deletion parents and eight retained deeper failures have fixed-digit witnesses. Neither scale cleared a full deep bundle in 61 reopening trials per scale. These obstructions leave other lower digits open.
- The largest relative improvement at rank 47 was 0.7763% at norm cap 1,024, from 0.374150% to 0.371245% error. The leader came from the Lab trial at 4,096. The 4,096 cap stayed at 0.08988588%. All 32 final leaders checked across both ranks had 4,096 nonzero residual entries in exact dyadic arithmetic.

For an optional local replay, extract `Matrix-rank47-diverse-run.zip` and run `python -B verify.py --snapshots` with Python 3.10 or newer. The standalone replay checks the ten rank-47 caps before and after, 76 obstruction witnesses and all four saved F₇ pools. It takes several minutes. Run `python -B overlap.py` in the same directory to check the shared 46 products within each snapshot. The local continuation state is in `results/live-20261227-diverse-1h`. Preserve its checkpoint and both SQLite databases together.

## Repair bounds and the next search

**The one-error F₇ leader needs at least ten product replacements.** Its residual is exactly the unit at (0,2,8). To change nine products, the nine old products plus this missing unit would have to admit a decomposition with at most nine terms. All 48 paired products are independent on each flattening. Among the 1,362,649,145 groups of nine, ordinary flattenings exclude all but 7,409,327. Projected skew matrices exclude the rest. A smaller repair could leave some selected terms unchanged. This is a local replacement bound for the archived formula. It gives no global lower bound on ordinary rank.

The same leader, after rescaling and sorting products, appears in the four snapshots. The two-error entries with ranks (2,2,2) all replace its product 25 in zero-based final file order. They consequently need at least nine further product changes. A CPU sample using the original selector drew 1,024 initial 16-product groups for each of the eight final entries. Projected tests ruled out 8,105 draws. The other 87 represented 64 different fixed complements. Removing terms independent of the remaining terms on two legs reduced these to four smaller tensors, all of full displayed rank. This excludes direct closure of all 8,192 draws with the other 31 products fixed. It leaves other groups and sequences of moves open.

For an optional local replay, extract `Matrix-rank47-repair-cuts.zip`, copy `Matrix-rank47-diverse-run.zip` into the extracted directory and follow `F7-analysis.md`. The .NET 11 and Python checks reproduce both results on CPU. The live [screen](../../src/LiveDefectCuts.cs) independently rejects all 64 of the difficult groups. It caches exclusions for the specific parent and group. Unscreened attempts remain available for exploring uphill paths.

### What changed after the one-hour run

- F₇ walk probes now use 256 steps. The comparison above uses 13 complete triplets, excluding unmatched batches. The former F₇ rank-49 turn draws fresh rank-48 starts. The previous 256-step result concerns sampled throughput only.
- The archive formerly reserved its last three fresh places by taking the end of an ascending list, favoring high-error proposals. It now favors the lowest fresh errors. Non-trap neighbors sharing at least 44 products compete for one position. Proximity to a trap also removes coupled-error credit. Separate recoding donors preserve all four projection minima. Replay reduced the final pool from 24 entries to 16, retaining only one of the eight (2,2,2) siblings and demoting it.
- The modular worker already forwarded current points to the general queue. The [new handoff](../../src/RankLiveResearch.cs) also protects the best orbit starts and keeps improving descendants from mutations, coupled windows, SAT and CUDA. The four [original orbit controls](Corrections/orbit-starts.json) are available on a clean checkout.
- Rank-47 F₇ windows rotate independently through 16, 20, 24 and 32 products. The [nonlinear worker](../../src/LiveDefectNonlinear.cs) solves projected systems on three or four products with 4, 8, 16 and 32 left-null rows. The selector prepares the next sketch and reuses it while the parent survives. A planted two-leg repair and the mixed-mode controls at all four widths pass.
- The scaled solver already handled multiple witnesses. It now retains up to 32 per obstruction and combines compatible changes from all three modes. The planted joint correction replays exactly modulo 16. The saved deeper branches at q = 4 and q = 8 still gave no full clearance in 16 additional trials per scale.
- The [scheduler](../../docs/rank-search.md) starts at 30% walks, 30% defect repair, 25% independent prime starts, 10% continuous methods and 5% scaled lifting. The previous 584-second gap between defect wall time and kernel time includes upload, preparation, waits and selection. It cannot be attributed to Jacobian elimination alone. The new schedule limits the charge for defect overhead and keeps the full elapsed time visible. Sorted cyclic traces replace the product-weight intervals in the Lab heuristic. On resume this removed nine of the ten alternate donors. Neither a trace match nor a norm–error product establishes equivalence.

### Isolated verification results

| F₇ orbit | Original errors | After linked basis changes |
| --- | ---: | ---: |
| Split | 12 | 3 |
| Skew | 16 | 4 |
| Cycle | 17 | 17 |
| SkewS3 | 18 | 18 |

The first SAT control reduced Split from 12 errors to 8. A single linked shear reproduces those factors exactly. Repeating greedy shears takes the original to 3 errors with residual ranks (2,3,3). The Jacobian has rank 2,072 and appending the residual raises it to 2,073 before and after compression. The smaller support helps target repairs. It gives no new rank identity. A further 300 ms SAT control on the compressed input returned 3 errors.

The [independent CUDA control](../../tools/ChecksDefect/DiversityControls.cs) exercised 34 trajectories through six mode solves each, including one perturbation per trajectory. The first solve used 512 restarts per fibre and the next five used 32 each. All 204 combined scores passed full CPU replay. The best rank-47 error counts outside the imported orbit controls were 32 over F₇, 33 over F₁₁ and 35 over F₁₃. The four orbit minima stayed unchanged. On an in-memory copy of the one-hour checkpoint, four 8,192-proposal F₇ batches improved the original independent starts from (48,53,416,164) to (40,53,413,160). These controls predate the screened campaign below and give no estimate of long-run discovery rates.

Run `dotnet run --file Build.cs` and the following commands from the repository root. The last command uses the local live checkpoint in memory. It leaves the production databases closed.

```powershell
dotnet build tools/ChecksDefect
dotnet run --no-build --project tools/ChecksDefect -- --field
dotnet run --no-build --project tools/ChecksDefect -- --prime
dotnet run --no-build --project tools/ChecksDefect -- --resume-field results/live-20261227-diverse-1h/checkpoint.json
```

## Direct symmetry controls at ranks 40 through 47

[ChecksOrbits](../ChecksOrbits/Lower.cs) can start directly at each of these eight product counts. It draws whole signed orbits independently of any saved 47-product formula. The first layout takes as many free orbits as fit and fills the remainder with smaller ones. The second replaces one free orbit with smaller orbits. Each pair shares the initial free-orbit prefix and the search seed. The control uses up to twelve sweeps and verifies every result against all matrix units. The live worker keeps its time limit.

From the repository root, choose a new output filename and run the CPU comparison with eight trials per layout.

```powershell
dotnet run --project tools/ChecksOrbits -- --lower results/lower-orbits.json 8
```

The 1,920 trials covered five actions over F7, F11 and F13. In 288 pairs where the free orbit size divided the rank, the all-free layout won 228 times on residual support, tied 26 times and lost 34 times. SplitS3 went against the aggregate with 6 wins and 13 losses in 24 pairs. This comparison measures a short search with these initializations. It does not estimate the existence of formulas by rank.

Only one trial beat the error count of retaining the same number of schoolbook products. At rank 43 over F13, seven size-six SkewS3 orbits and one fixed product left 20 errors. Of the 240 retained leaders, 211 were missing entries of the target with no other errors. The smallest value of the product count plus the largest residual flattening rank was 52. None of these leaders can reach 47 by appending products alone.

An exact formula with fewer terms can be padded to 47 by splitting terms. A prescribed symmetry can forbid the split, which is why the control tests smaller orbit layouts directly. The primality of 47 alone imposes no obstruction to an unrestricted sum or to a mixture of orbit sizes.

### Signed orbit and rank-drop controls

The [signed control](../ChecksOrbits/Signed.cs) uses generators 17, 18 and 16 in that order from the zero-based map list of [RankOrbitSeeds](../../src/RankOrbitSeeds.json). They generate nested projective subgroups of orders two, four and eight. The order-two generator squares to negative identity on two legs. Over the rationals and fields of 7 or 11 elements it cannot fix a nonzero simple product. An invariant multiset must therefore have even cardinality. This restriction concerns this action. The live reflection named `Skew` exchanges legs and is a different action.

Each control starts from scratch. After the short search, six joint solves each free one leg from every representative simultaneously. Across 144 starts over F7, F11 and F13, the joint solves improved 15 scores. The best errors were 18 at 23 pairs, 20 at 11 four-term orbits, 44 at five eight-term orbits, 28 for the A4 layout of three twelves and three triples, 19 for 15 cyclic triples and 22 for seven free SkewS3 orbits. None beat the support count obtained by simply omitting schoolbook products at its rank.

```powershell
dotnet run --project tools/ChecksOrbits -- --signed results/signed-orbits.json 8
dotnet run --project tools/ChecksOrbits -- --drops
```

The drop controls append off-target or cancelling orbits to the schoolbook decomposition. They exercise both direct deletion and simultaneous weight elimination, then independently replay the compact endpoint. The new [background routing](../../src/RankLiveResearch.cs) and [exact endpoint handling](../../src/LiveModularOrbit/Search.cs) were added after launching the screened run. The signed subgroup experiments are separate CPU controls.

## One-hour screened run

The search completed **205,582 rounds** from 39,761,123 to 39,966,705, with 121,523 visits at rank 47 and 84,059 at rank 46. The final checkpoint was saved and the worker exited cleanly. No ordinary formula of rank 47 or lower was verified. The replay archive (`Matrix-rank47-screened-run.zip`) includes the integer partial identities, field candidates, GPU samples, proof programs and CPU controls. Extract it and run `python -B verify.py --snapshots`. The archive README gives the separate .NET replacement checks and rational deformation replay.

### Why the GPU was underused

The first worker charged background graph work to the regular walk budget. After 57,094 rounds that ledger showed 144.6 seconds of elapsed time for just 0.155 seconds of CUDA work, with no regular walk batch dispatched. A clean checkpoint at round 39,818,217 preserved the search. The [scheduler fix](../../src/LiveAllocation.cs) charges only graph kernel time, clears excessive historical walk debt and groups up to 16 short prime solves per dispatch. The remaining 52 minutes 15 seconds ran from the same checkpoint. Compilation and testing time was outside the hour.

| Segment | Revision | Rounds | GPU samples | Mean GPU use | Timed kernel share |
| --- | --- | ---: | ---: | ---: | ---: |
| Before checkpoint | 5a2cf10c | 57,094 | 31 | 18.6% | 14.2% |
| After resume | 656ca8a7 | 148,488 | 206 | 42.3% | 37.1% |

All eight engines ran after the restart. Device samples include other activity on the GPU. The event times cover the search kernels. The two intervals have different lengths, startup costs and workloads. After resume, defect repair occupied 1,500 seconds of elapsed time for 369 seconds of CUDA work. The pipeline recorded 948 seconds waiting for proposals and 154 seconds waiting for selection. The next scheduling experiment should dispatch ready work during those waits and measure the effect on completed proposals per second.

### What changed in the search

- The worker completed 10,977,280 walks, 1,027,350,528 defect proposals and 29,641 SAT runs. The 42 fresh F7 probes delivered 177 sampled parents and no new endpoints. No numerical, SAT or pipeline failure was reported.
- The protected F7 starts finished at 17, 23, 20, 19, 3, 3, 17 and 17 errors in archive order. The independent prime lanes reached three errors over both F7 and F11. The final general F7 pool retained 24 distinct candidates. Sixteen had rank-one residuals. All 24 failed both the one-mode and full linearized repair tests.
- Of 59,040 F7 nonlinear trials, 15,291 cleared their selected witness bundles. None improved the nonlinear score. The larger repair windows produced no exact result. All 13 new binary hits had mod-4 obstructions. The archive also checks 36 retained scaled parents and eight deeper branches. Rank 46 received 4,121 scaled turns. The live SAT and large-window routes still target rank 47.
- At cap 768 the rank-47 numerical error fell from 0.511377% to 0.496217%. The best cap-4096 error stayed at 0.0898859%. Exact dyadic replay found all 4,096 coefficients wrong for each of the ten capped rank-47 leaders on both sides of the run.

### What the three-error candidates compute

The late checkpoint at round 39,942,705 contains **four exact integer identities for partial multiplication**. They compute 61 of the 64 target monomials with 47 products and introduce no off-target terms. Three use only coefficients in {-1, 0, 1}. For each product, rescale the first two legs over the field, compensate on the third and choose centered representatives minimizing the product of squared leg norms. Integer expansion of all 4,096 coefficients gives the result. Each residual has a flattening of rank three. Appending terms to these fixed products costs three more.

| Candidate in the archive | Missing trace coordinates, zero-based | Minimum products that must change |
| --- | --- | ---: |
| Protected F7 Split | (0,1,4), (0,3,12), (10,11,14) | 11 |
| Protected F7 Skew | (0,1,4), (2,11,12), (8,1,6) | 11 |
| Prime lane F7 Skew | (0,1,4), (2,9,4), (2,11,12) | 10 |
| Prime lane F11 Split | (2,9,4), (8,1,6), (10,9,6) | 10 |

The bounds apply to arbitrary replacements over the indicated field, hence also to integer replacements. They leave rational repairs with bad reduction at that prime open. They give no lower bound on the rank of matrix multiplication itself.

For each protected start, the CPU checker covers all 5,178,066,751 choices of ten products. It projects the selected legs modulo the residual column spaces and uses a rank inequality to prune groups. Three-slice skew matrices exclude all but 47 Split and 48 Skew groups. A further substitution test eliminates every exception. A rank-one slice S lets us subtract x tensor S to remove one of the hypothetical replacement terms. On a projection to three dimensions, all 343 possible images of x fail the reduced rank budget. For the late prime lanes the nine-product tests cover 1,362,649,145 groups each.

A separate test catches hidden deletion neighbours. At the pause, F7 archive entries 4 and 11 shared only six canonical products. A linked shear raises this to 46, leaving one changed coefficient. A parent-free test is possible. For residual R, check whether R plus some old product has tensor rank at most two by examining its matrix pencil. This checks one-product reversibility even after arbitrary invertible basis changes.

### Independent audit of the proposed rank-48 deformations

Over the rationals the full differential has rank 2,153. Holding U fixed leaves rank 1,472 and 16 directions after V/W rescalings. All 136 second-order coefficients belong to the differential image. The replay constructs an exact four-parameter affine family by finding directions whose mixed quadratic terms vanish identically. This calculation does not establish a smooth 16-dimensional rational family.

On this four-parameter family, projecting the constant legs modulo the variation columns and iterating on possible relations proves that all 16 U triples have independent V and W legs for every finite parameter value. Every pair of triples has at least one full six-dimensional leg. The U planes are disjoint for each pair, so the corresponding paired factors are also independent. Flattening therefore rules out all 16 three-to-two and 120 six-to-five collapses on this family. Other charts and more global changes remain open.

The 17 signed maps of the stored seed generate 128 lifts and 32 projective classes. There are 19 nonidentity projective involutions. Six square to a negative identity on two legs. Testing all unordered pairs gives 60 that anticommute on at least one leg. Such a pair has no common eigenline on that leg outside characteristic two. Its 2-group cannot have an odd invariant multiset of products. This explains a restriction on those particular layouts. It does not show that the binary hits arose from the same symmetry.

## Search after the screened run

The [live scheduler](../../docs/rank-search.md) now gives the largest initial share to the signed searches at ranks 40, 42, 44, 45 and 46. The protected prime starts, joint repairs and rank-48 walks run alongside them. These are implementation checks on isolated inputs. The screened campaign checkpoint has only been read for compatibility testing.

### New starting points

The [profile replay](Corrections/Profiles.cs) ([Python reference](Corrections/profiles.py)) checks all four integer partial identities from the [screened run](../../fixtures/partial.json). Each has 35 products of trace one, 11 of trace two and one of trace four. The sum is 61. All 564 cyclic matrix products ABC, BCA and CAB are idempotent. The full target has trace 64. That scalar equation is necessary but leaves the rest of the tensor equations open.

The generator partitions the 64 trace cells into singles and pairs. Paired cells differ in at least two vertex indices. The two triangles then give exactly two trace contributions. Pairs sharing one vertex can produce a non-idempotent matrix product. Subsequent solves are unrestricted.

| Products | Trace one | Trace two |
| ---: | ---: | ---: |
| 47 | 30 | 17 |
| 46 | 28 | 18 |
| 45 | 26 | 19 |
| 44 | 24 | 20 |

For the tested H2 and H4 actions all 64 target cells have trivial stabilizers. In H8 a nonidentity diagonal sign action fixes each target coordinate with sign +1. In a free orbit it pairs equal contributions, ruling out a termwise reduction at 2 of a rational formula. For the tested 45-product cyclic and A₄ layouts and 42-product SkewS3 layout, every orbit size is divisible by three. Since trace is constant on each orbit and 64 is prime to three, a rational solution needs a factor of three in some denominator. These restrictions apply only to the specified layouts. The background solver initializes weights with the relevant inverse over F₇, F₁₁ or F₁₃.

### Higher orders and exact paths

[The fixed-U and moving-U calculation](Corrections/Jets.cs) ([Python reference](Corrections/jets.py)) pins one W coefficient per term to fix the V/W rescaling. For each order n it solves the same rational linear system with right-hand side equal to the negative sum of products of V and W coefficients of positive orders adding to n. Free coordinates above first order are set to zero. All 16 basis directions and eight seeded mixtures satisfy all 4,096 equations through order 16.

For each of the 16 individual directions a common-denominator fit gives a rational curve. The checker expands every coefficient of the numerator tensor and compares it to the target times the squared denominator. The eight mixtures passed the finite-order tests but yielded no such certificate at the fitted degree. This leaves the existence of a joint 16-parameter rational family open.

Four fixed-U gauge choices give affine charts of dimensions 4, 2, 3 and 2. Filtering the Fixed-V and Fixed-W charts against the 141-dimensional gauge space also yields **twelve exact non-gauge moving-U rational curves** (five with V fixed and seven with W fixed) plus two 1D moving-U affine charts. The [export](../../src/RankAffine.json) stores the base multiplied by 256, the integer directions for each chart and the exact dyadic numerator and denominator coefficients of all 28 rational paths. The [walk generator](../../src/LiveWalkAffine.cs) samples all four families and checks all three paired-column matrices before launching a walk. The finite-field control covers every point of the projective line over 3, 5, 7, 11 and 13, including infinity, cancelling removable singularities across the two moving legs. Of 704 fixed-U path and point pairs, 574 were regular and 130 had a pole; of 528 moving-U pairs, 344 were regular (including 284 over 5, 7, 11 and 13 that move U off the base configuration) and 184 had a pole. All 918 regular evaluations replayed with zero tensor error. No single-curve paired-column reduction occurred, leaving multi-parameter and walk transitions open.

### Full tangent calculation over the rationals

[The intrinsic calculation](Corrections/Intrinsic.cs) ([Python reference](Corrections/intrinsic.py)) includes all 2,304 factor coordinates. The 48 infinitesimal vertex basis changes and 96 term rescalings span 141 dimensions. Pinning their pivot coordinates leaves Jacobian rank 2,153 and ten free tangent directions. For each fixed leg we subtract the dimension of the gauge transformations leaving that leg unchanged. The dimensions are 64 − 63 = 1 for U and 65 − 63 = 2 for each of V and W. The sixteen fixed-U paths above thus have only one independent tangent modulo gauge. Nine independent directions move U modulo basis changes and term rescalings.

All 55 polarized quadratic right-hand sides lie in the rational Jacobian image. The ten individual series satisfy the coefficient equations through degree ten with all higher free coordinates set to zero in this chart. No common-denominator fit up to degree five passed the polynomial identity test. These computations leave higher mixed obstructions, other choices of coordinates and the existence of a smooth ten-dimensional family open.

Evaluating a truncated series at a field element can violate the identity. Over F₇, F₁₁ and F₁₃ the 280 nonzero evaluations gave 33,600 comparisons of pairs of original U triples. Eight comparisons had combined dimension below four. No evaluation gave the exact tensor. These drops occurred at seven distinct evaluations. Solving for each whole mode in turn with the other two fixed gave 21 inconsistent systems. An intersection alone gives no six-to-five decomposition.

### What the exported curves cover

[The tangent replay](Corrections/Span.cs) ([Python reference](Corrections/span.py)) differentiates the stored numerator and denominator coefficients at zero and checks each derivative in the full Jacobian kernel. The 16 fixed-U derivatives span one dimension modulo the 141 gauge directions. The five fixed-V derivatives and seven fixed-W derivatives each span two dimensions. Together the 28 paths span five of the ten intrinsic dimensions and cover four of the nine independent U motions at the base point.

For an affine line in the pinned coordinates of `Intrinsic.cs`, let c be the ten tangent coefficients. The quadratic coefficient of the tensor on the line is linear in the 55 products cᵢcⱼ. Exact elimination gives rank 54. The only possible nonzero vector of products, up to scale, fills a symmetric matrix of rank two. Since ccᵀ has rank one for nonzero c, **no nonconstant straight line exists in this particular pinned chart**, even after extending the rationals. The earlier second-order solves allow a quadratic correction. Other gauges and curved paths remain open.

[The plane replay](Corrections/Planes.cs) ([Python reference](Corrections/planes.py)) checks the 12 moving-U curves over the algebraic closure of the rationals. On each curve the original 16 triples stay dependent identically. The checker forms polynomial exterior products of pairs of lines, cancels their scalar gcd and takes the exterior product of each pair of resulting planes. A common zero of all its coordinates signals an intersection. It tests infinity separately using the homogeneous degrees. To identify actual poles it cancels the gcd of all product numerators against the squared common denominator. It also checks that no product vanishes at a regular point.

Among **1,440 curve and block-pair tests**, 176 pairs have at least one finite intersection and 132 meet at infinity. Every such intersection is at a pole of at least one product. At every regular parameter the original triples have dimension two and their pairwise sums have dimension four. This excludes the proposed plane intersection on those individual curves. It leaves other reductions and joint deformations open. Over the five sampled finite fields, 284 evaluations moved at least one plane and all 344 regular evaluations retained the same dependent triples.

[Span.cs](Corrections/Span.cs) checks that the 28 exported tangent vectors span the five-dimensional kernel of the first-order coplanarity map. The [restricted calculation](../../docs/theorems/rank-48-restricted-tangents.md) finds one independent direction changing coplanarity among the 32 products with rank-one factors and four among the 16 with rank-two factors. The two blocks solve all 1 and 10 respective quadratic correction equations internally. These are separate audit results. The final line of `Span.cs` uses a mixed selection of products. [Loops.cs](Corrections/Loops.cs) checks the signed orbit partition. Extending these motions to rational curves remains open.

The [theorem catalog](../../docs/theorems/README.md) separates public proofs and replays from archived campaign exclusions. See the [binary reference audit](../../docs/theorems/binary-quotient-connectivity-and-2adic-obstructions.md#verification) for the distinction between the five-representative replay and the full classification.

### Matrix-rank sums and signed orbits

[The replay](Corrections/Loops.cs) ([Python reference](Corrections/loops.py)) groups the trace indices into rows (i, j′, k) and columns (i″, j, k″). The target becomes the 64 by 64 identity. Each nonzero simple product contributes a matrix of rank equal to the matrix rank of its U factor. The same applies cyclically to V and W. Since a single erroneous tensor entry can change the matrix rank by at most one, the error count is at least

`max(0, 64 − min(sum rank U, sum rank V, sum rank W))`.

The four three-error formulas have matrix-rank sums (61,61,61), (62,62,61), (61,62,61) and (62,61,61). Each attains its floor. Their common trace profile does not determine the ranks of the individual legs or prove a common origin.

The score 64 − R holds for 314 of 1,920 ordinary lower-rank trials and 87 of 144 signed trials. One rank-43 SkewS3 trial over F₁₃ scored 20, below 21. Its matrix-rank sums are (48,48,48), giving a lower bound of 16. The archive stores factors for the winners only. Of those winners, 62 of 240 ordinary and 8 of 18 signed formulas attain their matrix-rank floor. All 258 scores replayed. The prime engine now imports qualifying starts at their original rank, including the rank-43 exception.

For a saturated U sum, write Uᵢ = Lᵢ Rᵢᵀ with both factors of full column rank dᵢ. The cross-flattening factors as AB through the direct sum of the column spaces, of dimension 64. Since both matrices are square, AB = I if and only if BA = I. Block (i,j) of BA is Rᵢᵀ Vⱼ Wᵢ Lⱼ. Multiplication on the left by Lᵢ and on the right by Rⱼᵀ gives Uᵢ Vⱼ Wᵢ Uⱼ = δᵢⱼ Uᵢ. Full column rank gives the converse. The replay checks all 2,304 pairs over the rationals in all three orientations on the rank-48 seed.

The seed decomposes into two orbits of lengths 32 and 16 under the projective order-32 group. Under H4, H8 and H16 the respective free and stabilized orbit counts are (10,4), (4,4) and (2,2). The observed involutions have two eight-dimensional eigenspaces on each leg. The [sector builder](../../src/LiveModularOrbit/Signed.cs) uses projective cosets and all four compatible sign masks per selected stabilizer.

| Group | Rank | Free orbits of rank-one matrices | Stabilized orbits of rank-two matrices |
| --- | ---: | ---: | ---: |
| H4 | 46 | 7 × 4 | 9 × 2 |
| H4 | 42 | 5 × 4 | 11 × 2 |
| H8 | 44 | 3 × 8 | 5 × 4 |
| H8 | 40 | 2 × 8 | 6 × 4 |
| H16 | 40 | 1 × 16 | 3 × 8 |

The [factored solver](../../src/LiveModularOrbit/Loop.cs) uses six four-vectors per orbit and constructs the second column by symmetry when d = 2. It uses compatible seed products or deduplicated dual columns to make every diagonal block the identity, stratifying replacement orbits across all stabilizer sectors. Because varying a single vector layer decouples across orbit blocks in the 64 by 64 reverse product, each solve exhaustively evaluates F_p^(dim ker) per orbit (at most 49 to 2,197 points) to find the exact blockwise global optimum while preserving every diagonal identity. After a stalled six-layer sweep, a guided coupled `(L, R)` Grassmannian tunnel re-dualizes a defective orbit outside the one-layer kernel while maintaining I_d on its diagonal block. The [A₄ and SkewS3 solver](../../src/LiveModularOrbit/Tied.cs) instead solves a full tensor system with a free leg per orbit and screens nonexact proposals for matrix-rank sums of at least 64. A₄ uses three orbits of size 12 and three of size 3, so its matrix-rank sums are multiples of three and cannot equal 64.

The isolated control reconstructed the known 48-product identity from both H8 and H16 for every tested field. Across 1,170 lower-rank loop updates, H8 at rank 40 over F₇ reached 88 violated loop entries and 120 tensor errors, while H16 at rank 40 over F₇ reached **84 tensor errors** (the lowest tensor score across all loop lanes). Another 216 joint A₄ and SkewS3 updates reached 40 and 46 errors respectively. No new exact identity emerged in these short controls. On a read-only replay of the screened checkpoint, basis changes compressed the F₇ Split residual from 16 entries to four at rank 46 and from twelve to three at rank 47. One short SAT check at each rank left both scores unchanged.

The [background loop worker](../../src/RankLiveLoops.cs) preserves independent factored coordinates and sectors for both the loop-error leader and the tensor-error leader (`TensorBestZ`, `TensorBestSectors`), alternating revisits across them and triggering a Grassmannian re-dualization escape after a single stalled revisit sweep. Its elapsed time is excluded from GPU accounting. Because restricting both columns of a rank-two factor to fixed two-dimensional stabilizer eigenspaces imposes four independent equations $(BA)_ {b,b} = I_2$ on four layer parameters (`dim Ker = 0` on all six single-layer solves, compared with `dim Ker = 2` for mixed-eigenspace rank-two orbits and `3` for free rank-one orbits), [pure eigenspace constructions](../../src/LiveModularOrbit/LoopEigen.cs) are reserved for occasional unseeded cold restarts; the isolated test covers both signs and every supported mask across 120 cases. [Two-layer CP-SAT](../../src/LiveModularOrbit/LoopSat.cs) keys retries by a content hash of `(sectors, z)` across both loop (`1–160` loop errors) and tensor (`1–256` tensor / `1–240` loop errors) leaders, scoring `LoopSatGains` and `TensorSatGains` separately because $AB - I_{64} = A(BA - I_{64})A^{-1}$ preserves rank rather than Hamming sparsity away from zero.

### Structure-preserving GPU refinement and 10-minute pilot

Opening loop-to-GPU admission from `≤ 64` to `≤ 512` tensor errors (`≤ 256` on `Tied`) exposed dimensional collapse in unguarded `ModeStep`: across 60 matched 240-update loop candidates (`SparseOrbit` compressed median `128`, best `72`), 24 unguarded CUDA `ModeStep` updates reached median `72` / best `45`, but `0 / 26` candidates with `≤ 64` errors retained full `(16, 16, 16)` factor dimensions (the 45-error point collapsed to spans `(13, 10, 12)` and paired ranks `(30, 32, 33)`). Selecting a 16-dimensional column transversal per solved mode (`ModeStep`, bypassing guards at exact zero error) combined with exact paired-column absorption and residual coordinate-fibre refill (`AbsorbAndRefill`) reached **median `56` / best `29`** on the same 60 starts while keeping **`36 / 36` (`100%`)** of `≤ 64`-error candidates at full `spans = (16, 16, 16)` and `paired = (R, R, R)` (`1,736` absorbed collapses).

A 10-minute instrumented live GPU pilot (`results/live-20261227-pilot-10m`) completed **29,368 rounds** (`17,345` at rank 47 and `12,023` at rank 46), `442,368` walks, `84,120` factored loop visits (`5,608` per lane), `24,334` tied/signed dispatches, `75,938` prime dispatches and `1,882` CP-SAT runs (`834` gains, `0` failures, `34` distinct `LoopSat` candidate hashes, `2` live `LoopSatGains` on `H8/R44/F₁₁`, and `16` loop errors on `H8/R44/F₁₃`). All **21 / 21** bridged `loop/*` and `tied/*` GPU prime lanes maintained `spans = (16, 16, 16)` and `paired = (R, R, R)`:

| Bridged GPU lane | Rank | Field | Raw tensor errors | After basis / absorption | After GPU `ModeStep` | Spans & paired ranks |
|---|---:|---|---:|---:|---:|---|
| `loop/H16` | 40 | F₁₁ / F₁₃ / F₇ | 72 / 92 / 72 | 51 / 61 / 128 | **24 / 29 / 39** | `(16,16,16)`, `(40,40,40)` |
| `loop/H8` | 40 | F₇ / F₁₁ / F₁₃ | 132 / 92 / 136 | 110 / 80 / 100 | **26 / 26 / 27** | `(16,16,16)`, `(40,40,40)` |
| `tied/SkewS3` | 42 | F₁₃ / F₇ / F₁₁ | 34 / 34 / 40 | 23 / 28 / 30 | **22 / 23 / 23** | `(16,16,16)`, `(42,42,42)` |
| `loop/H4` | 42 | F₁₃ / F₇ | 284 / 136 | 282 / 138 | **27 / 33** | `(16,16,16)`, `(42,42,42)` |
| `loop/H8` | 44 | F₇ / F₁₁ / F₁₃ | 92 / 72 / 76 | 72 / 84 / 61 | **22 / 27 / 37** | `(16,16,16)`, `(44,44,44)` |
| `tied/A4` | 45 | F₇ / F₁₁ / F₁₃ | 28 / 28 / 28 | 19 / 19 / 21 | **19 / 19 / 19** | `(16,16,16)`, `(45,45,45)` |
| `loop/H4` | 46 | F₁₁ / F₁₃ / F₇ | 176 / 216 / 180 | 182 / 216 / 180 | **20 / 29 / 88** | `(16,16,16)`, `(46,46,46)` |

No exact rational identity of rank `≤ 47` emerged in the 10-minute pilot. Subsequent `PrimeStep` visits now also heal dimension-deficient imported baselines automatically on their first GPU step (`101 / 101` prime lanes passing `FullStructure` in `ChecksDefect -- --prime`).

### Matrix-rank feasibility, quotient repair windows, and batched GPU pilot

A subsequent 30-minute run (`120,481` rounds, `1,556,480` walks, `354,672` loop visits, `6,129` CP-SAT runs, `30.2%` mean GPU utilization / `27.0%` timed CUDA share) retained full factor dimensions and paired-column ranks on `119 / 119` prime lanes, but exposed four deeper bottlenecks:

1. **Rank-one monomial collapse (`2 / 119` prime lanes feasible):** Per-fibre GPU voting and unit-pair refills reduced $4 \times 4$ factor ranks from $2 \to 1$, dropping $\min_a \sum_{r=1}^R \mathrm{rk}_ {4 \times 4}(L_r^{(a)}) < 64$ on `117 / 119` prime leaders (`48` pinned at their resulting error floor, and bridged lower-rank lanes converging to `64 − R` truncated schoolbook subsets). Even the two surviving $\ge 64$-rank-sum leaders (`orbit/SkewS3 R47 F₇` at `21` errors, sums `67, 66, 67`; `allgpu R46 F₁₁` at `22` errors, sums `77, 68, 67`) had collapsed $64 \times 64$ cross-flattening ranks `(46, 46, 46)` and `(43, 43, 43)` (error floors `18` and `21`).
2. **Repair-window size obstruction:** Holding untouched products fixed, exact single-step closure required at least `14` replacements on `orbit/SkewS3 R47 F₇` and `13` on `allgpu R46 F₁₁` (excluding `8–12`-product windows on at least `68 / 119` archived leaders), whereas `LiveRepair.cs` selected only `8–12` products.
3. **Loop span mismatch and orbit-cloning trap:** All `15 / 15` loop tensor leaders preserved matrix-rank sums `(64, 64, 64)` while losing at least one factor dimension, and the `16`-error `H8/R44` (`cfRk = 56`) and `32`-error `H8,H16/R40` (`cfRk = 48`) loop records arose from isolated direct-sum orbit-clone blocks corresponding to `1,136–1,344` tensor errors. (Note: away from full rank, $\mathrm{rk}(AB)$ and $\mathrm{rk}(BA)$ need not coincide; an isolated duplicate $2k \times 2k$ block in $BA$ forces $\mathrm{rk}(BA) \le 64 - k$ and, by Sylvester's rank inequality, $\mathrm{rk}(AB) \le 64 - \lceil k / 2 \rceil$, whereas a coupled vanishing $2 \times 2$ principal minor $1 - M_{ij} M_{ji} \equiv 0 \pmod p$ does not by itself force rank deficiency; see [Theorem 3(3)](../../docs/theorems/partial-61-monomial-identities-and-signed-orbit-obstructions.md) and the three $\mathbb{F}_ 7$ counterexamples verified in `ChecksDefect -- --loops`.)
4. **Host/driver serialization:** `field.cu` executed `389,944` per-call `cudaMalloc`/`cudaFree` and event allocations, per-round binary graph ticks consumed `304.5 s` wall for `0.27 s` CUDA, and `"trace"` consumed `50.0%` of prime visits (`10 / 12` stuck at their error floor).

Upgrading `native/field.cu` to a persistent thread-local device/pinned workspace with multi-system `field_modes_batch` launches (`16`-lane prime batches at `2,048` restarts/fibre, `8`-solve signed/tied batches at `4,096` restarts, and 4-way batched `JointRepairBatch` at `4,096` restarts deduplicating repeated CUDA proposals before applying the guarded shortlist limit and forwarding every accepted `FullFeasible` pass candidate directly to `AcceptJointFeasible`), eliminating intermediate `status.json` `FlushFileBuffers` stalls and per-completion `Modular` JSON round-trips, gating non-walk graph ticks to every 64th round, cutting `"trace"` to `12.5%` while focusing `37.5%` on feasible F₇/F₁₁ lanes (`3×` weighting on priority ordinary-rank frontiers led by `orbit/SkewS3` R47 F₇ and `allgpu` R46 F₁₁), decoupling rank-47 `JointRepairBatch` source selection (`50%` partial identities, `25%` prime lanes, `25%` ordinary F₇ archive) from a $4 \times 4$ Latin-square window-width schedule across `{12, 16, 20, 24}`, freezing atomic per-lane baselines (`BaselineSupport`, `BaselineErrors`, `BaselineTargetHoles`, `BaselineMinCrossRank`), rotating CP-SAT `NextExtra` collision-freely across all four independent `PrimeLane` champions (`Best`, `FeasibleBest`, `RepairBest`, and `CrossBest` explicitly rewarding $64 \times 64$ cross-flattening rank recovery and net reduction in target-monomial holes `targetHoles` without replacement holes elsewhere), enforcing full `(R, R, R)` paired-column ranks alongside `(16, 16, 16)` leg spans and `(64, 64, 64)` rank sums on `LoopLane.FeasibleTensorBest`, and integrating exact three-orientation matrix-rank flat intersection ([Corollary 2.1(2)](../../docs/theorems/partial-61-monomial-identities-and-signed-orbit-obstructions.md)) into both `MinReplacementBound` and `16, 20, 24`-product window selection (`SelectQuotientWindow` and `LiveRepair.SelectQuotientTerms`) produced the following results in a 5-minute continuation from the merged `v3+v4` checkpoint (`results/live-20261227-feasible-v5-5m`, `+25,563` rounds = `153,378` equiv./30m, `+507,904` walks = `3.05M` equiv./30m, `+918` CP-SAT runs with `381` gains and `0` failures, `+18,537` GPU `JointSolves` with `+433` `JointGains`):

- **GPU starvation eliminated (`30.2% → 62.5%` steady-state GPU utilization):** Steady-state mean GPU utilization rose from `30.2%` (30m) and `44.4%` (`v4`) to **`62.5%`** (`median = 61.0%`, `p75 = 68.0%`, **`277.0 W`** mean power), timed CUDA kernel share rose from `27.0%` (30m) and `39.1%` (`v4`) to **`56.9%`** (`170.74 s / 300 s`), main-thread overhead outside `switch(engine)` fell **6×** (`69.10 s / 23.0%` in `v4` down to **`11.64 s / 3.9%`**), and kernel-to-wall efficiencies reached **`79.0%`** on `walk`, **`61.9%`** on `prime`, **`54.0%`** on `signed`, and **`53.0%`** on `defect`.
- **Universal structural, scheduling, and baseline invariants:** **`119 / 119` (`100%`)** of prime lanes and **`15 / 15` (`100%`)** of loop lanes (`FeasibleTensorBest`, including full `(R, R, R)` paired ranks) satisfy `FullFeasible`; **`0 / 119`** prime lanes had inconsistent baselines; and `JointRepairBatch` distributed `+8,844` jobs cleanly across partial identities (`+2,652`), prime lanes (`+3,981`, visiting all four widths `{12, 16, 20, 24}`), and the ordinary F₇ defect archive (`+2,211` = `25.0%`, up from `0`).
- **Exact three-orientation replacement bounds and separated target vs. off-target progress:** Three-orientation matrix-rank flat intersection proves that both `orbit/SkewS3` R47 F₇ and `allgpu` R46 F₁₁ still require $\mathbf{\ge 14}$ and $\mathbf{\ge 13}$ simultaneous product replacements respectively across `FeasibleBest`, `RepairBest`, and `CrossBest` (correcting the weaker single-orientation `12` and `11` bounds). Meanwhile, 3-mode flat-guided windows drove further structural improvements: `allgpu` R46 F₁₁ holds **`19` feasible errors** (`18` missing target monomials + **`1` off-target error**, `cfRanks = (46,46,46)`) while its `CrossBest` trimmed off-target errors from `19 → 13` (`30` total errors at `cfMin = 48`, `17 / 20` target holes); `orbit/SkewS3` R47 F₇ holds **`19` feasible errors** (`17` target holes + `2` off-target, `cfRanks = (47,47,47)`) while its `CrossBest` climbed to **`cfMin = 49`** (`+3` over `46`) and **`16 / 18` target holes**; and `orbit/Split` R46 F₁₁ dropped to **`9` feasible errors** while its `CrossBest` jumped to **`cfMin = 62`** with **`2 / 4` missing target monomials** (`62 / 64` exact multiplication monomials at rank 46, `13` off-target errors):

| Feasible prime lane (`v5-5m`) | Rank | Field | `FeasibleBest` errors (`target` + `off`) | `FeasibleBest` / `CrossBest` `cfRanks` (30m) | `CrossBest` (`target / base`, `off`, total) | Verified 3-mode replacement bound |
|---|---:|---|---|---|---|---:|
| `allgpu` *(priority)* | 46 | F₁₁ | **19** (`18` + **`1`**) | **`(46,46,46)`** / **`min 48`** (`43`) | **`17 / 20`**, `13` off (`30` total) | $\mathbf{\ge 13}$ (`19` err) |
| `orbit/SkewS3` *(priority)* | 47 | F₇ | **19** (`17` + **`2`**) | **`(47,47,47)`** / **`min 49`** (`46`) | **`16 / 18`**, `14` off (`30` total) | $\mathbf{\ge 14}$ (`19` err) |
| `allgpu` *(priority)* | 47 | F₁₁ | **15** (`15` + **`0`**) | `(49,49,49)` / **`min 51`** (`49`) | **`13 / 15`**, `15` off (`28` total) | $\mathbf{\ge 12}$ (`15` err) |
| `orbit/Skew` *(priority)* | 47 | F₇ | **7** (`4` + `3`) | `(60,60,60)` / **`min 62`** (`61`) | **`2 / 3`**, `28` off (`30` total) | $\ge 4$ (`7` err) |
| `orbit/Split` *(priority)* | 47 | F₇ | **8** (**`2`** + `6`) | `(61,61,61)` / **`min 62`** (`61`) | **`2 / 3`**, `24` off (`26` total) | $\ge 4$ (`9` err) |
| `orbit/Split` *(priority)* | 46 | F₁₁ | **9** (`5` + `4`) | `(59,59,59)` / **`min 62`** (`60`) | **`2 / 4`**, `13` off (`15` total) | $\ge 4$ (`10` err) |
| `orbit/Split` | 47 | F₁₁ | **9** (`5` + `4`) | `(59,59,59)` / `min 61` (`61`) | `3 / 3`, `10` off (`13` total) | $\ge 4$ (`9` err) |
| `orbit/Skew` *(priority)* | 46 | F₇ | **10** (`4` + `6`) | `(60,60,60)` / `min 60` (`60`) | **`3 / 4`**, `9` off (`12` total) | $\ge 4$ (`26` err) |
| `orbit/Skew` *(priority)* | 46 | F₁₁ | **10** (`5` + `5`) | `(59,59,60)` / **`min 61`** (`60`) | `4 / 4`, `12` off (`16` total) | $\ge 4$ (`25` err) |
| `sparse` *(priority)* | 47 | F₁₁ | **22** (`15` + `7`) | `(49,49,49)` / **`min 51`** (`49`) | **`12 / 15`**, `21` off (`33` total) | $\mathbf{\ge 12}$ (`22` err) |
| `sparse` *(priority)* | 46 | F₇ | **24** (`19` + `5`) | `(45,45,45)` / **`min 47`** (`45`) | **`18 / 19`**, `9` off (`27` total) | $\mathbf{\ge 14}$ (`24` err) |

Replay of the `v5` window selector across 32 seeds per width exposed a remaining mathematical gap: `PrimeLanes` bypassed [`LiveDefectCuts.cs`](../../src/LiveDefectCuts.cs) (`491 / 640` = `76.7%` of sampled prime windows excluded by indispensable peeling, Koszul exterior flattenings, or rank-one slice substitution), all `237` minimum-width subsets across `19` small-bound champion slots (`bound ≤ 10`) were excluded by `Screen`, and deterministic cocircuit tie-breaking restricted `allgpu` R46 F₁₁ to `1 / 32` distinct width-24 windows.

Strengthening [`AnalyzeThreeModeReplacementCore`](../../src/LivePrime/ReplacementBounds.cs) ([Corollary 2.1(2)](../../docs/theorems/partial-61-monomial-identities-and-signed-orbit-obstructions.md)) with exhaustive [`Screen`](../../src/LiveDefectCuts.cs) evaluation over surviving three-orientation flat families (`≤ 256` subsets, upgrading `Indispensable` peeling to `UInt128` for `R + \|\mathcal{R}\|_0 \le 128`), diversifying `rkQ × R` quotient cocircuit covers via randomized focus-error neighborhoods and pivot-order jitter (`32 / 32` distinct width-24 windows on `allgpu` R46 F₁₁), separating prime-lane `JointRepairBatch` jobs via a $4 \times 4 \times 4$ orthogonal schedule into `75%` screened exact-closure windows (prioritizing widths `20–24` on `orbit/Split` and `orbit/Skew`, auto-promoting widths with `≥ 87.5%` exclusion, and recovering via diversified redraws and 1-product exchanges) and `25%` unscreened exploratory intermediate windows, prioritizing `[20, 24, 16, 24]` CP-SAT windows at `≤ 16` errors in [`LiveRepair.cs`](../LiveSat/LiveRepair.cs), and staging `JointRepairBatch` screening + Pass-0 linear preparation asynchronously in the background (`StageJointBatch`) produced the following verified state across two 5-minute continuations (`v6-5m` and `v7-5m`, merged with `v3–v5` including `v3` loop tiebreakers into `results/live-20261227-hour-ready-v2`):

- **Strengthened replacement bounds, diversified exact-closure windows, and lower `defect` host overhead:** Exhaustive flat-subset screening raised `10` `RepairBest` bounds (`orbit/Split` and `orbit/Skew` from `≥ 4` to **`≥ 6`**, `orbit/Split` R46 F₇ from `≥ 5` to **`≥ 7`**, `sparse` R47 F₁₁ from `≥ 12` to **`≥ 13`**, `sparse` R46 F₁₃ and `orbit/SkewS3` R45 F₁₁ from `≥ 13` to **`≥ 14`**) with **`0` zero-viable leaks** across all `≤ 256`-subset flats. Adaptive exact-closure routing in `v7-5m` (`+22,070` rounds, `+920` CP-SAT runs / `+395` gains / `0` failures, `+15,960` `JointSolves` / **`+444` `JointGains`**) achieved **`96.8%` (`120 / 124`)**, **`100.0%` (`91 / 91`)**, and **`96.4%` (`187 / 194`)** first-draw width-24 survival on `orbit/Split` R47 F₇, `orbit/Skew` R47 F₇, and `orbit/Split` R46 F₁₁ (`0` wasted exact-closure attempts at widths `12` and `16`), while asynchronous `StageJointBatch` cut `defect` host wall-minus-CUDA overhead from `54.77 s` (`v5`, unscreened primes) and `58.77 s` (`v6`, synchronous prime screening) down to **`49.80 s`** (`v7`, `56.07 s` CUDA / `105.87 s` wall = **`53.0%`** efficiency with full prime screening active).
- **Complete inherited-hole elimination at `(63, 63, 63)` cross-flattening rank (`R47 F₇ orbit/Split`):** All **`119 / 119`** prime lanes and **`15 / 15`** loop lanes pass `FullFeasible` (`0` inconsistent baselines, `0` saved bound mismatches). Across `v6-5m` and `v7-5m`, `orbit/Split` R47 F₇ `CrossBest` advanced from `(62, 62, 62)` (`2` target holes, `26` errors) to **`(63, 63, 63)` cross-flattening ranks with `0` missing target monomials (`64 / 64` exact multiplication monomials of $T_4$, `0` inherited errors remaining from the 3-error partial identity, and `15` off-target errors)**; `orbit/Skew` R46 F₁₁ `CrossBest` rose to **`(62, 62, 62)`** (`3 / 4` target holes, `20` errors); `allgpu` R47 F₁₁ `CrossBest` cut missing target monomials to **`12`** (`27` errors at `(51, 51, 51)`); `orbit/SkewS3` R47 F₇ and `allgpu` R46 F₁₁ trimmed `CrossBest` errors to **`28`** (`cf = 49`, `16` target holes) and **`29`** (`cf = 48`, `17` target holes); and `sparse` feasible errors fell from `24 → 21` (`R46 F₇`) and `26 → 23` (`R46 F₁₃`):

| Merged pre-hour frontier (`hour-ready-v2`) | Rank | Field | `FeasibleBest` errors (`target` + `off`) | `CrossBest` $64 \times 64$ `cfRanks` | `CrossBest` (`target / base`, `inh`, `off`, total) | Verified `Screen`+3-mode bound |
|---|---:|---|---|---|---|---:|
| `orbit/Split` *(priority)* | 47 | F₇ | **8** (`2` + `6`) | **`(63, 63, 63)`** | **`0 / 3`**, **`0` inh**, `15` off (**`15` total**) | $\mathbf{\ge 6}$ (`8` err) |
| `orbit/Split` *(priority)* | 46 | F₁₁ | **9** (`5` + `4`) | **`(62, 62, 62)`** | **`2 / 4`**, **`1` inh**, `13` off (`15` total) | $\mathbf{\ge 6}$ (`10` err) |
| `orbit/Skew` *(priority)* | 46 | F₁₁ | **10** (`5` + `5`) | **`(62, 62, 62)`** | **`3 / 4`**, **`2` inh**, `17` off (`20` total) | $\mathbf{\ge 6}$ (`25` err) |
| `orbit/Skew` *(priority)* | 47 | F₇ | **7** (`4` + `3`) | **`(62, 62, 62)`** | **`2 / 3`**, `2` inh, `28` off (`30` total) | $\mathbf{\ge 6}$ (`7` err) |
| `allgpu` *(priority)* | 46 | F₁₁ | **19** (`18` + **`1`**) | **`(48, 48, 48)`** | **`17 / 18`**, `17` inh, **`12` off** (`29` total) | $\mathbf{\ge 13}$ (`19` err) |
| `orbit/SkewS3` *(priority)* | 47 | F₇ | **19** (`17` + **`2`**) | **`(49, 49, 49)`** | **`16 / 17`**, `18` inh, **`12` off** (`28` total) | $\mathbf{\ge 14}$ (`19` err) |
| `allgpu` *(priority)* | 47 | F₁₁ | **15** (`15` + **`0`**) | **`(51, 51, 51)`** | **`12 / 14`**, **`11` inh**, `15` off (`27` total) | $\mathbf{\ge 12}$ (`15` err) |
| `sparse` *(priority)* | 46 | F₇ | **21** (`20` + **`1`**) | **`(47, 47, 47)`** | **`17 / 20`**, `17` inh, `10` off (`27` total) | $\mathbf{\ge 14}$ (`21` err) |
| `sparse` *(priority)* | 47 | F₁₁ | **22** (`15` + `7`) | **`(52, 51, 52)`** | **`12 / 15`**, `12` inh, `21` off (`33` total) | $\mathbf{\ge 13}$ (`22` err) |
| `sparse` *(priority)* | 46 | F₁₃ | **23** (`20` + `3`) | **`(47, 46, 46)`** | **`19 / 20`**, `20` inh, `12` off (`31` total) | $\mathbf{\ge 13}$ (`23` err) |

No exact rational identity of rank `≤ 47` was found in the short pilots.

### One-hour `cbd5ac6b` campaign, $216$ $\langle 2, 2, 2 \rangle$ subproblem deficits, and nonlinear block-recruitment pilot

A full one-hour GPU campaign on revision `cbd5ac6b` (`results/live-20261227-cbd5ac6b-1h`) completed **`299,534` rounds** (`239,918 → 539,452`), `5,996,544` GPU walks, `217,569` joint solves (`6,192` gains), and `11,434` CP-SAT runs (`0` failures) at **`60.8%` mean GPU utilization**, improving `87 / 119` feasible prime populations (`11 / 15` loop populations), lowering best `FullFeasible` errors to **`6`** at rank 47, **`8`** at rank 46, and **`22`** at rank 45, and reaching full **`(64, 64, 64)` cross-flattening ranks with `64 / 64` exact target monomials (`0` inherited errors, `35` off-target errors)** on rank-46 $\mathbb{F}_ 7$ `orbit/Split` (`CrossBest`). No exact ordinary-rank solution was found.

Post-campaign algebraic audit across all $\binom{4}{2}^3 = \mathbf{216}$ coordinate-pair restrictions $T_4 \twoheadrightarrow \langle 2, 2, 2 \rangle$ ([Winograd 1971](https://doi.org/10.1016/0024-3795(71)90009-7): every exact decomposition over any field requires $\ge 7$ active products on each of the $216$ restrictions; see [`subtensor-2x2x2-deficits-and-frozen-core-obstruction.md`](../../docs/theorems/subtensor-2x2x2-deficits-and-frozen-core-obstruction.md) and [`Subproblems216.cs`](Corrections/Subproblems216.cs)) established why the leading trajectories stalled:

- **Universal local $\langle 2, 2, 2 \rangle$ deficit (`0 / 119` prime feasible champions passing all $216$ blocks):** Whereas [`fixtures/rank48.json`](../../fixtures/rank48.json) passes all `216 / 216` restrictions (`minActive = 7` over $\mathbb{Q}, \mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}$), **`0 / 119`** prime `FeasibleBest` champions, **`0 / 19`** `CrossBest` champions, **`0 / 21`** `RepairBest` champions, and **`0 / 15`** loop `FeasibleTensorBest` champions in `cbd5ac6b` satisfied all $216$ subproblems.
- **Zero first-order restricted Jacobian on the $42$-product frozen core:** On $\mathbb{F}_ 7$ `orbit/Split`, the raw, feasible, repair, and `(64, 64, 64)` cross-flattening champions at both rank 47 and rank 46 retain the **same $42$ products** outside $b_{\star} = \{0, 2\} \times \{0, 2\} \times \{1, 3\}$, leaving only `5 / 7` active products at rank 47 (`deficit = 2`) and `4 / 7` at rank 46 (`deficit = 3`). Of those $42$ outside products, **21 vanish on two restricted $2 \times 2$ legs** and **21 vanish on all three restricted $2 \times 2$ legs**, so all $42$ outside products have **identically zero first-order Jacobian columns** on $b_{\star}$ ($\mathrm{rk}(J|_ {b_{\star}}) < \mathrm{rk}[J|_ {b_{\star}} \mid \mathcal{R}|_ {b_{\star}}]$: `44 < 45` and `50 < 51` at R47; `34 < 35` and `40 < 41` at R46). Recruiting outside donors requires opening at least two legs simultaneously while cancelling induced external spillover.

Implementing dual-frame $216$-subproblem bitset tracking and flat/window cover cuts ([`Evaluate216`](../../src/Subproblems/Evaluation.cs), preserving pre-`SparseOrbit` projections via `BasisInv`), locked-block nonlinear $\mathrm{GL}_ 2(\mathbb{F}_ p)^3$-gauged Strassen + two-leg [donor recruitment](../../src/RankBlockRecruit.cs) across 4-pass GPU [`JointRepairBatch`](../../src/RankLiveJoint.cs) waves and 3-pass complete-hint linear-absorber / exact Tucker-core CP-SAT ([`BlockAndTuckerRepair.cs`](../LiveSat/BlockAndTuckerRepair.cs)), independent `BlockBest` and 8-point non-dominated `ParetoFrontier` retention per `PrimeLane`, periodic unsymmetrized `BA = I_{64}` affine-kernel sweeps on tight $\sum \mathrm{rk} = 64$ candidates, budget reallocation (joint share for [partial targets](../../src/RankLiveJoint.cs) cut from `50%` at R47 to **`4.2%`** overall / `6.25%` at R47 with top-frontier slot reservation; $\mathbb{F}_ 7 / \mathbb{F}_ {11} / \mathbb{F}_ {13}$ CP-SAT share raised from `27.0%` to **`67.2%`** with partial SAT throttled to `7.1%`), and host-overhead elimination (skipping unchanged `PrimeBatchStep` outputs, bounding `MinReplacementBoundBounded` via `ComputeMaxUsefulRepairBound`, final-pass `ReplayJoint` `ScoreCeiling`, `6`-way joint batches, and `12`-way signed/tied batches) produced the following verified results across a 5-minute + 2-minute continuation from a copy of `cbd5ac6b` (`results/live-20261227-next-ready`, `+28,264` rounds = `242k–339k` equiv./h, `+36,505` `JointSolves` / **`+1,912` `JointGains`**, `+741` CP-SAT runs / `+301` gains / `0` failures):

- **Higher GPU utilization and kernel efficiency (`60.8% → 66.6%` steady-state GPU utilization):** Mean steady-state GPU utilization rose to **`66.6%`** (`median = 65.0%`, `p75 = 71.0%`, **`303.5 W`** mean power), with kernel-to-wall efficiencies rising from `59.4% → 67.8%` on `defect`, `56.0% → 62.1%` on `prime`, `51.9% → 56.3%` on `signed`, and `79.6%` on `walk`.
- **First `FullFeasible` rank-47 and rank-46 candidates passing all $216 / 216$ $\langle 2, 2, 2 \rangle$ subproblem tests (`0 / 119 → 6 / 119`):** Nonlinear GPU block recruitment (`+3,007` waves, **`+2,553` accepted `FullFeasible` $\ge 7$-active states = `84.9%`**, `+132` `BlockBest`/Pareto records) reduced deficient $\langle 2, 2, 2 \rangle$ block counts below `FeasibleBest` on **`84 / 119`** prime lanes (`393` non-dominated `ParetoFrontier` points retained, `23` `FeasibleErrors` records improved including `R47 F₁₃ groups/D4` `39 → 23` and `R47 F₁₃ orbit/SkewS3` `39 → 25`, `119 / 119` `FullFeasible` and `MinRepairBound` checks exact), and produced **six `FullFeasible` `BlockBest` champions with `0 / 216` deficient $\langle 2, 2, 2 \rangle$ blocks** across both dual coordinate frames (including `R46 F₇ orbit/Split` escaping the $42$-product frozen core at `63` errors and `(64, 64, 64)` rank sums vs. `88` errors / `(61, 61, 61)` in uncoupled borrowing, and **`R47 F₇ orbit/Skew` reaching `0 / 216` deficient blocks at `29` errors with `63 / 64` exact target monomials**):

| `0 / 216`-deficient `FullFeasible` `BlockBest` (`next-ready`) | Rank | Field | Deficient $\langle 2,2,2\rangle$ blocks (`minActive`) | Errors (`target holes` + `off-target`) | Matrix-rank sums | $64 \times 64$ `cfRanks` | Verified replacement bound |
|---|---:|---|---|---|---:|---:|---:|
| `orbit/Skew` | 47 | F₇ | **`0 / 216`** (`7`) | **`29`** (**`1`** + `28`) | `(64, 64, 65)` | **`(62, 62, 63)`** | $\ge 8$ |
| `orbit/Skew` | 46 | F₇ | **`0 / 216`** (`7`) | **`35`** (`9` + `26`) | `(65, 68, 70)` | `(55, 55, 58)` | $\ge 12$ |
| `orbit/Skew` | 46 | F₁₁ | **`0 / 216`** (`7`) | **`35`** (`5` + `30`) | `(66, 67, 64)` | `(59, 59, 59)` | $\ge 10$ |
| `orbit/Skew` | 47 | F₁₁ | **`0 / 216`** (`7`) | **`52`** (`3` + `49`) | `(64, 65, 66)` | `(62, 62, 62)` | $\ge 12$ |
| `orbit/Split` | 46 | F₇ | **`0 / 216`** (`7`) | **`63`** (`4` + `59`) | `(64, 64, 64)` | `(60, 60, 60)` | $\ge 10$ |
| `orbit/Split` | 46 | F₁₁ | **`0 / 216`** (`7`) | **`68`** (`6` + `62`) | `(71, 67, 65)` | `(60, 60, 59)` | $\ge 13$ |

### Lower-rank follow-up

The [four-hour campaign at ranks 40–46](../../docs/research-log.md#four-hours-on-lower-ranks) restored joint repairs at rank 42. Its best structurally feasible result fell from 67 to 27 errors. Across the retained lower-rank records, 20 distinct candidates passed the active-product counts on all 216 restrictions in both bases. Every one had a restricted leg span below four somewhere. See [the block replay](../../docs/research-log.md#active-products-and-exact-blocks) for the difference between covering a block and computing it correctly, and see [subsequent four-law, projected-support and cross-prime campaigns](../../docs/research-log.md#quotient-projected-supports-multi-frame-shears-and-cross-prime-transfer) together with the [quotient-projected support and shear theorem](../../docs/theorems/projected-bilinear-obstruction-and-multi-frame-shears.md) and [Witt-jet lifting, projective height and Puiseux degeneration theorem](../../docs/theorems/witt-jet-lifting-projective-height-and-valued-degenerations.md) for the dual-frame `0 / 0 / 0 / 0` archives across ranks 40–46.

### Repair and scheduling controls

The four integer partial formulas have separate repair records over each of F₇, F₁₁ and F₁₃, while live joint repairs take one quarter of scheduled defect turns and persistent CP-SAT repair now accepts ranks 40 through 47 over F₇, F₁₁ and F₁₃ alongside the existing F₂, F₃, F₅ and F₇ banks. In the isolated check each partial record received 16 attempts with 12, 16, 20 or 24 products (246 CUDA solves across 384 calls; all twelve records stayed at three errors), and lower-rank CP-SAT controls verified nonincreasing residuals at `(F₇, 44)`, `(F₁₁, 45)` and `(F₁₃, 43)`. Six GPU solves per signed lane retained the 18-error H2 and 20-error H4 records. No ordinary rank improvement was verified.

Four pipeline configurations matched every committed factor, score, pending seed and non-timing counter over 56 batches each. Isolating pool readiness per population and auto-staging deferred slots cut cumulative producer wait time across 56 batches from 49.24 ms (one asynchronous producer) to 32.23 ms (two) and 15.77 ms (four), with mean eight-batch bursts falling from 44.48 ms to 41.59 ms and 38.60 ms. The live scheduler dispatches another engine while the target defect pool is still preparing or selecting. A repeat measured median bursts of 41.41 ms with two producers and 44.23 ms with four. The isolated tests show no consistent speed advantage for four producers. A separate selection-overlap control forces a delayed same-pool request and checks that an unrelated ready pool proceeds. Sustained utilization still needs a timed campaign.

Run from the repository root after rebuilding the CUDA libraries and LiveSat with `dotnet run --file Build.cs`. The export command writes a separate copy for comparison.

```powershell
dotnet run --file tools/Rank47/Corrections/Profiles.cs
dotnet run --file tools/Rank47/Corrections/Loops.cs
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --file tools/Rank47/Corrections/ProjectedSupportCheck.cs
dotnet run --file tools/Rank47/Corrections/WittJetAndHeightCheck.cs
dotnet run --file tools/Rank47/Corrections/Span.cs
dotnet run --file tools/Rank47/Corrections/Planes.cs
dotnet run --file tools/Rank47/Corrections/Intrinsic.cs -- --degree 10
dotnet run --file tools/Rank47/Corrections/Jets.cs -- --degree 16 --export "$env:TEMP/RankAffine.json"
Get-FileHash src/RankAffine.json, "$env:TEMP/RankAffine.json"
$env:PATH = (Resolve-Path bin).Path + ";" + $env:PATH
dotnet run --project tools/ChecksDefect -- --independent
dotnet run --project tools/ChecksDefect -- --loops
dotnet run --project tools/ChecksDefect -- --prime
dotnet run --project tools/ChecksDefect -- --gpu-ab
dotnet run --project tools/ChecksQuotient -- --allocation
```

## Research workflow

The numerical work explains how to look for other constructions. None of it is a prerequisite for verifying the bound. The CPU programs are separate from the production runner and contain no checkpoint updates. Build the twelve programs and two shared libraries from here with

```powershell
dotnet build Rank47.slnx -m:1 -p:UseSharedCompilation=false -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true -warnaserror:IDE0005
```

1. [Lab](Lab/README.md) contains the input factors, curvature and continuation solvers and exact replay for the unequal and nearly equal weight families. Look at the stationary point at [N = 24,414](Lab/next/lower/point-24414.json). Its observed relative error is 0.000148437139365. Numerical continuation alone gives no certificate.
2. [Branches](Branches/README.md) contains four asymmetric saddle points. Each has one negative curvature direction. All four have higher error than the lowest saved solution at the corresponding norm. Continuity between those samples remains unproved.
3. [Circuit](Circuit/README.md) solves the sparse leading cancellation symbolically in a learned 11-dimensional basis per mode. Two nonzero parameters remain after rescaling. Its 45 cancelling pairs refer to these coordinates. The cyclic certificate uses 42 pairs in different coordinates after specialization.
4. [Remainder](Remainder/README.md) decomposes the finite remainder and supplies a joint numerical fit. The [joint coefficients](Remainder/joint.json) are a reconstruction seed. Their exact binary64 replay fails the pole and constant equations. [Geometry](Geometry/README.md) recovers projective frames, specializes to integer supports and solves the remaining linear equations exactly.
5. [ExactBorder](ExactBorder/Program.cs) generates the cyclic identity directly from sparse factors. [Certificate](Certificate/README.md) checks the exported factors independently. Preserve both certificates when exploring changes.

## Open work

- For an isolated nonzero specialization with fixed X, Y, M and S, keep degree six. Its coefficient at (4,14,5) minus that at (0,14,4) must equal 1/t². Check the combined residual at all 4,096 coordinates with exact arithmetic. For coefficientwise cancellation through degree four, change at least one of X, M or S or change the order pattern.
- Examine the other stationary configurations for distinct integer supports. Check exact coefficient identities before reporting rank claims. Matching numerical fits or term counts do not establish equivalence.
- For smaller border rank, look for an explicit rank reduction or a new degeneration using at most 46 terms. Removing any single leading triple without changing the others breaks the connected cancellation.

The production search is controlled separately. Consult the repository [README](../../README.md) and inspect the local campaign state before considering any restart.
