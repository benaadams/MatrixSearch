# Higher-order errors in the 47-product formula

The [core proofs and verifiers](../../../proofs/) run from a fresh checkout. References to ZIP archives and campaign directories below document historical runs and require local copies.

**No ordinary 47-product algorithm was found.** The [reduced formula](reduced.json) uses only −1, 0 and 1 in its factor arrays. It eliminates degrees five and six and attains the smallest possible number of nonzero degree-three entries with X, Y, M and S fixed. Changing Y as well can cancel degree three, but the starting X, M and S already obstruct cancellation through degree four.

## C# research tools

Run these file-based apps from the repository root with .NET 11. The SDK builds their references to [MatrixMath](../../MatrixMath/) and the [correction solvers](Research/) automatically. The default CPU runs require no Python or CUDA. See [original theorems](../../../docs/theorems/README.md) for the mathematical statements certified by these tools.

```sh
dotnet run --file tools/CheckMath.cs
dotnet run --file tools/Rank47/Corrections/Finite.cs -- --q 2 --iterations 2 --expanded
dotnet run --file tools/Rank47/Corrections/Prime.cs -- --families 0 1 63 --trials 1 --save tmp/prime
dotnet run --file tools/Rank47/Corrections/Symmetry.cs -- --group D4 A4 S3xC2 --trials 2 --save tmp/orbits
dotnet run --file tools/Rank47/Corrections/Jets.cs -- --export tmp/RankAffine.json
dotnet run --file tools/Rank47/Corrections/Intrinsic.cs -- --export tmp/intrinsic.json
dotnet run --file tools/Rank47/Corrections/Span.cs
dotnet run --file tools/Rank47/Corrections/Planes.cs
dotnet run --file tools/Rank47/Corrections/Profiles.cs
dotnet run --file tools/Rank47/Corrections/Loops.cs
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --file tools/Rank47/Corrections/ProjectedSupportCheck.cs
dotnet run --file tools/Rank47/Corrections/WittJetAndHeightCheck.cs
```

- [Finite](Finite.cs) checks the Jacobian by finite differences and runs damped least squares on the original and reduced certificates. The default has 262 variables. Use `--independent`, `--first-order` or `--expanded` for 786, 885 or 888 variables respectively.
- [Prime](Prime.cs) samples the 64 parameter families over 7, 11 and 13. [Symmetry](Symmetry.cs) enforces the orbit constraints during each mode solve. Use `--prime 7` to limit the field. Both accept `--gpu 512` for CUDA restarts after the Windows build. Run `dotnet run --file tools/CheckMath.cs -- --gpu` to check planted CUDA systems.
- [Jets](Jets.cs) reconstructs [RankAffine.json](../../../src/RankAffine.json) and verifies the polynomial identities. [Intrinsic](Intrinsic.cs) computes the gauge quotient, checks the 55 quadratic pairs, tests truncated paths for plane intersections and exports verified curves. A truncated series alone gives no certificate.
- [Span](Span.cs) certifies the 28 curve tangents, pinned-chart straight-line exclusion and five-dimensional kernel of the coplanarity differential. The [two rank-profile blocks](../../../docs/theorems/rank-48-restricted-tangents.md) contribute complementary images of dimensions 1 and 4, with quadratic corrections confined to each block. The block results are from a separate audit. The last `Span.cs` line concerns a mixed support. [Loops](Loops.cs) checks the signed orbit partition. [Planes](Planes.cs) verifies across all 1,440 curve $\times$ plane-pair exterior wedge tests over $\overline{\mathbb{Q}}$ (including $\infty$) that every plane intersection occurs at a product pole.
- [Profiles](Profiles.cs) verifies the four 47-product 61-monomial integer identities, 564 idempotent cyclic products, trace-start generators and arithmetic orbit stabilizer checks. [Loops](Loops.cs) replays the 258 lower-rank matrix-rank error-floor leaders and the 2,304 saturated reverse-product identities $U_i V_j W_i U_j = \delta_{ij} U_i$. [Subproblems216](Subproblems216.cs) verifies all $216$ $\langle 2, 2, 2 \rangle$ index-pair restrictions ($\ge 7$ active products, $4\text{D}$ leg spans, $16\text{D}$ paired-column Winograd ranks, and $\ge 8$ local $2 \times 2$ cross-flattening matrix-rank sums) on [`fixtures/rank48.json`](../../../fixtures/rank48.json) over $\mathbb{Q}, \mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}$ and on the six lower-rank $(R = 40, \dots, 45)$ four-law (`0/0/0/0`) finite-field controls in [`fixtures/field/clean_lower40_45.json`](../../../fixtures/field/clean_lower40_45.json), certifies universal separation witnesses across all local conditions, exact helper invariance and quadratic bilinearity of secant normal-bundle projection $W^{\mathsf{T}}(T_4 - P(\theta + \Delta))$, the strengthened 4-term 27-partition error floor, and the $42$-product ($21$ two-leg-vanishing + $21$ three-leg-vanishing) zero first-order restricted Jacobian obstruction on [`fixtures/partial.json`](../../../fixtures/partial.json), and supports full-archive dual-frame checkpoint auditing (including `CleanBest` / `CleanAlt`) via `--checkpoint <path>`.

- [ProjectedSupportCheck](ProjectedSupportCheck.cs) verifies the [quotient-projected bilinear support obstruction and elementary basis-shear invariance theorems](../../../docs/theorems/projected-bilinear-obstruction-and-multi-frame-shears.md) against direct $4096 \times (48R + 256|S|)$ augmented systems, planted two-leg + full-Jacobian perturbations of [`fixtures/rank48.json`](../../../fixtures/rank48.json) over $\mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}$, all $72$ signed unit shears on `rank48.json`, and all twelve lower-rank (`R40`–`R46`) four-law seeds in [`fixtures/field/clean_lower40_45.json`](../../../fixtures/field/clean_lower40_45.json).
- [WittJetAndHeightCheck](WittJetAndHeightCheck.cs) verifies the [Witt-jet lifting, Strassen² Kuranishi tangent excess, projective gauge height, and decoupled fractional Puiseux degeneration theorems](../../../docs/theorems/witt-jet-lifting-projective-height-and-valued-degenerations.md), certifying exact `mod 4` linearity across the five binary rank-47 quotient classes, $\mathrm{rk}(J(\mathrm{Strassen}^{\otimes 2})) = 2{,}101$ (with $\dim(\ker J) = 251 = 143\text{ gauge} + 108\text{ Kuranishi-obstructed}$), zero-error cross-prime `WeightedSamples` reconstruction of gauge-scrambled `rank48.json`, four-law preservation across `clean_lower40_45.json`, and fractional Puiseux aliasing elimination.

The Python implementations below remain independent references. Randomized C# and Python solvers use different random streams. Compare exact residuals, dimensions and symmetry checks across languages. The generated field JSON uses the same format for [ChecksWalk](../../ChecksWalk/).

## Reproduce on CPU

Run from `tools/Rank47` with Python 3.10+ and .NET 11. The exact checks use dictionaries of polynomial coefficients, integer arithmetic and rational elimination from the standard library. The default commands do not write any certificates.

```powershell
python Corrections/search.py
python Corrections/lift.py
python Corrections/circuit.py
python Corrections/first.py
python Corrections/scaled.py
dotnet run --project Certificate -- ExactBorder/border47.json Corrections/reduced.json
```

Use `python Corrections/search.py --write` to regenerate only `Corrections/reduced.json`. The independent .NET verifier expands all 4,096 coordinates and compares with direct evaluations at eleven dyadic parameters. Its exit code tests the limit. A successful limit check allows higher-order errors.

## What the free dimensions can change

Use the [trace convention and definitions of F, J and Q](../README.md#proof). Indices start at zero. Write Rᵢ for the tensor multiplying tⁱ in

```text
F(X + tY + t²W) + t F(M + tD) + t² F(S) − t² T.
```

The [original cyclic solution](../ExactBorder/border47.json) supplies W₀,D₀. With X,Y,M,S fixed the entire solution of R₂ = 0 is

```text
(W,D) = (W₀,D₀) + Σ zⱼ Kⱼ,     Kⱼ ∈ ker [J(X,·) J(M,·)].
```

[Column elimination](exact.py) replaces each leg in turn by a coordinate vector. For the cyclic system it sums the three rotations of each column. Every dependent column gives a kernel vector with coefficient one on that new column and zero on all later columns. The vectors are independent and their count is the nullity. [The checker](search.py) substitutes the affine family and requires every polynomial coefficient of R₀,R₁,R₂ to vanish.

| Corrections | Columns | Pivots | Free |
|---|---:|---:|---:|
| Cyclic | 672 | 410 | 262 |
| Independent | 2,016 | 1,230 | 786 |

In both systems R₃ is +1 at (2,11,4), (4,11,13), (6,10,11), (7,10,11) and −1 at (6,10,15), (7,10,15), (10,15,12), including all rotations. That fixes 21 entries. At (4,3,15), (6,11,15), (7,11,15) the values are 1+x, x, x for a common scalar x. The same relation holds after either simultaneous rotation, possibly with different x. These three disjoint triples force at least three more nonzero entries. The reduced formula attains **24**.

For a test at one parameter, let Δ take the entry at (4,14,5) minus the entry at (0,14,4). Direct symbolic expansion gives

```text
ΔR₃ = 0,   ΔR₄ = −1,   ΔR₅ = 0,
Δ(P(t) − t²T) = t⁴ (−1 + t² ΔF(W)).
```

Thus every nonzero finite solution requires ΔF(W) = 1/t². Eliminating degree six precludes this. For integer corrections and rational t, the fixed +1 cubic entry also forces t = ±1/q for a positive integer q by the rational root theorem. If W has ternary entries, each of the two entries of F(W) has magnitude at most 33, so q² ≤ 66 and q ≤ 8.

## Finding a sparse correction

For the constructive search, keep cyclic symmetry. Set D equal to D₀ with coordinate 10 of the second leg of middle product 6 set to −1, including its rotations. Require R₃ to have just the 21 fixed entries and +1 at the rotations of (4,3,15). Fixing D makes these constraints linear in W. Require one unchanged leg in each leading product, so that every leading product has degree at most four. An unchanged leg has both Y and W zero. The nine middle products already have degree at most four.

Branching over the choice of unchanged leg leaves 32 feasible patterns, which can overlap. Within each pattern substitute the remaining affine solution into R₄. Group entries by their entire nonconstant polynomial part. In a group of size n whose most frequent constant occurs m times, at least n−m entries survive at any assignment. Nonzero constant polynomials always survive. The smallest summed bound across the patterns is **96**. Evaluating the free coordinates at zero and trying single-coordinate roots of affine entries attains that bound. The optimality claim for R₄ uses all these extra restrictions.

| Formula | Nonzero entries of R₃…R₆ | Squared Frobenius norms of R₃…R₆ |
|---|---|---|
| Original | 45, 225, 0, 174 | 45, 306, 0, 276 |
| Reduced | 24, 96, 0, 0 | 24, 96, 0, 0 |

## Allowing arbitrary higher coefficients

[lift.py](lift.py) first constructs an example that clears R₃. It solves a linear system for extra coefficients at t³ in the leading factors and t² in the middle factors, together with a map I+tL applied to all legs. The map contributes the derivative of its action on T at degree three because the original sum starts at t²T. Direct expansion gives 132 nonzeros at degree four. At (0,0,2) the residual is exactly −t⁴, so this example has no nonzero exact specialization either.

The second check establishes an obstruction over characteristic zero for **any** formal series with the same X,M,S and outer powers 0,1,2. No cyclic symmetry is required. Only the following coefficients can affect degrees through four.

```text
F(X + tY′ + t²W′ + t³Z + t⁴H)
+ t F(M + tD′ + t²E + t³F′)
+ t² F(S + tU + t²V).
```

1. Every admissible Y′ differs from Y by an element of ker J(X,·), of dimension 642. Infinitesimal linear maps on the three modes of X span 528 dimensions there, since F(X) = 0. Choose a complementary 114 directions. Applying an invertible formal change of coordinates independently on each mode removes the other 528 components. This also transforms the target to t² times the action of the three maps I+tLᵢ+O(t²) on T. The constant legs X,M,S stay fixed.
2. The degree-two target is still T. Solve its pivot equations polynomially in the 114 parameters, adding all 786 homogeneous directions. Dropping any unsolved consistency equations only enlarges the family. Give Z,H,E,F′,U,V independent entries.
3. At the 17 coordinates in `CUBIC`, the normalized product's degree-three coefficients are p, −p and fifteen zeros, in order. The first coordinate (1,12,10) has zero target derivative for every choice of maps. Hence p must vanish and the target derivative must vanish at all 17 coordinates.
4. Take the degree-four entry at (2,8,13) minus that at (1,4,13). The normalized product difference is identically −1 + p D′[23,13], using the flat row numbering. Its required value is therefore −1. On the target side the terms linear in the second-order maps cancel in this difference. The code parametrizes all first-order maps satisfying step 3 and expands the three pairwise products of maps on T. Their difference is identically zero. This contradicts −1.

This excludes a power-series identity through degree four with those starting factors. It leaves open an isolated nonzero parameter when the degree-six term is retained, as well as constructions with different initial factors.

## Varying the leading circuit

[circuit.py](circuit.py) embeds each basis vector of the [33-term circuit](../Circuit/circuit.json) as the corresponding pivot leg in [Geometry](../Geometry/exact.json). Each frame has rank 11. At P = Q = 1 the embedded X agrees entrywise with Geometry. Its X, M and S blocks agree with the cyclic starting blocks as multisets of individual simple tensors.

Keep these three embeddings, M and S fixed. The first-order equation holds after setting Y[75,2] = −1/P and Y[79,2] = −1/Q in Geometry row order. Solving for W,D and expanding all coordinates gives R₀ = R₁ = R₂ = 0. Repeating the formal-series proof above gives the same degree-four difference **−1** after the cubic conditions, with middle row 17 in this ordering. The calculation works in ℚ[P,P⁻¹,Q,Q⁻¹]. Every division uses a nonzero rational times a monomial. Thus the result includes the diagonal P = Q and every other nonzero pair, with no exceptional pivot values.

This excludes formal cancellation through degree four in that embedding. Other embeddings, changes to M,S and isolated finite specializations remain possible. The projected numerical parameters alone do not determine the embeddings.

## Scaled starts

[scaled.py](scaled.py) absorbs the outer t and t² into the first leg of each middle and tail product. It evaluates the 47 integer products at t = ±2 and counts entries differing from 4T. Both signs give the same counts.

| Start | mod 8 | mod 16 | mod 32 |
|---|---:|---:|---:|
| Reduced | 0 | 24 | 117 |
| Cubic-clearing example | 0 | 0 | 132 |

For even m a change x → x + mH adds m J(x,H) modulo 2m. At (2,11,4) the reduced start has error 8 modulo 16 and every partial derivative is even. The fixed cubic coefficient +1 forces the same obstruction for **every integral W,D** satisfying the degree-two equation with these X,Y,M,S. For the cubic-clearing example the difference at (2,8,13) and (1,4,13) is 16 modulo 32 and both derivatives vanish modulo two. In each check fewer than two initial legs per product are odd at the tested coordinate, even before assigning the outer powers. The obstruction therefore survives every placement of those powers. A scaled search must revisit lower bits to advance these starts.

## Compatible first-order directions

[first.py](first.py) keeps the consistency equations dropped in the obstruction proof. Eliminating W,D for the 114 first-order coordinates leaves 36 tensor entries spanning **24 linearly independent homogeneous quadratics** with 110 distinct monomials. This counts polynomials, without assuming the equations cut the dimension by 24.

Join two coordinates whenever their product occurs. Setting 15 coordinates to zero covers every edge. The script exhibits 15 disjoint edges, so no smaller set of coordinates suffices in this basis. The surviving 99 can vary freely. The pivot solution adds linear and quadratic functions of them to W,D, along with all 786 homogeneous directions. Substitution verifies R₀,R₁,R₂ identically in all **885** variables.

There is more freedom than coordinate deletion alone reveals. Write the 24 equations as A(u)v = 0 with u in the 15 omitted coordinates and v in the other 99. For each row, span the v forms multiplying the entries of u. The rows with one-dimensional spans together contribute at most the dimension of the sum of those spans. Counting each remaining row separately gives an upper bound of 15 on the rank of A(u). A rational sample attains it. The common kernel in u has dimension three. Its basis consists of sums of the normalized directions at zero-based pairs (41,69), (33,72) and (35,75). Adding these to the 99 gives **102 + 786 = 888** independent parameters. The expansion checks every mixed monomial through degree two. These directions preserve the degeneration and leave the higher equations to solve.

The three arbitrary mode maps used for normalization act on 16-dimensional spaces. Compatible changes of basis on the three 4-dimensional matrix indices fix T, so they supply no extra target parameters. With Y fixed, requiring a zero W leg in every leading product forces F(W) = 0, contradicting the finite test above even modulo primes where the test reduces and t is a unit. The unrestricted condition on ΔF(W) is cubic.

## Finite-parameter probe

The [optional numerical search](finite.py) uses NumPy on CPU. From `tools/Rank47` run

```powershell
$env:OPENBLAS_NUM_THREADS = '2'
python Corrections/finite.py
```

The probe starts separately from the original and reduced formulas at each of the 16 values ±1/q above. It minimizes ‖t⁻²P(t) − T‖ using damped least squares with up to 250 iterations. All 262 real parameters are free, including directions that restore degree six. The iterates need not remain integral or ternary. The solver checks its analytic Jacobian against directional differences and weights each cyclic orbit by its multiplicity.

None of the 32 runs reached zero. The smallest observed residual norm was about 0.308814 at t = 1/8 from both starts, using NumPy 2.5.5 and two OpenBLAS threads. Numerical fits cannot exclude solutions elsewhere in the same family.

For the larger searches the solver uses all 4,096 entries and a separate derivative for each leg. The Jacobian check uses three central differences at a nonzero point, cancelling the quadratic and quartic errors. A seed requests independent Gaussian starting coordinates of standard deviation 0.1. These commands reproduce the tested configurations with NumPy 2.5.5.

```powershell
$env:OPENBLAS_NUM_THREADS = '4'
python Corrections/finite.py --independent --seed 47 --iterations 120 --q 8 1 2 3 4 5 6 7
python Corrections/finite.py --first-order --seed 47 --iterations 120 --q 8 1 4
$env:OPENBLAS_NUM_THREADS = '3'
python Corrections/finite.py --first-order --seed 47 --q 8
python Corrections/finite.py --expanded --seed 47 --q 8
```

| Parameters | Runs | Iteration limit | Smallest observed norm | Starting formula and t |
|---:|---:|---:|---:|---|
| 786 | 32 | 120 | 0.318663 | Reduced, −1/8 |
| 885 | 12 | 120 | 0.296262 | Reduced, 1/8 |
| 885 | 4 | 250 | 0.286657 | Reduced, 1/8 |
| 888 | 4 | 250 | 0.299761 | Reduced, 1/8 |

The 888-parameter runs start with the same 885 coordinates and three zeros. The larger family contains the smaller one, even when a local solver ends with a larger residual. The bound q ≤ 8 used fixed Y and ternary W. It gives no exhaustive list for the enlarged family. These local fits have different starts and budgets. None is an exact identity.

## Leading spaces and finite fields

Run these from the repository root. Only the last two Python searches use NumPy. The default field budget uses seed 47 and two sweeps. The nonlinear search takes two samples **per pair mask**. The symmetry search takes two trials per group. Use `--trials`, `--sweeps`, `--prime` and `--seed` to vary it. The explicit output folders below keep the two sets of results separate.

```powershell
python tools/Rank47/Corrections/deform.py
python tools/Rank47/Corrections/deform.py --original
python tools/Rank47/Corrections/deform.py --coupled 128
python tools/Rank47/Corrections/islands.py
python tools/Rank47/Corrections/prime.py --save tmp/Rank47/prime
python tools/Rank47/Corrections/symmetry.py --save tmp/Rank47/groups
dotnet run --project tools/ChecksWalk -- --field tmp/Rank47/prime/p7.json
```

[Leading spaces](deform.py) computes exact action ranks of 721 on T and 528 on X. The 47-dimensional infinitesimal stabilizer of T acts with rank 47 on X. The difference 528 − 47 = 481 counts tangent directions in that quotient. It does not establish 481 independent extra parameters for a finite specialization.

For a shear G in one mode, the script pulls T back through G⁻¹. Projecting two modes modulo their leading spans kills J(X,Y). For an order-one construction with 14 tail products the resulting matrix rank must be at most 14. The three original ranks were all seven. All 210 unit shears changing a leading subspace passed this necessary test. None solved the order-one coefficient equation with the inherited 14 tail products allowed to change one common leg. The order-two scan releases W,D and one common leg of S. It also checks single-mode combinations from the linear kernel, testing invertibility and a change of leading space. There were no solutions in these trials. The joint calculation below removes those single-mode restrictions.

### Coupled leading spaces

[The coupled solver](coupled.py) works in a frame where X stays fixed. Three independent 16 × 16 matrices pull back T. The first two nonconstant equations are

```text
J(X,Y) + F(M)                      = 0
J(X,W) + Q(X,Y) + J(M,D) + F(S)   = (I+L₀) ⊗ (I+L₁) ⊗ (I+L₂) T.
```

The exact Jacobian includes all 1,584 Y entries, 432 M entries, 2,016 W and D entries, 240 S entries and 768 frame entries. To measure motion of a leading space, project each change of an X factor modulo its original 11-dimensional span. The solver quotients these motions by the action of the infinitesimal stabilizer of T, computed on the same projections. For both the original and reduced formula the Jacobian has rank 3,234. Stabilizer motion has dimension 39. No independent motion of these spaces remains in this tangent calculation. This conclusion concerns the chosen frame chart at the two starting points. Changes of the internal configuration of X and other components of the solution set remain open.

The finite test combines tangent directions and uses the initial Jacobian to correct the nonlinear residual. It rejects singular frames, inverts each accepted frame, and expands the result over the rationals. For three changed spaces it also checks that projecting the pulled-back target onto all three five-dimensional quotients gives the sum of the five projected S products. Cycling the contracted indices supplies a separate positive control.

On the reduced point, 128 trials with seed 47 yielded **11 verified three-mode refits** passing the projected-tail check. They came from directions with stabilizer tangent motion. No inequivalence claim follows. The smallest residual support at t = ±1 was 248 entries. That count is for rational specialization. The other trials gave six one-mode and 27 two-mode refits, 41 singular frames, 20 unresolved residuals and 23 iteration limits.

See the [leading-space tangent certificate](../../../docs/theorems/leading-space-tangents.md) for the chart, quotient and minimal replay.

### The 64 pair masks

The [stratum dimension proof](../../../docs/theorems/border-compatibility-strata.md) gives the resulting dimensions including the 786 homogeneous directions.

[The exact block check](first.py) splits off the three common directions. Use 41−69, 33−72 and 35−75 for the three difference coordinates. From low to high bits of the mask, the pairs are

| Group | First bit | Second bit |
|---|---|---|
| 1 | (8,77) | (41−69,99) |
| 2 | (13,71) | (33−72,101) |
| 3 | (14,74) | (35−75,97) |

A set bit requires a nonzero pair. Each group has four equations involving one shared scalar form in v, plus two 2 × 2 matrix equations on the two pairs. Elimination checks 27 independent forms with unit pivots. With b active pairs in g occupied groups the rank of A(u) is 2b+g. The dimension is 3+2b+99−(2b+g) = 102−g, before the 786 W,D kernel directions. The counts at dimensions 102, 101, 100 and 99 are 1, 9, 27 and 27. These are support strata. The kernel in v can depend on the directions of the nonzero pairs.

[Nonlinear specialization](prime.py) samples each mask separately. Use `--families 0 5 63` for a subset. Each seed depends on the prime, mask and trial so a single mask reproduces its full-run draws. Sparse sampling sets the common directions and v to zero and uses a random unit coordinate per active pair. Both variants solve for W,D and replay degrees zero through two. [The cubic projection](anchor.py) then includes Z,E,U and the first derivative of three unrestricted frame changes. It checks the remaining cubic coefficients and includes a positive control on the reduced formula. A nonzero cubic remainder is allowed for finite specialization.

At each nonzero t the solver alternates 256 × 47 mode systems with 16 right hand sides and coordinate voting. It checks consistent solves atomically. Inconsistent solves can propose changes from independent subsystems. Scratch passes can restore missing factor dimensions by adding complementary directions to redundant rows and can perturb dependent paired columns. A nonexact pass must retain all three spans of dimension 16 and all three paired-column ranks of 47. The final point is encoded back into Z,E,U at its chosen t, and the script checks the low orders and the finite specialization. Such an encoding at one t gives no extra cancellation at degree three.

[Symmetric sums](symmetry.py) use permutations of the contracted indices. D₄ uses 5×8 + 4 + 2 + 1, A₄ uses 3×12 + 6 + 3 + 1 + 1 and S₃ × C₂ uses 3×12 + 6 + 3 + 2. The solver constructs the full linear map from all tied variables on one leg to the 4,096 coefficients, removes duplicate equations and attempts exact elimination. It tests all three planted mode recoveries, scores proposals against the full tensor and perturbs tied entries after stalled sweeps. Orbit-leg voting rolls back rank losses. Nonexact leaders must also have 47 distinct products, group closure and matrix rank sums of at least 65 on each leg. Exact identities bypass heuristic rank filters.

### Field controls

The optional [CUDA mode solver](../../../native/field.cu) batches randomized restarts of each inconsistent linear subproblem. Even-numbered restarts use coordinate voting with random order, frozen fraction and occasional perturbations. Odd-numbered restarts first solve a random minor of up to 47 rows and 47 columns by modular Gauss–Jordan elimination. All right-hand sides use the same sampled rows and columns. Wider orbit systems rotate the active columns. Free coefficients start at zero and every update is scored on the whole system, including equations omitted from the minor. The subsequent voting passes can make further strict improvements. [The host](batch.py) replays shortlisted deltas and the searches replay the full tensor. A restart is one proposed mode update. Many share the same starting formula. The CPU solvers work without CUDA. For GPU checks, build `matrix_field.dll` with `dotnet run --file Build.cs` and keep it in `bin`. Run from the repository root with NumPy.

```powershell
python tools/Rank47/Corrections/batch.py
python tools/Rank47/Corrections/prime.py --save tmp/Rank47/field
python tools/Rank47/Corrections/prime.py --sparse --trials 1 --save tmp/Rank47/sparse
python tools/Rank47/Corrections/prime.py --sparse --trials 1 --gpu 512 --save tmp/Rank47/allgpu
python tools/Rank47/Corrections/symmetry.py --trials 4 --sweeps 3 --gpu 1024 --save tmp/Rank47/groups
dotnet run --project tools/ChecksWalk -- --field tmp/Rank47/sparse/p11.json
```

All 64 masks yielded usable starts at each prime. The two unrestricted trials gave 766, 1,280 and 1,536 usable specializations. One sparse trial gave 362, 614 and 744. Each sparse CUDA mode received 512 restarts, for 5,283,840 proposals over the three primes. The orbit experiment used 331,776 proposals. No complete mode solve occurred outside the planted controls.

| Prime | Unrestricted CPU | Sparse CPU | Sparse with CUDA | D₄ | A₄ | S₃ × C₂ |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 112 | 53 | 48 | 416 | 340 | 164 |
| 11 | 120 | 44 | 48 | 372 | 424 | 658 |
| 13 | 109 | 53 | 52 | 432 | 544 | 284 |

The table gives nonzero residual counts. The best was mask 5 over F₁₁ at t = 3. It missed 26 of the 64 required entries and had 18 extra entries. Its residual flattening ranks were 13, 14 and 12. The zero tensor alone misses 64 entries. Earlier unguarded searches reached 46 errors while losing factor dimensions. These scores give no rank bound. GPU proposals changed the search trajectories and did not improve every field.

The replay archive (`Matrix-rank47-field-controls.zip`) contains all 18 leaders, per-mask results and a standalone Python checker. Extract it and run `python -B verify.py`. The C# `--field` checker also reproduced all 18 scores and rank diagnostics. Only a zero residual enters field lifting, both directly and after a compatible basis change. Rational reconstruction requires exact verification.
