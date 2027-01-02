# Product retention bounds for the 46-product Split parent over $\mathbb{F}_ {11}$

Fix the `FeasibleBest` array in the `orbit/Split` lane with `Rank = 46` and `P = 11` in [the nonlinear controls](../../fixtures/checks/nonlinear-controls.json), using zero-based products and coordinates in the saved frame. Remove products 22, 29, 40 and 41. Call the other 42 products the core.

**Theorem.** Any exact decomposition of $T_4$ over $\mathbb{F}_ {11}$ retaining at least 36 of those 42 core products has at least 48 products. In particular, even with one extra slot, every exact repair of this parent at rank 46 or 47 must give up at least seven core products.

At length 46 the [nine-donor corollary](#corollary-for-nine-donors-at-rank-46) requires changing at least ten core products. Both bounds allow all four local products to change freely.

The retained products are fixed as rank-one tensors, up to permutation and factor rescalings preserving their outer products. All replacement factors are arbitrary. This is an ordinary tensor rank bound conditional on retaining part of one finite-field parent. It gives no unrestricted rank bound for $T_4$, no border rank bound and no restriction on intermediate improvements in residual weight.

## Reduction to six donors

The factors live in three copies $X,Y,Z$ of $\mathbb{F}_ {11}^{16}$. Let $X_0,Y_0,Z_0$ be the coordinate spans on the following submatrices of $4\times 4$ matrices.

| Mode | Row-major coordinates |
|---|---|
| $X_0$ | 5, 7, 13, 15 |
| $Y_0$ | 4, 6, 12, 14 |
| $Z_0$ | 1, 3, 9, 11 |

The corresponding row and column pairs are $I=J=\{1,3\}$ and $K=\{0,2\}$ in the cyclic order $I\times J$, $J\times K$, $K\times I$. Write $M$ for $T_4$ restricted to this block and extended by zero. It is the $2\times2$ multiplication tensor, of rank seven by the [lower bound of Winograd](https://doi.org/10.1016/0024-3795(71)90009-7) and the [construction of Strassen](../known-bounds-and-foundations.md).

The [standalone verifier](../../tools/Rank47/SplitCoreCheck.cs) checks all 4,096 entries of $T_4-\sum_{t\in C}D_t=M$, with $C$ the core and $D_t=x_t\otimes y_t\otimes z_t$. Each core term touches at most one local factor space, meaning at most one of its three ordinary coordinate restrictions is nonzero. In each paired mode the parent’s 46 columns are independent.

Choose any six donors $S\subset C$. Retaining the other 36 products leaves the exact tensor

$$
Q_S=M+\sum_{t\in S}D_t.
$$

We prove $\mathrm{rank}\,Q_S\ge12$ for every $S$. This suffices because we can select any 36 retained products. More generally, if $|F|=d\le6$, extend $F$ to a six-set $S$. Subadditivity gives $\mathrm{rank}\, Q_F\ge12-(6-d)=6+d$. In particular the 42 five-sets with all three projected ranks at most three require at least 11 products.

## Projection and contraction

We can work in each local space plus the span of the donor vectors on that leg. A retraction onto that sum fixes $Q_S$ and cannot increase the number of terms. A bar denotes a vector modulo its local space. Put $r_X=\dim\mathrm{span}\{\bar x_t:t\in S\}$, and similarly on the other two legs. By independence of the paired columns, the $X$ unfolding after quotienting out $X_0$ has rank $r_X$. Thus in any replacement after the restriction to these local-plus-donor spaces

$$
Q_S=\sum_i a_i\otimes b_i\otimes c_i
$$

the $\bar a_i$ span an $r_X$-dimensional space, and likewise in the other modes. If vectors are independent modulo a local space, a linear retraction onto that space can kill all of them. Adjoin the vectors to a basis of the local space, extend to a basis and map the additional basis vectors to zero.

If $r_X\ge5$, choose five independent projected factors $\bar a_i$ and kill the corresponding five replacement factors by such an $X$ retraction. Use ordinary coordinate projections in $Y,Z$. These two projections together kill every original donor, so the surviving tensor is $M$. At least seven terms survive and the replacement has at least 12 terms. Apply the same reasoning in the other modes.

For the remaining cases, an $X$ slice means contraction against a functional vanishing on $X_0$, leaving a matrix on the **full** $Y,Z$ spaces. The slice is a linear combination of the original donor pairs. In a replacement it is

$$
\sum_i u_i b_i\otimes c_i,\qquad u_i=\lambda(\bar a_i).
$$

The rows $u$ form a space $U$ of dimension $r_X$ and the map to slices is injective, since the quotient unfolding has rank $r_X$. We count nonzero rows and slices up to nonzero scalar. A nonzero row with only one nonzero entry gives a rank-one slice. Also, deleting a set of indices reduces the span of the remaining $\bar a_i$ exactly when some nonzero row is supported on the deleted set.

## Exhaustion

The verifier grows subsets in increasing order. Each extension appends at most one pivot row to each projected basis. When a rank reaches five, every completion is excluded by the preceding projection argument. The verifier counts all completions by a binomial coefficient. The enumeration covers $\binom{42}{6}=5{,}245{,}786$ six-sets.

| Number | Verified condition |
|---:|---|
| 5,244,225 | Some projected rank is at least five. |
| 7 | The three ranks are all three. These seven teams partition the core. |
| 1,512 | Five members of one team and an outsider, with ranks $4,4,4$. |
| 42 | At most one member of each team, with ranks $4,4,4$ and a common untouched leg. |

The verifier finds all 42 five-sets with ranks at most three and checks that each is contained in one of the seven teams. Each has ranks $3,3,3$. The following arguments cover the last three rows.

## The seven teams

For each of the seven teams there is just one donor $t$ touching $Z_0$. Its vector $y_t$ is nonzero modulo $Y_0$. Let $\beta_i$ be the class of $b_i$ modulo $Y_0+\langle y_t\rangle$. Keep the other two legs at full dimension when calculating each single-leg quotient. The verifier computes the following data for each team.

1. The tensor after taking this $Y$ quotient has $Y$ unfolding rank two and $X$ unfolding rank four. Thus the $\beta_i$ span dimension two and at least four indices have $\beta_i\ne0$.
2. The $X$ slice space has dimension three. Among its $11^2+11+1=133$ projective slices, 23 have rank two and 110 have rank four.

We claim that some two indices with independent $\beta$ can be deleted while leaving a spanning set of $\bar a_i$. Suppose otherwise. Make a graph with vertices all indices having $\beta_i\ne0$ and edges all independent pairs. It is connected, since the nonzero vectors span two dimensions and vectors from different lines are adjacent.

Each edge supports a nonzero row of $U$ by the assumed loss of span. It must be nonzero at both endpoints, since there are no rank-one slices. Rows for edges of a spanning tree are independent, as one sees by removing leaves. There are at least four vertices, but $\dim U=3$, so there are exactly four vertices. The three tree rows span $U$ and every row vanishes off those four indices.

A rank-four slice then forces the four $b_i$ and the four $c_i$ at the vertices to be independent in their respective spaces. Thus the rank of each slice is precisely the support size of its row. Take two adjacent tree edges and add nonzero multiples of their rows, avoiding cancellation at their shared endpoint. This is possible over $\mathbb{F}_ {11}$ and produces a row of weight three, contradicting the absence of rank-three slices.

Choose the two indices in the claim. Their $b_i$ are independent modulo $Y_0+\langle y_t\rangle$, hence these two vectors together with $y_t$ are independent modulo $Y_0$. Retract $Y$ to kill all three. Among the remaining replacement indices choose three independent $\bar a_i$ and retract $X$ to kill those factors. Ordinary $Z$ projection kills all original donors except $t$, and the $Y$ retraction kills $t$. Five distinct replacement terms disappear, leaving $M$. This proves the bound 12.

## Five team members and an outsider

Let $F$ consist of the five team members. The bound for a whole team and subadditivity imply $\mathrm{rank}\, Q_F\ge11$. On each leg the outsider increases projected rank from three to four. Retract $Y$ onto $Y_0$ plus the five $Y$ vectors, killing the outsider. Also retract $X$ onto $X_0$ plus the five $X$ vectors, killing a replacement factor outside this span. Such a factor exists because the projected $X$ rank of $Q_S$ is four. The combined maps fix $Q_F$, kill the original outsider and remove at least one replacement term. Consequently $\mathrm{rank}\, Q_S\ge12$.

## Six distinct teams

Cyclically rename the modes so that no donor touches $Z_0$. The verifier uses the first such choice in the original $X,Y,Z$ order. For the resulting $X$ quotient it checks all $11^3+11^2+11+1=1{,}464$ projective slices in each case. Of the 42 sets, 36 have one rank-one slice and six have none.

Deleting a single index can therefore reduce the span of $\bar a_i$ for at most one index. Distinct such indices would give distinct projective rank-one slices by injectivity. Since the projected $Y$ rank is four, select a replacement with $\bar b_i\ne0$ whose deletion preserves the projected $X$ rank. Kill it by a $Y$ retraction, then kill four other replacement terms using independent $\bar a_i$. Ordinary $Z$ projection kills every original donor. The surviving tensor is $M$, again requiring seven terms.

## Corollary for seven donors at rank 46

**Corollary.** Any exact decomposition of $T_4$ over $\mathbb{F}_ {11}$ retaining at least 35 of the same 42 core products has at least 47 products. Thus a repair at rank 46 must give up at least eight core products.

Fix 35 core products and let $S$ be the seven remaining donors. A rank-46 repair has at most 11 products available for $Q_S$. If any projected rank is at least five, the same single-leg retraction as above kills five replacement products while preserving $M$ after projection on the other two legs. Hence it suffices to consider the seven-element sets whose three projected ranks are at most four.

Every six-element subset of such a set must belong to the 1,561 sets passing the earlier test at four. To enumerate the candidates once each, the verifier extends each passing six-element set by a core index larger than its maximum, checks membership of the other six subsets, and verifies the three projected ranks directly. All 258 candidates have projected ranks $4,4,4$.

* In 252 cases, $S$ contains a whole six-product team $G$. The extra donor increases the projected $X$ rank from three to four. Retract $X$ onto the sum of $X_0$ and the span of the team's $X$ vectors, killing the extra donor. The result is $Q_G$, which the theorem's seven-team argument proves has rank at least 12. Therefore $Q_S$ has rank at least 12.
* Each of the other six sets meets every team once. Choose a common untouched leg as $Z$ as in the six-team transversal argument. The verifier checks that the projective $X$ slices have rank two in 144 cases and rank four in 1,320 cases. No one index can lower the projected $X$ rank on deletion. Kill one replacement with nonzero projected $Y$ factor and four others with independent projected $X$ factors. The ordinary $Z$ projection kills every original donor, leaving $M$. Hence $Q_S$ has rank at least 12.

In either case the 35 fixed products and at least 12 replacements require at least 47 products. The bound leaves open whether a rank-47 repair with seven donors exists.

## Corollary for eight donors at rank 46

**Corollary.** Any exact decomposition of $T_4$ over $\mathbb{F}_ {11}$ retaining at least 34 of the same 42 core products has at least 47 products. A repair at rank 46 must change at least nine core products.

Fix 34 core products and let $S$ be the other eight donors. If some projected rank is at least six, retract that leg to remove six replacement products and project the other two legs onto the block. The resulting tensor $M$ requires seven products, so $\mathrm{rank}\,Q_S\ge13$.

The verifier covers all $\binom{42}{8}=118{,}030{,}185$ sets by the same increasing-order enumeration, counting every completion of a partial set once a projected rank reaches six. Just 4,620 sets have all three ranks at most five. Among them 210 have one donor whose deletion lowers at least two projected ranks, and 4,410 have two such donors.

Choose such a donor $t$, write $F=S\setminus\{t\}$ and call two affected modes $X,Y$. Before either retraction, choose a replacement factor outside $Y_0+\mathrm{span}\{y_j:j\in F\}$. Such a factor exists since the projected $Y$ unfolding of $Q_S$ has greater rank than that of $Q_F$. Retract $Y$ onto this subspace while killing that replacement factor. Retract $X$ onto $X_0+\mathrm{span}\{x_j:j\in F\}$ while killing $x_t$. Together these maps fix $Q_F$, remove the original donor $t$ and remove at least one replacement term. The seven-donor result gives $\mathrm{rank}\,Q_S\ge1+\mathrm{rank}\,Q_F\ge13$. With the 34 retained products this requires at least 47 products.

The same argument gives a necessary condition for a length-46 repair with nine donors. If deleting one donor lowers projected rank on two legs, the two retractions leave an eight-donor tensor of rank at least 13 and kill at least one replacement. This requires at least 14 replacements, exceeding the 13 available.

## Corollary for nine donors at rank 46

**Corollary.** Any exact decomposition of $T_4$ over $\mathbb{F}_ {11}$ retaining at least 33 of the same 42 core products has at least 47 products. Every exact repair of this parent at rank 46 must change at least ten core products.

Fix 33 core products and let $S \subset C$ be the nine remaining donors. An exact repair at rank 46 has at most $4 + 9 = 13$ products available for $Q_S = M + \sum_{t \in S} D_t$.

1. **Projected rank at least seven.** If some mode unfolding modulo its local 4-dimensional block space has rank at least seven, single-leg retraction onto that local space kills seven replacement terms while ordinary coordinate projections onto the block on the other two modes leave $M$, giving $\mathrm{rank}(Q_S) \ge 7 + 7 = 14$. Across all $\binom{42}{9} = 445{,}891{,}810$ nine-donor subsets, the verifier prunes $445{,}799{,}065$ sets by this bound, leaving $92{,}745$ nine-sets with all three projected off-block ranks at most six.
2. **Two-leg deletion retraction to eight donors.** Among those $92{,}745$ nine-sets, $82{,}780$ contain at least one donor $t \in S$ whose deletion lowers projected off-block rank on two or more modes. As noted above, the two-leg retraction onto $S \setminus \lbrace t \rbrace$ kills $t$ and at least one replacement product while fixing $Q_{S \setminus \lbrace t \rbrace}$, so the eight-donor corollary implies $\mathrm{rank}(Q_S) \ge 1 + \mathrm{rank}(Q_{S \setminus \lbrace t \rbrace}) \ge 14$.
3. **Koszul exterior flattenings on the $9{,}965$ drop-free nine-sets (and directly on all $3{,}780$ two-team $5 + 4$ windows).** Among the $3{,}780$ two-team $5 + 4$ nine-sets, $1{,}008$ fail the drop-free condition (and so are already covered by Step 2), while the remaining $2{,}772$ form part of the $9{,}965$ drop-free nine-sets. For each drop-free nine-set (and directly for every $5 + 4$ nine-set), let $C_S \in \mathbb{F}_ {11}^{d_0 \times d_1 \times d_2}$ be the concise Tucker core of $Q_S$, with $d_a \le 4 + 6 = 10$. For any $m = 2q + 1 \le d_a$ and any linear map $\Pi : \mathbb{F}_ {11}^{d_a} \to W = \mathbb{F}_ {11}^m$, the [Koszul exterior flattening](exact-flat-redecomposition-by-kruskal-pencils.md)

$$
K_q^{(a)}(\Pi(C_S)) : \Lambda^q W \otimes (\mathbb{F}_ {11}^{d_c})^{\ast} \to \Lambda^{q+1} W \otimes \mathbb{F}_ {11}^{d_b}
$$

maps every rank-one tensor $w \otimes u \otimes v$ with $u \in \mathbb{F}_ {11}^{d_b}$ and $v \in \mathbb{F}_ {11}^{d_c}$ to $(w \wedge -) \otimes (u \otimes v^{\mathsf{T}})$ of matrix rank at most $\binom{2q}{q}$. By subadditivity, $\mathrm{rank}(Q_S) \le 13$ forces $\mathrm{rank}(K_q^{(a)}(\Pi(C_S))) \le \binom{2q}{q} \cdot 13$, namely $26$ at $(m, q) = (3, 1)$ and $78$ at $(m, q) = (5, 2)$. Using the explicit deterministic Vandermonde projection matrices $\Pi = [I_m \mid V_{\mathrm{shift}}]$ with $(V_{\mathrm{shift}})_ {s, r - m} \equiv (1 + ((s + \mathrm{shift}) \bmod 10))^{r - m + 1} \pmod{11}$ for $\mathrm{shift} \in \lbrace 0, 1, 2 \rbrace$:

| Nine-donor family | Tested sets | Drop-reducible | Drop-free | $m = 3$ $(\mathrm{rk} > 26)$ | $m = 5$ $(\mathrm{rk} > 78)$ | Surviving at $k = 13$ |
|---|---:|---:|---:|---:|---:|---:|
| All two-team $5 + 4$ sets (Vandermonde basis) | 3,780 | 1,008 | 2,772 | 3,763 | 17 | 0 |
| All two-team $5 + 4$ sets (`LiveSat` seed-0 screen) | 3,780 | 1,008 | 2,772 | 3,670 | 110 | 0 |
| All drop-free nine-sets across $\binom{42}{9}$ (Vandermonde basis) | 9,965 | 0 | 9,965 | 9,943 | 22 | 0 |

Every nine-element subset $S \subset C$ therefore satisfies $\mathrm{rank}(Q_S) \ge 14$, so $33$ retained core products plus $Q_S$ require at least $33 + 14 = 47$ products. By the same two-leg deletion retraction from ten donors to nine, any ten-donor subset $S \subset C$ containing a donor $t \in S$ whose deletion lowers projected off-block rank on at least two modes satisfies $\mathrm{rank}(Q_S) \ge 1 + \mathrm{rank}(Q_{S \setminus \lbrace t \rbrace}) \ge 15$, excluding a width-14 replacement on that subset as well. This exclusion applies specifically to exact rank-46 decompositions retaining fixed core products of this $\mathbb{F}_ {11}$ `orbit/Split` parent. Wider two-team windows of 10 to 12 donors (14 to 16 total slots) still retain concise Tucker cores of size at most $10 \times 10 \times 10$; under the same Vandermonde $m \in \lbrace 3, 5 \rbrace$ exterior-rank bounds, $441$ of $756$ two-team $5 + 5$ sets and $318$ of $630$ two-team $6 + 4$ sets survive at width $14$ (315 and 312 fail, respectively; among the Vandermonde-surviving width-14 sets, $66$ of the $318$ two-team $6 + 4$ sets and $0$ of the $441$ two-team $5 + 5$ sets fail the two-leg deletion check, leaving $252$ surviving $6 + 4$ sets), while all $252$ two-team $6 + 5$ sets at width $15$ and all $21$ two-team $6 + 6$ sets at width $16$ survive those bounds.

## Verification

From the repository root, run the standalone .NET 11 verifier against the tracked fixture.

```sh
dotnet run --file tools/Rank47/SplitCoreCheck.cs
```

To check a campaign checkpoint directly, append `-- path/to/checkpoint.json`. The verifier recomputes the hypotheses from the selected parent. All row operations are exact modulo 11. The computation checks the finite input data used in the proof, while the argument about arbitrary replacement factors is independent of the search implementation.
