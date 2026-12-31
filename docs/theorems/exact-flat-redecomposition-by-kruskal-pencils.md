# Exact re-decomposition of a drop set: repair is a rank question, settled by a spectral pencil

This document states and proves the results behind `RankGpu.LiveState.DecideExactFlat` in [`src/LivePrime/ExactFlat.cs`](../../src/LivePrime/ExactFlat.cs) and [`src/LivePrime/ExactFlatCompound.cs`](../../src/LivePrime/ExactFlatCompound.cs), which settle the drop sets that survive the replacement-bound screens of [`ReplacementBounds.cs`](../../src/LivePrime/ReplacementBounds.cs) and the joint repair windows of [`Preparation.cs`](../../src/LiveJoint/Preparation.cs): a drop set is rebuilt into an exact endpoint, proven to admit no repair, or left undecided.

---

## 1. Repair is a rank question

Let $\mathbb{F}$ be a field, $T \in \mathbb{F}^{n \times n \times n}$ the target (with $n = 16$ and $T = T_4$), $x = (u_t, v_t, w_t)_ {t < N}$ a candidate of $N$ products with residual $R = T - \sum_{t} u_t \otimes v_t \otimes w_t$, and $S \subset \{0, \dots, N-1\}$ a drop set of size $k$. Put

$$
G_S \;=\; R + \sum_{t \in S} u_t \otimes v_t \otimes w_t \;=\; T - \sum_{t \notin S} u_t \otimes v_t \otimes w_t .
$$

**Proposition 1 (repair iff rank).** There exist $k$ rank-one tensors with

$$
T \;=\; \sum_{t \notin S} u_t \otimes v_t \otimes w_t \;+\; \sum_{s < k} x_s \otimes y_s \otimes z_s
$$

if and only if $\mathrm{rk}(G_S) \le k$.

*Proof.* Both statements are $G_S = \sum_{s<k} x_s \otimes y_s \otimes z_s$. $\blacksquare$

So replacing the products of $S$ is the tensor rank of one $16 \times 16 \times 16$ tensor, and that tensor arrives with a decomposition into $k + \|R\|_ 0$ terms: the dropped products and the residual entries.

---

## 2. The regime with two full mode spans

Write $\mathrm{rk}_ a(G)$ for the rank of the mode $a$ unfolding of $G$, an $n \times n^2$ matrix with rows indexed by the coordinate of mode $a$, and $k^{\ast} = \max_a \mathrm{rk}_ a(G_S)$.

**Theorem 1 (decision and construction by a spectral pencil).** Suppose $\mathrm{rk}(G_S) = k^{\ast}$, that two modes, say $1$ and $2$, have $\mathrm{rk}_ 1(G_S) = \mathrm{rk}_ 2(G_S) = k^{\ast}$, and let $G_S = \sum_{r < k^{\ast}} \alpha_r \otimes \beta_r \otimes \gamma_r$ be a decomposition.

1. **(Bases and blocks.)** $\beta_1, \dots, \beta_{k^{\ast}}$ is a basis of the mode-1 span of $G_S$ and $\gamma_1, \dots, \gamma_{k^{\ast}}$ a basis of its mode-2 span. Grouping the terms by the direction of their mode-0 leg gives

$$
G_S \;=\; \sum_{[\alpha]} \alpha \otimes H_{[\alpha]} ,
$$

with $\mathrm{rk}\, H_{[\alpha]}$ equal to the number of terms of the group, and this decomposition into direction blocks is unique. The rank-one terms are unique, up to permuting them and rescaling them by triples with product $1$, if no two $\alpha_r$ are proportional; inside a group of several terms every factorization of $H_{[\alpha]}$ gives its terms.

2. **(Core.)** Let $U_a$ be the mode $a$ span. In the reduced row basis of $U_a$ a vector of $U_a$ has as coordinates its entries at the pivot columns $\pi^a_1, \dots, \pi^a_{\dim U_a}$. Hence the core $G$ with $G[i, j, l] = G_S[\pi^0_i, \pi^1_j, \pi^2_l]$ is $G = \sum_r \alpha_r \otimes \beta_r \otimes \gamma_r$ with every leg written in the coordinates of its mode, and $\mathrm{rk}(G) = \mathrm{rk}(G_S)$.

3. **(Pencil.)** For $v \in \mathbb{F}^{\dim U_0}$ let $\mathcal{T}(v) = \sum_i v_i\, G[i, \cdot, :]$, a $k^{\ast} \times k^{\ast}$ matrix. If $\mathcal{T}(x)$ is invertible, then for every $y$,

$$
\mathcal{M}(y) \;=\; \mathcal{T}(y)\,\mathcal{T}(x)^{-1} \;=\; B \,\mathrm{diag}\!\left(\frac{y \cdot \alpha_r}{x \cdot \alpha_r}\right) B^{-1}, \qquad B = [\,\beta_1 \ \cdots\ \beta_{k^{\ast}}\,].
$$

4. **(Decision.)** For every $x$ with $\mathcal{T}(x)$ invertible and every $y$, the pencil $\mathcal{M}(y)$ is diagonalizable over $\mathbb{F}$ with eigenvalues $\lambda_r = (y \cdot \alpha_r)\,/\,(x \cdot \alpha_r)$, its spectral projectors $\Pi_\lambda$ sum to $I$, and the block $\Pi_\lambda \times_1 G$ is the sum of the terms with eigenvalue $\lambda$. Such a block has $t_\lambda = \dim \ker(\mathcal{M}(y) - \lambda I)$ terms, it is one mode-0 direction times a matrix of rank $t_\lambda$ when its terms share a direction, and it is an instance of the same form with $t_\lambda$ terms otherwise. For $y = e_i$ the eigenvalue of a term is coordinate $i$ of its normalized leg $(x \cdot \alpha_r)^{-1} \alpha_r$. So once $\mathcal{T}(x)$ has full rank, any failure of the construction proves $\mathrm{rk}(G_S) > k^{\ast}$: a pencil that is not diagonalizable over $\mathbb{F}$, a block of another shape, no $y$ separating terms that share no single direction, or products that do not reproduce $G_S$.

5. **(Construction.)** Otherwise the products read off from the blocks form a decomposition of $G_S$ into $k^{\ast}$ terms. A block with one direction $\alpha$ equals $\alpha \otimes H_{[\alpha]}$, and every rank factorization $H_{[\alpha]} = \sum_{s < t} x_s y_s^{\mathsf{T}}$ gives its $t$ products. A block of $t_\lambda < k^{\ast}$ terms in several directions, written in the reduced basis of its mode-1 span, is an instance of the same form with $t_\lambda$ terms.

*Proof.*

**(1)** Let $A = [\alpha_r]$, $B = [\beta_r]$ and $C = [\gamma_r]$, each with $k^{\ast}$ columns. Minimality of the decomposition makes the paired matrices $A \odot C$, $B \odot C$ and $A \odot B$ full rank: if $\sum_r \lambda_r\, \alpha_r \otimes \gamma_r = 0$ with $\lambda_{r_0} \ne 0$, then

$$
G_S = \sum_r \beta_r \otimes (\alpha_r \otimes \gamma_r) = \sum_{r \ne r_0} \bigl(\beta_r - \lambda_{r_0}^{-1} \lambda_r\, \beta_{r_0}\bigr) \otimes (\alpha_r \otimes \gamma_r),
$$

a decomposition with $k^{\ast} - 1$ terms. The mode-1 unfolding is $B\,(A \odot C)^{\mathsf{T}}$, so $\mathrm{rk}_ 1(G_S) = \mathrm{rk}\, B = k^{\ast}$: the $k^{\ast}$ vectors $\beta_r$ are independent in a space of dimension $k^{\ast}$, a basis; likewise the $\gamma_r$. For the blocks, (3) holds for every decomposition under the hypotheses, and the invertibility of $\mathcal{T}(x)$ depends on $G_S$ and $x$ alone. For such $x$ and for every $y$, the tensor $\Pi_\lambda \times_1 G$ depends on $G_S$ alone and is, by (3), a sum of the terms of one decomposition whose normalized legs take the value $\lambda$ at $y$, and equally a sum of such terms of a second decomposition. Two terms are separated by some $y$ unless their normalized legs coincide, that is, unless their mode-0 legs are proportional. The blocks of the finest common refinement are therefore the direction groups of both decompositions, so the groups coincide and so do their matrices. When no two $\alpha_r$ are proportional, Kruskal's theorem gives uniqueness of the rank-one terms, because $k_A + k_B + k_C \ge 2 k^{\ast} + 2$ holds with $k_B = k_C = k^{\ast}$ and $k_A \ge 2$ there. When two of them are proportional, their group has a matrix of rank at least two, with more than one factorization.

**(2)** The mode $a$ unfolding is $\sum_r a_r\, (b_r \otimes c_r)^{\mathsf{T}}$ for the legs $a_r, b_r, c_r$ of mode $a$ and the other two modes, and its column space is $U_a$ because the vectors $b_r \otimes c_r$ are independent. Row-reducing its transpose gives a basis $e_1, \dots, e_d$ of $U_a$ with $e_s[\pi_{s'}] = \delta_{s s'}$ at the pivot columns, so for $v = \sum_s c_s e_s$ in $U_a$ the coordinates are $c_s = v[\pi_s]$. The core is $G_S$ with each leg replaced by its coordinates, which is the stated decomposition; its lift by the bases is $G_S$, so the ranks agree.

**(3)** With the coordinates of (2), $\mathcal{T}(v) = \sum_r (v \cdot \alpha_r)\, \beta_r \gamma_r^{\mathsf{T}} = B \,\mathrm{diag}(v \cdot \alpha)\, C^{\mathsf{T}}$. By (1), $B$ is invertible and $C$ has full column rank, so $\mathcal{T}(x)$ is invertible exactly when $x \cdot \alpha_r \ne 0$ for all $r$; then $\mathrm{diag}(x \cdot \alpha)\, C^{\mathsf{T}} = B^{-1} \mathcal{T}(x)$, and substituting into $\mathcal{T}(y)\,\mathcal{T}(x)^{-1}$ gives the displayed identity.

**(4)** A matrix of the form $B \,\mathrm{diag}(\cdot)\, B^{-1}$ is diagonalizable with the stated eigenvalues, its eigenspace for $\lambda$ is spanned by the $\beta_r$ with $\lambda_r = \lambda$, and the spectral projector $\Pi_\lambda = \prod_{\mu \ne \lambda} (\mathcal{M} - \mu I)\,/\,(\lambda - \mu)$ fixes exactly those $\beta_r$ and kills the others; applying it to mode 1 of $G$ gives their sum. The projectors sum to $I$ on every $\beta_r$. In a block the mode-1 and mode-2 legs are independent, being subsets of bases, so the block has rank $t_\lambda$ and satisfies the hypotheses with $t_\lambda$ terms; when its mode-0 legs are proportional the block is $\alpha \otimes H_{[\alpha]}$ with $\mathrm{rk}\, H_{[\alpha]} = t_\lambda$. For $y = e_i$ the eigenvalue $\lambda_r$ is coordinate $i$ of $(x \cdot \alpha_r)^{-1} \alpha_r$. Under $\mathrm{rk}(G_S) = k^{\ast}$ none of the listed failures can occur: terms that share no single direction have normalized legs that differ in some coordinate, and $y = e_i$ for that coordinate separates them. Each failure therefore forces $\mathrm{rk}(G_S) > k^{\ast}$.

**(5)** A rank factorization of $H_{[\alpha]}$ gives $t$ products summing to $\alpha \otimes H_{[\alpha]}$. For a block of $t_\lambda < k^{\ast}$ terms in several directions, its mode-1 span has dimension $t_\lambda$ and the $\beta_r$ of the block are its basis; the coordinate tensor of (2) is $\sum_r \alpha_r \otimes \beta_r' \otimes \gamma_r$ with $\beta_r'$ a basis, so the hypotheses hold with $t_\lambda$ terms, with $\mathcal{T}(x)^{-1}$ replaced by any right inverse of $\mathcal{T}(x)$, which exists when $x \cdot \alpha_r \ne 0$ for all $r$ of the block. Each recursive block is strictly smaller, so the recursion terminates. $\blacksquare$

**Corollary 1 (what the solver returns for a drop set of size $k$).** If $k^{\ast} > k$ the set is dead, by Proposition 1. If $k^{\ast} \le k$ and two modes have dimension $k^{\ast}$, the solver returns a repair, checked by its residual, when a run with a contraction of full rank finds a decomposition into $k^{\ast}$ terms whose products lie in $\mathbb{F}$. A failed run with a contraction of full rank returns *dead* when $k^{\ast} = k$, and *undecided* when $k^{\ast} < k$, since the tensor may then still have rank $k^{\ast} + 1, \dots, k$ with dependent legs. The solver also returns *undecided* when it finds no contraction of full rank, and when fewer than two modes reach $k^{\ast}$. A repair may use fewer than $k$ products.

Over a small field the last case is common, and it is resolved by computing the same blocks over a larger field.

**Lemma 1 (a form of small degree does not vanish everywhere).** Let $\mathbb{F}$ have $q$ elements, let $d \ge 1$ and let $1 \le D \le q$. A homogeneous form of degree $D$ in $d$ variables that vanishes at every point of $\mathbb{F}^ d$ is zero, whereas for $d \ge 2$ some form of degree $q + 1$ vanishes at every point of $\mathbb{F}^ d$. A nonzero form of degree $D$ is zero at a uniformly drawn point of $\mathbb{F}^ d$ with probability at most $D / q$.

*Proof.* We argue by induction on $d \ge 1$. For $d = 1$, $F(x_1) = a\, x_1^D$ vanishes at $x_1 = 1$, so $a = 0$. For $d \ge 2$, write $F(x_1, \dots, x_d) = \sum_{j=0}^{D} F_j(x_1, \dots, x_{d-1})\, x_d^{D - j}$, where each $F_j$ is homogeneous of degree $j$. Evaluating at $(0, \dots, 0, 1)$ gives $F_0 = 0$, so for every fixed $a \in \mathbb{F}^{d-1}$ the univariate polynomial $t \mapsto F(a, t) = \sum_{j=1}^{D} F_j(a)\, t^{D - j}$ has degree at most $D - 1 \le q - 1$ and vanishes at all $q$ elements of $\mathbb{F}$; hence $F_j(a) = 0$ for all $a \in \mathbb{F}^{d-1}$ and $1 \le j \le D$, and the induction hypothesis gives $F_j = 0$. For the second statement, let $U \subset \mathbb{F}^ d$ be a subspace of codimension two: every point off $U$ lies on one of the $q + 1$ hyperplanes through $U$, and the product of their defining linear forms is a nonzero form of degree $q + 1$ vanishing on $\mathbb{F}^ d$. The probability bound is the Schwartz–Zippel lemma. $\blacksquare$

**Proposition 2 (passing to an extension).** Let $\mathbb{F}$ be a finite field, $E$ an extension of $\mathbb{F}$, and $G \in \mathbb{F}^{d_0 \times t \times t}$ with $d_0 \ge 2$ and mode-1 and mode-2 spans of dimension $t$.

1. $\mathrm{rk}(G) \ge \mathrm{rk}_ E(G)$, the rank over $E$.
2. If $G = \sum_{r < t} \alpha_r \otimes \beta_r \otimes \gamma_r$ over $E$, then $\mathrm{rk}(G) = t$ if every $\alpha_r$ is proportional to a vector of $\mathbb{F}^{d_0}$, and $\mathrm{rk}(G) > t$ otherwise.
3. Let $x$ be such that $\mathcal{T}(x)$ is invertible. Every block $\Pi_\lambda \times_1 G$ of Theorem 1(4) is a sum of direction blocks; if every direction is proportional to a vector of $\mathbb{F}^{d_0}$, all blocks are tensors of $\mathbb{F}$ and the products of Theorem 1(5) lie in $\mathbb{F}$.

*Proof.* (1) A decomposition over $\mathbb{F}$ is a decomposition over $E$. (2) A decomposition over $\mathbb{F}$ into $t$ terms is one over $E$, and by Theorem 1(1) it has the same direction blocks as the given one, hence the same directions; this is the second statement. For the first, group the terms by direction, scaling each mode-0 leg into $\mathbb{F}^{d_0}$: $G = \sum_{s} u_s \otimes H_s$ with $u_s \in \mathbb{F}^{d_0}$ and $H_s \in E^{t \times t}$. An automorphism $\sigma$ of $E$ over $\mathbb{F}$ fixes $G$ and the $u_s$, so $\sum_s u_s \otimes \sigma(H_s)$ is a second block decomposition of $G$; by Theorem 1(1) it is the same one, $\sigma(H_s) = H_s$, and the entries of $H_s$ lie in the fixed field $\mathbb{F}$. A rank factorization of $H_s$ over $\mathbb{F}$ gives $\mathrm{rk}\, H_s$ products with all legs in $\mathbb{F}$, $t$ in total. (3) The eigenvalue of a term with mode-0 leg $c\,u$ is $(y \cdot cu)\,/\,(x \cdot cu) = (y \cdot u)\,/\,(x \cdot u)$, independent of $c$, so the terms of one direction share their eigenvalue and every block is a union of direction blocks, the rank of the matrix of a direction being the number of its terms. By the argument of (2) each block is then a tensor of $\mathbb{F}$. The direction read from a rank-one block is scaled to first nonzero entry $1$, so it is a $u_s$, and its matrix is $H_s$ times an element of $\mathbb{F}$. The reduced row basis of a matrix over $\mathbb{F}$ has its entries in $\mathbb{F}$, and so do the coordinates read at its pivot columns; hence the factorization of a rank-one block, and the coordinates of the mode-1 legs of a block of several directions, lie in $\mathbb{F}$. The ratios of the single-term case lie in $\mathbb{F}$ as well. $\blacksquare$

**Proposition 3 (deterministic singularity certificates: shrunk subspaces and bivariate pencils).** Let $f$ be a field and $\mathcal{T}(x) = \sum_{i < d_0} x_i G_i$ with $G_i \in f^{t \times t}$.

1. **(Shrunk subspace.)** If there exists a subspace $F \subseteq f^ t$ of dimension $s$ whose joint image $W = \sum_{i < d_0} G_i F \subseteq f^ t$ has dimension $u < s$ (or the same holds for the transposes $G_i^{\mathsf{T}}$), then for every field extension $\overline{f} \supseteq f$ and every $x \in \overline{f}^{d_0}$, $\mathrm{rk}_ {\overline{f}}(\mathcal{T}(x)) \le t - (s - u) < t$, so $\det \mathcal{T}(x) \equiv 0$.
2. **(Bivariate exhaustion.)** If $d_0 = 1$ and $\mathrm{rk}(G_0) < t$, or if $d_0 = 2$, $|f| \ge t$, and $\mathcal{T}(0, 1)$ together with $\mathcal{T}(1, \alpha)$ for $t$ distinct elements $\alpha \in f$ all have rank below $t$, then $\det \mathcal{T}(x) \equiv 0$.

In either case Theorem 1(3) proves $\mathrm{rk}(G_S) > k^{\ast}$ deterministically (`dead` when $k^{\ast} = k$).

*Proof.* (1) Extend bases of $F$ and $W$ to bases of $f^ t$. In those two bases over $f$, every $G_i$ vanishes on the $(t - u) \times s$ rows outside $W$ and columns inside $F$, so for every $x \in \overline{f}^{d_0}$ the matrix $\mathcal{T}(x)$ maps $F \otimes_ f \overline{f}$ of dimension $s$ into $W \otimes_ f \overline{f}$ of dimension $u$ and has rank at most $u + (t - s) < t$; transposing preserves the determinant. (2) For $d_0 = 1$, $\det(x_0 G_0) = x_0^ t \det G_0 = 0$. For $d_0 = 2$, $F(x_0, x_1) = \det(x_0 G_0 + x_1 G_1) = \sum_{j=0}^{t} c_j x_0^ j x_1^{t - j}$ satisfies $c_0 = F(0, 1) = 0$, so $\alpha \mapsto F(1, \alpha)$ is a polynomial of degree at most $t - 1$ vanishing at $t$ distinct points of $f$, hence identically zero. $\blacksquare$

**Corollary 2 (verdicts with shrunk subspaces and an extension).** Let $E$ be an extension of $\mathbb{F}$ with at least $25$ elements (or $E = \mathbb{F}$ when $|\mathbb{F}| \ge 25$). Whenever Proposition 3 certifies $\det \mathcal{T}(x) \equiv 0$ over $\mathbb{F}$ or $E$, $\mathrm{rk}(G_S) > k^{\ast}$ is proven deterministically: *dead* when $k^{\ast} = k$ and *undecided* when $k^{\ast} < k$. Otherwise, a run over $E$ that finds no contraction of full rank proves nothing on its own: by Lemma 1 the determinant of $\mathcal{T}(x)$ (of degree $k^{\ast} \le 16$) is then identically zero with probability at least $1 - (16 / 25)^{200}$, and the solver reports such a set with $k^{\ast} = k$ as *singular*, a diagnostic verdict kept apart from *dead* and not pruned from the deterministic replacement bound. A run over $E$ with a contraction of full rank that fails proves $\mathrm{rk}_ E(G_S) > k^{\ast}$ by Theorem 1(4), hence $\mathrm{rk}(G_S) > k^{\ast}$ by Proposition 2(1): *dead* when $k^{\ast} = k$ and *undecided* otherwise. A run over $E$ that finds $k^{\ast}$ products returns *live* when they lie in $\mathbb{F}$, and *dead* when $k^{\ast} = k$ and one of them does not, by Proposition 2(2).

**Remark (Wong's second sequence and what is drawn).** Over $\mathbb{F}_ p$ the hyperplanes $x \cdot \alpha_r = 0$ can cover the whole of $\mathbb{F}_ p^{\dim U_0}$: by Lemma 1, $p + 1$ of them suffice in every dimension of at least two, passing through a common subspace of codimension two, and fewer never do. So once $k^{\ast} \ge p + 1$ the determinant of $\mathcal{T}(x)$, a form of degree $k^{\ast}$, can vanish at every point of $\mathbb{F}_ p^{\dim U_0}$ without being zero. When $d_0 \le 2$, the solver evaluates deterministic projective points directly (at most $\min(q, t) + 1$ points over a field of size $q$). When $d_0 \ge 3$ and no full-rank contraction is found in the draws, the solver runs Wong's second sequence from the highest-rank observed contraction $A_0 = \mathcal{T}(x^{(0)})$ of rank $r < t$: starting at $V_0 = \ker A_0$, it iterates $W_{m+1} = \sum_{i < d_0} G_i V_m$ and $V_{m+1} = A_0^{-1}(W_{m+1})$ (and likewise on $(G_i^{\mathsf{T}}, A_0^{\mathsf{T}})$) and certifies Proposition 3(1) as soon as $\dim W_{m+1} < \dim V_m$. Only when neither finds a contraction nor certifies a shrunk subspace over $\mathbb{F}_ p$, and $p < 25$, does the solver repeat over the smallest extension of $\mathbb{F}_ p$ with at least $25$ elements ($\mathbb{F}_ {32}$, $\mathbb{F}_ {27}$, $\mathbb{F}_ {25}$, $\mathbb{F}_ {49}$, $\mathbb{F}_ {121}$, $\mathbb{F}_ {169}$, $\mathbb{F}_ {289}$, $\mathbb{F}_ {361}$ and $\mathbb{F}_ {529}$ for $p = 2, 3, 5, 7, 11, 13, 17, 19$ and $23$). Both runs seed $x$ from the drop set ($64$ draws over $\mathbb{F}_ p$ when an extension exists, $200$ over the field of size $\ge 25$, missing a nonzero determinant of degree at most $16$ with probability at most $(16 / 25)^{200} < 10^{-39}$). Every *dead* verdict rests on an exact proof: Theorem 1(4), Proposition 2(2), Proposition 3, or Proposition 4 below.

---

## 2.5. Deterministic Tucker-core rank lower bounds outside the spectral-pencil regime

Let $C_S \in \mathbb{F}^{d_0 \times d_1 \times d_2}$ be the concise Tucker core of $G_S$ extracted at the pivot coordinates of its three mode spans $(U_0, U_1, U_2)$, so $\mathrm{rk}(C_S) = \mathrm{rk}(G_S)$ by Theorem 1(2). Whenever Kruskal's spectral pencil leaves $G_S$ unsettled—because fewer than two mode spans reach $k^{\ast}$, because $k^{\ast} < k$ (including wider repair windows with $17 \le k \le 27$ where $d_a \le 16 < k$), or because a singular pencil has no shrunk subspace—[`ExactFlatCompound.cs`](../../src/LivePrime/ExactFlatCompound.cs) tests three deterministic rank lower bounds directly on $C_S$ (inspired in part by the compound-matrix Cauchy–Binet and rank-factorization formalizations in [`constantterm/gln`](https://github.com/constantterm/gln)).

**Proposition 4 (Polarized compound-2 Cauchy–Binet, multi-order exterior core flattenings, and rank-one slice substitution).** Let $\mathbb{F}$ be any field and $C_S \in \mathbb{F}^{d_0 \times d_1 \times d_2}$ a tensor with mode $a$ slices $S_0, \dots, S_{d_a - 1} \in \mathbb{F}^{d_b \times d_c}$.

1. **(Polarized compound-2 Cauchy–Binet bound.)** Define the $\binom{d_a + 1}{2} \times \binom{d_b}{2}\binom{d_c}{2}$ matrix $\Phi^{(a)}(C_S)$ over $\mathbb{F}$ with rows indexed by pairs $0 \le i \le i' < d_a$ and columns indexed by pairs $((j_1 < j_2),\, (l_1 < l_2))$ by

$$
\Phi^{(a)}(C_S)_ {(i \le i'),\, ((j_1 < j_2), (l_1 < l_2))} =
\begin{cases}
S_i[j_1, l_1]\, S_i[j_2, l_2] - S_i[j_1, l_2]\, S_i[j_2, l_1], & i = i', \\
S_i[j_1, l_1]\, S_{i'}[j_2, l_2] - S_i[j_1, l_2]\, S_{i'}[j_2, l_1] + S_{i'}[j_1, l_1]\, S_i[j_2, l_2] - S_{i'}[j_1, l_2]\, S_i[j_2, l_1], & i < i'.
\end{cases}
$$

   Then

$$
\mathrm{rk}\bigl(\Phi^{(a)}(C_S)\bigr) \le \binom{\mathrm{rk}(C_S)}{2}.
$$

   In particular, if $\mathrm{rk}(\Phi^{(a)}(C_S)) > \binom{k}{2}$ for any mode $a \in \{0, 1, 2\}$ (or on any $d_b' \times d_c'$ sub-block of $S_i$), then $\mathrm{rk}(G_S) = \mathrm{rk}(C_S) > k$.

2. **(Multi-order Koszul / Landsberg–Ottaviani exterior flattenings on the Tucker core.)** Let $q \ge 1$, put $m = 2q + 1$, and let $\pi : \mathbb{F}^{d_a} \to \mathbb{F}^ m$ be any linear map producing projected slices $\tilde{S}_ s = \sum_{i=0}^{d_a - 1} \pi_{s, i} S_i \in \mathbb{F}^{d_b \times d_c}$ for $0 \le s < m$. Define the exterior multiplication operator

$$
K_q^{(a)}(\pi(C_S)) : \Lambda^q(\mathbb{F}^ m) \otimes \mathbb{F}^{d_c} \longrightarrow \Lambda^{q+1}(\mathbb{F}^ m) \otimes \mathbb{F}^{d_b}, \qquad \omega \otimes z \longmapsto \sum_{s=0}^{m-1} (e_s \wedge \omega) \otimes (\tilde{S}_ s z).
$$

   Then $K_q^{(a)}(\pi(C_S))$ has matrix size $\bigl(\binom{2q+1}{q+1} d_b\bigr) \times \bigl(\binom{2q+1}{q} d_c\bigr)$ and satisfies

$$
\mathrm{rk}\bigl(K_q^{(a)}(\pi(C_S))\bigr) \le \binom{2q}{q}\,\mathrm{rk}(C_S).
$$

   Evaluating $(q, m) \in \{(1, 3),\, (2, 5),\, (3, 7)\}$ gives per-term rank caps $\binom{2q}{q} \in \{2, 6, 20\}$ and maximum matrix size $(35 d_b) \times (35 d_c) \le 560 \times 560$, certifying $\mathrm{rk}(G_S) > k$ whenever $\mathrm{rk}(K_q^{(a)}(\pi(C_S))) > \binom{2q}{q} k$ (for up to $k \le \lceil 35 \cdot 16 / 20 \rceil - 1 = 27$).

3. **(Rank-one slice substitution peeling.)** Suppose some mode $a$ slice $S_{i_0} = v_0 w_0^{\mathsf{T}} \ne 0$ of $C_S$ has matrix rank $1$, and let $\bar{\pi}_ b : \mathbb{F}^{d_b} \to \mathbb{F}^{d_b} / \mathrm{span}\{v_0\}$ and $\bar{\pi}_ c : \mathbb{F}^{d_c} \to \mathbb{F}^{d_c} / \mathrm{span}\{w_0\}$ be the quotient projections. Then

$$
\mathrm{rk}\bigl((\mathrm{id} \otimes \bar{\pi}_ b \otimes \mathrm{id})(C_S)\bigr) \le \mathrm{rk}(C_S) - 1 \qquad \text{and} \qquad \mathrm{rk}\bigl((\mathrm{id} \otimes \mathrm{id} \otimes \bar{\pi}_ c)(C_S)\bigr) \le \mathrm{rk}(C_S) - 1.
$$

   Hence if either quotiented core is certified to have rank strictly above $k - 1$, then $\mathrm{rk}(G_S) = \mathrm{rk}(C_S) > k$.

*Proof.*

**(1)** Let $R = \mathrm{rk}(C_S)$ and write $C_S = \sum_{r=1}^{R} u_r \otimes v_r \otimes w_r$, so $S_i = \sum_{r=1}^{R} u_r[i]\, v_r w_r^{\mathsf{T}}$. For any two matrices $A, B \in \mathbb{F}^{d_b \times d_c}$, let $\beta_2(A, B) = \Lambda^2(A + B) - \Lambda^2(A) - \Lambda^2(B) \in \Lambda^2(\mathbb{F}^{d_b}) \otimes \Lambda^2(\mathbb{F}^{d_c})$ denote the polarized $2 \times 2$ compound form, whose $((j_1 < j_2), (l_1 < l_2))$ coordinate is $A_{j_1, l_1} B_{j_2, l_2} - A_{j_1, l_2} B_{j_2, l_1} + B_{j_1, l_1} A_{j_2, l_2} - B_{j_1, l_2} A_{j_2, l_1}$, with $\Lambda^2(A) = \frac{1}{2}\beta_2(A, A)$ in characteristic $\ne 2$ and $\Lambda^2(A)_ {(j_1 < j_2), (l_1 < l_2)} = A_{j_1, l_1} A_{j_2, l_2} - A_{j_1, l_2} A_{j_2, l_1}$ in every characteristic. Because every rank-one matrix $M_r = v_r w_r^{\mathsf{T}}$ satisfies $\Lambda^2(M_r) = 0$ identically, expanding $\Lambda^2(\sum_{r=1}^{R} u_r[i] M_r)$ for $i = i'$ and $\beta_2(\sum_{r=1}^{R} u_r[i] M_r,\, \sum_{s=1}^{R} u_s[i'] M_s)$ for $i < i'$ over $\mathbb{Z}$ eliminates every diagonal term $r = s$:

$$
\Phi^{(a)}(C_S)_ {i = i'} = \sum_{1 \le r < s \le R} u_r[i]\, u_s[i]\, \beta_2(M_r, M_s), \qquad
\Phi^{(a)}(C_S)_ {i < i'} = \sum_{1 \le r < s \le R} \bigl(u_r[i]\, u_s[i'] + u_s[i]\, u_r[i']\bigr)\, \beta_2(M_r, M_s).
$$

Every row of $\Phi^{(a)}(C_S)$ therefore lies in the linear span of the $\binom{R}{2}$ vectors $\{\beta_2(M_r, M_s) : 1 \le r < s \le R\}$, whence $\mathrm{rk}(\Phi^{(a)}(C_S)) \le \binom{R}{2}$.

**(2)** Linearity of $\pi$ and $K_q^{(a)}$ gives $K_q^{(a)}(\pi(C_S)) = \sum_{r=1}^{R} K_q^{(a)}((\pi u_r) \otimes v_r \otimes w_r)$. For a single term $\tilde{u} \otimes v \otimes w$, $K_q^{(a)}(\tilde{u} \otimes v \otimes w) = (\tilde{u} \wedge -) \otimes (v w^{\mathsf{T}})$. If $\tilde{u} = 0$ this map is zero; if $\tilde{u} \ne 0$, extending $\tilde{u}$ to a basis of $\mathbb{F}^ m$ diagonalizes exterior multiplication $\tilde{u} \wedge - : \Lambda^q(\mathbb{F}^ m) \to \Lambda^{q+1}(\mathbb{F}^ m)$ onto the $\binom{m - 1}{q} = \binom{2q}{q}$ basis wedges of degree $q$ omitting $\tilde{u}$, while $\mathrm{rk}(v w^{\mathsf{T}}) \le 1$. By Kronecker rank multiplicativity and rank subadditivity, $\mathrm{rk}(K_q^{(a)}(\pi(C_S))) \le \sum_{r=1}^{R} \binom{2q}{q} = \binom{2q}{q} R$.

**(3)** Write $C_S = \sum_{r=1}^{R} u_r \otimes v_r \otimes w_r$ with $R = \mathrm{rk}(C_S)$. Evaluating slice $i_0$ of mode $a$ gives $\sum_{r=1}^{R} u_r[i_0]\, v_r \otimes w_r = v_0 \otimes w_0 \ne 0$, so $u_{r_0}[i_0] \ne 0$ for at least one $r_0 \in \{1, \dots, R\}$. Solving for $v_{r_0} \otimes w_{r_0}$ and substituting back into $C_S$ yields

$$
C_S = \bigl(u_{r_0}[i_0]^{-1} u_{r_0}\bigr) \otimes v_0 \otimes w_0 + \sum_{r \ne r_0} \bigl(u_r - u_{r_0}[i_0]^{-1} u_r[i_0]\, u_{r_0}\bigr) \otimes v_r \otimes w_r.
$$

Applying $\bar{\pi}_ b$ to mode $b$ annihilates $v_0$ (and applying $\bar{\pi}_ c$ to mode $c$ annihilates $w_0$), leaving a decomposition into at most $R - 1$ rank-one tensors. $\blacksquare$

---

## 3. Use in the search

The replacement bound of [`rank-search.md`](../rank-search.md) keeps the drop sets of size $k$ that pass its necessary conditions and enumerates at most $256$ of them for the Koszul screen. `ResolveExactFlats` applies the cached verdicts to those subsets: only a proven-dead subset leaves the list (counted in `FlatExactPruned`), an unknown one is settled inline within a small time budget or queued for a background worker, and a candidate whose subsets are all proven dead moves on to $k + 1$. The scheduler thread only performs cache lookups and the budgeted inline decisions. A live verdict carries the kept products followed by the replacement products and is delivered through `QueueWorkerHit`, so it is lifted like any other field endpoint. Drop sets of up to `FlatMaxProducts = 27` products are checked: Kruskal's spectral pencil runs when $k^{\ast} \le 16$ and two modes reach $k^{\ast}$, while Proposition 4 certifies deterministic `Dead` verdicts on the Tucker core up to $k = 27$ (counted in `FlatExactCompound`, broken down into `FlatExactCompound2`, `FlatExactKoszul3`, `FlatExactKoszul5`, `FlatExactKoszul7`, and `FlatExactSubstituted`). Singular pencils certified dead by Proposition 3 are counted in `live.scheduler.FlatExactShrunk`; runs decided over an extension are counted in `FlatExactExtended`; runs without a contraction, shrunk-subspace certificate, or Proposition 4 compound cut over the extension are counted in `FlatExactSingular`, with diagnostic drop-set and window verdicts in `FlatExactSingularVerdicts` and `FlatWindowSingular` (not pruned from `MinRepairBound` and not included in `JointDeadFlat*`).

The joint engine prepares its windows across widths $12$, $16$, $20$, and $24$ on the thread pool, and [`CheckJointWindow`](../../src/LivePrime/ExactFlat.cs) settles each prepared window's products (up to width $24$ in live `Joint` batches, while replacement-bound screening in [`ReplacementBounds.cs`](../../src/LivePrime/ReplacementBounds.cs) and direct `DecideExactFlat` / `CheckJointWindow` calls evaluate drop sets up to `FlatMaxProducts = 27`) the same way. In `ExactMode` ([`Preparation.cs`](../../src/LiveJoint/Preparation.cs)), proven-dead quotient windows trigger width escalation (`12 -> 16 -> 20 -> 24`), a diverse retry draw at width $24$, and constructive 2-leg/3-leg residual-overlap and Tucker-subspace swaps via [`TryExchangeDeadJointWindowByTuckerCore`](../../src/LivePrime/ExactFlat.cs) (`FlatWindowCoreExchanged`, promoting `ExactViable` whenever a redraw, escalation, or swap replaces a fallback window with a viable non-dead window) before falling back to single-leg exploratory descent (where stalled dead-flat windows skip the third rotated GPU pass if neither of the first two passes reduced parent errors). There a dead or undecided verdict only counts, in `live.scheduler.FlatWindowDead` and `FlatWindowUndecided`: a window that cannot be closed still serves the single-leg passes, which descend without closing, as in the runs of the [research log](../research-log.md#exact-verdicts-on-drop-sets-and-joint-windows). Only a live verdict changes anything, by delivering the exact endpoint. Passes on proven-dead windows are counted separately, in `JointDeadFlatSolves`, `JointDeadFlatMs` and `JointDeadFlatGains`, and `JointDeadFlatClosed` must stay zero: a closed window would contradict Theorem 1.

Verdicts are a function of the candidate, the drop set and the prime, and the cache is keyed by all three. The cache and the worker belong to the process, and each search delivers a found repair once, when its results are collected; a worker still busy is awaited before the state freezes.

---

## 4. Reproducible verification

Run from the repository root with `.NET 11`; no GPU is required:

```sh
dotnet test tests/MatrixSearch.Tests -c Release --filter ExactFlatTests
```

`ExactFlatTests` verifies:

- Drop sets of sizes $2$, $5$ and $9$ from [`fixtures/rank48.json`](../../fixtures/rank48.json) over $\mathbb{F}_ 7$, of size $6$ over $\mathbb{F}_ {11}$, of size $8$ over $\mathbb{F}_ {13}$ and of size $4$ over $\mathbb{F}_ {17}$ are rebuilt into exact formulas of at most $48 - k + k^{\ast}$ products with zero residual.
- The same drop sets on a formula with one perturbed kept product are dead, and a single drop from a perturbed formula is dead.
- A remainder with mode-0 legs in a plane is rebuilt from seven directions over $\mathbb{F}_ 7$ and from the eight directions of $\mathbb{P}^1(\mathbb{F}_ 7)$ over $\mathbb{F}_ {49}$: those cover every contraction over $\mathbb{F}_ 7$, although the remainder has a repair.
- A remainder over $\mathbb{F}_ 3$ of rank $7$ over $\mathbb{F}_ {27}$ and rank $8$ over $\mathbb{F}_ 3$, four products in the directions of $\mathbb{P}^1(\mathbb{F}_ 3)$ around a $2 \times 3 \times 3$ tensor whose pencil has an irreducible determinant, is dead as a drop set of seven, since the three directions over $\mathbb{F}_ {27}$ lie outside $\mathbb{F}_ 3$; as a drop set of eight it has a repair over $\mathbb{F}_ 3$ and is left undecided.
- Singular pencils with a bivariate mode-0 span (a $2 \times 3 \times 3$ tensor) or a higher-dimensional `(3 -> 2)` shrunk subspace ($3 \times 5 \times 5$ with minimal left and right polynomial kernel degree $2$) are proven dead deterministically over $\mathbb{F}_ 7$ without an extension run, while larger drops that admit a repair stay undecided.
- The $3 \times 3 \times 3$ alternating tensor $x_0\, (e_0 \wedge e_1) + x_1\, (e_0 \wedge e_2) + x_2\, (e_1 \wedge e_2)$, whose contractions are $3 \times 3$ skew-symmetric (commutative rank $2$) with no shrunk subspace (non-commutative rank $3$), is proven *dead* deterministically as a drop set of three by Proposition 4(1) (with $\mathrm{rk}\, \Phi^{(0)} = 6 > \binom{3}{2} = 3$) and stays *undecided* as a drop set of six.
- Single-mode $k^{\ast}$ $(15, 7, 7)$ cores at $k = 15$ (uniquely certified dead by polarized compound-2, $\binom{16}{2} = 120 > 105$), sub-maximal-span $(16, 12, 12)$ cores at $k = 20$ (uniquely certified dead by $K_3^{(a)}$ at $m = 7$, $35 \cdot 12 = 420 > 400$), and $(10, 6, 6)$ cores with a rank-one slice at $k = 11$ (uniquely certified dead after one Proposition 4(3) substitution peel) are all settled deterministically without rejecting planted rank $k$ controls up to $k = 24$.
- A pencil with repeated eigenvalues, four products in one direction and two in another, is factored block by block.
- The window check returns the verdict it settled when the verdict cache starts over on that entry.
