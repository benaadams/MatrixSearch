# Secant normal-bundle quadratic bilinearity, two-leg fixed-support covers, and $0 \times 0$ single-pass donor saddles

This document states and proves **exact two-leg and three-leg fixed-support cover bounds for linearly invisible residual coordinates, exact quadratic bilinearity of secant normal-bundle projection under simultaneous multi-product two-leg plus single-leg helper updates, and the intrinsic $|A_b^{(3)}(P)| + |A_b^{(2)}(P)| \ge 7$ single-pass reachability condition**, valid over **every field** $\mathbb{F}$.

These results explain two empirical barriers observed in the lower-rank $(40 \le R \le 46)$ finite-field search campaigns:

1. Why single-product two-leg witness escapes (`TryApplyWitnessCoupledEscape` in [`local-2x2x2-conciseness-paired-rank-and-partition-floors.md`](local-2x2x2-conciseness-paired-rank-and-partition-floors.md)) leave minimum-error candidates at ranks $40 \le R \le 45$ obstructed in $100\%$ of single steps (`3` to `6` products must move two legs simultaneously even before coefficient compatibility is considered).
2. Why preliminary flat-intersection-viable exact repair windows failed single-pass reachability (`0 / 1,959` in the one-hour `3bf26eff` run) whenever any restricted $\langle 2, 2, 2 \rangle$ block satisfied $|A_b^{(3)}(P)| + |A_b^{(2)}(P)| < 7$.

---

## 1. Zero-Jacobian-row invisible coordinates and exact two-leg fixed-support covers

Let $T_4 = \sum_{i,j,k \in \{0,1,2,3\}} E_{ij} \otimes E_{jk} \otimes E_{ki} \in \mathbb{F}^{16} \otimes \mathbb{F}^{16} \otimes \mathbb{F}^{16}$ over an arbitrary field $\mathbb{F}$, and let

$$
P(\theta) = \sum_{r=1}^{R} L_r^{(0)} \otimes L_r^{(1)} \otimes L_r^{(2)} \in \mathbb{F}^{4096}
$$

have residual $R_0 = T_4 - P(\theta) \in \mathbb{F}^{4096}$ and $4096 \times 48R$ differential $J(P) = \mathrm{d}P_{\theta}$. Write each tensor index $u \in \{0, \dots, 4095\}$ as $(c_0(u), c_1(u), c_2(u)) \in \{0, \dots, 15\}^3$, and for each product $r \in \{1, \dots, R\}$ let

$$
\nu_r(u) = \bigl|\bigl\{a \in \{0, 1, 2\} : L_r^{(a)}[c_a(u)] \ne 0\bigr\}\bigr| \in \{0, 1, 2, 3\}
$$

count the number of nonzero factor entries of product $r$ at coordinate $u$. Define the **linearly invisible residual support** $\mathcal{I}_ 1(P)$ and **cold residual support** $\mathcal{I}_ 0(P)$:

$$
\mathcal{I}_ 1(P) = \bigl\{u \in \{0, \dots, 4095\} : (R_0)_ u \ne 0 \;\wedge\; \max_{1 \le r \le R} \nu_r(u) \le 1\bigr\}, \qquad \mathcal{I}_ 0(P) = \bigl\{u \in \mathcal{I}_ 1(P) : \max_{1 \le r \le R} \nu_r(u) = 0\bigr\}.
$$

For each product $r \in \{1, \dots, R\}$ and fixed mode $f \in \{0, 1, 2\}$, define the **fixed-leg invisible coverage set**:

$$
\Sigma_{r, f}(P) = \bigl\{u \in \mathcal{I}_ 1(P) : L_r^{(f)}[c_f(u)] \ne 0\bigr\}.
$$

**Proposition 1 (Zero-Jacobian-row obstructions, cold three-leg coordinates, and exact two-leg set-cover lower bound).** Over every field $\mathbb{F}$:

1. **Exact characterization of zero Jacobian rows:** Row $u$ of $J(P)$ vanishes identically $(e_u^{\mathsf{T}} J(P) = 0)$ if and only if $\max_{1 \le r \le R} \nu_r(u) \le 1$. Consequently, every $u \in \mathcal{I}_ 1(P)$ supplies a 1-sparse left-null obstruction witness $w_u = (R_0)_ u^{-1} e_u$ satisfying $w_u^{\mathsf{T}} J(P) = 0$ and $w_u^{\mathsf{T}} R_0 = 1$. Fix any row-pivot basis $B \subseteq \{0, \dots, 4095\}$ of $J(P)$ $(|B| = \mathrm{rk}\, J(P))$ and let $r_{\mathrm{elim}}(P) = R_0 - v_B$ (where $v_B \in \mathrm{im}\, J(P)$ agrees with $R_0$ on $B$) have Hamming weight $h_{\mathrm{elim}}(P) = \|r_{\mathrm{elim}}(P)\|_ 0$ on $B^c$. Then the minimum residual coset weight $d_N(P) = \min_{v \in \mathrm{im}\, J(P)} \|R_0 - v\|_ 0$ satisfies

$$
|\mathcal{I}_ 1(P)| \;\le\; d_N(P) \;\le\; \min\bigl(\|R_0\|_ 0,\, h_{\mathrm{elim}}(P)\bigr),
$$

   with $d_N(P) = 0 \iff h_{\mathrm{elim}}(P) = 0 \iff R_0 \in \mathrm{im}\, J(P)$.

2. **Three-leg requirement on cold residual coordinates:** If $\mathcal{I}_ 0(P) \ne \varnothing$, then for **every** simultaneous perturbation $\Delta$ that modifies at most two legs on each product $r \in \{1, \dots, R\}$, $(T_4 - P(\theta + \Delta))_ u = (R_0)_ u \ne 0$ for all $u \in \mathcal{I}_ 0(P)$. In particular, no simultaneous two-leg-per-product update of any width $|S_2| \le R$ can solve $P(\theta + \Delta) = T_4$ without modifying all three legs simultaneously on at least one product.
3. **Exact two-leg fixed-support set-cover lower bound:** Suppose $\mathcal{I}_ 0(P) = \varnothing$, and suppose a simultaneous update $\Delta$ modifies two legs on a product subset $S_2 \subseteq \{1, \dots, R\}$ (leaving leg $f_r \in \{0, 1, 2\}$ fixed on each $r \in S_2$) and modifies at most one leg on every remaining product $r \notin S_2$. If $P(\theta + \Delta) = T_4$ (or more generally if $(T_4 - P(\theta + \Delta))_ u = 0$ for all $u \in \mathcal{I}_ 1(P)$), then

$$
\bigcup_{r \in S_2} \Sigma_{r, f_r}(P) = \mathcal{I}_ 1(P),
$$

   and therefore $|S_2| \ge \kappa_2(P)$, where

$$
\kappa_2(P) = \min\Bigl\{|S_2| : S_2 \subseteq \{1, \dots, R\},\; \exists\, (f_r)_ {r \in S_2} \in \{0, 1, 2\}^{S_2} \text{ with } \bigcup_{r \in S_2} \Sigma_{r, f_r}(P) = \mathcal{I}_ 1(P)\Bigr\}.
$$

4. **Single-coordinate vs. multi-coordinate first-leg covers and shared-fibre compatibility:** If a simultaneous two-leg update restricts each product $r \in S_2$ to modify **at most one coordinate** $c_r \in \{0, \dots, 15\}$ on its first edited leg $a_r \in \{0, 1, 2\} \setminus \{f_r\}$ $(\Delta L_r^{(a_r)} = \alpha_r E_{c_r})$, then product $r$ can contribute only on the coordinate slice $\Sigma_{r, f_r, a_r, c_r}(P) = \{u \in \Sigma_{r, f_r}(P) : c_{a_r}(u) = c_r\}$, forcing the strictly larger slice-cover lower bound

$$
|S_2| \;\ge\; \kappa_{2, 1}(P) = \min\Bigl\{|S_2| : S_2 \subseteq \{1, \dots, R\},\; \exists\, (f_r, a_r, c_r)_ {r \in S_2} \text{ with } \bigcup_{r \in S_2} \Sigma_{r, f_r, a_r, c_r}(P) = \mathcal{I}_ 1(P)\Bigr\} \;\ge\; \kappa_2(P).
$$

   Conversely, opening every required first-leg coordinate $c \in \{c_{a_r}(u) : u \in U_r\}$ across an assigned subset $U_r \subseteq \Sigma_{r, f_r}(P)$ attains $\kappa_2(P)$, and whenever two invisible coordinates $u_1, u_2 \in U_r$ covered solely by $r$ share the same second-leg coordinate $c_{b_r}(u_1) = c_{b_r}(u_2) = j$, exact simultaneous cancellation of $(R_0)_ {u_1}$ and $(R_0)_ {u_2}$ by a single scalar $\Delta L_r^{(b_r)}[j]$ holds if and only if

$$
(R_0)_ {u_1}\, L_r^{(f_r)}\bigl[c_{f_r}(u_2)\bigr]\, \Delta L_r^{(a_r)}\bigl[c_{a_r}(u_2)\bigr] \;=\; (R_0)_ {u_2}\, L_r^{(f_r)}\bigl[c_{f_r}(u_1)\bigr]\, \Delta L_r^{(a_r)}\bigl[c_{a_r}(u_1)\bigr].
$$

*Proof.* (1) The column of $J(P)$ corresponding to coordinate $c$ of leg $a$ of product $r$ has row $u$ entry $\delta_{c, c_a(u)} L_r^{(b)}[c_b(u)] L_r^{(c')}[c_{c'}(u)]$, where $\{a, b, c'\} = \{0, 1, 2\}$. This entry vanishes for all $(r, a, c)$ if and only if no product $r$ has two nonzero factor entries at $(c_0(u), c_1(u), c_2(u))$, i.e. $\max_r \nu_r(u) \le 1$. Because $(J(P)\,\xi)_ u = 0$ for all $\xi \in \mathbb{F}^{48R}$ and all $u \in \mathcal{I}_ 1(P)$, every vector $R_0 - v$ with $v \in \mathrm{im}\, J(P)$ retains its nonzero entry $(R_0)_ u \ne 0$ on $\mathcal{I}_ 1(P)$, giving $\|R_0 - v\|_ 0 \ge |\mathcal{I}_ 1(P)|$.

(2) Fix $u \in \mathcal{I}_ 0(P)$. Then $L_r^{(0)}[c_0(u)] = L_r^{(1)}[c_1(u)] = L_r^{(2)}[c_2(u)] = 0$ for every $r \in \{1, \dots, R\}$. If product $r$ leaves at least one leg $f_r \in \{0, 1, 2\}$ unchanged, its post-update factor $(L_r^{(f_r)} + \Delta L_r^{(f_r)})[c_{f_r}(u)] = L_r^{(f_r)}[c_{f_r}(u)] = 0$, so product $r$ contributes $0$ at coordinate $u$ and $P(\theta + \Delta)_ u = 0 \ne (T_4)_ u$.

(3) Take any $u \in \mathcal{I}_ 1(P)$. Every untouched product has $P_r(\theta)_ u = 0$ because $\nu_r(u) \le 1 < 3$. Every single-leg helper product $h \notin S_2$ modifies at most one leg $e_h$, so $\Delta P_h(\theta)_ u = (J_h(P)\,\Delta_h)_ u = 0$ by (1), leaving $P_h(\theta + \Delta)_ u = P_h(\theta)_ u = 0$. Finally, each two-leg product $r \in S_2$ holds leg $f_r$ fixed, so its post-update contribution at $u$ is

$$
\bigl(L_r^{(a_r)} + \Delta L_r^{(a_r)}\bigr)[c_{a_r}(u)] \cdot \bigl(L_r^{(b_r)} + \Delta L_r^{(b_r)}\bigr)[c_{b_r}(u)] \cdot L_r^{(f_r)}[c_{f_r}(u)],
$$

which can be nonzero only if $L_r^{(f_r)}[c_{f_r}(u)] \ne 0$, i.e. $u \in \Sigma_{r, f_r}(P)$. Since $(T_4)_ u - P(\theta)_ u = (R_0)_ u \ne 0$ and $P(\theta)_ u = 0$, achieving $P(\theta + \Delta)_ u = (T_4)_ u \ne 0$ requires at least one $r \in S_2$ with $u \in \Sigma_{r, f_r}(P)$ (computed via exact branch-and-bound in [`ComputeNonlinearSupportCover`](../../src/Subproblems/SupportCover.cs)).

(4) When $\Delta L_r^{(a_r)} = \alpha_r E_{c_r}$ has support size at most $1$ and $u \in \mathcal{I}_ 1(P)$ satisfies $\nu_r(u) \le 1$ with $L_r^{(f_r)}[c_{f_r}(u)] \ne 0$, we necessarily have $L_r^{(a_r)}[c_{a_r}(u)] = L_r^{(b_r)}[c_{b_r}(u)] = 0$, so $(L_r^{(a_r)} + \Delta L_r^{(a_r)})[c_{a_r}(u)] \ne 0$ requires $c_{a_r}(u) = c_r$, restricting the invisible coverage of product $r$ to $\Sigma_{r, f_r, a_r, c_r}(P)$. Under unrestricted first-leg support, $L_r^{(a_r)}[c_{a_r}(u_i)] = L_r^{(b_r)}[j] = 0$ on $u_1, u_2 \in \mathcal{I}_ 1(P) \cap \Sigma_{r, f_r}(P)$ with $c_{b_r}(u_1) = c_{b_r}(u_2) = j$, so the post-update entry of product $r$ at $u_i$ is $\Delta L_r^{(a_r)}[c_{a_r}(u_i)] \cdot \Delta L_r^{(b_r)}[j] \cdot L_r^{(f_r)}[c_{f_r}(u_i)]$; equating this to $(R_0)_ {u_i}$ for $i \in \{1, 2\}$ and eliminating $\Delta L_r^{(b_r)}[j] \ne 0$ yields the stated cross-ratio identity ([`TryMultiProductNonlinearRepair`](../../src/BlockRecruit/NonlinearRepair.cs)). $\square$

---

## 2. Exact bilinearity of secant normal-bundle projection under multi-product updates

Let $W = [w_1 \;\cdots\; w_m] \in \mathbb{F}^{4096 \times m}$ be any matrix of $m$ linearly independent left-null obstruction witnesses satisfying

$$
W^{\mathsf{T}} J(P) = 0, \qquad W^{\mathsf{T}} R_0 = \mathbf{1}_ m = (1, \dots, 1)^{\mathsf{T}} \in \mathbb{F}^m.
$$

(Gaussian elimination of $J(P)^{\mathsf{T}}$ on a pivot set $B$ of size $\mathrm{rk}\, J(P)$, augmented by $R_0$, yields $h_{\mathrm{elim}}(P)$ normalized left-null witnesses supported on $\{u_q\} \cup B$ with pairwise-disjoint non-pivot coordinates $u_q \in \mathrm{supp}(r_{\mathrm{elim}}(P)) \subseteq B^c$, so any subset of size $m$ satisfies $m \le h_{\mathrm{elim}}(P) \le 4096 - \mathrm{rk}\, J(P) = \dim_{\mathbb{F}} \mathrm{coker}\, J(P)$ and $\mathrm{rk}(W^{\mathsf{T}}) = m$; note that because these witnesses share pivot coordinates in $B$, $h_{\mathrm{elim}}(P)$ and $m$ can strictly exceed $\|R_0\|_ 0 \ge d_N(P)$, as witnessed by the rank-46 $\mathbb{F}_ {11}$ `orbit/Split` leader with $\|R_0\|_ 0 = 8$, $d_N(P) \le 8$, and $m = h_{\mathrm{elim}}(P) = 11$ independent witnesses in [`GetMultiWitnessObstructionBasis`](../../src/Subproblems/Jacobian.cs).)

**Theorem 1 (Exact bilinearity of secant normal-bundle projection and helper invariance).** Over every field $\mathbb{F}$, partition $\{1, \dots, R\} = S_2 \sqcup S_1 \sqcup S_0$, and consider any simultaneous update $\Delta$ such that:

- On each **nonlinear product** $t \in S_2$, two legs $a_t = (c_t + 1) \bmod 3$ and $b_t = (c_t + 2) \bmod 3$ vary by $(\Delta L_t^{(a_t)}, \Delta L_t^{(b_t)}) \in \mathbb{F}^{16} \times \mathbb{F}^{16}$ while the third leg $c_t \in \{0, 1, 2\}$ remains fixed $(\Delta L_t^{(c_t)} = 0)$.
- On each **linear helper product** $h \in S_1$ (with $S_1 \cap S_2 = \varnothing$), **at most one fixed leg** $e_h \in \{0, 1, 2\}$ varies across the entire helper stage by an arbitrary vector $\Delta L_h^{(e_h)} \in \mathbb{F}^{16}$ while its other two legs remain fixed (modifying two different legs of the same helper $h$ across successive coordinate steps introduces a quadratic cross term on $h$ and transfers $h$ into $S_2$).
- Each remaining product $r \in S_0$ is unchanged $(\Delta_r = 0)$.

Then:

1. **Exact cancellation of all linear helper terms and all cubic terms under $W^{\mathsf{T}}$:**

$$
W^{\mathsf{T}}\bigl(T_4 - P(\theta + \Delta)\bigr) = \mathbf{1}_ m - \sum_{t \in S_2} B_{W, t}\bigl(\Delta L_t^{(a_t)},\, \Delta L_t^{(b_t)}\bigr),
$$

   where $B_{W, t} : \mathbb{F}^{16} \times \mathbb{F}^{16} \to \mathbb{F}^m$ is the exact bilinear map

$$
B_{W, t}(u, v) = W^{\mathsf{T}}\bigl(u^{(a_t)} \otimes v^{(b_t)} \otimes L_t^{(c_t)}\bigr)
$$

   (orienting the simple tensor according to modes $(a_t, b_t, c_t)$). In particular, $W^{\mathsf{T}}(T_4 - P(\theta + \Delta))$ is **identically independent** of every helper displacement $\{\Delta L_h^{(e_h)}\}_ {h \in S_1}$.
2. **Reduction to an $m \times 16|S_2|$ linear system and invariance under subsequent helper projection:** For any fixed choice of first-leg perturbations $\{\Delta L_t^{(a_t)}\}_ {t \in S_2}$, simultaneous annihilation of all $m$ independent normal-bundle obstructions $W^{\mathsf{T}}(T_4 - P(\theta + \Delta)) = 0$ is equivalent to the exact $m \times 16|S_2|$ linear system over $\mathbb{F}$:

$$
\sum_{t \in S_2} G_t\bigl(\Delta L_t^{(a_t)}\bigr)\, \Delta L_t^{(b_t)} = \mathbf{1}_ m, \qquad \bigl(G_t(u)\bigr)_ {q, j} = w_q^{\mathsf{T}}\bigl(u^{(a_t)} \otimes E_j^{(b_t)} \otimes L_t^{(c_t)}\bigr) \quad (1 \le q \le m,\; 0 \le j < 16).
$$

   Moreover, once $(\Delta L_t^{(a_t)}, \Delta L_t^{(b_t)})_ {t \in S_2}$ satisfies this system at $\theta' = \theta + \Delta_{S_2}$, any subsequent single-leg-per-product linear solve on the disjoint helper set $S_1$ (whether by coordinate voting in [`native/field.cu`](../../native/field.cu) or exact sparse $LU$ elimination in [`TrySolveExactWindowLinearClosure`](../../src/BlockRecruit/WindowClosure.cs)) leaves $W^{\mathsf{T}}(T_4 - P(\theta' + \Delta_{S_1})) = 0$ **identically satisfied**.

*Proof.* (1) Expand $P(\theta + \Delta) - P(\theta)$ product by product using trilinearity of $(X, Y, Z) \mapsto X \otimes Y \otimes Z$:

- For $r \in S_0$, $P_r(\theta + \Delta) - P_r(\theta) = 0$.
- For $h \in S_1$, only leg $e_h$ changes, so all second- and third-order terms on $h$ vanish and $P_h(\theta + \Delta) - P_h(\theta) = J_h(P)\,\Delta_h$.
- For $t \in S_2$, leg $c_t$ is fixed $(\Delta L_t^{(c_t)} = 0)$, so the third-order term $\Delta L_t^{(0)} \otimes \Delta L_t^{(1)} \otimes \Delta L_t^{(2)}$ vanishes identically, leaving

$$
P_t(\theta + \Delta) - P_t(\theta) = J_t(P)\,\Delta_t + \bigl(\Delta L_t^{(a_t)}\bigr)^{(a_t)} \otimes \bigl(\Delta L_t^{(b_t)}\bigr)^{(b_t)} \otimes L_t^{(c_t)}.
$$

Summing over $\{1, \dots, R\} = S_2 \sqcup S_1 \sqcup S_0$ gives

$$
P(\theta + \Delta) - P(\theta) = J(P)\,\Delta + \sum_{t \in S_2} \bigl(\Delta L_t^{(a_t)}\bigr)^{(a_t)} \otimes \bigl(\Delta L_t^{(b_t)}\bigr)^{(b_t)} \otimes L_t^{(c_t)}.
$$

Left-multiplying $T_4 - P(\theta + \Delta) = R_0 - (P(\theta + \Delta) - P(\theta))$ by $W^{\mathsf{T}}$ and applying $W^{\mathsf{T}} J(P) = 0$ and $W^{\mathsf{T}} R_0 = \mathbf{1}_ m$ eliminates $J(P)\,\Delta$ completely and yields the exact identity in (1).

(2) Expanding $\Delta L_t^{(b_t)} = \sum_{j=0}^{15} (\Delta L_t^{(b_t)})_ j E_j$ inside $B_{W, t}(\Delta L_t^{(a_t)}, \Delta L_t^{(b_t)})$ yields $G_t(\Delta L_t^{(a_t)})\,\Delta L_t^{(b_t)}$. Finally, for any helper update $\Delta_{S_1}$ supported on one leg per product $h \in S_1$ with $S_1 \cap S_2 = \varnothing$, each product $h \in S_1$ has identical paired legs at $\theta'$ and at $\theta$ $(\theta'_ h = \theta_h)$, so $P(\theta' + \Delta_{S_1}) - P(\theta') = \sum_{h \in S_1} J_h(P(\theta'))\,\Delta_h = \sum_{h \in S_1} J_h(P(\theta))\,\Delta_h \in \mathrm{im}\, J(P(\theta)) \subseteq \ker W^{\mathsf{T}}$, proving $W^{\mathsf{T}}(T_4 - P(\theta' + \Delta_{S_1})) = W^{\mathsf{T}}(T_4 - P(\theta')) = 0$. $\square$

**Corollary 1.1 (Homogeneous cokernel $K_0$ invariance and quiet second-leg lifting).** Let $K_0 = \ker(J(P)^{\mathsf{T}}) \cap R_0^{\perp}$ denote the homogeneous cokernel subspace orthogonal to $R_0$. For any guard matrix $U_0 = [u_1 \;\cdots\; u_s] \in \mathbb{F}^{4096 \times s}$ with columns in $K_0$ $(U_0^{\mathsf{T}} J(P) = 0$ and $U_0^{\mathsf{T}} R_0 = 0)$ and any simultaneous update $\Delta$ on $S_2 \sqcup S_1 \sqcup S_0$ satisfying the hypotheses of Theorem 1:

$$
U_0^{\mathsf{T}}\bigl(T_4 - P(\theta + \Delta)\bigr) = -\sum_{t \in S_2} B_{U_0, t}\bigl(\Delta L_t^{(a_t)},\, \Delta L_t^{(b_t)}\bigr),
$$

which is likewise **identically independent** of every single-leg helper displacement $\{\Delta L_h^{(e_h)}\}_ {h \in S_1}$. In particular, if $(\Delta L_t^{(a_t)}, \Delta L_t^{(b_t)})_ {t \in S_2}$ annihilates the inhomogeneous witnesses $W^{\mathsf{T}}(T_4 - P(\theta')) = 0$ while exciting a nonzero homogeneous projection $u^{\mathsf{T}} \Delta_{\mathrm{quad}} \ne 0$ for some $u \in K_0$, then $u^{\mathsf{T}}(T_4 - P(\theta' + \Delta_{S_1})) = -u^{\mathsf{T}} \Delta_{\mathrm{quad}} \ne 0$ obstructs every subsequent single-pass linear helper solve on $S_1$.

**Complete test for Corollary 1.1.** Choose a linear elimination map $E$ with kernel $\mathrm{im}\,J(P)$. Use this same map for the parent residual $R_0$ and candidate residual $R'$. Write $r=E R_0$ and $r'=E R'$. All homogeneous projections vanish on the candidate precisely when

$$
r' \in \mathrm{span}\{r\}.
$$

Indeed, the annihilator of $K_0$ is $\mathrm{im}\,J(P)+\mathrm{span}\{R_0\}$ by finite-dimensional duality. Applying $E$ gives the stated criterion. For $r=0$ the test requires $r'=0$. Otherwise choose $i$ with $r_i \ne 0$. Test every coordinate $j$ for $r_i r_j'=r_i' r_j$. Each failed equality gives the separating row

$$
u_j^{\mathsf T}=\left(e_j^{\mathsf T} - \frac{r_j}{r_i}e_i^{\mathsf T}\right) E.
$$

This row vanishes on every column of the parent Jacobian and on $R_0$, and evaluates nontrivially on $R'$. A failure at $r_j=0$ detects new support. Other failures detect inconsistent ratios on the original support. When $r'$ is a nonzero multiple of $r$, all homogeneous tests pass and the parent linear system still cannot cancel $R'$. Even $r'=0$ only certifies compatibility with the full parent linear system. A restricted helper window can have a smaller image.

[The implementation](../../src/RankHomogeneous.cs) pulls separating rows back through the sparse pivots in reverse order. The [nonlinear solver](../../src/BlockRecruit/NonlinearRepair.cs) pulls back up to $24$ separating cokernel rows across adaptive feedback rounds and runs alternating transpose bilinear elimination ([`TryAlternatingCokernelRefine`](../../src/BlockRecruit/NonlinearDeltas.cs), alternating $\Delta B \leftrightarrow \Delta A$ solves across all $m$ inhomogeneous witnesses and active homogeneous guards) before checking the full condition again after CPU helpers. Run `dotnet run --project tools/ChecksDefect -- --lower` to exercise the pivot, proportionality, support and high-error controls.

---

## 3. Intrinsic single-pass $\langle 2, 2, 2 \rangle$ activity reachability and the $0 \times 0$ donor saddle

For each of the $216$ coordinate-pair restrictions $b = (I_b, J_b, K_b) \in \binom{\{0, 1, 2, 3\}}{2}^3$ with vectorized $2 \times 2$ factor projections $u_{b,r}^{(a)} \in \mathbb{F}^4$, partition $\{1, \dots, R\} = A_b^{(3)}(P) \sqcup A_b^{(2)}(P) \sqcup A_b^{(1)}(P) \sqcup A_b^{(0)}(P)$ by restricted leg occupancy:

$$
A_b^{(d)}(P) = \Bigl\{r \in \{1, \dots, R\} : \bigl|\bigl\{a \in \{0, 1, 2\} : u_{b,r}^{(a)} \ne 0\bigr\}\bigr| = d\Bigr\} \qquad (d \in \{0, 1, 2, 3\}),
$$

so $A_b^{(3)}(P) = A_b(P)$ is the active product set on block $b$.

**Proposition 2 (Window- and axis-independent single-pass reachability bound and $0 \times 0$ alternating-pass saddle).** Over every field $\mathbb{F}$:

1. **Intrinsic single-pass activity ceiling:** For every repair window $S \subseteq \{1, \dots, R\}$ and every choice of single-pass editable axes $e = (e_r)_ {r \in S} \in \{0, 1, 2\}^S$ (even with zero coordinate locks), the maximum post-pass active set $A_b^{\max}(S, e)$ of Corollary 2.1(1) in [`local-2x2x2-conciseness-paired-rank-and-partition-floors.md`](local-2x2x2-conciseness-paired-rank-and-partition-floors.md) satisfies

$$
\bigl|A_b^{\max}(S, e)\bigr| \;\le\; \bigl|A_b^{(3)}(P)\bigr| + \bigl|S \cap A_b^{(2)}(P)\bigr| \;\le\; \bigl|A_b^{(3)}(P)\bigr| + \bigl|A_b^{(2)}(P)\bigr|,
$$

   with the first inequality attained when $e_r$ selects the unique vanishing restricted leg on block $b$ for every $r \in S \cap A_b^{(2)}(P)$. Consequently, whenever any block $b \in \{1, \dots, 216\}$ satisfies $|A_b^{(3)}(P)| + |A_b^{(2)}(P)| < 7$, **no** single-leg-per-product pass of any width $|S| \le R$ and any axis assignment $e$ can produce an exact decomposition of $T_4$.
2. **Zero-Jacobian $0 \times 0$ saddle on $A_b^{(1)}(P) \cup A_b^{(0)}(P)$:** For every product $r \in A_b^{(1)}(P) \cup A_b^{(0)}(P)$ and every mode $a \in \{0, 1, 2\}$, at least one of the two paired restricted legs $u_{b,r}^{(b')}$ or $u_{b,r}^{(c')}$ vanishes, so the restricted partial derivative $\Pi_b(\partial P / \partial L_r^{(a)}) = 0$ vanishes identically across all three modes $a \in \{0, 1, 2\}$. Pre-seeding rank-2 $2 \times 2$ diagonal entries on the $3 - d$ vanishing restricted legs of $7 - |A_b^{(3)}(P)| - |S \cap A_b^{(2)}(P)|$ donor products in $S \cap (A_b^{(1)}(P) \cup A_b^{(0)}(P))$ lifts each seeded donor into $A_b^{(2)}$ (or $A_b^{(3)}$) so Pass 0 acquires nonzero restricted Jacobian columns on block $b$ ([`TrySeedExactWindowDonors`](../../src/BlockRecruit/WindowClosure.cs)).

*Proof.* (1) Under a single-leg edit on mode $e_r$ of product $r \in S$, the two paired restricted vectors $u_{b,r}^{(e'_ r)}$ and $u_{b,r}^{(e''_ r)}$ remain unchanged. Product $r$ can therefore be active on block $b$ after the pass only if both $u_{b,r}^{(e'_ r)} \ne 0$ and $u_{b,r}^{(e''_ r)} \ne 0$, which requires $r \in A_b^{(3)}(P) \cup A_b^{(2)}(P)$ (and for $r \in A_b^{(2)}(P)$ requires $e_r$ to be the unique mode with $u_{b,r}^{(e_r)} = 0$). Untouched products $r \notin S$ remain active iff $r \in A_b^{(3)}(P)$, giving $|A_b^{\max}(S, e)| \le |A_b^{(3)}(P)| + |S \cap A_b^{(2)}(P)|$; Winograd's bound $R_{\mathbb{F}}(\langle 2, 2, 2 \rangle) = 7$ completes the claim.

(2) If $r \in A_b^{(1)}(P) \cup A_b^{(0)}(P)$, at least two of $(u_{b,r}^{(0)}, u_{b,r}^{(1)}, u_{b,r}^{(2)})$ are zero; thus for every $a \in \{0, 1, 2\}$, $\{b', c'\} = \{0, 1, 2\} \setminus \{a\}$ contains at least one zero restricted leg, making $u_{b,r}^{(b')} \otimes u_{b,r}^{(c')} = 0 \in \mathbb{F}^{16}$ and hence $\Pi_b(\partial P / \partial L_r^{(a)}) = 0$. $\square$

---

## 4. Empirical audit on the `3bf26eff` lower-rank archive and twelve `R40` to `R46` four-law seeds

Across the one-hour `--skip-47` lower-rank checkpoint (`round 2,490,644`), Proposition 1(3)–(4) certifies $\kappa_2(P) \in [3, 6]$ simultaneous two-leg products (versus $\kappa_{2, 1}(P) \in [8, 15]$ under single-coordinate first-leg edits) on the minimum-error feasible leaders at ranks $40$ through $45$, while Proposition 2 explains why `0 / 85` flat-screen-viable width-24 exact windows on the top $12$ lower-rank lanes passed raw `CanCloseAll216InOnePass` before donor pre-seeding (`57 / 85` viable immediately after `TrySeedExactWindowDonors`, including `57 / 60 = 95.0%` across the four leading rank-46 `orbit/Split` and `orbit/Skew` lanes at $8$ to $10$ errors).

Simultaneous four-criterion optimization ([`BlockNeed4Law` / `IsBlockClean4Law`](../../src/BlockRecruit/CleanBlocks.cs) + incremental dual-frame four-law-guarded GPU fibre descent [`CleanGuard`](../../src/LivePrime/ModeSolver.cs) + exhaustive standalone scalar, sparsity-preferring plateau, and exact tensor-preserving proportional-leg $\mathrm{GL}_ 2(\mathbb{F}_ p)$ two-product shear CPU descent [`PolishCleanRecordCpu`](../../src/BlockRecruit/CleanDescent.cs)—where whenever $L_{t_1}^{(a)} = \lambda L_{t_2}^{(a)}$, setting $L_{t_1}^{(b)\ast} = L_{t_1}^{(b)} + s L_{t_2}^{(b)}$ and $L_{t_2}^{(c)\ast} = L_{t_2}^{(c)} - s\lambda L_{t_1}^{(c)}$ preserves $P(\theta)$ identically across all $4,096$ entries while rotating restricted $2 \times 2$ factor bases out of 1-coordinate local minima) establishes twelve explicit finite-field candidates across **every rank** $40 \le R \le 46$ passing global feasibility (`(16, 16, 16)` leg spans, `(R, R, R)` paired ranks, $\ge 64$ matrix-rank sums) and **all four local $\langle 2, 2, 2 \rangle$ conditions simultaneously (`0 / 0 / 0 / 0` failures across all $216$ blocks)** in [`fixtures/field/clean_lower40_45.json`](../../fixtures/field/clean_lower40_45.json) (notably, both rank-40 seeds reproduce **all $64$ target multiplication monomials** with zero target holes):

| Clean seed (`fixtures/field/clean_lower40_45.json`) | Field | Errors | Local failures (act / span / paired / rank-sum) | Exact blocks | Missing target terms |
|---|---|---:|---|---:|---:|
| Rank 40 `tied/H4` | $\mathbb{F}_ {11}$ | $133$ | $0 / 0 / 0 / 0$ | $32 / 216$ | $0$ |
| Rank 40 `tied/H8` | $\mathbb{F}_ 7$ | $140$ | $0 / 0 / 0 / 0$ | $36 / 216$ | $0$ |
| Rank 41 `orbit/Cycle` | $\mathbb{F}_ 7$ | $129$ | $0 / 0 / 0 / 0$ | $16 / 216$ | $7$ |
| Rank 41 `orbit/SplitS3` | $\mathbb{F}_ {11}$ | $137$ | $0 / 0 / 0 / 0$ | $11 / 216$ | $2$ |
| Rank 42 `tied/SkewS3` | $\mathbb{F}_ {11}$ | $76$ | $0 / 0 / 0 / 0$ | $8 / 216$ | $12$ |
| Rank 43 `orbit/Cycle` | $\mathbb{F}_ 7$ | $105$ | $0 / 0 / 0 / 0$ | $38 / 216$ | $1$ |
| Rank 44 `orbit/Skew` | $\mathbb{F}_ 7$ | $76$ | $0 / 0 / 0 / 0$ | $9 / 216$ | $17$ |
| Rank 44 `loop/H8` | $\mathbb{F}_ {13}$ | $83$ | $0 / 0 / 0 / 0$ | $10 / 216$ | $10$ |
| Rank 45 `tied/A4` | $\mathbb{F}_ 7$ | $60$ | $0 / 0 / 0 / 0$ | $24 / 216$ | $14$ |
| Rank 45 `orbit/Split` | $\mathbb{F}_ {11}$ | $65$ | $0 / 0 / 0 / 0$ | $54 / 216$ | $4$ |
| Rank 46 `orbit/Split` | $\mathbb{F}_ 7$ | $39$ | $0 / 0 / 0 / 0$ | $101 / 216$ | $2$ |
| Rank 46 `orbit/Skew` | $\mathbb{F}_ {11}$ | $42$ | $0 / 0 / 0 / 0$ | $105 / 216$ | $1$ |

Pre-ceiling four-law cross-prime transfer rescue ([`CrossPrimeTransfer.cs`](../../src/LivePrime/CrossPrimeTransfer.cs)) and multi-wave CPU polishing extend these controls to all $21$ `(Rank 40..46, Prime 7/11/13)` slots in [`fixtures/field/lower_frontier40_46.json`](../../fixtures/field/lower_frontier40_46.json) (including `R42 F7 = 121`, `R42 F13 = 91`, `R44 F11 = 81`, `R45 F13 = 78`, and `R46 F13 = 42` four-law errors alongside the `R46 F11 = 8` feasible-error leader).

> [!IMPORTANT]
> **Scope limitation.** Propositions 1 and 2 constrain **single simultaneous steps** from a fixed parent factorization $P(\theta)$ under the stated per-product leg-edit models (at most one leg per product in Proposition 2; at most two legs on $S_2$ and one leg on $S_1$ in Proposition 1(3)). Multi-step trajectories, unrestricted three-leg replacements, and distinct starting factorizations are not constrained by $\kappa_2(P)$, and the approximate finite-field clean seeds in `fixtures/field/clean_lower40_45.json` are structural search controls rather than exact rank upper bounds over $\mathbb{F}_ p$ or $\mathbb{Q}$.

---

## Implementation limits

The [fixed-support search](../../src/Subproblems/SupportCover.cs) uses one 128-bit mask per product and fixed axis. It counts every invisible and cold coordinate. If more than 128 non-cold invisible coordinates remain, it solves the covering problem on the first 128. The resulting lower bound applies to the full set. In this case `IsExact` is false and `UpperBound` is the product count plus one, indicating that the search has no certified full cover. For inputs that fit in the masks, budget exhaustion can also leave distinct lower and upper bounds.

## Verification

Run on CPU from a fresh checkout with the `.NET 11` SDK:

```sh
dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
dotnet run --project tools/ChecksDefect -- --lower
```
