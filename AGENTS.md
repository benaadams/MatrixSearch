# AGENTS.md — Contributor and Agent Guidelines for MatrixSearch

MatrixSearch investigates exact bilinear algorithms for $4 \times 4$ matrix multiplication $\langle 4, 4, 4 \rangle$ over $\mathbb{Q}$ in the open rank interval $40 \le R \le 47$, combining `.NET 11` C# symbolic algebra, CUDA search kernels, and OR-Tools CP-SAT workers.

---

## 1. Build, layout, and verification workflow (`.NET 11`)

- **SDK and language settings:** [`global.json`](global.json) pins `.NET 11.0.100`, [`Directory.Build.props`](Directory.Build.props) sets `TargetFramework=net11.0`, `LangVersion=15`, `Configuration=Release` by default, and `AppendTargetFrameworkToOutputPath=false`, and [`MatrixSearch.slnx`](MatrixSearch.slnx) compiles `MatrixSearch` once while the 37 check, xUnit test, and BenchmarkDotNet projects reference the production assembly via `InternalsVisibleTo`. Seven large read-only solver tables copy to `bin/tables/` (verified by SHA-256 on first use), and `Build.cs` stages the host CP-SAT worker in `bin/LiveSat/` alongside the 15 `matrix_*` CUDA libraries. Core search modules are organized under focused subdirectories (`src/LivePrime/`, `src/BlockRecruit/`, `src/Subproblems/`, `src/LiveJoint/`, `src/FullRepair/`).
- **Build everything (managed + LiveSat + incremental CUDA libraries on Windows and Linux):**
  ```sh
  dotnet run --file Build.cs
  ```
  `Build.cs` records SHA-256 input stamps in `bin/LiveSat/.build-stamp` and `bin/.cuda-stamp` so unchanged `LiveSat` and `.cu` / `.cuh` translation units are skipped automatically (pass `-- --rebuild` to force full native recompilation, `-- --native-only` to build only `LiveSat` and CUDA modules without recompiling `MatrixSearch.dll`, or `MATRIX_CUDA_JOBS=1` for serial `nvcc` compilation). When running from a source checkout, `MatrixSearch` also checks these stamps at GPU/SAT startup and automatically invokes `Build.cs` if any required `matrix_*` library or `LiveSat` worker is missing or outdated (`MATRIX_SKIP_AUTO_BUILD=1` disables automatic rebuilds).
- **Managed-only build, solution build, xUnit tests, and CPU benchmarks (no CUDA toolchain required):**
  ```sh
  dotnet run --file Build.cs -- --managed-only
  dotnet build MatrixSearch.slnx -c Release -warnaserror -p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true
  dotnet test tests/MatrixSearch.Tests -c Release --no-build
  DOTNET_EnableHWIntrinsic=0 dotnet test tests/MatrixSearch.Tests -c Release --no-build
  dotnet run --project benchmarks/MatrixSearch.Benchmarks -c Release -- --filter '*' --job short
  ```
- **Linux CUDA container (x64 or arm64):** `docker build -t matrixsearch -f docker/linux-cuda.Dockerfile docker`, then run the commands above inside it with `--gpus all` as shown in the [build guide](docs/running.md#build-and-test).
- **Zero-warning code-style gate:** All C# edits in `src/` and `tools/` must build cleanly with **0 warnings and 0 errors** under `-p:EnforceCodeStyleInBuild=true -p:GenerateDocumentationFile=true` (enforced automatically by `Build.cs`).
- **File-based `.NET 11` C# verifiers:** Run standalone and `#:project`-backed C# research apps directly from the repository root with `dotnet run --file <path>.cs`:
  ```sh
  dotnet run --file tools/CheckMath.cs
  dotnet run --file tools/Rank47/Corrections/Profiles.cs
  dotnet run --file tools/Rank47/Corrections/Loops.cs
  dotnet run --file tools/Rank47/Corrections/Subproblems216.cs
  dotnet run --file tools/Rank47/Corrections/ProjectedSupportCheck.cs
  dotnet run --file tools/Rank47/Corrections/WittJetAndHeightCheck.cs
  dotnet run --file tools/Rank47/Corrections/Span.cs
  dotnet run --file tools/Rank47/Corrections/Planes.cs
  dotnet run --file tools/Rank47/Corrections/Intrinsic.cs -- --degree 10
  dotnet run --file tools/Rank47/Corrections/Jets.cs -- --export tmp/RankAffine.json
  ```
- **Core proof and runtime regression checks:**
  ```sh
  dotnet run --project tools/Rank47/Certificate -- tools/Rank47/ExactBorder/border47.json tools/Rank47/Geometry/exact.json tools/Rank47/Corrections/reduced.json
  dotnet tools/ChecksQuotient/bin/ChecksQuotient.dll --allocation
  dotnet tools/ChecksDefect/bin/ChecksDefect.dll --lower-cpu
  dotnet tools/ChecksDefect/bin/ChecksDefect.dll --worker-results
  dotnet run --project tools/ChecksSat -c Release --no-build
  ```

---

## 2. Mathematical rigor and repository hygiene

1. **Exact 4,096-entry rational verification is mandatory for rank claims.** Every claimed rational rank $R$ algorithm must pass exact arbitrary-precision integer or rational (`BigInteger` / `Rational`) verification across all $16 \times 16 \times 16 = 4,096$ coordinates of $\mathrm{tr}(XYZ)$.
2. **Keep mathematical categories strictly separate:**
   - **Border rank** ($\underline{R}_ {\mathbb{Q}}(T_4) \le 47$, $P(t) \equiv t^2 T_4 \pmod{t^3}$ before division, hence $t^{-2}P(t) = T_4 + O(t)$) does **not** establish ordinary rank $R_{\mathbb{Q}}(T_4) \le 47$.
   - **Finite-field identities** (over $\mathbb{F}_ 2$ or $\mathbb{F}_ p$) require a verified exact lift to $\mathbb{Q}$ before implying anything in characteristic zero.
   - **Partial monomial identities** (e.g., $61$ of $64$ monomials in [`fixtures/partial.json`](fixtures/partial.json)) and **floating-point stationary points** are research diagnostics, not rank upper bounds.
   - **Local or restricted-family exclusions** (fixed binary reductions mod $4$, fixed starting blocks $(X, M, S)$, fixed parent replacement bounds, or specific $G$-invariant orbit layouts) must always state their exact hypotheses and never be overstated as unrestricted lower bounds on $R_{\mathbb{Q}}(T_4)$.
3. **Do not commit campaign state or scratch outputs.** Keep checkpoints, SQLite archives, temporary exports, and local proof dumps inside git-ignored directories (`results/`, `output/`, `tmp/`). Never overwrite or mutate an active live campaign directory during isolated testing; work on a separate copy.

---

## 3. Keeping documentation and theorem files up to date (Mandatory)

This repository is public. Whenever you prove a mathematical result, port a Python script to `.NET 11` C#, or modify search behavior, **you must update the documentation in the same change or follow-up documentation commit**:

1. **Separate genuine original discoveries from previously published results:**
   - **Original theorems and certified discoveries (`docs/theorems/*.md`):** Every genuine mathematical theorem, exact construction, or exhaustive structural obstruction established in this repository—and not previously covered in published literature—must be documented in **its own dedicated Markdown file** under [`docs/theorems/`](docs/theorems/README.md), added to the catalog table in [`docs/theorems/README.md`](docs/theorems/README.md), and cross-linked from relevant overview pages. Each theorem file must include:
     - Precise hypotheses, field/ring of validity ($\mathbb{Q}$, $\overline{\mathbb{Q}}$, $\mathbb{Z}_ {(p)}$, $\mathbb{F}_ p$, or arbitrary $\mathbb{F}$), and explicit scope limitations.
     - Complete proof or exact certificate structure.
     - Reproducible `.NET 11` C# verification command(s) runnable on CPU from a fresh checkout whenever possible.
   - **Previously established theorems and external bounds (`docs/known-bounds-and-foundations.md`):** Existing theorems, classical algebraic identities, and external rank or border-rank bounds from the research literature belong in the combined reference [`docs/known-bounds-and-foundations.md`](docs/known-bounds-and-foundations.md) with a **direct link to the published paper, arXiv/preprint URL, or upstream verification repository**.
2. **Use GitHub-compatible LaTeX math formatting:**
   - Format mathematical expressions using [GitHub's native MathJax subset](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) (applying equally to `.md` files and GitHub PR/issue bodies):
     - **Disallowed macros and CommonMark backslash escapes:** Never use `\operatorname{...}`, `\DeclareMathOperator`, `\newcommand`, `\def`, or `\colorbox` (GitHub's MathJax filter blocks them with `The following macros are not allowed`). Write operator names with `\mathrm{...}` instead—for example `\mathrm{rk}(J)`, `\mathrm{span}`, `\mathrm{tr}`, `\mathrm{GL}`, `\mathrm{im}`, `\mathrm{vec}`, `\mathrm{prim}`, `\mathrm{char}`, `\mathrm{sort}`. Avoid backslash-escaped ASCII punctuation inside inline `$...$` (such as `\,`, `\;`, `\!`, `\{`, `\}`, `\|`), which CommonMark unescapes before MathJax runs (turning `\mathrm{rk}\, J` into `rk,J` and `\{` into grouping `{`); prefer `\mathrm{rk}(J)`, `\lbrace ... \rbrace`, `\lVert ... \rVert`, and `\lvert ... \rvert`.
     - **Never place `$...$` inside Markdown link labels `[link text](url)`:** GitHub's math renderer skips `<a>` link text and displays raw `$...$` source. Use plain text or Unicode (`F₁₁`, `⟨2, 2, 2⟩`, `2 × 2`, `16 × 16`, `Strassen²`) inside `[...]`, or move the `$...$` formula outside the link brackets.
     - **Inline `$...$` delimiter boundaries:** Keep no space immediately after an opening `$` or before a closing `$`. An opening `$` must be preceded by whitespace or start-of-line, never by `-`, `–`, `—`, `*`, `_`, `[`, or alphanumeric characters (write `rank-48` or `rank $R$`, never `rank-$48$` or `rank-$R$`; write `2 to 3`, never `$2$–$3$`; write `**10**` or `$\mathbf{\ge 12}$`, never `**$10$**` or `**$\ge 12$**`). Never wrap bare `$...$` directly inside parentheses as `($...$)` (GitHub's currency heuristic suppresses expressions such as `($72 + 10(47 - R)$)`); put parentheses inside math `$(...)$` or include prose inside the parentheses `(up to $...$)`.
     - **Markdown emphasis vs. LaTeX subscripts:** Never wrap theorem statements, list items, or clauses containing `$...$` in outer `*...*` or `_..._` Markdown italics (GitHub's parser skips `$...$` inside `<em>`), and avoid literal `*` inside `$...$` (use `\star`, `\ast`, `\times`, or `\cdot`). Whenever an inline-math subscript `_` immediately follows punctuation (`}`, `)`, `]`, `|`, `'`), place a space after `_`—for example `\mathbb{F}_ p`, `\mathcal{M}_ {48}`, `\mathrm{rk}_ {64 \times 64}`, `\|T_4 - P\|_ 0`, `(BA)_ {r,s}`—so CommonMark does not treat `}_` or `|_` as a left-flanking `_..._` italic opener across formulas.
     - **Display equations:** Fence with `$$` alone on their own lines and surround by blank lines:
       ```markdown
       $$
       T_4 = \sum_{r=1}^{R} U_r \otimes V_r \otimes W_r.
       $$
       ```
     - Escape literal currency dollar signs as `\$` outside code spans (and wrap shell variables like `$blas` in backticks), and avoid raw HTML tags or non-standard TeX packages inside `$...$` / `$$...$$`.
3. **Keep `.NET 11` C# commands primary after Python-to-C# ports:**
   - Whenever a Python research, audit, or proof-replay script is ported to `.NET 11` C# (e.g., under `tools/Rank47/Corrections/*.cs` or `proofs/`), update [`README.md`](README.md), [`proofs/README.md`](proofs/README.md), [`docs/theorems/`](docs/theorems/README.md), [`tools/Rank47/README.md`](tools/Rank47/README.md), and [`tools/Rank47/Corrections/README.md`](tools/Rank47/Corrections/README.md) so command blocks lead with `dotnet run --file ...` (retaining Python scripts only as optional independent cross-checks where useful).
4. **Sync operational docs with code changes:**
   - Changes to engine shares, floors, batch sizes, CP-SAT wire protocols, loop/orbit solvers, or CLI flags must be reflected in [`docs/rank-search.md`](docs/rank-search.md), [`docs/running.md`](docs/running.md), and [`tools/Rank47/README.md`](tools/Rank47/README.md).

---

## 4. Performance, SIMD, and allocation guidelines

Hot CPU paths in `src/` and `tools/` feed GPU and SAT workers and should remain allocation-minimized and tuned across **AVX-512, AVX2, ARM64 Neon / SSE (128-bit), and scalar**:

1. **Prefer safe SIMD over `unsafe` and `Unsafe`:**
   - Use `Span<T>` / `ReadOnlySpan<T>` with `MemoryMarshal.Cast<T, Vector512<T>>` (and `Vector256<T>` / `Vector128<T>`), slicing all loop spans to the same `[..vecLen]` before `for (int i = 0; i < vecLen; i++)`. RyuJIT eliminates every inner-loop bounds check and fuses memory operands (`vfmadd231pd`, `vpshufb`, `vpmuludq`) without `unsafe` pointers or `Unsafe` helpers.
   - Only retain `unsafe` where interop requires it (for example P/Invoke `fixed` pinning to CUDA libraries).
2. **Maintain cross-ISA parity (AVX-512, AVX2, Neon / SSE, scalar):**
   - Always guard `Vector512`, `Vector256`, and `Vector128` code behind `*.IsHardwareAccelerated` or specific ISA `IsSupported` checks (`Avx512F`, `Avx512BW`, `Avx2`, `Fma`, `Ssse3`, `Sse2`, `AdvSimd.Arm64`); never execute `Vector512` unconditionally on non-AVX-512 hosts.
   - Prefer single-instruction lane permutes (`Avx512F.Shuffle`, `Avx.Permute`, `Avx2.Permute4x64`, `Sse2.Shuffle`, `AdvSimd.ExtractVector128`) and lookup-table shuffles (`vpshufb` / `pshufb` / Neon `TBL` via [`PrimeFieldSimd.SmallModTable`](src/PrimeFieldSimd.cs)) over `Vector512.Shuffle` / `Vector256.Shuffle` with runtime index vectors, which emit multi-instruction masked permutes.
   - Verify correctness across all four ISA tiers before committing:
     ```sh
     dotnet test tests/MatrixSearch.Tests -c Release --no-build
     DOTNET_EnableAVX512=0 dotnet test tests/MatrixSearch.Tests -c Release --no-build
     DOTNET_EnableAVX2=0 dotnet test tests/MatrixSearch.Tests -c Release --no-build
     DOTNET_EnableHWIntrinsic=0 dotnet test tests/MatrixSearch.Tests -c Release --no-build
     ```
3. **Allocation and scratch-buffer discipline:**
   - Use small `[InlineArray]` structs (`InlineBuf4`/`8`/`16`/`32`/`48`/`64`/`256<T>` in [`src/PrimeFieldSimd.cs`](src/PrimeFieldSimd.cs)) instead of `stackalloc` for small fixed scratch buffers to avoid GS security cookies and dynamic stack probes.
   - Do **not** place large `[InlineArray]` structs (e.g., 4,096 elements) with `= default` on hot paths—the stack probe and prologue zeroing hurt throughput; rent from `ArrayPool<T>.Shared` or reuse a caller-owned workspace instead.
   - Return `ArrayPool<T>.Shared` rentals directly on the normal path without wrapping them in `try`/`finally`. Avoiding exception-handling funclets prevents register-spilling barriers on hot paths, and letting the pool replace an array on an exceptional abort is negligible compared to exception overhead.
   - Keep steady-state inner loops at **0 B** managed allocation (no per-call LINQ, delegates/closures, jagged `T[][]`, or temporary `BigInteger` allocations when `int`/`long`/`Int128` or pooled buffers suffice).
4. **Algorithmic and arithmetic best practices:**
   - **Eliminate `% p` integer division in inner loops:** use [`PrimeFieldSimd`](src/PrimeFieldSimd.cs) small-prime shuffle tables for $p \le 15$, shift-add Mersenne reduction for $p = 2^{31} - 1$, Granlund–Montgomery odd inverses for divisibility tests, and precomputed magic reciprocals for general primes.
   - **Eliminate cache and bandwidth walls first:** favor cache/register blocking (e.g., Compact-WY blocked Householder QR, multi-fibre register-resident tensor contractions, 64-byte-aligned hybrid sparse/dense elimination, symmetric Gram construction) over isolated micro-tweaks.
   - **Preserve numerical and exactness contracts:** never introduce FMA into bit-exact replay/verification routines (such as `LiveQR.Replay`), never alter documented trajectory reduction orders (such as `LiveSchedule.Als`), and never replace numerically required Householder QR with ill-conditioned normal equations.
5. **Measure, inspect JIT assembly, and respect RyuJIT limits:**
   - Benchmark every optimization before and after with `dotnet run --project benchmarks/MatrixSearch.Benchmarks -c Release -- --filter '<pattern>' --job short`, and check the generated disassembly (`FullOpts`) to verify hoisted constants, eliminated bounds checks, zero unexpected register spills, and proper inlining.
   - Keep hot methods compact and split cold ISA fallbacks, slow overflow paths, or rare `BigInteger` paths into `[MethodImpl(MethodImplOptions.NoInlining)]` helpers so RyuJIT does not exhaust its inline budget; mark tiny SIMD primitives `[MethodImpl(MethodImplOptions.AggressiveInlining)]`.
   - Always trust measurements over intuition—revert changes that regress benchmark timing even if they look shorter in source or assembly (for example, cross-lane `vhaddpd` reductions can regress on Zen 5 compared to `Vector512.Sum`).
   - Update the CPU benchmark table in [`docs/running.md`](docs/running.md) whenever optimizations materially move the reported numbers.
