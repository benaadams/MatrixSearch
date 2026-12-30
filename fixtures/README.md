# Reference formulas

The search and CPU checks read these small mathematical inputs directly. A fresh run does not require a previous campaign.

| File | Contents |
|---|---|
| [rank48.json](rank48.json) | The 48 rational products used for the reference decomposition and its deformations. |
| [laurent48.json](laurent48.json) | Coefficients of the one-parameter family used by the reconstruction controls. See the [exact family proof](../proofs/Family48/Family.md). |
| [rank7.json](rank7.json) | Two seven-product formulas for 2×2 multiplication used to construct walk starts. |
| [binary47.json](binary47.json) | The 47 binary exchanges of the rank-47 control. The walk also reads the original factors from the pinned schemes submodule and verifies all 48 identities over the binary field. |

The live solver also starts from the [field](field/) and [orbit](orbits/) factor tables (including the 12 initial four-law lower-rank controls in [`field/clean_lower40_45.json`](field/clean_lower40_45.json) and the complete 21-slot `R40`–`R46` $\times$ $\{\mathbb{F}_ 7, \mathbb{F}_ {11}, \mathbb{F}_ {13}\}$ polished frontier and low-error `FeasibleBest` seeds in [`field/lower_frontier40_46.json`](field/lower_frontier40_46.json)). The [partial formulas](partial.json) are input to the joint repair search. The [regression inputs](checks/) exercise symmetry, residual screening and the numerical border profile in `tools/ChecksDefect`.

Campaign checkpoints, population histories and benchmark outputs stay in the ignored root directories. If a local discovery audit is present, the live worker can also import its orbit and GPU starts.
