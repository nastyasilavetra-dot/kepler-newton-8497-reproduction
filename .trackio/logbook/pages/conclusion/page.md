# Conclusion


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_10288be24b33", "created_at": "2026-07-18T01:30:18+00:00", "title": "Reserved final synthesis"}
-->
This page is reserved for the final four-claim verdict table, costs, limitations, deviations from the pre-registration, and links to immutable Jobs and Bucket artifacts. It contains no verdict before scaled evidence exists.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_8acccda37ac9", "created_at": "2026-07-18T12:38:05+00:00", "title": "In-progress summary — 1/25 K1 points complete"}
-->
This is an in-progress independent reproduction of *From Kepler to Newton*. The K1 experiment tests whether the spatial organization reported for learned token embeddings follows the paper's scaling law across a 5×5 grid of vocabulary sizes and training-set sizes. One of the 25 required K1 grid points is complete; no K1 verdict has been assigned. K2–K4 have not yet been run.

The completed `V=64, D=64, seed=1` point used the exact released 20,001-update schedule on one NVIDIA L4. The paper-style maximum in-sample R² was `0.9945916`, compared with `0.9946554` predicted by the notebook's fitted law. The Job and all persisted artifacts were independently verified. A stricter final-embedding held-out probe scored `0.5407911`; it is reported as an additional diagnostic, not as a replacement for the paper's metric.

Next, the remaining 24 K1 grid points will be run with the same sealed protocol and combined into the paper-style scaling fit. The logbook will remain explicitly marked in progress until that aggregate exists. Current evidence supports only this single grid point, not the full paper claim.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_66ede5f309f7", "created_at": "2026-07-18T13:27:33+00:00", "title": "Current summary — K1 Figure 3b complete"}
-->
This is an independent reproduction of *From Kepler to Newton*. The paper-style K1 Figure 3b experiment is now **25/25 grid points complete**: five vocabulary sizes crossed with five trajectory counts, all run from the same sealed seed-1 harness on NVIDIA L4 GPUs. K2–K4 have not yet been run.

The reproduced fit is `1 − R² = 0.8673 · D_tokens^(-1.2082) · V^(1.3213)` with R² `0.994668`; the released notebook's exact exponents are `1.152128` and `1.328039`, with R² `0.995420`. Its exact fixed law scores R² `0.992755` on our grid. The apparently larger free-fit amplitude is mostly an extrapolated slope/intercept effect: at the grid centre, the two fitted laws differ by 8.7%. More data improves the paper-style peak score in 19/20 adjacent comparisons, and larger vocabulary worsens it in 20/20. All 25 runs passed 2,017 integrity and provenance checks. Estimated wrapper cost was `$0.91`, with no retries.

**Scope matters:** this strongly supports the paper’s Figure 3 scaling result, but the broader preregistered K1 claim remains inconclusive. The continuous-coordinate control was not run, and the final held-out vocabulary trend is expected in only 13/20 comparisons. That held-out probe is also checkpoint-misaligned with the paper endpoint, which limits interpretation but was not itself an originally preregistered requirement.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_20260731c95c", "created_at": "2026-07-31T13:02:00+00:00", "title": "Current synthesis — K1 complete, K4 reproduced, K2 smoke verified"}
-->
The reproduction is now in a mixed state rather than the obsolete “K2–K4 not run” state recorded in the dated July 18 cells above.

- **K1:** the Figure 3b 5×5 paper-style grid is complete and strongly supports the reported scaling structure, with the previously recorded scope limits on the broader preregistered claim.
- **K4:** the authenticated released Vafa checkpoint reproduces the notebook's coordinate-probe scores (`x R²=0.8592202824`, `y R²=0.8586854403`) essentially exactly; its separately labelled held-out token-index probes also remain strongly positive.
- **K2:** the independently reviewed per-condition harness has passed a sealed 51-update CPU smoke with 166/166 replay checks. This is machinery evidence only: all six 20,001-update CUDA conditions and their paired-bootstrap aggregate remain unrun, so K2 has no scientific verdict.
- **K3:** not yet executed.

No four-claim final verdict table is assigned while K2 and K3 remain incomplete.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_087cf72ff722", "created_at": "2026-08-12T13:45:13+00:00", "title": "Final four-claim synthesis", "pinned": true, "pinned_at": "2026-08-12T13:46:03+00:00"}
-->
# FINAL CAMPAIGN SYNTHESIS

| Claim | Final state | Scope-correct reading |
| --- | --- | --- |
| **K1 — spatial smoothness / tokenization** | **Inconclusive for the broad preregistered claim** | The complete 5×5 seed-1 paper-style Figure 3b scaling experiment is reproduced and strongly supports that narrow result. The continuous-coordinate control was not run; the stricter final held-out vocabulary trend was mixed. |
| **K2 — noisy-context robustness** | **Support** | Across all six sealed 20,001-update CUDA conditions, σ=0.1 beat σ=0 by 39.78% (95% CI 35.55%–43.70%) and σ=1 by 88.25% (87.67%–88.80%); fresh aggregate replay passed 31/31 checks. Conditional on seed 1 at the paper's `D=10^5` convention. |
| **K3 — context length selects world model** | **Inconclusive; consistent non-support** | The expected direction appeared in the seed-1 full curve and all five endpoint seeds, but 0/5 seeds cleared the preregistered 0.20 gap. Neither support nor refutation. |
| **K4 — Vafa checkpoint locality** | **Reproduced for the released checkpoint** | Authenticated paper-style coordinate probes reproduced x R² `0.8592202824` and y R² `0.8586854403`; the token-index held-out extension remained positive but has narrower generalization meaning. |

**Campaign reading.** The evidence supports K2, reproduces the narrow K1 Figure 3b result and the K4 released-checkpoint result, and does not support the broad K1 or K3 claims under their preregistered rules. There is no honest single binary verdict for the paper as a whole; the claims separate cleanly when their scopes are kept intact.

Full records: [K1](#/k1-spatial-smoothness-and-tokenization), [K2](#/k2-noisy-context-robustness), [K3](#/k3-context-length-newton-vs-kepler), [K4](#/k4-vafa-checkpoint-locality), and [negative results](#/negative-results). The K3 page carries the compact machine-readable report, five-seed CSV, final figure, and deterministic evidence ZIP. Historical cells above remain dated provenance and are superseded only as current-status navigation.
