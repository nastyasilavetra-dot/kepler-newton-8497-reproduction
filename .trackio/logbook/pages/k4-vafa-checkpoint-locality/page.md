# K4 — Vafa checkpoint locality


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_59b77015e830", "created_at": "2026-07-18T01:30:16+00:00", "title": "Claim and decision rule"}
-->
**Challenge claim.** The original Vafa et al. planetary-transformer embeddings have poor fine spatial locality despite large-scale training, with x/y linear-probe R² around 0.86 (Section 2, Figure 2).

**Confirmatory design.** Retrieve `next_token.zip` from the [Drive folder](https://drive.google.com/drive/folders/1qfdwQE2LpeZ1shGyrbX5y4xwze-DLbCF) linked by both the Newton–Kepler repository and the original [`keyonvafa/inductive-bias-probes`](https://github.com/keyonvafa/inductive-bias-probes) repository; record archive/checkpoint SHA-256 and state-dict configuration. Run the paper’s copied Figure 2 harness without retraining, then independently recompute x/y probes through the original MIT-licensed loader path because the copied config/model code is not byte-identical. Compare true-versus-decoded position diagnostics and use held-out bins or points where technically possible.

**Decision rule.** `verified` requires authenticated checkpoint evidence in the reported neighborhood plus visibly poor fine locality. If the checkpoint cannot be authenticated or retrieved, the verdict is `inconclusive`; our own substitute model cannot answer this claim.
