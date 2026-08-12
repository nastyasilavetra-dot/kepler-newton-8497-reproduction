# K2 — Noisy-context robustness


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_42b6c8c48a29", "created_at": "2026-07-31T13:02:00+00:00", "title": "Corrected sealed scope and decision rule"}
-->
**Corrected sealed target.** K2 tests the regression noise-response curve in **Figure 5-left at the paper's `D=10^5` convention**, restricted to 1,000 training trajectories. It is not an exact Figure 4 reproduction and does not claim the classification comparison, all five training-data scales, a held-out input-perturbation sweep, or training-seed generality.

The six preregistered training-noise conditions are `σ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1.0}`. Every condition uses the released 2-layer, 1-head, 32-dimensional continuous GPT; AdamW with `(β₁, β₂)=(0.9,0.999)`, `ε=1e-8`, and zero weight decay; 20,001 inclusive updates; seed 1; and the same ordered data generated once from NumPy's legacy `RandomState(1)`. Indices `[0,1000)` are training trajectories and `[1000,2000)` are held out. The paper-token label is 100,000 positions; shifted next-state training actually supplies 99,000 input/target pairs.

The primary endpoint is mean Euclidean position error over the 50 autoregressively generated points after conditioning on the first 50, averaged over all 1,000 fixed held-out trajectories. A separately seeded 500-sample-with-replacement endpoint is retained only as a released-code comparator. The primary preregistered test asks whether `σ=0.1` beats both `σ=0` and `σ=1` with paired 95% bootstrap confidence intervals and a material relative reduction exceeding 10%, conditional on the sealed seed-1 realization.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_8f0943c781af", "created_at": "2026-07-31T13:02:00+00:00", "title": "K2 CPU smoke — verified harness, no scientific verdict"}
-->
**Status: the per-condition harness smoke is verified; K2 itself is not yet reproduced or refuted.**

The exact independently reviewed staged patch had SHA-256 `8f0943c781afb09192ef15124bd4f6c77250eb2eff549c385191c267a7f939e8` and was subsequently committed as `c95c08d8acf1eeeb10fe9dc4444161c70acb527f`. Before execution, 94 repository tests passed; latest Ruff lint and formatting checks passed for all K2-owned files; and independent reviewers passed numerical parity, path/provenance/transaction behavior, producer/verifier agreement, and the complete schema-mutation matrix.

The sealed smoke used CPU, `σ=0.1`, 64 training trajectories, 64 held-out trajectories, batch size 16, and 51 updates. Trackio `0.31.5` logged locally under project `kepler-newton-k2-smoke`; telemetry is explicitly marked as non-aggregate evidence. The promoted bundle contains exactly six expected files, no `.k2-incomplete`, no `failure.json`, and no partial directory. Independent replay passed **166/166 checks**, including authenticated source loading, regenerated data, strict `torch.load(..., weights_only=True)`, initial/final model-state hashes, all train and held-out predictions, metric recomputation, and final-minibatch MSE.

Smoke diagnostics:

- held-out full-64 mean 50-step position error: `1.7340972574`;
- held-out median position error: `1.7542372212`;
- held-out global R²: x `−0.6070341834`, y `−0.6038531218`;
- final clean next-state test MSE: `0.2739314735`;
- initial model-state SHA-256: `e81b90e6653baef5e945f31769a1a0840ada0c919f1e4e813a7d4c1423c6e25a`;
- final model-state SHA-256: `41dc46a3ed5be5522c2e7616aff702506a2d86358abfcea02de04b344d786ff2`.

Bundle SHA-256 values: `artifacts.json` `0507f7a531a2e32382b278f23ae49e6c720dc469b1afea9173569d4535c2534b`; `checkpoint.pt` `7a182d9ddda2220fdbf6a164c92896b0e73a7dd2a6fac7dc26fd081c4e0fa6df`; `config.json` `eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26`; `diagnostic.png` `b5a4fd0fa1c11f2b41e9382b3f95541fa233047f6f64e99e7983fff39947d3b7`; `evidence.npz` `e276df3a7c2b408d749968b2599b1aafc8fe2204e0385afd5b0e5902c5341fd7`; `summary.json` `b27267ec82c683583b42bff63b3c6e6ed857ebd321cf89d95ec78754a786fe67`.

**Scope limit.** This 51-update CPU smoke is deliberately weak and has `supports_claim_verdict=false` and `eligible_for_confirmatory_aggregate=false`. It tests execution and evidence integrity, not the paper's noise-robustness claim. This host has no CUDA device; Apple MPS is not eligible for the sealed confirmatory protocol. The six 20,001-update CUDA conditions have not run, and the six-run paired-bootstrap aggregate layer remains to be implemented and independently reviewed before any K2 verdict is possible.


---
<!-- trackio-cell
{"type": "dashboard", "id": "cell_c95c08d8acf1", "created_at": "2026-07-31T13:02:00+00:00", "title": "K2 local smoke dashboard", "dashboard_project": "kepler-newton-k2-smoke"}
-->
**🎯 Trackio dashboard** `kepler-newton-k2-smoke`

trackio-local-dashboard://kepler-newton-k2-smoke

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_k2final20260731b", "created_at": "2026-07-31T18:30:00+00:00", "title": "K2 FINAL VERDICT: support"}
-->
# ✅ K2 FINAL VERDICT — **SUPPORT**

All six preregistered noise conditions completed on fresh single-use Modal T4 containers (sealed 20,001 updates, seed 1, shared initial-state hash `742662a8…c6e25a`); every source bundle producer-verified 169/169 and replayed 169/169 in independent fresh containers.

Sealed 10,000-replicate paired bootstrap (seed 8497): primary **σ=0.1 beats σ=0** (relative error reduction **39.78%**, CI [35.55%, 43.70%]; difference CI [−0.07655, −0.05751]) **and beats σ=1** (**88.25%**, CI [87.67%, 88.80%]; difference CI [−0.78161, −0.74391]). Both gates clear both comparators → `verdict: support`. Descriptive optimum σ=0.03 at 100% bootstrap mass.

Final independent fresh-container aggregate replay (Modal app `ap-cVHfzwvQsiFvekxPkVEvDJ`): **31/31 checks, 0 failures, `support`, training disabled** — receipt `receipts/k2_fresh_aggregate_verify_ap-cVHfzwvQsiFvekxPkVEvDJ.json`. Full numeric table and hash chain on the `kepler-newton-k2` page. Conditional on seed 1 at the paper's `D=10^5` convention; `released_random500` excluded. Total Modal spend ≈ $0.63.
