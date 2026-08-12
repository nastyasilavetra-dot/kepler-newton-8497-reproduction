# Kepler → Newton · K2


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_bb27477db338", "created_at": "2026-07-31T15:10:59+00:00", "title": "Current sealed K2 protocol (supersedes draft)"}
-->
# K2 — Moderate training noise and free-running Kepler robustness

> **Supersession note:** this current source-bound protocol replaces the earlier local 12:43 draft, which described obsolete 16/183 rollout and shortened-training settings. That draft was never published to the Space and is not evidence-authoritative.

## Claim and paper scope

Adding a moderate amount of Gaussian context noise during training reduces autoregressive error accumulation in continuous Kepler prediction.

- **Claim-bearing target:** Figure 5-left, `D = 10^5` curve only.
- **Not claimed:** Figure 4 exact reproduction, the other Figure 5 data scales, classification sweeps, or training-seed generality.
- **Noise grid:** `σ ∈ {0, 0.01, 0.03, 0.1, 0.3, 1}`.

## Sealed data and training protocol

- Generate one ordered 2,000-trajectory dataset with legacy NumPy `RandomState(seed=1)`; use identities `[0,1000)` for training and `[1000,2000)` for held-out evaluation.
- Each trajectory has 100 points on the released-code-faithful inclusive grid `linspace(0, 20, 100)`; the effective spacing is `20/99`, not exactly `0.2`.
- Model: two-layer, one-head continuous GPT, embedding width 32, learned position embeddings, SiLU activation, block size 100.
- Optimizer: explicit AdamW defaults (`β=(0.9,0.999)`, `ε=1e-8`, weight decay `0`).
- Train for 20,001 updates. Learning rate is `1e-3` for 10,000 updates, then `1e-4` for 10,001 updates.
- Every noise condition runs in a fresh process with identical data and initial-state identities.

## Endpoint and uncertainty

The primary endpoint is full-held-out free-running suffix position error:

1. condition on the first 50 positions;
2. generate the next 50 autoregressively;
3. compute each trajectory's mean Euclidean error over generated positions only;
4. average over all 1,000 fixed held-out identities.

The released random-500-with-replacement scalar is retained only as a separately labelled diagnostic and is excluded from the claim endpoint.

The preselected confirmatory condition is `σ = 0.1`, compared with `σ = 0` and `σ = 1`. Support requires, against **both** comparators, a paired difference CI strictly below zero and a ratio-of-means reduction CI lower endpoint strictly above 10%. Strict boundary equality is inconclusive. The complete curve, observed optimum, and exact split-tie optimum frequencies remain descriptive.

Uncertainty uses 10,000 paired held-out-trajectory percentile-bootstrap replicates from `numpy.random.Generator(PCG64(seed=8497))` with linear quantile interpolation. It is conditional on one trained seed-1 model per condition and does not estimate training-seed, initialization, CUDA, data-resampling, architecture, or integrator uncertainty.

## Execution and evidence boundary

Confirmatory execution is CUDA-only. Exactly one independently verified aggregate-eligible bundle for each of the six canonical noise levels is required before the sealed aggregate can issue a K2 verdict. CPU runs are smoke-only.

- **Canonical config SHA-256:** `eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26`
- **Aggregate protocol SHA-256:** `2677f62ec42758dfcf77802f555e5cd8d5613ed94f407a6c689f061f43f077cd`
- **Pinned upstream commit:** `d1e37bd3597ae507b1726e10d9b40ff942606ab3`


---
<!-- trackio-cell
{"type": "code", "id": "cell_58974b713fb7", "created_at": "2026-07-31T15:10:59+00:00", "title": "Canonical K2 experiment configuration", "language": "json", "source_file": "configs/k2_noise.json", "source_sha256": "eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26"}
-->
```json
{
  "claim_id": "K2",
  "title": "Single-scale noisy-context robustness at D=10^5 paper tokens",
  "source_entrypoint": "independent_k2_adapter_over_pinned_model_cv_and_generate_kepler_cv",
  "scope": {
    "target": "Figure 5-left regression noise response at one training-data scale",
    "training_trajectories": 1000,
    "paper_token_convention": 100000,
    "actual_shifted_next_state_pairs": 99000,
    "not_claimed": [
      "exact Figure 4 reproduction",
      "all five Figure 5-left data scales",
      "classification sweep",
      "full Figure 5 regression-versus-classification comparison",
      "training-seed generality"
    ]
  },
  "paper": {
    "arxiv_version": "2602.06923v1",
    "pdf_sha256": "705de6b9fb5740ed0ec95fb15d625becc3c0ee4d5c7c4ea8fa56fbe9cf87adf5",
    "qualitative_figure": "Figure 4",
    "quantitative_target": "Figure 5 left, D=10^5 curve only",
    "training_dynamics_figure": "Figure 9",
    "claim": "Adding a moderate amount of Gaussian context noise during training reduces autoregressive error accumulation in continuous Kepler prediction.",
    "evaluation_text": "Condition on the first 50 points, autoregressively generate the next 50 points, and average Euclidean position error over generated points."
  },
  "source_provenance": {
    "upstream_commit": "d1e37bd3597ae507b1726e10d9b40ff942606ab3",
    "upstream_manifest_sha256": "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788",
    "upstream_license": null,
    "files_sha256": {
      "kepler_cv.py": "822d8d2baf5e953e0475a74a6b5eb0a55b0a059bf6e7438fffa0c65ca5ab59e3",
      "model_cv.py": "8113ffcb84f6953f4939b094aee8bc6b44a5181bda359cad114c15455323337f",
      "generate_kepler_cv.py": "c89a64a8fccb99a740ec1318290d822431ee917dd4409c99191bf9806e1734eb",
      "fig4_notebook": "bfe498ef178e7309896519f825d04248638107467b4735a91d680418fc27ee2e",
      "fig5_notebook": "6df6d4e5fdaf4878b69884f8b97cf0088bed1e99e6b6170f73279088bbf8d991"
    }
  },
  "data": {
    "generation_rule": "Generate one ordered 2000-trajectory array from a legacy NumPy RandomState seeded once with 1, then split indices [0,1000) for training and [1000,2000) for held-out evaluation.",
    "shared_across_noise_levels": true,
    "persist": [
      "orbital parameters",
      "ordered trajectory IDs",
      "split indices",
      "array SHA-256 digests",
      "dtype and shape",
      "SciPy version",
      "finite-value checks"
    ]
  },
  "common": {
    "num_points_per_trajectory": 100,
    "nominal_dt_argument": 0.2,
    "time_grid_policy": "released_code_faithful",
    "time_grid": "numpy.linspace(0, num_points * nominal_dt_argument, num_points)",
    "time_start": 0.0,
    "time_end": 20.0,
    "effective_time_spacing": 0.20202020202020202,
    "paper_time_grid_divergence": "The paper calls the spacing 0.2; the released generator ends at 20.0 with 100 inclusive points, giving spacing 20/99. This reproduction follows released code.",
    "gravitational_parameter": 1.0,
    "eccentricity_range": [0.0, 0.8],
    "semi_major_axis_range": [0.5, 2.0],
    "orientation_range": [0.0, 6.283185307179586],
    "integrator": "scipy.integrate.solve_ivp",
    "integrator_rtol": 1e-8,
    "integrator_atol": 1e-8,
    "n_layer": 2,
    "n_head": 1,
    "n_embd": 32,
    "attention_alpha": 0.0,
    "bias": true,
    "dropout": 0.0,
    "input_dim": 2,
    "activation": "SiLU",
    "position_embeddings": "learned",
    "block_size": 100,
    "optimizer": "torch.optim.AdamW",
    "optimizer_betas": [0.9, 0.999],
    "optimizer_epsilon": 1e-8,
    "weight_decay": 0.0,
    "n_steps": 20001,
    "batch_size": 128,
    "seed": 1,
    "lr_schedule": {
      "initial_lr": 0.001,
      "multiply_by": 0.1,
      "at_step": 10000,
      "trace_requirement": "10000 updates at 1e-3 followed by 10001 updates at 1e-4"
    },
    "released_evaluation_frequency_steps": 100,
    "conditioning_points": 50,
    "generated_points": 50
  },
  "training_semantics": {
    "noise": "Fresh zero-mean absolute-coordinate Gaussian noise is added to all 99 input positions and both coordinates; targets remain clean.",
    "normalization": "none",
    "training_dtype": "float32",
    "loss": "MSE flattened over batch, all 99 sequence positions, and x/y coordinates",
    "trajectory_sampling": "with replacement",
    "condition_isolation": "Every sigma runs in a fresh process. The adapter resets seed 1 immediately before model construction and again before training so initial state and draw counts are identical across conditions.",
    "cuda_determinism": "Record torch/CUDA/cuDNN versions and deterministic settings. Single-run CUDA nondeterminism is not represented by trajectory bootstrap intervals.",
    "periodic_evaluation_divergence": "The independent adapter omits unrelated periodic activation probes and random generation checks. This changes the released global RNG stream; the adapter intentionally controls initialization and training draw counts identically across sigma instead of claiming bitwise released-sweep parity.",
    "adapter_parity_requirement": "Tiny CPU parity test against the pinned train_model loop with periodic probe/evaluation calls replaced by RNG-free stubs."
  },
  "confirmatory": {
    "training_trajectories": 1000,
    "held_out_trajectories": 1000,
    "noise_scale": [0.0, 0.01, 0.03, 0.1, 0.3, 1.0],
    "shared_train_and_heldout_identities_across_noise_levels": true,
    "fresh_process_per_noise_level": true,
    "require_identical_initial_state_hash_across_noise_levels": true,
    "require_identical_data_hashes_across_noise_levels": true,
    "device": "cuda",
    "single_training_seed": true,
    "paper_loop_inclusive_endpoint": true,
    "released_step_count_exceeds_paper_axis_by_one_update": true
  },
  "evaluation": {
    "primary_metric": "full1000_heldout_mean_position_error_generated_50_final_step",
    "selection_step": 20001,
    "checkpoint_selection": "final released evaluation, not best over training",
    "per_trajectory_metric": "mean Euclidean distance across the 50 generated points",
    "aggregate": "arithmetic mean across all 1000 fixed held-out trajectories",
    "released_comparator": {
      "name": "released_random500_with_replacement_final",
      "sample_size": 500,
      "sampling": "with replacement from held-out identities",
      "evaluation_seed": 8497,
      "role": "separately labelled diagnostic approximating released Figure 5 scalar semantics; not the primary extension"
    },
    "secondary_metrics": [
      "median per-trajectory mean position error",
      "per-trajectory mean position error quantiles 05/25/75/95",
      "global flattened r2_x and r2_y",
      "per-trajectory r2_x and r2_y with finite-count and NaN policy",
      "next-state clean test MSE"
    ],
    "per_trajectory_r2_nan_policy": "Persist NaN for a coordinate with zero target variance; exclude NaN only from the explicitly labelled finite-trajectory mean and report finite/NaN counts.",
    "nonfinite_policy": "Do not clip or replace divergent coordinates. Any nonfinite generated coordinate, distance, loss, or aggregate fails that run and makes the aggregate inconclusive until a sealed retry succeeds.",
    "save_generated_coordinates_and_per_step_distances": true
  },
  "uncertainty": {
    "method": "paired nonparametric percentile bootstrap over the 1000 fixed held-out trajectory identities",
    "bootstrap_replicates": 10000,
    "bootstrap_seed": 8497,
    "resample_size": 1000,
    "sampling": "sample trajectory indices with replacement; apply each sampled index vector to all six conditions",
    "confidence_level": 0.95,
    "interval": "percentile using the 2.5th and 97.5th percentiles with NumPy linear quantile interpolation",
    "ties": "For bootstrap optimum frequencies, tied minimum means split one unit of selection mass equally among tied sigma values.",
    "optimum_uncertainty": "Report bootstrap argmin selection frequency for every sigma; treat this as descriptive and do not turn it into a global optimum hypothesis test.",
    "boundary": "Intervals quantify held-out-trajectory variation conditional on the sealed seed-1 models/data. They do not estimate training-seed, initialization, CUDA, or training-dataset uncertainty."
  },
  "decision_rule": {
    "primary_noise_scale": 0.1,
    "comparators": [0.0, 1.0],
    "direction": "lower mean position error is better",
    "statistical_superiority": "For both comparators, the upper endpoint of the paired 95% bootstrap CI for mean(error_sigma_0.1 - error_comparator) must be below zero.",
    "minimum_material_relative_reduction": 0.1,
    "materiality": "For both comparators, the lower endpoint of the paired 95% bootstrap CI for 1 - mean(error_sigma_0.1)/mean(error_comparator) must exceed 0.10.",
    "support": "Both statistical-superiority and materiality requirements hold against sigma=0 and sigma=1, conditional on the sealed seed-1 realization.",
    "refute": "Sigma=0.1 has higher mean error than either comparator and the paired 95% difference CI lies entirely above zero, or it has a materially negative relative reduction against either comparator.",
    "inconclusive": "Any other finite result, any missing/failed condition, any data/initial-state hash mismatch, or any nonfinite run.",
    "six_level_curve_role": "Report all six values, observed optimum, and bootstrap optimum frequencies; do not substitute a post-selected optimum for the primary sigma=0.1 tests.",
    "aggregate_required_for_verdict": true
  },
  "evidence_requirements": [
    "sealed config bytes and adapter/source hashes",
    "data/split manifests and SHA-256 hashes",
    "initial and final model-state hashes",
    "exact LR/update trace",
    "all trajectory IDs and orbital parameters",
    "generated coordinates and per-step distances",
    "full1000 and released-random500 endpoint labels",
    "package/device/determinism metadata",
    "pickle-free arrays, weights-only-safe checkpoints, and artifact manifest"
  ],
  "released_code_divergence": {
    "figure4_notebook": "Qualitative toy demonstration: 1000 training trajectories, 10 test trajectories, eccentricity in [0.1,0.8], full-batch training, 1001 updates, sigma=0.1. Its displayed mean_error averages all 100 points including the 50 exact context points.",
    "paper_and_generator_eccentricity": "Paper and generate_kepler_cv.py use eccentricity in [0.0,0.8].",
    "active_main_num_trajectories": 1000000,
    "active_main_noise_scale": [0.1, 0.3, 1.0],
    "full_six_level_sweep_is_commented_out": true,
    "figure5_final_endpoint": "Notebook indexes eval_results[-1]; np.min is applied to the scalar final mean_error and is a no-op.",
    "released_eval_sampling": "kepler_cv.py evaluates generation on 500 random held-out indices with replacement; primary reproduction scores all 1000 fixed held-out identities and also records a separately seeded random-500 diagnostic.",
    "seed_forwarding_bug": "train_one_model accepts seed but does not pass it to train_model; the independent adapter resets seed explicitly before model construction and training."
  },
  "failure_and_retry_policy": {
    "failed_run": "Preserve error/log provenance locally; do not treat partial artifacts as eligible evidence.",
    "retry": "Retry only from identical sealed config/source/data bytes in a fresh process, record attempt identity and reason, and never select among successful retries by metric value.",
    "aggregate": "Exactly one verified successful attempt per sigma may enter the aggregate."
  },
  "smoke": {
    "training_trajectories": 64,
    "held_out_trajectories": 64,
    "noise_scale": 0.1,
    "n_steps": 51,
    "batch_size": 16,
    "lr_schedule": {
      "initial_lr": 0.001,
      "multiply_by": 0.1,
      "at_step": 25
    },
    "released_evaluation_frequency_steps": 50,
    "device": "cpu",
    "supports_claim_verdict": false
  },
  "failure_policy": "A smoke run cannot support K2. The aggregate remains inconclusive until all six canonical noise levels complete from sealed config bytes and every required artifact verifies."
}
```

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_ef04257b2f97", "created_at": "2026-07-31T15:02:04+00:00", "title": "Aggregate claim harness implemented and independently reviewed"}
-->
**Status: implementation milestone; 0/6 confirmatory CUDA runs complete. No K2 scientific verdict exists yet.**

The sealed six-condition K2 aggregate claim harness is implemented, adversarially tested, and independently reviewed.

- **Reviewed candidate diff:** `3df2dd879b1ae7db36cb60227f660c0899803b7002ab4cdf0fb5926379aa80b9`
- **Implementation commit:** `2ca47e01e38c82e0914f86f82281fdb571d36020`
- **Verification gates:** 122/122 full tests; 28/28 aggregate tests; Ruff, formatting, compile, diff, and unmocked runtime guard clean.
- **Statistical contract:** six canonical noise conditions; paired 10,000-replicate PCG64 trajectory bootstrap; ratio-of-means reductions; linear percentile intervals; exact split tie mass; strict support/refute/inconclusive rules.
- **Evidence boundary:** one independently verified aggregate-eligible bundle per sigma; coordinate errors independently recomputed from saved generated/truth arrays; shared provenance and identity invariants enforced; `released_random500` excluded from the claim endpoint.
- **Transaction boundary:** hidden partial self-verifies before promotion; aggregate directory, entry set, marker, manifest, and artifact bytes are end-bracketed; OS atomic no-replace promotion prevents late-destination clobber.
- **Adversarial review:** failure-sink constructor, transitive verifier-helper replacement, imported dependency replacement, 9.5% threshold mutant, forged claim fields, concurrent artifact/entry mutation, hidden identities, and promotion races are rejected.

**What this proves:** the claim-level aggregation substrate is complete and independently reviewed.

**What remains:** execute the six preregistered CUDA conditions, independently verify every source bundle, then run this sealed aggregate to obtain the first scientific K2 verdict.

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_k2final20260731", "created_at": "2026-07-31T18:30:00+00:00", "title": "K2 FINAL VERDICT: support — six CUDA runs, independent replays, sealed aggregate, fresh-container replay"}
-->
# ✅ K2 FINAL VERDICT — **SUPPORT**

The complete preregistered K2 protocol has been executed end-to-end on Modal T4 GPUs. This is the first and final scientific verdict for K2.

## Six confirmatory CUDA runs (all producer-verified 169/169)

Each condition trained in a fresh single-use T4 container for the sealed 20,001 updates; all six share the required initial model-state hash `742662a8951fd084fa072527e23b10d7ac1daf316b3789a63f2acf9bc0a6f1a6`.

| σ | held-out mean 50-step position error | held-out R² x | held-out R² y |
|---:|---:|---:|---:|
| 0.00 | 0.168579 | 0.964112 | 0.964167 |
| 0.01 | 0.178276 | 0.970394 | 0.971294 |
| 0.03 | **0.076209** (minimum) | **0.994430** | **0.994260** |
| 0.10 (primary) | 0.101518 | 0.990617 | 0.990606 |
| 0.30 | 0.168221 | 0.971069 | 0.969932 |
| 1.00 | 0.864087 | 0.555366 | 0.553526 |

## Independent replay — every source run

Each of the six bundles was replayed in a separate fresh T4 container with training disabled: **169/169 checks each, 0 failures**. Downloaded local copies pass exact entry-set, byte-count, and SHA-256 verification. σ=0's raw Trackio DB was lost post-verification (documented receipt-parser failure); the bundle itself verifies completely.

## Sealed 10,000-replicate paired bootstrap aggregate

`verdict: support` — `support_rule_met: true`, `refute_rule_met: false`. Bootstrap index SHA-256 `6dcb2cf16c688a8a7efd5b61c2ffd604d7d7ea12045178709f2f848925553fd8`; seed 8497; PCG64.

Primary σ=0.1 versus both comparators (support requires difference CI strictly < 0 **and** relative-reduction CI lower bound > 10%):

- **vs σ=0:** relative reduction **39.78%**, CI **[35.55%, 43.70%]**; paired mean-difference CI **[−0.07655, −0.05751]** → statistical superiority + material reduction.
- **vs σ=1:** relative reduction **88.25%**, CI **[87.67%, 88.80%]**; paired mean-difference CI **[−0.78161, −0.74391]** → statistical superiority + material reduction.

Observed optimum (descriptive only): **σ=0.03**, 100% of bootstrap replicates. Both decision gates pass both comparators; no multiplicity adjustment per sealed protocol.

Aggregate artifact SHA-256: `aggregate.npz` `e44e2e46…8e759fe`, `artifacts.json` `078ae6cb…048ddd2`, `config.json` `eeeb930b…1dc00e26`, `summary.json` `853e8981…1b03575`. Harness commit `ad1365f1b84de8bddccc507cd394870786704181` (clean).

## Verification chain

1. Six source producer verifications: 169/169 each.
2. Six independent fresh-container source replays: 169/169 each.
3. Aggregate producer self-verification: 31/31.
4. Downloaded aggregate byte verification: exact.
5. **Final independent fresh-container aggregate replay (Modal app `ap-cVHfzwvQsiFvekxPkVEvDJ`): 31/31 checks, 0 failures, verdict `support`, training disabled, `independent_fresh_container: true`.** Receipt: `receipts/k2_fresh_aggregate_verify_ap-cVHfzwvQsiFvekxPkVEvDJ.json`.

## Negative result preserved

One aggregate attempt directly on the Modal Volume failed atomic rename with `Errno 22`; it remains a marked hidden partial carrying no verdict. The counted aggregate used native container storage for atomic promotion, then copied the completed bundle to the Volume and verified the persisted copy. Total Modal spend ≈ $0.63.

**Scope:** verdict is conditional on training seed 1 at the paper's `D=10^5` convention with 1,000 training trajectories, per the sealed protocol. `released_random500` excluded from the claim endpoint throughout.
