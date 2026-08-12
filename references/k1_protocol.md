# K1 protocol — spatial smoothness and tokenization

## Scope

K1 tests the paper's claim that token vocabulary size and trajectory coverage control the emergence of a spatially ordered token embedding for one-dimensional sine trajectories. The confirmatory grid remains the preregistered cross-product `V,D ∈ {64,128,256,512,1024}`. An individual grid run is eligible only as input to the confirmatory aggregate; no single run supports a verdict. A smoke run checks only execution, metric plumbing, artifact integrity, and rough throughput; it cannot verify or falsify K1.

## Fidelity boundary

The runner verifies the complete pinned upstream checkout against `references/upstream.json` before importing `sine.py` or `model.py`. Those files remain in the gitignored, unlicensed upstream checkout and are never redistributed. Confirmatory construction is sealed to canonical config SHA-256 `677ffdcb9c0b3ea72031bff556af6a01f2f934be65bcbe415efdc93b6b859de0`; confirmatory execution additionally requires upstream-manifest SHA-256 `7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788` and commit `d1e37bd3597ae507b1726e10d9b40ff942606ab3`. Valid custom configurations or manifests remain smoke/exploratory only.

The runner uses the pinned upstream data generator and model constructor. Its auditable training loop retains the released behavior that matters for K1:

- AdamW with zero weight decay;
- sampling training and test trajectories with replacement from NumPy's seeded RNG;
- next-token loss over all 99 transitions in each 100-point trajectory;
- upstream embedding-coordinate in-sample R² at every update;
- learning rate multiplied by `0.1` at the configured transition step;
- CPU or CUDA only, never implicit Apple MPS.

For the confirmatory 20,001-update runs, steps `0–9999` use `1e-3` and steps `10000–20000` use `1e-4`. The last low-rate update is the released script's documented one-update excess over the paper's 20,000-update description.

## Independent held-out-bin probe

The primary spatial-map diagnostic is `embedding_coordinate_r2_heldout_interleaved_5fold`:

1. assign token bin `i` to fold `i mod 5`;
2. for each fold, fit an ordinary linear regression from token embeddings to `linspace(-1,1,V)` coordinates using only the other four folds;
3. predict the held-out fold exactly once;
4. concatenate all out-of-fold predictions and compute one aggregate R²;
5. report each fold's R² as a stability diagnostic.

This prevents embedding-row resubstitution. The upstream comparator fits and scores on all token rows and is therefore labeled `embedding_coordinate_r2_upstream_in_sample`. The independent probe uses a float64 analysis matrix; its own in-sample refit is diagnostic only and can differ from the upstream float32 comparator at rounding scale.

The interleaved split tests interpolation across the vocabulary's coordinate order. It does not test extrapolation beyond the observed coordinate range and must not be described as doing so.

## CPU canary `k1-smoke-v64-d64-s1`

The canary used `V=64`, `D=64`, seed `1`, 2 layers, 1 head, embedding width 32, batch size 32, and 101 updates on macOS arm64 CPU. Its shortened analogue used `1e-3` through step 49 and `1e-4` from step 50.

Observed results:

- train loss: `4.1456208 → 3.1034534`;
- random held-out-trajectory batch loss: `4.1348615 → 3.1871850`;
- upstream in-sample R²: `0.9854510` at the final update;
- interleaved five-fold held-out-bin R²: `0.9324670`;
- fold R² range: `0.9172883–0.9735316`;
- recorded pre-probe compute timer: `8.1466 s`, covering data/model setup and training; the timer originally stopped immediately before the final probe and has been corrected for subsequent runs;
- peak process RSS: `462.73 MiB`.

These values establish that the harness trains, the LR transition occurs, both probes execute, and artifacts round-trip. They are not claim evidence.

## Artifact and provenance checks

Trackio run `kepler-newton-k1 / k1-smoke-v64-d64-s1` stores:

- `metrics.npz` — 101 values for each stepwise metric;
- `token_embedding.npy` — shape `(64,32)`, no pickle payload;
- `checkpoint.pt` — 29 state tensors plus effective config and pinned commit;
- `summary.json` — labeled result and environment summary;
- `artifacts.json` — SHA-256 and byte size for the other four files.

Schema-v2 runs also persist the harness Git commit and start-of-run dirty state, exact Python process argv, and SHA-256 values for `k1.py`, `k1_runner.py`, `run_k1.py`, the source config, upstream manifest, `pyproject.toml`, and `uv.lock`. The same provenance object is stored in the summary, checkpoint, and artifact manifest. Executable run IDs carry the harness commit prefix. Confirmatory grid points refuse to start from a dirty worktree; smoke runs may proceed but record that they were dirty.

All four manifest digests and sizes were rechecked; the checkpoint loads with `weights_only=True`; the LR array changes exactly between steps 49 and 50; all metric arrays are finite.

The first import exposed a provenance bug: Python 3.12 wrote two untracked `.pyc` files into the verified upstream checkout. The tracked upstream bytes were unchanged. The importer now temporarily disables bytecode writes and restores `sys.path` and `sys.modules` to their pre-import state; regressions assert both checkout and interpreter cleanliness. A post-fix isolated rerun was bitwise identical to the recorded canary across metric arrays, token embeddings, and checkpoint tensors. The upstream checkout again verifies clean at the pinned commit.

## First sealed L4 point — runtime and protocol discovery

HF Job [`6a5b6bfcbee6ee1cf4ecf462`](https://huggingface.co/jobs/chupilka/6a5b6bfcbee6ee1cf4ecf462) ran the canonical `V=64, D=64, seed=1` point from clean harness commit `4181099b482a77a3eb632c724da277f9f0bf389b` on one NVIDIA L4. The 20,001 updates plus final probe took `126.6262 s`; total remote-wrapper time was `155.8462 s`, an estimated `$0.0346` at the live `$0.80/hour` rate. This estimate is not a billing statement.

The persisted artifacts passed 36 independent checks: both artifact manifests and all byte sizes/SHA-256 values match the Bucket read-back; the checkpoint loads with `weights_only=True`; its 29 state tensors, effective config, provenance, and embedding agree with the standalone files; all five metric arrays are finite and length 20,001; and the LR transition is exact.

Observed diagnostics:

- released paper-style maximum upstream in-sample R²: `0.9945916` at step `325`;
- Figure 3b fitted-law expectation at this point: `0.9946554`;
- final upstream in-sample R²: `0.9307712`;
- final independent interleaved five-fold held-out-bin R²: `0.5407911`, with fold R² `0.1171–0.7191`;
- train loss: `4.14520 → 0.00532`;
- random held-out-trajectory test loss: minimum `2.08133` at step `399`, final `12.82869`.

This point strongly matches the released **peak** in-sample scaling endpoint, while the final embedding and trajectory loss show substantial late-training degradation/overfitting. It does not support a K1 verdict by itself, but its `max(R2s)` value is a valid input to the paper-style 5×5 aggregate. The final held-out probe answers a separate, stricter question about the end-of-training embedding and must remain labelled as such. A future peak-aligned held-out probe would be useful as an optional extension, but it is not required before launching the remaining paper-reproduction grid. The machine-readable receipt is `references/runs/k1_l4_v64_d64_20260718.json`.

## Completed 25-point Figure 3b aggregate

The remaining 24 preregistered points ran as separate Hugging Face Jobs on NVIDIA L4 GPUs with 15-minute timeouts, no automatic retries, and the same sealed harness/config/upstream digests as the first point. All 24 reached `COMPLETED`. Together with the first point, the downloaded 5×5 grid passed 2,017 programmatic checks with zero failures: wrapper and inner artifact hashes/sizes, exact effective configs and clean provenance, 20,001 finite metric rows, exact LR transitions, `weights_only=True` checkpoint loads, checkpoint/standalone embedding equality, and independent recomputation of all final held-out probes.

Using the authors' released Figure 3b endpoint, `max(R2s)` over each run, the notebook-equivalent nonlinear refit is

`1 − R² = 0.8673 · D_tokens^(-1.2082) · V^(1.3213)`

with fit R² `0.994668`. The released notebook's exact fit is `0.518134 · D_tokens^(-1.152128) · V^(1.328039)` with R² `0.995420`; that exact law scores R² `0.992755` on the independently rerun grid. The paper's rounded display coefficients (`0.52`, `1.15`, `1.33`) score `0.987656`. The apparent `0.867` versus `0.518` amplitude gap is mostly a slope/intercept parameterization effect: amplitude is extrapolated at `V=D_tokens=1`, far outside the grid, and correlated with both exponents. At the grid centre (`V=256`, `D_tokens=25,600`), the reproduced and notebook laws predict `1−R²=0.006224` and `0.006821`, an 8.7% difference. Holding the notebook's exact exponents fixed and refitting only amplitude gives `A_tokens=0.501875` with R² `0.994121`.

Approximate model-based 95% Wald intervals are `A_tokens ∈ [0.1244, 1.6101]`, `α_D ∈ [1.1350, 1.2814]`, and `α_V ∈ [1.2398, 1.4027]`, so the notebook coefficients fall inside the reproduction intervals. These are fit-local diagnostics assuming independent, homoscedastic residuals. All points share one seed and have no training replicates, so the intervals do not estimate run-to-run or seed-to-seed uncertainty.

Increasing data improves peak R² in 19/20 adjacent comparisons. The sole exception is `V=128`, `D=512→1024`, where peak R² changes from `0.9990337` to `0.9989387` (`−0.0000949`). Increasing vocabulary worsens peak R² in all 20/20 adjacent comparisons. Final in-sample R² is below the earlier paper-style peak in all 25 runs (median drop `0.03217`, maximum `0.09240`), showing systematic late-training degradation under the released schedule. In the separate final held-out diagnostic, greater data helps in 20/20 comparisons but larger vocabulary hurts in only 13/20. That diagnostic is also checkpoint-misaligned with the paper's best-over-training endpoint, so it must not be substituted for the paper metric.

The 25 wrappers consumed an estimated `$0.9100` at the listed `$0.80/hour` rate, based on 4,094.91 aggregate wrapper-seconds; this is not a billing statement. The public machine-readable report is `references/runs/k1_grid25_20260718.json`, and the public logbook carries the CSV, Job manifest, source-digest manifest, plots, full analysis source, exact `pyproject.toml`/`uv.lock`, and compressed evidence bundle.

**Verdict boundary:** the paper-style Figure 3b scaling result is strongly reproduced. The broader preregistered K1 claim remains inconclusive because the continuous-coordinate control was not run and the final held-out vocabulary trend is mixed (13/20 comparisons in the expected direction). The final held-out checkpoint's mismatch with the paper's best-over-training endpoint further limits interpretation, but was not itself an originally preregistered requirement. We therefore do not promote the full challenge K1 claim to `verified` or `falsified` from this grid alone.
