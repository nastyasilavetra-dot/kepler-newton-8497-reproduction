# Pinned upstream source audit

Repository: `https://github.com/KindXiaoming/newton-kepler.git`  
Commit: `d1e37bd3597ae507b1726e10d9b40ff942606ab3`  
Paper authority: arXiv `2602.06923v1`, PDF SHA-256 `705de6b9fb5740ed0ec95fb15d625becc3c0ee4d5c7c4ea8fa56fbe9cf87adf5`

This audit distinguishes the paper protocol, analysis notebooks, and active released scripts before any reproduction result is produced.

## License boundary

The pinned tracked tree has 25 files and no `LICENSE` or `COPYING` file. Upstream source stays in `.cache/upstream/newton-kepler/`, which is gitignored. This reproduction does not redistribute it.

## K1 — sine spatial map

- `sine.py:322` exposes `train_one_model(..., n_steps=2001, lr=1e-3, ...)`.
- Active sweep configurations use 20,001 updates with initial `lr=1e-3` (`sine.py:491-496`, `sine.py:516-521`).
- The immutable v1 paper specifies 10,000 steps at `1e-3`, followed by 10,000 steps at `1e-4` (PDF text lines 253-254). `train_model` multiplies the optimizer learning rate by 0.1 halfway through (`sine.py:258-261`), matching the two-phase schedule apart from the released loop's one inclusive terminal update.
- Figure 3b notebook loads the 5×5 grid `D,V ∈ {64,128,256,512,1024}`.
- For every grid point, Figure 3b cell 4 appends `np.max(loaded_results['R2s'])`; the released paper-style endpoint is therefore the maximum stepwise in-sample R², not the final-step R².
- Figure 3b cell 5 fits `A=2.571496e-3` when `D` is the number of trajectories. Its plotted approximation `A≈0.52` labels `D` as training tokens (`100 × num_trajectories`). These are the same law in different units; every reported coefficient must state which `D` it uses.
- `evaluate_embedding_R2` fits and scores on the same embedding rows (`sine.py:202-214`); it is an in-sample diagnostic, not a held-out probe.

Reproduction policy: use the released two-phase schedule (`1e-3` then `1e-4`) and independently report the one-update difference between the paper's 20,000 updates and the script's 20,001-update loop. Use the released `max(R2s)` endpoint for the paper-style grid aggregate and retain final-step metrics as separately labelled diagnostics. Optionally, a later extension may retain the peak-R² embedding and evaluate the held-out-bin probe at that same checkpoint; this extension is not required for the paper reproduction.

## K2 — noisy context

- The immutable v1 paper defines the quantitative endpoint as mean Euclidean position error over 50 autoregressively generated points after 50 conditioning points (PDF text lines 352–367). Figure 4 is a qualitative trajectory demonstration; Figure 5 left is the quantitative six-noise response across five data scales; Figure 9 shows regression training dynamics through step 20,000.
- Figure 4 notebook generates 1,010 trajectories, uses 1,000 for training and ten for testing, samples eccentricity from `[0.1, 0.8]`, trains full-batch for 1,001 updates, and demonstrates `noise_scale=0.1`. Its displayed `mean_error` includes the 50 exact context points. It is not the Figure 5 endpoint.
- The paper and `generate_kepler_cv.py` sample eccentricity from `[0.0, 0.8]`, semi-major axis from `[0.5, 2.0]`, and orientation from `[0, 2π]`. The paper calls the time spacing `0.2`, but released generation uses 100 inclusive points from 0 to `num_points * dt = 20`, yielding effective spacing `20/99 ≈ 0.2020202`. K2 follows and labels this released-code grid.
- Figure 5-left sweeps trajectory counts `{10,100,1000,10000,100000}` and all six noise levels `{0,0.01,0.03,0.1,0.3,1}`. This reproduction targets only the 1,000-trajectory / paper-convention `D=10^5` curve, not all five scales or full Figure 5.
- `kepler_cv.py:679` exposes the released sweep unit. Its training loop uses AdamW, batch 128, a tenfold LR drop halfway through, and an inclusive 20,001-update loop when `n_steps=20001`. Figure 5 notebook cell 7 selects `eval_results[-1]`; the surrounding `np.min` receives a scalar and is a no-op, so the paper-style selection is final evaluation rather than best-over-training.
- Released generation evaluation samples 500 held-out indices with replacement every 100 steps and couples those and unrelated probe draws into the global training RNG. The independent adapter omits unrelated periodic probes, explicitly resets initialization/training seeds per fresh sigma process, scores all fixed 1,000 held-out identities as the stricter primary extension, and records a separately seeded random-500-with-replacement diagnostic. It does not claim bitwise parity with the released multi-model RNG stream.
- One ordered 2,000-trajectory array is generated once per condition from the same sealed seed-1 rule and split `[0:1000]` / `[1000:2000]`; generating train and test separately with the released helper would duplicate identities because it resets NumPy on each invocation. Data/split hashes and initial-state hashes must match across all sigma conditions.
- `train_one_model(seed=...)` does not forward `seed` to `train_model`; the independent adapter therefore replaces it as the literal source entrypoint while retaining pinned `model_cv.py` and `generate_kepler_cv.py`. A tiny CPU parity test must compare adapter updates against the lower-level pinned loop with unrelated periodic evaluators replaced by RNG-free stubs.
- Executable source authentication is bound to canonical `references/upstream.json` SHA-256 `7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788`; caller-selected byte-different manifests are rejected before import. Public execution reconstructs and requires exact run-config equality from the sealed project config, and confirmatory runs additionally require a clean committed harness.
- Trackio is opt-in and local-only: public-logbook discovery and inherited `TRACKIO_SPACE_ID` / `TRACKIO_SERVER_URL` are refused. Runs write to unique partial directories, finish tracking in success/failure paths, preserve ineligible failure provenance, and atomically rename only complete evidence.
- Aggregate-eligible confirmatory runs are CUDA-only. Every completed bundle contains the exact sealed config bytes, hashes all runtime harness/source components, records the final sampled clean-test minibatch identities, and ships with a fail-closed verifier that uses `allow_pickle=False` and `weights_only=True`.
- The pinned classification path imports missing `model_2d`, so full Figure 5 cannot be reproduced from this release without external source.

Reproduction policy: run one fresh-process seed-1 model for each of the six noise levels on the same 1,000 training trajectories and score the same 1,000 held-out identities at released update 20,001. The primary preregistered test fixes `sigma=0.1` against `sigma=0` and `sigma=1`: paired percentile-bootstrap difference intervals must lie below zero and paired relative-reduction intervals must lie entirely above 10% for both comparators. Report all six values and bootstrap argmin frequencies descriptively. The verdict is conditional on this one data scale, one training/data realization, and recorded device stack; trajectory bootstrap intervals do not quantify seed or CUDA uncertainty. Any missing condition, nonfinite rollout, data/initial-state mismatch, or ambiguous retry makes the aggregate inconclusive.

## K3 — context length

- `kepler_cv_blocksize.py:1410-1423` matches the paper sweep: 10,000 trajectories, block sizes `{1,2,5,10,20,50,100}`, noise 0.1, all-token loss, and 20,001 steps.
- `sweep_parameters` checks for a result filename that includes `_seed_{seed}` (`line 1365`) but saves a filename without the seed (`line 1390`). Sweep reruns can therefore fail to recognize their own completed outputs.
- Both `run_linear_probes` and `run_geometry_probes` fit and predict on the same activation matrix (`lines 707-716` and `937-946`), so the released paper-style R² is a resubstitution score rather than held-out generalization.
- Geometry probing in `train_one_model` also uses training orbital parameters (`lines 1184-1194`).

Reproduction policy: wrappers own deterministic output names; report the released in-sample probe exactly under an explicit `paper_style_in_sample` label, then add a separate trajectory/orbital-identity-held-out probe rather than conflating the two.

## K4 — Vafa checkpoint retrieval

- The Figure 2 notebook points to public Google Drive folder `1qfdwQE2LpeZ1shGyrbX5y4xwze-DLbCF` and expects `./ckpt.pt`.
- The folder contains `next_token.zip` (Drive file `1VvNsecWEilXqzijmsBi0sVz--TII1Qqf`) plus two force-transfer archives.
- An HTTP range read of the `next_token.zip` central directory shows a 1,210,673,524-byte archive containing `next_token/ckpt.pt`; the checkpoint is 1,302,528,498 bytes unpacked and has ZIP CRC32 `76e14277`.
- Full download, archive/checkpoint SHA-256, state-dict inspection, and provenance cross-check remain pending. CRC32 alone is not accepted as provenance.
- The original repository is MIT-licensed and was inspected at commit `75152cc30d3d7dcd37995cba45fe9476a056b1b0`; its README links the same Drive folder and identifies `next_token` as the 8-GPU, 600,000-step pretraining checkpoint.
- The Newton–Kepler Figure 2 harness is not byte-identical to the original loader: its config reduces `num_data_points` from 10,000,000 to 1,000 and adds batch/accumulation fields, while its copied `model.py` differs by 72 insertions and 25 deletions. K4 must therefore compare the copied analysis harness with an independent/original-loader path rather than trusting one notebook execution.

## Classification-path omission

`kepler.py` imports `model_2d`, but no `model_2d.py` exists in the 25-file tracked tree or anywhere in the repository's public Git history; the broken import is present from initial commit `2087112b6459c5c0ded39823246db515f40b30d7`. The tokenized 2D classification comparison is therefore not runnable from this repository without external source. We do not fabricate it.

## Device assumptions

`kepler_cv.py` and `kepler_cv_blocksize.py` select CUDA when available and CPU otherwise. They do not select Apple MPS. Fidelity smoke begins on CPU; scaled evidence uses CUDA on Hugging Face Jobs.
