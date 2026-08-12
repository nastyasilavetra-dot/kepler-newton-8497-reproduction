# kepler-newton-k4


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_f498188c929b", "created_at": "2026-07-31T08:53:44+00:00", "title": "Artifact: kepler-newton-k4/probe_predictions.npz:v0", "artifact": "kepler-newton-k4/probe_predictions.npz:v0", "artifact_type": "k4-run-artifact"}
-->
**📦 Artifact** `kepler-newton-k4/probe_predictions.npz:v0` · k4-run-artifact · 0.2 MB

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#kepler-newton-k4/probe_predictions.npz:v0


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_1f32dd1c27e7", "created_at": "2026-07-31T08:53:44+00:00", "title": "Artifact: kepler-newton-k4/spatial_probe.png:v0", "artifact": "kepler-newton-k4/spatial_probe.png:v0", "artifact_type": "k4-run-artifact"}
-->
**📦 Artifact** `kepler-newton-k4/spatial_probe.png:v0` · k4-run-artifact · 0.6 MB

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#kepler-newton-k4/spatial_probe.png:v0


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_210ee399243c", "created_at": "2026-07-31T08:53:44+00:00", "title": "Artifact: kepler-newton-k4/summary.json:v0", "artifact": "kepler-newton-k4/summary.json:v0", "artifact_type": "k4-run-artifact"}
-->
**📦 Artifact** `kepler-newton-k4/summary.json:v0` · k4-run-artifact · 3.3 kB

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#kepler-newton-k4/summary.json:v0


---
<!-- trackio-cell
{"type": "artifact", "id": "cell_b8cf35511acc", "created_at": "2026-07-31T08:53:44+00:00", "title": "Artifact: kepler-newton-k4/artifacts.json:v0", "artifact": "kepler-newton-k4/artifacts.json:v0", "artifact_type": "k4-run-artifact"}
-->
**📦 Artifact** `kepler-newton-k4/artifacts.json:v0` · k4-run-artifact · 553 B

https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts#kepler-newton-k4/artifacts.json:v0


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_26e7c17475f8", "created_at": "2026-07-31T08:59:00+00:00", "title": "K4 verdict — released Vafa checkpoint"}
-->
**Verdict: reproduced for the released checkpoint.** The authenticated Vafa `next_token` checkpoint reproduces the notebook's paper-style linear-probe result essentially exactly.

- x coordinate: R² `0.8592202824` versus reported `0.8592` (signed difference `+0.0000202824`).
- y coordinate: R² `0.8586854403` versus reported `0.8587` (signed difference `−0.0000145597`).
- Preregistered held-out token-index extension: x R² `0.8204693195`; y R² `0.8104818871`. These retain `95.49%` and `94.39%` of the respective in-sample scores.

The archive SHA-256 is `56a92eed4f6d6d56e5dd3ab46fadb18a6c9535071e6141cd5c81838af75d08d1`; the decompressed checkpoint SHA-256 is `c5c7f40cc35cc7f66dd3bab1243925a3cea154f6b2f08f119a7a97c6f88ccb51`. It loaded with PyTorch `weights_only=True` using a narrow allowlist for `pathlib.PosixPath` and NumPy scalar/dtype metadata. Static pickle inspection found no project-defined globals.

The original `inductive-bias-probes` model at commit `75152cc3` accepted all 153 checkpoint keys under strict loading. The paper repository's copied loader at commit `d1e37bd3` requires `strict=False` only because its attention-analysis patch adds twelve deterministic lower-triangular causal-mask buffers (`blocks.0.attn.bias` through `blocks.11.attn.bias`). There were no unexpected keys, and both x/y embedding tables remained bit-identical after loading.

The independent harness ran from clean commit `bb849757715fdc5e2f873a369f4e4b992fe2051d`; 57 repository tests passed before execution. Two complete probe repetitions produced exactly equal metrics and prediction arrays. Saved predictions independently recomputed all four summary R² values exactly, and every artifact matched its manifest SHA-256 and byte size. Trackio recorded one config row, one metric row, four output artifact links, and zero pending uploads.

**Scope limit.** This verifies linear recoverability of normalized token coordinates from this released checkpoint. The held-out split withholds interleaved token indices, not independent physical trajectories; it is stricter than the notebook's all-row fit but does not establish generalization to new systems or prove Keplerian dynamics. The diagnostic plot shows a stable S-shaped residual pattern, so the geometry is strongly coordinate-bearing but not perfectly linear. Checkpoint metadata records `iter_num=188749`, `epoch=9`, while the repository README gives a 600,000-step launch command; this is compatible with a best-validation checkpoint saved during a longer run, but the discrepancy remains recorded rather than inferred away.


---
<!-- trackio-cell
{"type": "dashboard", "id": "cell_5705a5a6e292", "created_at": "2026-07-31T08:59:00+00:00", "title": "K4 local metrics dashboard", "dashboard_project": "kepler-newton-k4"}
-->
**🎯 Trackio dashboard** `kepler-newton-k4`

trackio-local-dashboard://kepler-newton-k4
