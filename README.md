# From Kepler to Newton — independent reproduction

License-safe independent reproduction of ICML 2026 submission **#8497**, [OpenReview `ij3UfXzgYp`](https://openreview.net/forum?id=ij3UfXzgYp), arXiv [`2602.06923v1`](https://arxiv.org/abs/2602.06923v1).

**Campaign status: complete.** All four claims reached evidence-backed stopping points, the final Trackio logbook and compact K3 evidence bundle were published and read back for verification, and the repository was committed in a clean state. An inconclusive claim below is a completed scientific result under its preregistered rule, not pending implementation.

## Final claim status

| Claim | Final state | Scope-correct reading |
| --- | --- | --- |
| **K1 — spatial smoothness / tokenization** | **Inconclusive for the broad preregistered claim** | The complete 5×5 seed-1 paper-style Figure 3b experiment strongly reproduces the reported scaling structure. The continuous-coordinate control was not run, and the separate final held-out vocabulary trend was mixed. |
| **K2 — noisy-context robustness** | **Support** | Across six sealed 20,001-update CUDA conditions, `σ=0.1` beat `σ=0` by 39.78% (95% CI 35.55%–43.70%) and `σ=1` by 88.25% (87.67%–88.80%). Independent aggregate replay passed 31/31 checks. This result is conditional on seed 1 at the paper's `D=10^5` convention. |
| **K3 — context length selects world model** | **Inconclusive; consistent non-support** | The expected direction appeared in the seed-1 full curve and all five endpoint seeds, but 0/5 seeds cleared the preregistered 0.20 materiality gap. The evidence supports neither confirmation nor refutation. |
| **K4 — Vafa checkpoint locality** | **Reproduced for the released checkpoint** | Authenticated paper-style coordinate probes reproduced x R² `0.8592202824` and y R² `0.8586854403`. A separately labelled held-out token-index extension remained positive but has narrower generalization meaning. |

There is no honest single binary verdict for the paper as a whole. K2 is supported; the narrow K1 Figure 3b result and K4 released-checkpoint result are reproduced; the broad K1 and K3 claims are not supported under their frozen rules.

## Public record

- **Canonical Trackio logbook:** [chupilka/repro-from-kepler-to-newton](https://huggingface.co/spaces/chupilka/repro-from-kepler-to-newton)
- **Public artifact bucket:** [chupilka/repro-from-kepler-to-newton-artifacts](https://huggingface.co/buckets/chupilka/repro-from-kepler-to-newton-artifacts)
- **Final local K3 bundle:** [`outputs/k3/k3-final-public-20260812-v3/`](outputs/k3/k3-final-public-20260812-v3/)
- **Pinned final synthesis source:** [`.trackio/logbook/pages/conclusion/page.md`](.trackio/logbook/pages/conclusion/page.md)
- **Negative-results synthesis:** [`.trackio/logbook/pages/negative-results/page.md`](.trackio/logbook/pages/negative-results/page.md)

The changed public pages and artifacts were downloaded after publication and compared with the intended local bytes. The hardened K3 packager later reproduced all five V3 outputs byte-for-byte, so the admission hardening did not alter the published scientific evidence.

## Publication snapshot

This repository is a privacy-preserving publication snapshot of the completed campaign, not a rewrite of its evidence authority. It was exported from private source commit `2c76552e636cb25d467e14a873c3522678eb5351` (Git tree `c4d0d490c39330d3d29db63d7f84b078a8cdeff8`). The development history remains preserved privately because its commit metadata contains a personal email address.

Scientific provenance remains anchored by the hash-pinned configs, receipts, public Trackio record, and downloaded-back evidence artifacts. The snapshot omits a stale private handoff document, replaces machine-specific absolute paths with portable paths, and adds publication/licensing documentation; it does not change the independent harness or scientific artifacts. See [`PUBLICATION_SNAPSHOT.md`](PUBLICATION_SNAPSHOT.md) for the exact boundary.

## Set up and verify the repository

```bash
uv sync --frozen --dev
uv run python scripts/bootstrap_upstream.py
uv run pytest -q
```

At campaign closure the full suite passed **503 tests** with the gitignored canonical K3 dataset present. In a fresh public clone without that large local dataset, the expected result is **501 passed, 2 skipped**; both skips are dataset-backed K3 runner tests. The bootstrap command refuses to modify a dirty checkout and verifies the detached upstream commit, complete tracked-file set, sizes, and SHA-256 digests against [`references/upstream.json`](references/upstream.json).

The authors' repository had no license when this project was frozen. It is therefore fetched into the gitignored `.cache/upstream/newton-kepler/` directory and is **not redistributed here**. Public artifacts contain only our independent wrappers, configs, tests, analyses, receipts, and results.

## Claim map and rerun entry points

| Claim | Frozen config / protocol | Main local entry points |
| --- | --- | --- |
| **K1** | [`configs/k1_spatial_map.json`](configs/k1_spatial_map.json), [`references/k1_protocol.md`](references/k1_protocol.md) | [`scripts/run_k1.py`](scripts/run_k1.py), [`scripts/analyze_k1_grid.py`](scripts/analyze_k1_grid.py) |
| **K2** | [`configs/k2_noise.json`](configs/k2_noise.json), [`references/k2_aggregate_protocol.md`](references/k2_aggregate_protocol.md) | [`scripts/run_k2.py`](scripts/run_k2.py), [`scripts/aggregate_k2.py`](scripts/aggregate_k2.py), [`scripts/verify_k2_aggregate.py`](scripts/verify_k2_aggregate.py) |
| **K3** | [`configs/k3_context.json`](configs/k3_context.json), [`references/k3_protocol.md`](references/k3_protocol.md), [`configs/k3_seed_sensitivity.json`](configs/k3_seed_sensitivity.json), [`references/K3_SENSITIVITY_PROTOCOL.md`](references/K3_SENSITIVITY_PROTOCOL.md) | [`scripts/prepare_k3_data.py`](scripts/prepare_k3_data.py), [`scripts/run_k3.py`](scripts/run_k3.py), [`scripts/aggregate_k3.py`](scripts/aggregate_k3.py), [`scripts/build_k3_public_evidence.py`](scripts/build_k3_public_evidence.py) |
| **K4** | [`configs/k4_vafa.json`](configs/k4_vafa.json), [`references/source_audit.md`](references/source_audit.md) | [`scripts/run_k4.py`](scripts/run_k4.py) |

The scripts and frozen contracts preserve the exact experiment paths, but recreating every remote GPU campaign is not a cheap single-command smoke test. Before launching a confirmatory rerun, read the corresponding protocol, verify the pinned source/config bytes, measure current compute requirements, and treat paid execution as a separate approval decision. Smoke outputs cannot support a claim verdict.

## Repository guide

- [`configs/`](configs/) — frozen machine-readable experiment contracts.
- [`references/`](references/) — paper/source audit, protocols, pinned manifests, and run records.
- [`src/kepler_newton_repro/`](src/kepler_newton_repro/) — independent harness, verification, and aggregate logic.
- [`scripts/`](scripts/) — bootstrap, execution, analysis, aggregation, verification, Modal clients, and public-evidence builder.
- [`tests/`](tests/) — deterministic protocol, provenance, transaction, adversarial-admission, and final-publication checks.
- [`.trackio/logbook/`](.trackio/logbook/) — source of the published research logbook, including dated historical cells and the pinned final synthesis.

## Finished scope versus optional extensions

The campaign is finished at its declared scope. Further work would be a new extension, not completion debt. Examples include the unrun K1 continuous-coordinate control, a separately preregistered K3 common-initialization study, or broader multi-seed replications. Those may be scientifically interesting; none is required to make the existing results or repository complete.

## License

The independently authored code, tests, configs, protocols, and documentation in this publication snapshot are available under the [MIT License](LICENSE). The original paper authors' repository is not included or relicensed. Third-party dependencies and generated Trackio UI assets retain their own licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
