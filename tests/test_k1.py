from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from kepler_newton_repro.k1 import (
    CANONICAL_K1_CONFIG_SHA256,
    K1ConfigError,
    evaluate_embedding_probes,
    load_k1_experiment_config,
)
from kepler_newton_repro.k1_runner import learning_rate_for_step, run_id_for


PROJECT_ROOT = Path(__file__).parents[1]
K1_CONFIG = PROJECT_ROOT / "configs" / "k1_spatial_map.json"


def test_load_preregistered_k1_smoke_config() -> None:
    experiment = load_k1_experiment_config(K1_CONFIG)
    run = experiment.smoke_run()

    assert experiment.source_config_sha256 == CANONICAL_K1_CONFIG_SHA256
    assert experiment.is_canonical_protocol is True
    assert run.source_config_sha256 == CANONICAL_K1_CONFIG_SHA256

    assert experiment.claim_id == "K1"
    assert run.vocab_size == 64
    assert run.num_trajectories == 64
    assert run.num_points_per_trajectory == 100
    assert run.n_layer == 2
    assert run.n_head == 1
    assert run.n_embd == 32
    assert run.n_steps == 101
    assert run.batch_size == 32
    assert run.initial_lr == pytest.approx(1e-3)
    assert run.lr_drop_step == 50
    assert run.lr_multiplier == pytest.approx(0.1)
    assert run.device == "cpu"
    assert run.probe_folds == 5
    assert run.run_kind == "smoke"
    assert run.supports_claim_verdict is False
    assert run.eligible_for_confirmatory_aggregate is False


def test_build_confirmatory_run_only_from_preregistered_grid() -> None:
    experiment = load_k1_experiment_config(K1_CONFIG)
    run = experiment.confirmatory_run(vocab_size=256, num_trajectories=512)

    assert run.vocab_size == 256
    assert run.num_trajectories == 512
    assert run.n_steps == 20_001
    assert run.initial_lr == pytest.approx(1e-3)
    assert run.lr_drop_step == 10_000
    assert run.lr_multiplier == pytest.approx(0.1)
    assert run.run_kind == "confirmatory"
    assert run.supports_claim_verdict is False
    assert run.eligible_for_confirmatory_aggregate is True

    with pytest.raises(K1ConfigError, match="preregistered grid"):
        experiment.confirmatory_run(vocab_size=63, num_trajectories=512)


def test_loader_rejects_boolean_integer(tmp_path: Path) -> None:
    payload = json.loads(K1_CONFIG.read_text(encoding="utf-8"))
    payload["smoke"]["n_steps"] = True
    malformed = tmp_path / "k1.json"
    malformed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(K1ConfigError, match="smoke.n_steps"):
        load_k1_experiment_config(malformed)


def test_loader_rejects_lr_drop_outside_run(tmp_path: Path) -> None:
    payload = json.loads(K1_CONFIG.read_text(encoding="utf-8"))
    payload["smoke"]["lr_schedule"]["at_step"] = 101
    malformed = tmp_path / "k1.json"
    malformed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(K1ConfigError, match="before n_steps"):
        load_k1_experiment_config(malformed)


def test_loader_rejects_probe_folds_too_large_for_confirmatory_grid(
    tmp_path: Path,
) -> None:
    payload = json.loads(K1_CONFIG.read_text(encoding="utf-8"))
    payload["confirmatory"]["vocab_size"] = [8]
    payload["probe"]["folds"] = 5
    malformed = tmp_path / "k1.json"
    malformed.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(K1ConfigError, match="confirmatory vocabulary"):
        load_k1_experiment_config(malformed)


def test_valid_custom_config_cannot_become_confirmatory_evidence(
    tmp_path: Path,
) -> None:
    payload = json.loads(K1_CONFIG.read_text(encoding="utf-8"))
    payload["common"]["n_layer"] = 3
    custom = tmp_path / "k1.json"
    custom.write_text(json.dumps(payload), encoding="utf-8")

    experiment = load_k1_experiment_config(custom)

    assert experiment.is_canonical_protocol is False
    assert experiment.smoke_run().eligible_for_confirmatory_aggregate is False
    with pytest.raises(K1ConfigError, match="canonical K1 config digest"):
        experiment.confirmatory_run(vocab_size=64, num_trajectories=64)


def test_loader_rejects_false_source_entrypoint(tmp_path: Path) -> None:
    payload = json.loads(K1_CONFIG.read_text(encoding="utf-8"))
    payload["source_entrypoint"] = "false.py:pretend"
    custom = tmp_path / "k1.json"
    custom.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(K1ConfigError, match="source_entrypoint"):
        load_k1_experiment_config(custom)


def test_loader_rejects_noncanonical_probe_fold_count(tmp_path: Path) -> None:
    payload = json.loads(K1_CONFIG.read_text(encoding="utf-8"))
    payload["probe"]["folds"] = 4
    custom = tmp_path / "k1.json"
    custom.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(K1ConfigError, match="probe.folds"):
        load_k1_experiment_config(custom)


def test_loader_rejects_noncanonical_probe_metric_label(tmp_path: Path) -> None:
    payload = json.loads(K1_CONFIG.read_text(encoding="utf-8"))
    payload["probe"]["primary_metric"] = "misleading_5fold_label"
    custom = tmp_path / "k1.json"
    custom.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(K1ConfigError, match="probe.primary_metric"):
        load_k1_experiment_config(custom)


def test_heldout_probe_recovers_a_shared_linear_map() -> None:
    coordinates = np.linspace(-1.0, 1.0, 64)
    embeddings = np.column_stack(
        [coordinates, coordinates**2, np.sin(coordinates), np.ones_like(coordinates)]
    )

    result = evaluate_embedding_probes(embeddings, folds=5)

    assert result.independent_float64_in_sample_r2 == pytest.approx(1.0)
    assert result.heldout_r2 == pytest.approx(1.0)
    assert len(result.fold_r2) == 5
    assert result.n_bins == 64
    assert result.folds == 5


def test_heldout_probe_does_not_reuse_heldout_rows() -> None:
    embeddings = np.eye(20)

    result = evaluate_embedding_probes(embeddings, folds=5)

    assert result.independent_float64_in_sample_r2 == pytest.approx(1.0)
    assert result.heldout_r2 < 0.5


def test_learning_rate_schedule_changes_at_preregistered_step() -> None:
    run = load_k1_experiment_config(K1_CONFIG).smoke_run()

    assert learning_rate_for_step(run, 0) == pytest.approx(1e-3)
    assert learning_rate_for_step(run, 49) == pytest.approx(1e-3)
    assert learning_rate_for_step(run, 50) == pytest.approx(1e-4)
    assert learning_rate_for_step(run, 100) == pytest.approx(1e-4)
    assert run_id_for(run) == "k1-smoke-v64-d64-s1"
    assert run_id_for(run, harness_commit="a" * 40) == "k1-smoke-v64-d64-s1-gaaaaaaaa"

    with pytest.raises(ValueError, match="step"):
        learning_rate_for_step(run, 101)


@pytest.mark.parametrize("folds", [1, 20, 21])
def test_probe_rejects_degenerate_fold_counts(folds: int) -> None:
    with pytest.raises(ValueError, match="folds"):
        evaluate_embedding_probes(np.eye(20), folds=folds)
