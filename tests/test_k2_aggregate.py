from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

import kepler_newton_repro.k2_aggregate as aggregate_module
import kepler_newton_repro.k2_verify as k2_verify_module
from kepler_newton_repro.k2 import load_k2_experiment_config
from kepler_newton_repro.k2_aggregate import (
    BOOTSTRAP_REPLICATES,
    CANONICAL_NOISE_SCALES,
    HELD_OUT_TRAJECTORIES,
    K2AggregateError,
    K2SourceSnapshot,
    compute_k2_aggregate_statistics,
    execute_k2_aggregate,
    load_verified_k2_source_snapshot,
    validate_k2_source_snapshots,
    verify_k2_aggregate,
)

PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k2_noise.json"
FAKE_GIT = {"commit": "a" * 40, "dirty": False, "status": []}


def _error_matrix(means: tuple[float, ...]) -> np.ndarray:
    variation = np.linspace(-0.05, 0.05, HELD_OUT_TRAJECTORIES, dtype=np.float64)
    return np.stack(
        [np.asarray(mean + variation, dtype=np.float64) for mean in means], axis=0
    )


def _snapshots(errors: np.ndarray | None = None) -> tuple[K2SourceSnapshot, ...]:
    experiment = load_k2_experiment_config(CONFIG)
    if errors is None:
        errors = _error_matrix((1.0, 0.9, 0.8, 0.7, 0.75, 1.2))
    held_out_ids = np.arange(1000, 2000, dtype=np.int64)
    snapshots: list[K2SourceSnapshot] = []
    for index, scale in enumerate(CANONICAL_NOISE_SCALES):
        config = experiment.confirmatory_run(noise_scale=scale, device="cuda")
        summary = {
            "run_kind": "confirmatory",
            "eligible_for_confirmatory_aggregate": True,
            "supports_claim_verdict": False,
            "config": config.to_dict(),
            "provenance": {
                "source_config_sha256": experiment.source_config_sha256,
                "source_commit": "d1e37bd3597ae507b1726e10d9b40ff942606ab3",
                "upstream_manifest_sha256": (
                    "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788"
                ),
                "git": dict(FAKE_GIT),
                "harness_files_sha256": {"harness.py": "1" * 64},
                "pinned_source_sha256": {"source.py": "2" * 64},
            },
            "data_manifest": {
                "orbital_parameters": {"sha256": "3" * 64},
                "all_trajectories": {"sha256": "4" * 64},
                "train_ids": {"sha256": "5" * 64},
                "held_out_ids": {"sha256": "6" * 64},
                "final_test_batch_indices": {"sha256": "8" * 64},
                "split_rule": "train=[0,1000); held_out=[1000,2000)",
            },
            "model_state": {
                "initial_sha256": "7" * 64,
                "final_sha256": f"{index + 8:x}" * 64,
            },
        }
        artifact_sha256 = {
            "summary.json": f"{index + 1:x}" * 64,
            "evidence.npz": f"{index + 2:x}" * 64,
            "checkpoint.pt": f"{index + 3:x}" * 64,
            "config.json": experiment.source_config_sha256,
            "diagnostic.png": f"{index + 4:x}" * 64,
        }
        snapshots.append(
            K2SourceSnapshot(
                output_dir=Path(f"/synthetic/k2-sigma-{index}"),
                run_id=f"k2-sigma-{index}",
                noise_scale=float(scale),
                summary=summary,
                artifact_manifest_sha256=f"{index + 9:x}" * 64,
                artifact_sha256=artifact_sha256,
                held_out_ids=held_out_ids.copy(),
                held_out_per_trajectory_error=np.array(errors[index], copy=True),
            )
        )
    return tuple(snapshots)


def _refresh_artifact_manifest(output_dir: Path, name: str) -> None:
    manifest_path = output_dir / "artifacts.json"
    manifest = json.loads(manifest_path.read_text())
    content = (output_dir / name).read_bytes()
    manifest["files"][name] = {
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _write_fake_source_bundle(output_dir: Path, *, error_offset: float = 0.0) -> None:
    output_dir.mkdir()
    experiment = load_k2_experiment_config(CONFIG)
    config = experiment.confirmatory_run(noise_scale=0.1, device="cuda")
    held_out_ids = np.arange(1000, 2000, dtype=np.int64)
    truth = np.zeros((1000, 100, 2), dtype=np.float64)
    generated = np.zeros_like(truth)
    generated[:, 50:, 0] = np.linspace(0.1, 1.0, 1000)[:, None]
    errors = np.linalg.norm(generated[:, 50:] - truth[:, 50:], axis=2).mean(axis=1)
    np.savez(
        output_dir / "evidence.npz",
        held_out_ids=held_out_ids,
        held_out_trajectories=truth,
        held_out_generated=generated,
        held_out_per_trajectory_error=np.asarray(
            errors + error_offset, dtype=np.float64
        ),
    )
    summary = {
        "run_kind": "confirmatory",
        "eligible_for_confirmatory_aggregate": True,
        "supports_claim_verdict": False,
        "config": config.to_dict(),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    (output_dir / "checkpoint.pt").write_bytes(b"checkpoint")
    (output_dir / "config.json").write_bytes(b"{}\n")
    (output_dir / "diagnostic.png").write_bytes(b"diagnostic")
    files = {}
    for name in (
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    ):
        content = (output_dir / name).read_bytes()
        files[name] = {
            "sha256": hashlib.sha256(content).hexdigest(),
            "bytes": len(content),
        }
    (output_dir / "artifacts.json").write_text(
        json.dumps({"schema_version": 1, "files": files}, indent=2, sort_keys=True)
        + "\n"
    )


def test_source_snapshot_recomputes_errors_and_brackets_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _write_fake_source_bundle(source)
    calls = 0

    def passed_report(path: Path) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        return SimpleNamespace(passed=True, failures=())

    monkeypatch.setattr(aggregate_module, "verify_k2_run", passed_report)

    snapshot = load_verified_k2_source_snapshot(source)

    assert calls == 2
    np.testing.assert_allclose(
        snapshot.held_out_per_trajectory_error,
        np.linspace(0.1, 1.0, 1000, dtype=np.float64),
        rtol=0.0,
        atol=1e-15,
    )


def test_independent_verifier_source_snapshot_accepts_canonical_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _write_fake_source_bundle(source)
    calls = 0

    def passed_report(path: Path) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        return SimpleNamespace(passed=True, failures=())

    monkeypatch.setattr(aggregate_module, "verify_k2_run", passed_report)
    protocol = aggregate_module._verifier_protocol_from_config_bytes(
        CONFIG.read_bytes()
    )

    snapshot = aggregate_module._verifier_load_source_snapshot(source, protocol)

    assert calls == 2
    assert snapshot.summary["config"]["num_points_per_trajectory"] == 100
    np.testing.assert_allclose(
        snapshot.held_out_per_trajectory_error,
        np.linspace(0.1, 1.0, 1000, dtype=np.float64),
        rtol=0.0,
        atol=1e-15,
    )


def test_source_snapshot_rejects_saved_error_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _write_fake_source_bundle(source, error_offset=0.01)
    monkeypatch.setattr(
        aggregate_module,
        "verify_k2_run",
        lambda path: SimpleNamespace(passed=True, failures=()),
    )

    with pytest.raises(K2AggregateError, match="error vector does not recompute"):
        load_verified_k2_source_snapshot(source)


def test_source_snapshot_rejects_change_during_second_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    _write_fake_source_bundle(source)
    calls = 0

    def mutating_report(path: Path) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls == 2:
            (source / "diagnostic.png").write_bytes(b"changed during verification")
        return SimpleNamespace(passed=True, failures=())

    monkeypatch.setattr(aggregate_module, "verify_k2_run", mutating_report)

    with pytest.raises(K2AggregateError, match="artifact changed during snapshot"):
        load_verified_k2_source_snapshot(source)


def test_bootstrap_support_decision_and_tie_mass_are_deterministic() -> None:
    errors = _error_matrix((1.0, 0.9, 0.7, 0.7, 0.75, 1.2))

    bootstrap, statistics, index_digest = compute_k2_aggregate_statistics(errors)

    assert bootstrap.shape == (BOOTSTRAP_REPLICATES, 6)
    assert bootstrap.dtype == np.float64
    assert len(index_digest) == 64
    assert statistics["verdict"] == "support"
    assert statistics["support_rule_met"] is True
    assert statistics["refute_rule_met"] is False
    assert statistics["observed_optimum_noise_scales"] == [0.03, 0.1]
    frequencies = statistics["bootstrap_optimum_frequency"]
    assert frequencies[2] == pytest.approx(0.5)
    assert frequencies[3] == pytest.approx(0.5)
    assert sum(frequencies) == pytest.approx(1.0)
    assert all(item["statistical_superiority"] for item in statistics["comparisons"])
    assert all(item["material_reduction"] for item in statistics["comparisons"])


def test_bootstrap_refute_and_inconclusive_decisions() -> None:
    refute_errors = _error_matrix((1.0, 1.1, 1.2, 1.4, 1.3, 1.0))
    _, refute, _ = compute_k2_aggregate_statistics(refute_errors)
    assert refute["verdict"] == "refute"
    assert refute["support_rule_met"] is False
    assert refute["refute_rule_met"] is True

    inconclusive_errors = _error_matrix((1.0, 0.98, 0.97, 0.95, 0.96, 1.0))
    _, inconclusive, _ = compute_k2_aggregate_statistics(inconclusive_errors)
    assert inconclusive["verdict"] == "inconclusive"
    assert inconclusive["support_rule_met"] is False
    assert inconclusive["refute_rule_met"] is False

    noisy_negative = np.ones((6, HELD_OUT_TRAJECTORIES), dtype=np.float64)
    noisy_negative[3, :900] = 0.0
    noisy_negative[3, 900:] = 11.1
    noisy_negative[5] = 2.0
    _, conservative, _ = compute_k2_aggregate_statistics(noisy_negative)
    comparisons = cast(list[dict[str, object]], conservative["comparisons"])
    comparison_zero = comparisons[0]
    assert cast(float, comparison_zero["relative_reduction"]) < -0.10
    assert comparison_zero["materially_negative_reduction"] is False
    assert comparison_zero["refute_against_comparator"] is False
    assert conservative["verdict"] == "inconclusive"


def test_verifier_uses_sealed_ten_percent_boundary_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    means = np.asarray((1.0, 0.99, 0.98, 0.905, 0.97, 1.0), dtype=np.float64)
    errors = np.repeat(means[:, None], HELD_OUT_TRAJECTORIES, axis=1)
    bootstrap = np.repeat(means[None, :], BOOTSTRAP_REPLICATES, axis=0)
    monkeypatch.setattr(aggregate_module, "MATERIAL_RELATIVE_REDUCTION", 0.09)

    producer_statistics = aggregate_module.summarize_k2_aggregate_statistics(
        errors, bootstrap
    )
    protocol = aggregate_module._verifier_protocol_from_config_bytes(
        CONFIG.read_bytes()
    )
    _, _, verifier_statistics = aggregate_module._verifier_replay_statistics(
        errors, protocol
    )

    assert producer_statistics["verdict"] == "support"
    assert protocol.material_relative_reduction == 0.10
    assert verifier_statistics["verdict"] == "inconclusive"
    assert verifier_statistics["support_rule_met"] is False


def test_source_validation_sorts_grid_and_rejects_identity_mismatch() -> None:
    snapshots = _snapshots()

    ordered, shared = validate_k2_source_snapshots(
        tuple(reversed(snapshots)),
        project_root=PROJECT_ROOT,
    )

    assert tuple(snapshot.noise_scale for snapshot in ordered) == CANONICAL_NOISE_SCALES
    assert shared["git"] == FAKE_GIT

    duplicate = list(snapshots)
    duplicate[-1] = duplicate[0]
    with pytest.raises(
        K2AggregateError, match="identities must be unique|duplicate source"
    ):
        validate_k2_source_snapshots(duplicate, project_root=PROJECT_ROOT)

    mismatched = list(_snapshots())
    mismatched[2].summary["data_manifest"]["all_trajectories"]["sha256"] = "f" * 64
    with pytest.raises(K2AggregateError, match="shared identity"):
        validate_k2_source_snapshots(mismatched, project_root=PROJECT_ROOT)


def test_source_validation_rejects_smoke_or_noncanonical_config() -> None:
    snapshots = list(_snapshots())
    experiment = load_k2_experiment_config(CONFIG)
    snapshots[0].summary["run_kind"] = "smoke"
    snapshots[0].summary["eligible_for_confirmatory_aggregate"] = False
    snapshots[0].summary["config"] = experiment.smoke_run().to_dict()

    with pytest.raises(K2AggregateError, match="sealed sigma=0 run|not confirmatory"):
        validate_k2_source_snapshots(snapshots, project_root=PROJECT_ROOT)


@pytest.mark.parametrize(
    "callable_name",
    (
        "validate_k2_source_snapshots",
        "_read_regular_bytes",
        "_write_aggregate_body",
        "_load_aggregate_artifact_bytes",
        "_verify_k2_aggregate_core",
    ),
)
def test_runtime_guard_rejects_replaced_critical_callable(
    callable_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aggregate_module, callable_name, lambda *args, **kwargs: None)

    with pytest.raises(K2AggregateError, match="bytecode differs from source"):
        aggregate_module._assert_runtime_aggregate_matches_source()


def test_runtime_guard_rejects_replaced_source_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aggregate_module,
        "verify_k2_run",
        lambda path: SimpleNamespace(passed=True, failures=()),
    )

    with pytest.raises(
        K2AggregateError,
        match="dependency bytecode differs from source for verify_k2_run",
    ):
        aggregate_module._assert_runtime_aggregate_matches_source()


def test_runtime_guard_precedes_replaced_checks_constructor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DiscardingFailures(list[str]):
        def append(self, item: str) -> None:
            return None

    def compromised_init(instance: Any) -> None:
        instance.passed = 0
        instance.failures = DiscardingFailures()

    monkeypatch.setattr(aggregate_module._Checks, "__init__", compromised_init)

    report = verify_k2_aggregate(
        Path("/nonexistent/k2-aggregate"),
        run_dirs=tuple(Path(f"/nonexistent/run-{index}") for index in range(6)),
        project_root=PROJECT_ROOT,
    )

    assert report.passed is False
    assert report.checks_failed == 1
    assert any("_Checks.__init__" in failure for failure in report.failures)


@pytest.mark.parametrize("target", ("reader", "checks"))
def test_runtime_guard_rejects_replaced_source_verifier_helpers(
    target: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if target == "reader":
        monkeypatch.setattr(
            k2_verify_module, "_read_regular_bytes", lambda *args, **kwargs: b""
        )
    else:
        monkeypatch.setattr(
            k2_verify_module._Checks, "require", lambda *args, **kwargs: None
        )

    with pytest.raises(K2AggregateError, match="source-verifier bytecode differs"):
        aggregate_module._assert_runtime_aggregate_matches_source()


def test_runtime_guard_rejects_replaced_source_verifier_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        k2_verify_module, "generate_k2_predictions", lambda *args, **kwargs: None
    )

    with pytest.raises(
        K2AggregateError,
        match="dependency bytecode differs from source for generate_k2_predictions",
    ):
        aggregate_module._assert_runtime_aggregate_matches_source()


def test_transactional_aggregate_round_trip_and_bootstrap_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = _snapshots()
    by_name = {snapshot.run_id: snapshot for snapshot in snapshots}
    run_dirs = tuple(
        Path("/synthetic") / snapshot.run_id for snapshot in reversed(snapshots)
    )
    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )
    monkeypatch.setattr(
        aggregate_module, "_git_provenance", lambda path: dict(FAKE_GIT)
    )
    monkeypatch.setattr(
        aggregate_module,
        "load_verified_k2_source_snapshot",
        lambda path: by_name[path.name],
    )
    monkeypatch.setattr(
        aggregate_module,
        "_verifier_load_source_snapshot",
        lambda path, protocol: by_name[path.name],
    )
    output_dir = tmp_path / "k2-aggregate"

    result = execute_k2_aggregate(
        run_dirs=run_dirs,
        output_dir=output_dir,
        project_root=PROJECT_ROOT,
    )

    assert result.output_dir == output_dir
    assert {path.name for path in output_dir.iterdir()} == {
        "aggregate.npz",
        "artifacts.json",
        "config.json",
        "summary.json",
    }
    summary = json.loads(result.summary_path.read_text())
    assert summary["statistics"]["verdict"] == "support"
    assert summary["supports_claim_verdict"] is True
    assert summary["source_run_count"] == 6
    assert summary["config"]["bootstrap_rng"] == "numpy.random.Generator"
    assert summary["config"]["bootstrap_bit_generator"] == "PCG64"
    assert len(summary["bootstrap_index_sha256"]) == 64
    report = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert report.passed, report.failures
    assert report.checks_failed == 0

    original_manifest = result.manifest_path.read_bytes()
    original_summary = result.summary_path.read_bytes()
    original_evidence = result.evidence_path.read_bytes()

    original_summary_object = json.loads(original_summary)
    with np.load(result.evidence_path, allow_pickle=False) as archive:
        reference_bootstrap = np.array(archive["bootstrap_means"], copy=True)
    reference_index_sha256 = original_summary_object["bootstrap_index_sha256"]
    reference_statistics = original_summary_object["statistics"]
    original_replay = aggregate_module._verifier_replay_statistics

    def mutate_summary_during_replay(
        errors: np.ndarray,
        protocol: Any,
    ) -> tuple[np.ndarray, str, dict[str, object]]:
        replay = original_replay(errors, protocol)
        result.summary_path.write_bytes(original_summary + b" ")
        return replay

    monkeypatch.setattr(
        aggregate_module,
        "_verifier_replay_statistics",
        mutate_summary_during_replay,
    )
    changed_during_verification = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert changed_during_verification.passed is False
    assert any(
        "aggregate artifact changed during verification: summary.json" in failure
        for failure in changed_during_verification.failures
    )
    result.summary_path.write_bytes(original_summary)
    result.manifest_path.write_bytes(original_manifest)

    extra_entry = output_dir / "appeared-during-verification.tmp"

    def add_entry_during_replay(
        errors: np.ndarray,
        protocol: Any,
    ) -> tuple[np.ndarray, str, dict[str, object]]:
        replay = original_replay(errors, protocol)
        extra_entry.write_bytes(b"unexpected concurrent entry")
        return replay

    monkeypatch.setattr(
        aggregate_module,
        "_verifier_replay_statistics",
        add_entry_during_replay,
    )
    entry_changed_during_verification = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert entry_changed_during_verification.passed is False
    assert any(
        "aggregate output entries changed during verification" in failure
        for failure in entry_changed_during_verification.failures
    )
    extra_entry.unlink()

    monkeypatch.setattr(
        aggregate_module,
        "_verifier_replay_statistics",
        lambda errors, protocol: (
            reference_bootstrap,
            reference_index_sha256,
            reference_statistics,
        ),
    )

    def assert_summary_mutation_rejected(
        mutate: Callable[[dict[str, Any]], None],
        expected_failure: str,
    ) -> None:
        forged = json.loads(original_summary)
        mutate(forged)
        result.summary_path.write_text(
            json.dumps(forged, indent=2, sort_keys=True) + "\n"
        )
        _refresh_artifact_manifest(output_dir, "summary.json")
        mutation_report = verify_k2_aggregate(
            output_dir,
            run_dirs=run_dirs,
            project_root=PROJECT_ROOT,
        )
        assert mutation_report.passed is False
        assert any(
            expected_failure in failure for failure in mutation_report.failures
        ), mutation_report.failures
        result.summary_path.write_bytes(original_summary)
        result.manifest_path.write_bytes(original_manifest)

    claim_mutations: tuple[tuple[str, Callable[[dict[str, Any]], None], str], ...] = (
        (
            "verdict",
            lambda value: value["statistics"].__setitem__("verdict", "refute"),
            "statistics or verdict",
        ),
        (
            "support rule",
            lambda value: value["statistics"].__setitem__("support_rule_met", False),
            "statistics or verdict",
        ),
        (
            "refute rule",
            lambda value: value["statistics"].__setitem__("refute_rule_met", True),
            "statistics or verdict",
        ),
        (
            "comparison interval",
            lambda value: value["statistics"]["comparisons"][0].__setitem__(
                "mean_difference_ci95", [-0.3, 0.5]
            ),
            "statistics or verdict",
        ),
        (
            "relative reduction",
            lambda value: value["statistics"]["comparisons"][0].__setitem__(
                "relative_reduction", 0.001
            ),
            "statistics or verdict",
        ),
        (
            "primary scale",
            lambda value: value["config"].__setitem__("primary_noise_scale", 0.03),
            "config summary",
        ),
        (
            "comparators",
            lambda value: value["config"].__setitem__(
                "comparator_noise_scales", [0.0, 0.3]
            ),
            "config summary",
        ),
        (
            "material threshold",
            lambda value: value["config"].__setitem__(
                "minimum_material_relative_reduction", 0.09
            ),
            "config summary",
        ),
        (
            "verdict eligibility",
            lambda value: value.__setitem__("supports_claim_verdict", False),
            "explicitly support",
        ),
        (
            "source record identity",
            lambda value: value["source_runs"][0].__setitem__(
                "evidence_sha256", "f" * 64
            ),
            "source records",
        ),
        (
            "shared identity",
            lambda value: value["shared_invariants"].__setitem__(
                "initial_model_state_sha256", "f" * 64
            ),
            "shared invariants",
        ),
    )
    for label, mutate, expected_failure in claim_mutations:
        try:
            assert_summary_mutation_rejected(mutate, expected_failure)
        except AssertionError as exc:
            raise AssertionError(f"claim mutation was not rejected: {label}") from exc

    manifest = json.loads(original_manifest)
    manifest["schema_version"] = True
    result.manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    wrong_manifest_type = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert wrong_manifest_type.passed is False
    assert any("manifest schema" in failure for failure in wrong_manifest_type.failures)
    result.manifest_path.write_bytes(original_manifest)

    forged_summary = json.loads(original_summary)
    forged_summary["provenance"]["git"]["dirty"] = 0
    result.summary_path.write_text(
        json.dumps(forged_summary, indent=2, sort_keys=True) + "\n"
    )
    _refresh_artifact_manifest(output_dir, "summary.json")
    wrong_git_type = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert wrong_git_type.passed is False
    assert any("Git state differs" in failure for failure in wrong_git_type.failures)
    result.summary_path.write_bytes(original_summary)
    result.manifest_path.write_bytes(original_manifest)

    forged_summary = json.loads(original_summary)
    forged_summary["bootstrap_index_sha256"] = "0" * 64
    result.summary_path.write_text(
        json.dumps(forged_summary, indent=2, sort_keys=True) + "\n"
    )
    _refresh_artifact_manifest(output_dir, "summary.json")
    wrong_index_digest = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert wrong_index_digest.passed is False
    assert any(
        "bootstrap index digest" in failure for failure in wrong_index_digest.failures
    )
    result.summary_path.write_bytes(original_summary)
    result.manifest_path.write_bytes(original_manifest)

    result.evidence_path.write_bytes(b"not an npz archive")
    _refresh_artifact_manifest(output_dir, "aggregate.npz")
    malformed_evidence = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert malformed_evidence.passed is False
    result.evidence_path.write_bytes(original_evidence)
    result.manifest_path.write_bytes(original_manifest)

    with np.load(result.evidence_path, allow_pickle=False) as archive:
        arrays = {name: np.array(archive[name], copy=True) for name in archive.files}
    assert arrays["per_trajectory_errors"].shape == (1000, 6)
    arrays["bootstrap_means"][0, 0] += 0.001
    np.savez(result.evidence_path, **arrays)
    _refresh_artifact_manifest(output_dir, "aggregate.npz")
    forged = verify_k2_aggregate(
        output_dir,
        run_dirs=run_dirs,
        project_root=PROJECT_ROOT,
    )
    assert forged.passed is False
    assert any(
        "bootstrap means do not replay" in failure for failure in forged.failures
    )


def test_aggregate_refuses_dirty_git_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )
    monkeypatch.setattr(
        aggregate_module,
        "_git_provenance",
        lambda path: {"commit": "a" * 40, "dirty": True, "status": ["M file"]},
    )
    output_dir = tmp_path / "dirty-aggregate"

    with pytest.raises(K2AggregateError, match="clean Git state"):
        execute_k2_aggregate(
            run_dirs=tuple(Path(f"run-{index}") for index in range(6)),
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
        )

    assert not output_dir.exists()


@pytest.mark.parametrize("output_name", (".hidden-aggregate", "k2.partial-aggregate"))
def test_aggregate_refuses_unverifiable_output_identity(
    output_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )
    monkeypatch.setattr(
        aggregate_module, "_git_provenance", lambda path: dict(FAKE_GIT)
    )
    output_dir = tmp_path / output_name

    with pytest.raises(K2AggregateError, match="cannot be produced"):
        execute_k2_aggregate(
            run_dirs=tuple(Path(f"run-{index}") for index in range(6)),
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
        )

    assert not output_dir.exists()
    assert not list(tmp_path.glob(f".{output_name}.partial-*"))


def test_public_verifier_rejects_hidden_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )

    report = verify_k2_aggregate(
        tmp_path / ".hidden-aggregate",
        run_dirs=tuple(Path(f"run-{index}") for index in range(6)),
        project_root=PROJECT_ROOT,
    )

    assert report.passed is False
    assert report.failures == (
        "partial aggregate directory identities are not verifiable",
    )


def test_aggregate_refuses_broken_output_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = _snapshots()
    by_name = {snapshot.run_id: snapshot for snapshot in snapshots}
    run_dirs = tuple(Path("/synthetic") / snapshot.run_id for snapshot in snapshots)
    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )
    monkeypatch.setattr(
        aggregate_module, "_git_provenance", lambda path: dict(FAKE_GIT)
    )
    monkeypatch.setattr(
        aggregate_module,
        "load_verified_k2_source_snapshot",
        lambda path: by_name[path.name],
    )
    output_dir = tmp_path / "broken-output"
    output_dir.symlink_to(tmp_path / "missing-target", target_is_directory=True)

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        execute_k2_aggregate(
            run_dirs=run_dirs,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
        )

    assert output_dir.is_symlink()
    assert not list(tmp_path.glob(".broken-output.partial-*"))


def test_atomic_promotion_does_not_clobber_late_destination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = _snapshots()
    by_name = {snapshot.run_id: snapshot for snapshot in snapshots}
    run_dirs = tuple(Path("/synthetic") / snapshot.run_id for snapshot in snapshots)
    final_output = tmp_path / "late-destination"
    original_write = aggregate_module._write_aggregate_body

    def write_then_create_destination(**kwargs: Any) -> Any:
        result = original_write(**kwargs)
        final_output.mkdir()
        (final_output / "occupant.txt").write_text("must survive\n")
        return result

    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )
    monkeypatch.setattr(
        aggregate_module, "_git_provenance", lambda path: dict(FAKE_GIT)
    )
    monkeypatch.setattr(
        aggregate_module,
        "load_verified_k2_source_snapshot",
        lambda path: by_name[path.name],
    )
    monkeypatch.setattr(
        aggregate_module, "_write_aggregate_body", write_then_create_destination
    )
    monkeypatch.setattr(
        aggregate_module,
        "_verify_k2_aggregate_core",
        lambda *args, **kwargs: SimpleNamespace(passed=True, failures=()),
    )

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        execute_k2_aggregate(
            run_dirs=run_dirs,
            output_dir=final_output,
            project_root=PROJECT_ROOT,
        )

    assert (final_output / "occupant.txt").read_text() == "must survive\n"
    assert {path.name for path in final_output.iterdir()} == {"occupant.txt"}
    partials = list(tmp_path.glob(".late-destination.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k2-aggregate-incomplete").is_file()
    assert (partials[0] / "failure.json").is_file()


def test_aggregate_self_verification_failure_blocks_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = _snapshots()
    by_name = {snapshot.run_id: snapshot for snapshot in snapshots}
    run_dirs = tuple(Path("/synthetic") / snapshot.run_id for snapshot in snapshots)
    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )
    monkeypatch.setattr(
        aggregate_module, "_git_provenance", lambda path: dict(FAKE_GIT)
    )
    monkeypatch.setattr(
        aggregate_module,
        "load_verified_k2_source_snapshot",
        lambda path: by_name[path.name],
    )
    monkeypatch.setattr(
        aggregate_module,
        "_verify_k2_aggregate_core",
        lambda *args, **kwargs: SimpleNamespace(
            passed=False,
            failures=("forced independent replay failure",),
        ),
    )
    output_dir = tmp_path / "rejected-aggregate"

    with pytest.raises(K2AggregateError, match="pre-promotion verification failed"):
        execute_k2_aggregate(
            run_dirs=run_dirs,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
        )

    assert not output_dir.exists()
    partials = list(tmp_path.glob(".rejected-aggregate.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k2-aggregate-incomplete").is_file()
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["supports_claim_verdict"] is False
    assert "pre-promotion verification failed" in failure["exception_message"]


def test_aggregate_failure_preserves_partial_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = _snapshots()
    by_name = {snapshot.run_id: snapshot for snapshot in snapshots}
    run_dirs = tuple(Path("/synthetic") / snapshot.run_id for snapshot in snapshots)
    monkeypatch.setattr(
        aggregate_module, "_assert_runtime_aggregate_matches_source", lambda: None
    )
    monkeypatch.setattr(
        aggregate_module, "_git_provenance", lambda path: dict(FAKE_GIT)
    )
    monkeypatch.setattr(
        aggregate_module,
        "load_verified_k2_source_snapshot",
        lambda path: by_name[path.name],
    )
    monkeypatch.setattr(
        aggregate_module,
        "_write_aggregate_body",
        lambda **kwargs: (_ for _ in ()).throw(
            RuntimeError("forced aggregate failure")
        ),
    )
    output_dir = tmp_path / "failed-aggregate"

    with pytest.raises(RuntimeError, match="forced aggregate failure"):
        execute_k2_aggregate(
            run_dirs=run_dirs,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
        )

    assert not output_dir.exists()
    partials = list(tmp_path.glob(".failed-aggregate.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k2-aggregate-incomplete").is_file()
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["supports_claim_verdict"] is False
