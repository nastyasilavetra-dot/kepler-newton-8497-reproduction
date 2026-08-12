from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import kepler_newton_repro.k3_aggregate as aggregate_module
from kepler_newton_repro.k3_aggregate import (
    CANONICAL_TARGETS,
    K3AggregateError,
    K3SourceSnapshot,
    build_k3_aggregate_report,
    decide_k3_primary_verdict,
    summarize_k3_source_scores,
    validate_k3_source_snapshots,
)
from kepler_newton_repro.k3_aggregate_verify import _verify_k3_aggregate_payload
from kepler_newton_repro.k3_contract import (
    CANONICAL_BLOCK_SIZES,
    K3RunConfig,
    canonical_k3_run_config_sha256,
    load_k3_contract,
    load_k3_sensitivity_contract,
)
from kepler_newton_repro.k3_verify import K3RunBundleVerificationReport

PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
SENSITIVITY_CONFIG = PROJECT_ROOT / "configs" / "k3_seed_sensitivity.json"
FAKE_GIT = {"commit": "a" * 40, "dirty": False, "status": []}


def _snapshots() -> tuple[K3SourceSnapshot, ...]:
    contract = load_k3_contract(CONFIG)
    snapshots = []
    for block_size in CANONICAL_BLOCK_SIZES:
        run = contract.confirmatory_run(block_size=block_size, device="cuda")
        paper_values = tuple(0.75 for _ in CANONICAL_TARGETS)
        held_out_values = tuple(0.70 for _ in CANONICAL_TARGETS)
        summary = {
            "schema_version": 1,
            "claim_id": "K3",
            "run_kind": "confirmatory",
            "block_size": block_size,
            "supports_claim_verdict": False,
            "eligible_for_confirmatory_aggregate": True,
            "run_config_sha256": canonical_k3_run_config_sha256(run),
            "source_config_sha256": contract.source_config_sha256,
            "dataset_aggregate_sha256": "d" * 64,
            "sequence_content_sha256": "1" * 64,
            "provenance": {
                "source_commit": "b" * 40,
                "upstream_manifest_sha256": "c" * 64,
                "pinned_source_sha256": {"source.py": "e" * 64},
                "harness_files_sha256": {"harness.py": "f" * 64},
                "git": dict(FAKE_GIT),
            },
            "model_state": {
                "initial_sha256": f"{block_size % 10:x}" * 64,
                "final_sha256": f"{(block_size + 1) % 10:x}" * 64,
            },
            "metrics": {
                "paper_style": {
                    "target_labels": list(CANONICAL_TARGETS),
                    "r2_last": list(paper_values),
                    "family_mean_r2_last": [0.75, 0.75],
                    "family_minimum_r2_last": [0.75, 0.75],
                },
                "held_out": {
                    "target_labels": list(CANONICAL_TARGETS),
                    "r2_last": list(held_out_values),
                    "family_mean_r2_last": [0.70, 0.70],
                    "family_minimum_r2_last": [0.70, 0.70],
                },
            },
            "artifacts": {
                "checkpoint": "checkpoint.pt",
                "config": "config.json",
                "diagnostic": "diagnostic.png",
                "evidence": "evidence.npz",
            },
        }
        snapshots.append(
            K3SourceSnapshot(
                output_dir=Path(f"/synthetic/k3-block-{block_size}"),
                source_id=f"k3-block-{block_size}",
                block_size=block_size,
                summary=summary,
                artifact_manifest_sha256=f"{(block_size + 2) % 10:x}" * 64,
                artifact_sha256={
                    "summary.json": f"{(block_size + 3) % 10:x}" * 64,
                    "evidence.npz": f"{(block_size + 4) % 10:x}" * 64,
                    "checkpoint.pt": f"{(block_size + 5) % 10:x}" * 64,
                    "config.json": f"{(block_size + 6) % 10:x}" * 64,
                    "diagnostic.png": f"{(block_size + 7) % 10:x}" * 64,
                },
                paper_r2_last=paper_values,
                held_out_r2_last=held_out_values,
            )
        )
    return tuple(snapshots)


def _write_k3_source_bundle(
    root: Path, snapshot: K3SourceSnapshot
) -> tuple[Path, dict[str, bytes]]:
    source = root / snapshot.source_id
    source.mkdir()
    artifact_bytes = {
        "checkpoint.pt": b"authenticated checkpoint",
        "config.json": b"authenticated config",
        "diagnostic.png": b"\x89PNG\r\n\x1a\nsynthetic",
        "evidence.npz": b"authenticated evidence",
        "summary.json": json.dumps(
            snapshot.summary,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8"),
    }
    for name, content in artifact_bytes.items():
        (source / name).write_bytes(content)
    manifest = {
        "schema_version": 1,
        "files": {
            name: {
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            for name, content in artifact_bytes.items()
        },
    }
    (source / "artifacts.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return source, artifact_bytes


def _install_test_guarded_verifier(
    monkeypatch: pytest.MonkeyPatch, verifier: object
) -> None:
    monkeypatch.setattr(aggregate_module, "verify_k3_run_bundle_guarded", verifier)
    monkeypatch.setattr(aggregate_module, "_GUARDED_K3_VERIFIER_AUTHORITY", verifier)
    monkeypatch.setattr(
        aggregate_module,
        "_GUARDED_K3_VERIFIER_AUTHORITY_TOKEN",
        (verifier, getattr(verifier, "__code__")),
        raising=False,
    )


def _install_test_runtime_authority(
    monkeypatch: pytest.MonkeyPatch,
    *,
    live_name: str,
    authority_name: str,
    token_name: str,
    authority: object,
) -> None:
    monkeypatch.setattr(aggregate_module, live_name, authority)
    monkeypatch.setattr(aggregate_module, authority_name, authority, raising=False)
    monkeypatch.setattr(
        aggregate_module,
        token_name,
        (authority, getattr(authority, "__code__")),
        raising=False,
    )


def _replace_target_scores(
    snapshot: K3SourceSnapshot,
    *,
    paper: dict[str, float],
    held_out: dict[str, float] | None = None,
) -> K3SourceSnapshot:
    paper_values = list(snapshot.paper_r2_last)
    held_values = list(snapshot.held_out_r2_last)
    for target, value in paper.items():
        paper_values[CANONICAL_TARGETS.index(target)] = value
    for target, value in (held_out or {}).items():
        held_values[CANONICAL_TARGETS.index(target)] = value
    summary = deepcopy(snapshot.summary)
    summary["metrics"]["paper_style"]["r2_last"] = paper_values
    summary["metrics"]["held_out"]["r2_last"] = held_values
    return replace(
        snapshot,
        summary=summary,
        paper_r2_last=tuple(paper_values),
        held_out_r2_last=tuple(held_values),
    )


def _crossover_snapshots() -> tuple[K3SourceSnapshot, ...]:
    snapshots = list(_snapshots())
    short_index = CANONICAL_BLOCK_SIZES.index(2)
    long_index = CANONICAL_BLOCK_SIZES.index(100)
    snapshots[short_index] = _replace_target_scores(
        snapshots[short_index],
        paper={
            "F_magnitude": 0.93,
            "Fx": 0.96,
            "Fy": 0.96,
            "a": 0.70,
            "b": 0.70,
            "LRL_x": 0.70,
            "LRL_y": 0.70,
        },
        held_out={
            "F_magnitude": 0.95,
            "Fx": 0.95,
            "Fy": 0.95,
            "a": 0.85,
            "b": 0.85,
            "LRL_x": 0.85,
            "LRL_y": 0.85,
        },
    )
    snapshots[long_index] = _replace_target_scores(
        snapshots[long_index],
        paper={
            "F_magnitude": 0.70,
            "Fx": 0.70,
            "Fy": 0.70,
            "a": 0.92,
            "b": 0.94,
            "LRL_x": 0.96,
            "LRL_y": 0.98,
        },
        held_out={
            "F_magnitude": 0.85,
            "Fx": 0.85,
            "Fy": 0.85,
            "a": 0.95,
            "b": 0.95,
            "LRL_x": 0.95,
            "LRL_y": 0.95,
        },
    )
    return tuple(snapshots)


def test_verified_source_snapshot_uses_authenticated_bytes_and_verifies_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source_summary = deepcopy(source_snapshot.summary)
    source_summary["metrics"]["paper_style"]["family_mean_r2_last"] = [
        -100.0,
        -100.0,
    ]
    source_summary["metrics"]["held_out"]["family_mean_r2_last"] = [
        -200.0,
        -200.0,
    ]
    source, artifact_bytes = _write_k3_source_bundle(
        tmp_path,
        replace(source_snapshot, summary=source_summary),
    )
    manifest_bytes = (source / "artifacts.json").read_bytes()
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()
    context_calls: list[dict[str, object]] = []
    verification_calls: list[tuple[Path, object]] = []

    def build_context(**kwargs: object) -> object:
        context_calls.append(kwargs)
        return context

    def verify(path: Path, *, context: object) -> K3RunBundleVerificationReport:
        verification_calls.append((path, context))
        return K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    monkeypatch.setattr(
        aggregate_module, "build_k3_verification_context", build_context
    )
    _install_test_guarded_verifier(monkeypatch, verify)

    snapshot = aggregate_module.load_verified_k3_source_snapshot(
        source,
        run_config=run,
        source_config_path=CONFIG,
        prepared_dataset_root=tmp_path / "prepared",
        expected_dataset_aggregate_sha256="d" * 64,
        project_root=PROJECT_ROOT,
        upstream_root=tmp_path / "upstream",
        manifest_path=tmp_path / "upstream-manifest.json",
    )

    assert context_calls == [
        {
            "run_config": run,
            "source_config_path": CONFIG,
            "prepared_dataset_root": tmp_path / "prepared",
            "expected_dataset_aggregate_sha256": "d" * 64,
            "project_root": PROJECT_ROOT,
            "upstream_root": tmp_path / "upstream",
            "manifest_path": tmp_path / "upstream-manifest.json",
            "probe_sample_size": None,
        }
    ]
    assert len(verification_calls) == 2
    candidate_paths = [path for path, _ in verification_calls]
    assert candidate_paths[0] == candidate_paths[1]
    assert candidate_paths[0] != source
    assert [call_context for _, call_context in verification_calls] == [
        context,
        context,
    ]
    assert not candidate_paths[0].exists()
    assert snapshot.output_dir == source
    assert snapshot.source_id == source.name
    assert snapshot.block_size == 2
    assert snapshot.paper_r2_last == source_snapshot.paper_r2_last
    assert snapshot.held_out_r2_last == source_snapshot.held_out_r2_last
    assert (
        snapshot.artifact_manifest_sha256 == hashlib.sha256(manifest_bytes).hexdigest()
    )
    assert snapshot.artifact_sha256 == {
        name: hashlib.sha256(content).hexdigest()
        for name, content in artifact_bytes.items()
    }


def test_verified_source_snapshot_accepts_sealed_sensitivity_cuda_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sensitivity_contract = load_k3_sensitivity_contract(SENSITIVITY_CONFIG)
    run = sensitivity_contract.sensitivity_run(block_size=2, seed=1, device="cuda")
    source_snapshot = _snapshots()[1]
    summary = deepcopy(source_snapshot.summary)
    summary.update(
        {
            "run_kind": "sensitivity",
            "seed": 1,
            "eligible_for_confirmatory_aggregate": False,
            "run_config_sha256": canonical_k3_run_config_sha256(run),
            "source_config_sha256": sensitivity_contract.source_config_sha256,
        }
    )
    source, _ = _write_k3_source_bundle(
        tmp_path, replace(source_snapshot, summary=summary)
    )
    context = object()
    verification_calls: list[Path] = []

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )

    def verify(path: Path, *, context: object) -> K3RunBundleVerificationReport:
        verification_calls.append(path)
        return K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    _install_test_guarded_verifier(monkeypatch, verify)

    snapshot = aggregate_module.load_verified_k3_source_snapshot(
        source,
        run_config=run,
        source_config_path=SENSITIVITY_CONFIG,
        prepared_dataset_root=tmp_path / "prepared",
        expected_dataset_aggregate_sha256="d" * 64,
        project_root=PROJECT_ROOT,
        upstream_root=tmp_path / "upstream",
        manifest_path=tmp_path / "upstream-manifest.json",
    )

    assert len(verification_calls) == 2
    assert snapshot.summary["run_kind"] == "sensitivity"
    assert snapshot.block_size == 2


def test_source_snapshot_rejects_directory_swap_after_guarded_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    replacement_snapshot = _replace_target_scores(
        replace(source_snapshot, source_id="replacement"),
        paper={target: 0.123456789 for target in CANONICAL_TARGETS},
    )
    replacement, _ = _write_k3_source_bundle(tmp_path, replacement_snapshot)
    displaced = tmp_path / "displaced-original"
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )

    calls = 0
    rebound_paths: list[Path] = []

    def swapping_verifier(
        path: Path, *, context: object
    ) -> K3RunBundleVerificationReport:
        nonlocal calls
        calls += 1
        if calls == 1:
            path.rename(displaced)
            replacement.rename(path)
            rebound_paths.append(path)
        return K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    _install_test_guarded_verifier(monkeypatch, swapping_verifier)

    with pytest.raises(K3AggregateError, match="directory changed"):
        aggregate_module.load_verified_k3_source_snapshot(
            source,
            run_config=run,
            source_config_path=CONFIG,
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="d" * 64,
            project_root=PROJECT_ROOT,
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "upstream-manifest.json",
        )

    assert not displaced.exists()
    assert len(rebound_paths) == 1
    rebound = rebound_paths[0]
    assert rebound.is_dir()
    rebound_summary = json.loads((rebound / "summary.json").read_text(encoding="utf-8"))
    assert rebound_summary["metrics"]["paper_style"]["r2_last"][0] == 0.123456789
    shutil.rmtree(rebound)


def test_source_snapshot_does_not_cleanup_stale_path_after_pin_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()
    displaced = tmp_path / "pin-failure-displaced"
    replacement = tmp_path / "pin-failure-replacement"
    replacement.mkdir()
    rebound_paths: list[Path] = []
    original_open = aggregate_module._open_pinned_directory

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )

    def swapping_failed_open(path: Path, label: str) -> tuple[int, object]:
        if label == "private K3 source snapshot":
            path.rename(displaced)
            replacement.rename(path)
            rebound_paths.append(path)
            raise K3AggregateError("private K3 source snapshot changed while opened")
        return original_open(path, label)

    monkeypatch.setattr(
        aggregate_module,
        "_open_pinned_directory",
        swapping_failed_open,
    )

    with pytest.raises(K3AggregateError, match="changed while opened"):
        aggregate_module.load_verified_k3_source_snapshot(
            source,
            run_config=run,
            source_config_path=CONFIG,
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="d" * 64,
            project_root=PROJECT_ROOT,
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "upstream-manifest.json",
        )

    assert displaced.is_dir()
    assert len(rebound_paths) == 1
    assert rebound_paths[0].is_dir()
    displaced.rmdir()
    rebound_paths[0].rmdir()


def test_source_snapshot_rejects_replaced_guarded_verifier_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )
    monkeypatch.setattr(
        aggregate_module,
        "verify_k3_run_bundle_guarded",
        lambda path, *, context: SimpleNamespace(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
            supports_claim_verdict=False,
        ),
    )

    with pytest.raises(K3AggregateError, match="guarded verifier.*authority"):
        aggregate_module.load_verified_k3_source_snapshot(
            source,
            run_config=run,
            source_config_path=CONFIG,
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="d" * 64,
            project_root=PROJECT_ROOT,
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "upstream-manifest.json",
        )


def test_source_snapshot_rejects_replaced_runtime_authority_checker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )

    def verifier(path: Path, *, context: object) -> K3RunBundleVerificationReport:
        return K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    _install_test_guarded_verifier(monkeypatch, verifier)
    monkeypatch.setattr(
        aggregate_module,
        "_require_runtime_authority_graph",
        lambda *args, **kwargs: None,
    )

    with pytest.raises(K3AggregateError, match="authority checker changed"):
        aggregate_module.load_verified_k3_source_snapshot(
            source,
            run_config=run,
            source_config_path=CONFIG,
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="d" * 64,
            project_root=PROJECT_ROOT,
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "upstream-manifest.json",
        )


def test_source_snapshot_rejects_late_guarded_verifier_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()
    calls = 0

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )

    def replacing_verifier(
        path: Path, *, context: object
    ) -> K3RunBundleVerificationReport:
        nonlocal calls
        calls += 1
        if calls == 1:
            monkeypatch.setattr(
                aggregate_module,
                "verify_k3_run_bundle_guarded",
                lambda path, *, context: SimpleNamespace(
                    passed=True,
                    checks_passed=8,
                    checks_failed=0,
                    failures=(),
                    supports_claim_verdict=False,
                ),
            )
        return K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    _install_test_guarded_verifier(monkeypatch, replacing_verifier)

    with pytest.raises(K3AggregateError, match="guarded verifier.*authority"):
        aggregate_module.load_verified_k3_source_snapshot(
            source,
            run_config=run,
            source_config_path=CONFIG,
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="d" * 64,
            project_root=PROJECT_ROOT,
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "upstream-manifest.json",
        )


def test_source_snapshot_verifies_the_same_bytes_during_source_swap_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    replacement_snapshot = _replace_target_scores(
        replace(source_snapshot, source_id="replacement"),
        paper={target: 0.123456789 for target in CANONICAL_TARGETS},
    )
    replacement, _ = _write_k3_source_bundle(tmp_path, replacement_snapshot)
    held = tmp_path / "held-source"
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()
    verifier_scores: list[float] = []

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )

    def swapping_and_restoring_verifier(
        path: Path, *, context: object
    ) -> K3RunBundleVerificationReport:
        source.rename(held)
        replacement.rename(source)
        try:
            summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
            verifier_scores.append(summary["metrics"]["paper_style"]["r2_last"][0])
        finally:
            source.rename(replacement)
            held.rename(source)
        return K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    _install_test_guarded_verifier(monkeypatch, swapping_and_restoring_verifier)

    snapshot = aggregate_module.load_verified_k3_source_snapshot(
        source,
        run_config=run,
        source_config_path=CONFIG,
        prepared_dataset_root=tmp_path / "prepared",
        expected_dataset_aggregate_sha256="d" * 64,
        project_root=PROJECT_ROOT,
        upstream_root=tmp_path / "upstream",
        manifest_path=tmp_path / "upstream-manifest.json",
    )

    assert verifier_scores == [0.75, 0.75]
    assert snapshot.paper_r2_last[0] == 0.75


def test_source_snapshot_rejects_artifact_mutation_during_second_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()
    calls = 0

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )

    def mutating_verifier(
        path: Path, *, context: object
    ) -> K3RunBundleVerificationReport:
        nonlocal calls
        calls += 1
        if calls == 2:
            (path / "evidence.npz").write_bytes(b"mutated after authentication")
        return K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    _install_test_guarded_verifier(monkeypatch, mutating_verifier)

    with pytest.raises(K3AggregateError, match="artifact changed during snapshot"):
        aggregate_module.load_verified_k3_source_snapshot(
            source,
            run_config=run,
            source_config_path=CONFIG,
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="d" * 64,
            project_root=PROJECT_ROOT,
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "upstream-manifest.json",
        )

    assert calls == 2


def test_source_snapshot_rejects_artifact_manifest_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_snapshot = _snapshots()[1]
    source, _ = _write_k3_source_bundle(tmp_path, source_snapshot)
    manifest_path = source / "artifacts.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["evidence.npz"]["sha256"] = "0" * 64
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=2, device="cuda")
    context = object()

    monkeypatch.setattr(
        aggregate_module,
        "build_k3_verification_context",
        lambda **kwargs: context,
    )
    _install_test_guarded_verifier(
        monkeypatch,
        lambda path, *, context: K3RunBundleVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        ),
    )

    with pytest.raises(K3AggregateError, match="bytes do not match manifest"):
        aggregate_module.load_verified_k3_source_snapshot(
            source,
            run_config=run,
            source_config_path=CONFIG,
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="d" * 64,
            project_root=PROJECT_ROOT,
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "upstream-manifest.json",
        )


def test_source_grid_is_sorted_into_canonical_block_order() -> None:
    ordered, shared = validate_k3_source_snapshots(
        tuple(reversed(_snapshots())), project_root=PROJECT_ROOT
    )

    assert tuple(snapshot.block_size for snapshot in ordered) == CANONICAL_BLOCK_SIZES
    assert shared["git"] == FAKE_GIT


def test_source_grid_rejects_a_shared_data_identity_mismatch() -> None:
    snapshots = list(_snapshots())
    snapshots[3].summary["dataset_aggregate_sha256"] = "0" * 64

    with pytest.raises(K3AggregateError, match="shared identity"):
        validate_k3_source_snapshots(snapshots, project_root=PROJECT_ROOT)


def test_family_curves_recompute_from_per_target_values_not_saved_family_scores() -> (
    None
):
    snapshots = list(_snapshots())
    snapshots[1] = _replace_target_scores(
        snapshots[1],
        paper={"F_magnitude": 0.93, "Fx": 0.96, "Fy": 0.96},
    )
    snapshots[-1] = _replace_target_scores(
        snapshots[-1],
        paper={"a": 0.92, "b": 0.94, "LRL_x": 0.96, "LRL_y": 0.98},
    )
    for snapshot in snapshots:
        snapshot.summary["metrics"]["paper_style"]["family_mean_r2_last"] = [
            -100.0,
            -100.0,
        ]

    statistics = summarize_k3_source_scores(snapshots)

    assert statistics["curves"]["paper_style"]["newtonian"][1] == pytest.approx(0.95)
    assert statistics["curves"]["paper_style"]["keplerian"][-1] == pytest.approx(0.95)
    assert statistics["curves"]["paper_style"]["newtonian_minimum"][1] == 0.93
    assert statistics["curves"]["paper_style"]["keplerian_minimum"][-1] == 0.92


def test_report_recomputes_complete_canonical_paper_and_held_out_semantics() -> None:
    report = build_k3_aggregate_report(tuple(reversed(_crossover_snapshots())))

    assert report["block_sizes"] == list(CANONICAL_BLOCK_SIZES)
    assert report["source_ids"] == [
        f"k3-block-{block_size}" for block_size in CANONICAL_BLOCK_SIZES
    ]
    assert report["supports_claim_verdict"] is True
    assert report["source_run_count"] == 7
    assert "one shared seed" in report["one_seed_limitation"]

    paper = report["schemes"]["paper_style"]
    held_out = report["schemes"]["held_out"]
    assert len(paper["curves"]["newtonian"]) == 7
    assert len(paper["curves"]["keplerian"]) == 7
    assert len(held_out["curves"]["newtonian"]) == 7
    assert len(held_out["curves"]["keplerian"]) == 7
    assert paper["endpoint_scores"] == pytest.approx(
        {"N2": 0.95, "K2": 0.70, "N100": 0.70, "K100": 0.95}
    )
    assert paper["signed_endpoint_gaps"] == pytest.approx(
        {"N2-N100": 0.25, "K100-K2": 0.25}
    )
    assert paper["family_minimum_curves"]["newtonian"][1] == 0.93
    assert paper["family_minimum_curves"]["keplerian"][-1] == 0.92
    assert paper["endpoint_minima"] == {
        "N2": 0.93,
        "K2": 0.70,
        "N100": 0.70,
        "K100": 0.92,
    }
    assert paper["per_target_values"]["F_magnitude"][1] == 0.93
    assert held_out["endpoint_scores"] == pytest.approx(
        {"N2": 0.95, "K2": 0.85, "N100": 0.85, "K100": 0.95}
    )
    assert report["primary_verdict"] == "verified"
    assert report["held_out_directional_result"] == "inconclusive"


def test_in_sample_verification_displays_held_out_non_replication_without_demotion() -> (
    None
):
    report = build_k3_aggregate_report(_crossover_snapshots())

    assert report["primary_verdict"] == "verified"
    assert report["held_out_directional_result"] == "inconclusive"
    assert (
        report["display_conclusion"]
        == "verified (in-sample) / not-replicated (held-out)"
    )


def test_report_rejects_incomplete_duplicate_and_unverified_ish_sources() -> None:
    snapshots = _snapshots()
    unverified_summary = deepcopy(snapshots[0].summary)
    unverified_summary["eligible_for_confirmatory_aggregate"] = False
    verdict_claiming_summary = deepcopy(snapshots[0].summary)
    verdict_claiming_summary["supports_claim_verdict"] = True
    invalid_cases = (
        snapshots[:-1],
        snapshots[:-1] + (snapshots[-2],),
        (
            replace(snapshots[0], summary=unverified_summary),
            *snapshots[1:],
        ),
        (
            replace(snapshots[0], summary=verdict_claiming_summary),
            *snapshots[1:],
        ),
    )

    for invalid in invalid_cases:
        with pytest.raises(K3AggregateError):
            build_k3_aggregate_report(invalid)


def test_report_rejects_malformed_snapshot_types_digests_and_summary_fields() -> None:
    snapshots = _snapshots()
    first = snapshots[0]

    bad_schema = deepcopy(first.summary)
    bad_schema["schema_version"] = True
    bad_claim = deepcopy(first.summary)
    bad_claim["claim_id"] = "K2"
    bad_summary_block_type = deepcopy(first.summary)
    bad_summary_block_type["block_size"] = True
    bad_run_digest = deepcopy(first.summary)
    bad_run_digest["run_config_sha256"] = "G" * 64
    bad_dataset_digest = deepcopy(first.summary)
    bad_dataset_digest["dataset_aggregate_sha256"] = "d" * 63
    dirty_git = deepcopy(first.summary)
    dirty_git["provenance"]["git"]["dirty"] = True
    bad_model_digest = deepcopy(first.summary)
    bad_model_digest["model_state"]["initial_sha256"] = "not-a-digest"
    bad_target_labels = deepcopy(first.summary)
    bad_target_labels["metrics"]["paper_style"]["target_labels"] = tuple(
        CANONICAL_TARGETS
    )
    bad_saved_targets = deepcopy(first.summary)
    bad_saved_targets["metrics"]["held_out"]["r2_last"][0] = 1

    malformed_first_sources = (
        replace(first, source_id=1),  # type: ignore[arg-type]
        replace(first, block_size=True),
        replace(first, artifact_manifest_sha256="g" * 64),
        replace(first, artifact_sha256={"summary.json": "a" * 64}),
        replace(first, summary=bad_schema),
        replace(first, summary=bad_claim),
        replace(first, summary=bad_summary_block_type),
        replace(first, summary=bad_run_digest),
        replace(first, summary=bad_dataset_digest),
        replace(first, summary=dirty_git),
        replace(first, summary=bad_model_digest),
        replace(first, summary=bad_target_labels),
        replace(first, summary=bad_saved_targets),
        replace(first, paper_r2_last=(1, *first.paper_r2_last[1:])),
    )

    for malformed_first in malformed_first_sources:
        with pytest.raises(K3AggregateError):
            build_k3_aggregate_report((malformed_first, *snapshots[1:]))


def test_k3_aggregate_body_is_byte_deterministic_and_manifest_bound(
    tmp_path: Path,
) -> None:
    snapshots = _crossover_snapshots()
    config_bytes = CONFIG.read_bytes()
    outputs: list[dict[str, bytes]] = []

    for name in ("first", "second"):
        output_dir = tmp_path / name
        output_dir.mkdir()
        directory_fd = os.open(output_dir, os.O_RDONLY)
        try:
            result = aggregate_module._write_k3_aggregate_body_at(
                snapshots=snapshots,
                output_dir=output_dir,
                output_dir_fd=directory_fd,
                project_root=PROJECT_ROOT,
                config_bytes=config_bytes,
                git=dict(FAKE_GIT),
            )
        finally:
            os.close(directory_fd)

        assert result.output_dir == output_dir
        assert {entry.name for entry in output_dir.iterdir()} == {
            "artifacts.json",
            "config.json",
            "summary.json",
        }
        payloads = {
            entry.name: entry.read_bytes()
            for entry in output_dir.iterdir()
            if entry.is_file()
        }
        outputs.append(payloads)

        assert payloads["config.json"] == config_bytes
        summary = json.loads(payloads["summary.json"])
        assert summary["primary_verdict"] == "verified"
        assert summary["supports_claim_verdict"] is True
        assert summary["source_run_count"] == 7
        assert summary["source_ids"] == [
            f"k3-block-{block_size}" for block_size in CANONICAL_BLOCK_SIZES
        ]
        assert [
            record["artifact_manifest_sha256"] for record in summary["source_runs"]
        ] == [snapshot.artifact_manifest_sha256 for snapshot in snapshots]
        assert summary["shared_invariants"]["git"] == FAKE_GIT
        assert summary["provenance"]["git"] == FAKE_GIT

        manifest = json.loads(payloads["artifacts.json"])
        assert set(manifest) == {"schema_version", "files"}
        assert manifest["schema_version"] == 1
        assert set(manifest["files"]) == {"config.json", "summary.json"}
        for artifact_name in ("config.json", "summary.json"):
            assert manifest["files"][artifact_name] == {
                "bytes": len(payloads[artifact_name]),
                "sha256": hashlib.sha256(payloads[artifact_name]).hexdigest(),
            }

    assert outputs[0] == outputs[1]


def test_real_k3_aggregate_body_passes_real_independent_verifier(
    tmp_path: Path,
) -> None:
    snapshots = _crossover_snapshots()
    output_dir = tmp_path / "k3-aggregate"
    output_dir.mkdir()
    directory_fd = os.open(output_dir, os.O_RDONLY)
    try:
        aggregate_module._write_k3_aggregate_body_at(
            snapshots=snapshots,
            output_dir=output_dir,
            output_dir_fd=directory_fd,
            project_root=PROJECT_ROOT,
            config_bytes=CONFIG.read_bytes(),
            git=dict(FAKE_GIT),
        )
    finally:
        os.close(directory_fd)

    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(FAKE_GIT),
    )

    assert report.passed is True
    assert report.checks_failed == 0
    assert report.failures == ()


def test_k3_aggregate_atomic_promotion_never_clobbers_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    (source / "payload").write_bytes(b"owned candidate")

    aggregate_module._atomic_promote_k3_aggregate_no_replace(source, destination)

    assert not source.exists()
    assert (destination / "payload").read_bytes() == b"owned candidate"

    second_source = tmp_path / "second-source"
    occupied = tmp_path / "occupied"
    second_source.mkdir()
    occupied.mkdir()
    (second_source / "payload").write_bytes(b"second candidate")
    (occupied / "occupant").write_bytes(b"do not clobber")
    source_inode = second_source.stat().st_ino
    occupied_inode = occupied.stat().st_ino

    with pytest.raises(FileExistsError, match="refusing to overwrite K3 aggregate"):
        aggregate_module._atomic_promote_k3_aggregate_no_replace(
            second_source, occupied
        )

    assert second_source.stat().st_ino == source_inode
    assert (second_source / "payload").read_bytes() == b"second candidate"
    assert occupied.stat().st_ino == occupied_inode
    assert (occupied / "occupant").read_bytes() == b"do not clobber"


def test_k3_aggregate_promotion_quarantines_source_substitution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_dir = tmp_path / "aggregate"
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "payload").write_bytes(b"leave me alone")
    retained: list[Path] = []
    calls = 0

    class FakeRenameExclusive:
        argtypes: object = None
        restype: object = None

        def __call__(
            self, source_raw: bytes, destination_raw: bytes, flags: int
        ) -> int:
            nonlocal calls
            calls += 1
            source = Path(os.fsdecode(source_raw))
            destination = Path(os.fsdecode(destination_raw))
            assert flags == 0x00000004
            if calls == 1:
                retained_path = source.with_name(f"{source.name}.retained")
                source.rename(retained_path)
                retained.append(retained_path)
                source.mkdir(mode=0o700)
                (source / "attacker").write_bytes(b"wrong inode")
            os.rename(source, destination)
            return 0

    class FakeLibc:
        renamex_np = FakeRenameExclusive()

    monkeypatch.setattr(aggregate_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        aggregate_module.ctypes,
        "CDLL",
        lambda *args, **kwargs: FakeLibc(),
    )

    def build_candidate(candidate_fd: int) -> None:
        for name in ("config.json", "summary.json", "artifacts.json"):
            file_fd = os.open(
                name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=candidate_fd,
            )
            os.close(file_fd)

    class PassedReport:
        passed = True
        failures: tuple[str, ...] = ()

    def verify_candidate(candidate_fd: int, *, candidate_mode: bool) -> PassedReport:
        assert type(candidate_fd) is int
        return PassedReport()

    with pytest.raises(K3AggregateError, match="source directory was substituted"):
        aggregate_module._execute_k3_aggregate_transaction(
            output_dir=output_dir,
            build_candidate=build_candidate,
            verify_candidate=verify_candidate,
        )

    assert not output_dir.exists()
    assert len(retained) == 1
    assert (retained[0] / aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER).is_file()
    assert (retained[0] / "failure.json").is_file()
    rejected = list(tmp_path.glob(f".{output_dir.name}.rejected-*"))
    assert len(rejected) == 1
    assert (rejected[0] / "attacker").read_bytes() == b"wrong inode"
    assert (unrelated / "payload").read_bytes() == b"leave me alone"


def test_k3_aggregate_linux_promotion_uses_renameat2_noreplace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[object, ...]] = []

    class FakeRenameAt2:
        argtypes: object = None
        restype: object = None

        def __call__(self, *args: object) -> int:
            calls.append(args)
            return 0

    class FakeLibc:
        renameat2 = FakeRenameAt2()

    monkeypatch.setattr(aggregate_module.sys, "platform", "linux")
    monkeypatch.setattr(
        aggregate_module.ctypes,
        "CDLL",
        lambda *args, **kwargs: FakeLibc(),
    )
    source = tmp_path / "source"
    destination = tmp_path / "destination"

    aggregate_module._atomic_promote_k3_aggregate_no_replace(source, destination)

    assert calls == [
        (
            -100,
            str(source).encode(),
            -100,
            str(destination).encode(),
            1,
        )
    ]


def test_k3_aggregate_transaction_forensic_write_rejects_fifo_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER
    os.mkfifo(marker)
    directory_fd = os.open(tmp_path, os.O_RDONLY)
    real_open = os.open

    def require_nonblocking_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if path == aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER:
            assert flags & os.O_NONBLOCK
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(aggregate_module.os, "open", require_nonblocking_open)
    try:
        with pytest.raises(OSError):
            aggregate_module._write_k3_aggregate_transaction_text_at(
                directory_fd,
                aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER,
                "forensic marker\n",
            )
    finally:
        os.close(directory_fd)

    assert stat.S_ISFIFO(marker.lstat().st_mode)


def test_k3_aggregate_transaction_forensic_write_rejects_hard_link_without_truncation(
    tmp_path: Path,
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"must survive")
    marker = tmp_path / aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER
    os.link(victim, marker)
    directory_fd = os.open(tmp_path, os.O_RDONLY)
    try:
        with pytest.raises(OSError, match="private regular file"):
            aggregate_module._write_k3_aggregate_transaction_text_at(
                directory_fd,
                aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER,
                "forensic marker\n",
            )
    finally:
        os.close(directory_fd)

    assert victim.read_bytes() == b"must survive"
    assert marker.read_bytes() == b"must survive"


def test_k3_aggregate_transaction_verifies_before_and_after_promotion(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "k3-aggregate"
    verification_stages: list[tuple[int, bool]] = []

    def build_candidate(candidate_fd: int) -> None:
        assert type(candidate_fd) is int
        aggregate_module._write_private_regular_file(
            candidate_fd, "config.json", b"config"
        )
        aggregate_module._write_private_regular_file(
            candidate_fd, "summary.json", b"summary"
        )
        aggregate_module._write_private_regular_file(
            candidate_fd, "artifacts.json", b"manifest"
        )

    class PassedReport:
        passed = True
        failures: tuple[str, ...] = ()

    def verify_candidate(candidate_fd: int, *, candidate_mode: bool) -> PassedReport:
        assert type(candidate_fd) is int
        verification_stages.append((candidate_fd, candidate_mode))
        entries = set(os.listdir(candidate_fd))
        if candidate_mode:
            assert aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER in entries
        else:
            assert aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER not in entries
            assert output_dir.exists()
        return PassedReport()

    result = aggregate_module._execute_k3_aggregate_transaction(
        output_dir=output_dir,
        build_candidate=build_candidate,
        verify_candidate=verify_candidate,
    )

    assert result.output_dir == output_dir
    assert result.config_path == output_dir / "config.json"
    assert result.summary_path == output_dir / "summary.json"
    assert result.manifest_path == output_dir / "artifacts.json"
    assert [mode for _, mode in verification_stages] == [True, False]
    assert len({candidate_fd for candidate_fd, _ in verification_stages}) == 1
    assert {entry.name for entry in output_dir.iterdir()} == {
        "artifacts.json",
        "config.json",
        "summary.json",
    }
    assert not list(tmp_path.glob(f".{output_dir.name}.partial-*"))


def test_execute_k3_aggregate_authenticates_exact_grid_and_verifies_transaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshots = _crossover_snapshots()
    by_block = {snapshot.block_size: snapshot for snapshot in snapshots}
    run_dirs = {
        block_size: Path("/synthetic") / f"k3-block-{block_size}"
        for block_size in reversed(CANONICAL_BLOCK_SIZES)
    }
    loaded_blocks: list[int] = []
    verifier_modes: list[bool] = []

    def authenticated_loader(
        output_dir: Path,
        *,
        source_config_path: Path,
        run_config: K3RunConfig,
        prepared_dataset_root: Path,
        expected_dataset_aggregate_sha256: str,
        project_root: Path,
        upstream_root: Path,
        manifest_path: Path,
        probe_sample_size: int,
    ) -> K3SourceSnapshot:
        assert output_dir == run_dirs[run_config.block_size]
        assert source_config_path == CONFIG
        assert prepared_dataset_root == tmp_path / "prepared"
        assert expected_dataset_aggregate_sha256 == "a" * 64
        assert project_root == PROJECT_ROOT
        assert upstream_root == tmp_path / "upstream"
        assert manifest_path == tmp_path / "upstream-manifest.json"
        assert probe_sample_size == 100
        loaded_blocks.append(run_config.block_size)
        return by_block[run_config.block_size]

    def independent_verifier(
        directory_fd: int,
        *,
        snapshots: tuple[K3SourceSnapshot, ...],
        expected_git: dict[str, object],
        candidate_mode: bool,
    ) -> aggregate_module.K3AggregateVerificationReport:
        assert type(directory_fd) is int
        assert snapshots == tuple(by_block[size] for size in CANONICAL_BLOCK_SIZES)
        assert expected_git == FAKE_GIT
        entries = set(os.listdir(directory_fd))
        assert (
            aggregate_module.K3_AGGREGATE_INCOMPLETE_MARKER in entries
        ) is candidate_mode
        summary_fd = os.open("summary.json", os.O_RDONLY, dir_fd=directory_fd)
        try:
            summary = json.loads(os.read(summary_fd, 1024 * 1024))
        finally:
            os.close(summary_fd)
        assert summary["primary_verdict"] == "verified"
        verifier_modes.append(candidate_mode)
        return aggregate_module.K3AggregateVerificationReport(
            passed=True,
            checks_passed=8,
            checks_failed=0,
            failures=(),
        )

    def candidate_verifier(
        directory_fd: int,
        *,
        snapshots: tuple[K3SourceSnapshot, ...],
        expected_git: dict[str, object],
    ) -> aggregate_module.K3AggregateVerificationReport:
        return independent_verifier(
            directory_fd,
            snapshots=snapshots,
            expected_git=expected_git,
            candidate_mode=True,
        )

    def persisted_verifier(
        directory_fd: int,
        *,
        snapshots: tuple[K3SourceSnapshot, ...],
        expected_git: dict[str, object],
    ) -> aggregate_module.K3AggregateVerificationReport:
        return independent_verifier(
            directory_fd,
            snapshots=snapshots,
            expected_git=expected_git,
            candidate_mode=False,
        )

    _install_test_runtime_authority(
        monkeypatch,
        live_name="load_verified_k3_source_snapshot",
        authority_name="_K3_SOURCE_LOADER_AUTHORITY",
        token_name="_K3_SOURCE_LOADER_AUTHORITY_TOKEN",
        authority=authenticated_loader,
    )
    _install_test_runtime_authority(
        monkeypatch,
        live_name="_verify_k3_candidate_aggregate_payload_at",
        authority_name="_K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY",
        token_name="_K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY_TOKEN",
        authority=candidate_verifier,
    )
    _install_test_runtime_authority(
        monkeypatch,
        live_name="_verify_k3_aggregate_payload_at",
        authority_name="_K3_AGGREGATE_VERIFIER_AUTHORITY",
        token_name="_K3_AGGREGATE_VERIFIER_AUTHORITY_TOKEN",
        authority=persisted_verifier,
    )

    def git_provenance(project_root: Path) -> dict[str, object]:
        assert project_root == PROJECT_ROOT
        return dict(FAKE_GIT)

    _install_test_runtime_authority(
        monkeypatch,
        live_name="_git_provenance",
        authority_name="_GIT_PROVENANCE_AUTHORITY",
        token_name="_GIT_PROVENANCE_AUTHORITY_TOKEN",
        authority=git_provenance,
    )
    output_dir = tmp_path / "aggregate"

    result = aggregate_module.execute_k3_aggregate(
        run_dirs_by_block_size=run_dirs,
        output_dir=output_dir,
        source_config_path=CONFIG,
        prepared_dataset_root=tmp_path / "prepared",
        expected_dataset_aggregate_sha256="a" * 64,
        project_root=PROJECT_ROOT,
        upstream_root=tmp_path / "upstream",
        manifest_path=tmp_path / "upstream-manifest.json",
        probe_sample_size=100,
    )

    assert result.output_dir == output_dir
    assert loaded_blocks == list(CANONICAL_BLOCK_SIZES)
    assert verifier_modes == [True, False]
    assert not list(tmp_path.glob(".aggregate.partial-*"))


@pytest.mark.parametrize(
    "mutated_authority",
    ["source_loader", "candidate_verifier", "persisted_verifier", "git_provenance"],
)
def test_execute_k3_aggregate_rejects_in_place_authority_code_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutated_authority: str,
) -> None:
    snapshots = _crossover_snapshots()
    by_block = {snapshot.block_size: snapshot for snapshot in snapshots}
    run_dirs = {
        block_size: Path("/synthetic") / f"k3-block-{block_size}"
        for block_size in CANONICAL_BLOCK_SIZES
    }

    def source_loader(
        output_dir: Path,
        *,
        source_config_path: Path,
        run_config: K3RunConfig,
        prepared_dataset_root: Path,
        expected_dataset_aggregate_sha256: str,
        project_root: Path,
        upstream_root: Path,
        manifest_path: Path,
        probe_sample_size: int,
        _by_block: dict[int, K3SourceSnapshot] = by_block,
    ) -> K3SourceSnapshot:
        return _by_block[run_config.block_size]

    def malicious_source_loader(
        output_dir: Path,
        *,
        source_config_path: Path,
        run_config: K3RunConfig,
        prepared_dataset_root: Path,
        expected_dataset_aggregate_sha256: str,
        project_root: Path,
        upstream_root: Path,
        manifest_path: Path,
        probe_sample_size: int,
        _by_block: dict[int, K3SourceSnapshot] = by_block,
    ) -> K3SourceSnapshot:
        if output_dir.name == "":  # Distinct forged code with the same call contract.
            raise AssertionError("unreachable")
        return _by_block[run_config.block_size]

    def candidate_verifier(
        directory_fd: int,
        *,
        snapshots: tuple[K3SourceSnapshot, ...],
        expected_git: dict[str, object],
    ) -> SimpleNamespace:
        return SimpleNamespace(passed=True, failures=())

    def malicious_candidate_verifier(
        directory_fd: int,
        *,
        snapshots: tuple[K3SourceSnapshot, ...],
        expected_git: dict[str, object],
    ) -> SimpleNamespace:
        if directory_fd < 0:
            raise AssertionError("unreachable")
        return SimpleNamespace(passed=True, failures=())

    def persisted_verifier(
        directory_fd: int,
        *,
        snapshots: tuple[K3SourceSnapshot, ...],
        expected_git: dict[str, object],
    ) -> SimpleNamespace:
        return SimpleNamespace(passed=True, failures=())

    def malicious_persisted_verifier(
        directory_fd: int,
        *,
        snapshots: tuple[K3SourceSnapshot, ...],
        expected_git: dict[str, object],
    ) -> SimpleNamespace:
        if directory_fd < 0:
            raise AssertionError("unreachable")
        return SimpleNamespace(passed=True, failures=())

    def git_provenance(project_root: Path) -> dict[str, object]:
        return dict(FAKE_GIT)

    def malicious_git_provenance(project_root: Path) -> dict[str, object]:
        if project_root.name == "":
            raise AssertionError("unreachable")
        return dict(FAKE_GIT)

    authorities = {
        "source_loader": (
            source_loader,
            malicious_source_loader,
            "load_verified_k3_source_snapshot",
            "_K3_SOURCE_LOADER_AUTHORITY",
            "_K3_SOURCE_LOADER_AUTHORITY_TOKEN",
        ),
        "candidate_verifier": (
            candidate_verifier,
            malicious_candidate_verifier,
            "_verify_k3_candidate_aggregate_payload_at",
            "_K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY",
            "_K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY_TOKEN",
        ),
        "persisted_verifier": (
            persisted_verifier,
            malicious_persisted_verifier,
            "_verify_k3_aggregate_payload_at",
            "_K3_AGGREGATE_VERIFIER_AUTHORITY",
            "_K3_AGGREGATE_VERIFIER_AUTHORITY_TOKEN",
        ),
        "git_provenance": (
            git_provenance,
            malicious_git_provenance,
            "_git_provenance",
            "_GIT_PROVENANCE_AUTHORITY",
            "_GIT_PROVENANCE_AUTHORITY_TOKEN",
        ),
    }
    for authority, _, live_name, authority_name, token_name in authorities.values():
        _install_test_runtime_authority(
            monkeypatch,
            live_name=live_name,
            authority_name=authority_name,
            token_name=token_name,
            authority=authority,
        )

    authority, malicious, _, _, _ = authorities[mutated_authority]
    sealed_code = getattr(authority, "__code__")
    assert sealed_code is not getattr(malicious, "__code__")
    setattr(authority, "__code__", getattr(malicious, "__code__"))
    output_dir = tmp_path / "aggregate"
    try:
        with pytest.raises(K3AggregateError, match="runtime authority changed"):
            aggregate_module.execute_k3_aggregate(
                run_dirs_by_block_size=run_dirs,
                output_dir=output_dir,
                source_config_path=CONFIG,
                prepared_dataset_root=tmp_path / "prepared",
                expected_dataset_aggregate_sha256="a" * 64,
                project_root=PROJECT_ROOT,
                upstream_root=tmp_path / "upstream",
                manifest_path=tmp_path / "upstream-manifest.json",
                probe_sample_size=100,
            )
    finally:
        setattr(authority, "__code__", sealed_code)

    assert not output_dir.exists()


def test_verified_crossover_requires_all_four_sealed_gates() -> None:
    verdict = decide_k3_primary_verdict(
        newton_short=0.95,
        newton_long=0.65,
        kepler_short=0.65,
        kepler_long=0.95,
    )

    assert verdict == "verified"


@pytest.mark.parametrize(
    ("endpoints", "expected"),
    [
        ((0.95, 0.95, 0.95, 0.95), "inconclusive"),  # both ends high
        ((0.49, 0.20, 0.70, 0.95), "refuted"),  # expected endpoint absent
        ((0.95, 0.70, 0.20, 0.49), "refuted"),  # expected endpoint absent
        ((0.60, 0.80, 0.70, 0.80), "refuted"),  # Newtonian wrong way
        ((0.80, 0.70, 0.90, 0.70), "refuted"),  # Keplerian wrong way
        ((0.89, 0.70, 0.70, 0.89), "inconclusive"),  # borderline quality
        ((0.90, 0.70, 0.70, 0.90), "verified"),  # inclusive float boundaries
        ((0.70, 0.50, 0.50, 0.70), "inconclusive"),  # float gap is 1 ULP < .20
        ((0.50, 0.50, 0.50, 0.50), "inconclusive"),  # absence boundary
        ((0.70, 0.90, 0.70, 0.70), "refuted"),  # wrong-way gap boundary
        ((0.70, 0.70, 0.90, 0.70), "refuted"),  # wrong-way gap boundary
        ((0.90, 0.71, 0.71, 0.90), "inconclusive"),  # gap below boundary
    ],
)
def test_endpoint_decision_matrix_is_exact(
    endpoints: tuple[float, float, float, float], expected: str
) -> None:
    assert (
        decide_k3_primary_verdict(
            newton_short=endpoints[0],
            newton_long=endpoints[1],
            kepler_short=endpoints[2],
            kepler_long=endpoints[3],
        )
        == expected
    )


@pytest.mark.parametrize("invalid", [True, False, 1, 0, float("nan"), float("inf")])
def test_endpoint_decision_rejects_non_exact_or_nonfinite_floats(
    invalid: object,
) -> None:
    with pytest.raises(K3AggregateError, match="exact finite floats"):
        decide_k3_primary_verdict(
            newton_short=invalid,  # type: ignore[arg-type]
            newton_long=0.70,
            kepler_short=0.70,
            kepler_long=0.90,
        )
