from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from types import CodeType, FunctionType
from typing import Any

import pytest

import kepler_newton_repro.k3_aggregate_verify as verifier_module
from kepler_newton_repro.k3_aggregate_verify import (
    K3_AGGREGATE_INCOMPLETE_MARKER,
    _verify_k3_aggregate_payload,
    _verify_k3_candidate_aggregate_payload,
)
from kepler_newton_repro.k3_contract import (
    CANONICAL_BLOCK_SIZES,
    canonical_k3_run_config_sha256,
    load_k3_contract,
)

PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
EXPECTED_GIT = {"commit": "a" * 40, "dirty": False, "status": []}
TARGETS = (
    "F_magnitude",
    "F_direction_x",
    "F_direction_y",
    "Fx",
    "Fy",
    "r",
    "inv_r",
    "r_squared",
    "inv_r_squared",
    "inv_r_cubed",
    "x",
    "y",
    "e",
    "a",
    "b",
    "c",
    "average_radius",
    "LRL_x",
    "LRL_y",
    "LRL_magnitude",
    "LRL_angle",
    "n_x",
    "n_y",
    "1/a",
    "1/a^2",
    "1/b",
    "1/b^2",
)
NEWTONIAN_TARGETS = ("F_magnitude", "Fx", "Fy")
KEPLERIAN_TARGETS = ("a", "b", "LRL_x", "LRL_y")
SOURCE_ARTIFACTS = {
    "checkpoint.pt",
    "config.json",
    "diagnostic.png",
    "evidence.npz",
    "summary.json",
}
ONE_SEED_LIMITATION = (
    "All seven source runs use one shared seed and have no training or seed "
    "replicates; this aggregate does not estimate run-to-run or seed-to-seed "
    "uncertainty."
)


@dataclass(frozen=True, slots=True)
class _SyntheticSnapshot:
    output_dir: Path
    source_id: str
    block_size: int
    summary: dict[str, Any]
    artifact_manifest_sha256: str
    artifact_sha256: dict[str, str]
    paper_r2_last: tuple[float, ...]
    held_out_r2_last: tuple[float, ...]


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _target_values(block_size: int, *, held_out: bool) -> tuple[float, ...]:
    values = {target: 0.70 if held_out else 0.75 for target in TARGETS}
    if block_size == 2:
        values.update(
            {
                "F_magnitude": 0.95 if held_out else 0.93,
                "Fx": 0.95 if held_out else 0.96,
                "Fy": 0.95 if held_out else 0.96,
                "a": 0.85 if held_out else 0.70,
                "b": 0.85 if held_out else 0.70,
                "LRL_x": 0.85 if held_out else 0.70,
                "LRL_y": 0.85 if held_out else 0.70,
            }
        )
    elif block_size == 100:
        values.update(
            {
                "F_magnitude": 0.85 if held_out else 0.70,
                "Fx": 0.85 if held_out else 0.70,
                "Fy": 0.85 if held_out else 0.70,
                "a": 0.95 if held_out else 0.92,
                "b": 0.95 if held_out else 0.94,
                "LRL_x": 0.95 if held_out else 0.96,
                "LRL_y": 0.95 if held_out else 0.98,
            }
        )
    return tuple(values[target] for target in TARGETS)


def _synthetic_snapshots() -> tuple[_SyntheticSnapshot, ...]:
    contract = load_k3_contract(CONFIG)
    snapshots = []
    for block_size in CANONICAL_BLOCK_SIZES:
        run = contract.confirmatory_run(block_size=block_size, device="cuda")
        paper = _target_values(block_size, held_out=False)
        held_out = _target_values(block_size, held_out=True)
        source_id = f"k3-block-{block_size}"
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
            "sequence_content_sha256": _digest(f"sequence-{block_size}"),
            "provenance": {
                "source_commit": "b" * 40,
                "upstream_manifest_sha256": "c" * 64,
                "pinned_source_sha256": {"source.py": "e" * 64},
                "harness_files_sha256": {"harness.py": "f" * 64},
                "git": dict(EXPECTED_GIT),
            },
            "model_state": {
                "initial_sha256": _digest(f"initial-{block_size}"),
                "final_sha256": _digest(f"final-{block_size}"),
            },
            "metrics": {
                "paper_style": {
                    "target_labels": list(TARGETS),
                    "r2_last": list(paper),
                },
                "held_out": {
                    "target_labels": list(TARGETS),
                    "r2_last": list(held_out),
                },
            },
        }
        snapshots.append(
            _SyntheticSnapshot(
                output_dir=Path(f"/authenticated/{source_id}"),
                source_id=source_id,
                block_size=block_size,
                summary=summary,
                artifact_manifest_sha256=_digest(f"manifest-{block_size}"),
                artifact_sha256={
                    name: _digest(f"{block_size}-{name}") for name in SOURCE_ARTIFACTS
                },
                paper_r2_last=paper,
                held_out_r2_last=held_out,
            )
        )
    return tuple(snapshots)


def _verdict(
    newton_short: float,
    newton_long: float,
    kepler_short: float,
    kepler_long: float,
) -> str:
    if (
        newton_short >= 0.90
        and kepler_long >= 0.90
        and newton_short - newton_long >= 0.20
        and kepler_long - kepler_short >= 0.20
    ):
        return "verified"
    if (
        newton_short < 0.50
        or kepler_long < 0.50
        or newton_long - newton_short >= 0.20
        or kepler_short - kepler_long >= 0.20
    ):
        return "refuted"
    return "inconclusive"


def _expected_scheme(
    snapshots: tuple[_SyntheticSnapshot, ...], *, held_out: bool
) -> dict[str, object]:
    rows = [
        snapshot.held_out_r2_last if held_out else snapshot.paper_r2_last
        for snapshot in snapshots
    ]
    target_indices = {target: index for index, target in enumerate(TARGETS)}

    def family(targets: tuple[str, ...]) -> list[float]:
        return [
            math.fsum(row[target_indices[target]] for target in targets) / len(targets)
            for row in rows
        ]

    def minimum(targets: tuple[str, ...]) -> list[float]:
        return [min(row[target_indices[target]] for target in targets) for row in rows]

    newtonian = family(NEWTONIAN_TARGETS)
    keplerian = family(KEPLERIAN_TARGETS)
    newtonian_minimum = minimum(NEWTONIAN_TARGETS)
    keplerian_minimum = minimum(KEPLERIAN_TARGETS)
    short_index = CANONICAL_BLOCK_SIZES.index(2)
    long_index = CANONICAL_BLOCK_SIZES.index(100)
    endpoints = {
        "N2": newtonian[short_index],
        "K2": keplerian[short_index],
        "N100": newtonian[long_index],
        "K100": keplerian[long_index],
    }
    directional_result = _verdict(
        endpoints["N2"],
        endpoints["N100"],
        endpoints["K2"],
        endpoints["K100"],
    )
    return {
        "curves": {"newtonian": newtonian, "keplerian": keplerian},
        "endpoint_scores": endpoints,
        "signed_endpoint_gaps": {
            "N2-N100": endpoints["N2"] - endpoints["N100"],
            "K100-K2": endpoints["K100"] - endpoints["K2"],
        },
        "family_minimum_curves": {
            "newtonian": newtonian_minimum,
            "keplerian": keplerian_minimum,
        },
        "endpoint_minima": {
            "N2": newtonian_minimum[short_index],
            "K2": keplerian_minimum[short_index],
            "N100": newtonian_minimum[long_index],
            "K100": keplerian_minimum[long_index],
        },
        "per_target_values": {
            target: [row[index] for row in rows] for index, target in enumerate(TARGETS)
        },
        "directional_result": directional_result,
    }


def _expected_summary(
    snapshots: tuple[_SyntheticSnapshot, ...],
) -> dict[str, object]:
    paper = _expected_scheme(snapshots, held_out=False)
    held_out = _expected_scheme(snapshots, held_out=True)
    primary_verdict = paper["directional_result"]
    held_out_result = held_out["directional_result"]
    display = primary_verdict
    if primary_verdict == "verified" and held_out_result != "verified":
        display = "verified (in-sample) / not-replicated (held-out)"
    first = snapshots[0].summary
    provenance = first["provenance"]
    return {
        "schema_version": 1,
        "claim_id": "K3",
        "artifact_kind": "seven_source_crossover_aggregate",
        "supports_claim_verdict": True,
        "source_run_count": 7,
        "block_sizes": list(CANONICAL_BLOCK_SIZES),
        "source_ids": [snapshot.source_id for snapshot in snapshots],
        "schemes": {"paper_style": paper, "held_out": held_out},
        "primary_verdict": primary_verdict,
        "held_out_directional_result": held_out_result,
        "display_conclusion": display,
        "one_seed_limitation": ONE_SEED_LIMITATION,
        "source_runs": [
            {
                "source_id": snapshot.source_id,
                "block_size": snapshot.block_size,
                "artifact_manifest_sha256": snapshot.artifact_manifest_sha256,
                "artifact_sha256": dict(snapshot.artifact_sha256),
            }
            for snapshot in snapshots
        ],
        "shared_invariants": {
            "source_config_sha256": first["source_config_sha256"],
            "dataset_aggregate_sha256": first["dataset_aggregate_sha256"],
            "source_commit": provenance["source_commit"],
            "upstream_manifest_sha256": provenance["upstream_manifest_sha256"],
            "pinned_source_sha256": provenance["pinned_source_sha256"],
            "harness_files_sha256": provenance["harness_files_sha256"],
            "git": provenance["git"],
        },
        "provenance": {"git": dict(EXPECTED_GIT)},
        "artifacts": {"config": "config.json"},
    }


def _canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _write_payload(
    output_dir: Path,
    snapshots: tuple[_SyntheticSnapshot, ...],
    *,
    summary: dict[str, object] | None = None,
) -> None:
    output_dir.mkdir()
    artifacts = {
        "config.json": CONFIG.read_bytes(),
        "summary.json": _canonical_json_bytes(summary or _expected_summary(snapshots)),
    }
    for name, content in artifacts.items():
        (output_dir / name).write_bytes(content)
    manifest = {
        "schema_version": 1,
        "files": {
            name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in artifacts.items()
        },
    }
    (output_dir / "artifacts.json").write_bytes(_canonical_json_bytes(manifest))


def test_valid_persisted_payload_passes_independent_verification(
    tmp_path: Path,
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "k3-aggregate"
    _write_payload(output_dir, snapshots)

    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(EXPECTED_GIT),
    )

    assert report.passed is True
    assert report.checks_passed > 0
    assert report.checks_failed == 0
    assert report.failures == ()


def test_semantic_forgery_fails_even_with_refreshed_manifest(tmp_path: Path) -> None:
    snapshots = _synthetic_snapshots()
    forged_summary = _expected_summary(snapshots)
    forged_summary["primary_verdict"] = "refuted"
    output_dir = tmp_path / "forged-k3-aggregate"
    _write_payload(output_dir, snapshots, summary=forged_summary)

    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(EXPECTED_GIT),
    )

    assert report.passed is False
    assert report.checks_failed == 1
    assert report.failures == (
        "aggregate summary does not match independently reconstructed semantics",
    )


def test_explicit_candidate_verifier_requires_and_accepts_only_marker(
    tmp_path: Path,
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / ".k3-aggregate.partial-test"
    _write_payload(output_dir, snapshots)
    marker = output_dir / K3_AGGREGATE_INCOMPLETE_MARKER
    marker.write_bytes(b"K3 aggregate transaction incomplete\n")

    candidate_report = _verify_k3_candidate_aggregate_payload(
        output_dir,
        snapshots=tuple(reversed(snapshots)),
        expected_git=dict(EXPECTED_GIT),
    )
    persisted_report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(EXPECTED_GIT),
    )

    assert candidate_report.passed is True
    assert persisted_report.passed is False
    assert persisted_report.failures == (
        "aggregate output entries are incomplete or unexpected",
    )


def test_failure_record_is_rejected_explicitly(tmp_path: Path) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "failed-k3-aggregate"
    _write_payload(output_dir, snapshots)
    (output_dir / "failure.json").write_text("{}\n", encoding="utf-8")

    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(EXPECTED_GIT),
    )

    assert report.passed is False
    assert report.failures == ("failed aggregate payloads are not verifiable",)


def test_manifest_schema_and_payload_files_are_strict(tmp_path: Path) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "bad-manifest-k3-aggregate"
    _write_payload(output_dir, snapshots)
    manifest_path = output_dir / "artifacts.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["files"]["summary.json"]["bytes"] = True
    manifest_path.write_bytes(_canonical_json_bytes(manifest))

    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(EXPECTED_GIT),
    )

    assert report.passed is False
    assert report.failures == (
        "aggregate artifact byte count is malformed for summary.json",
    )


def test_canonical_config_digest_cannot_be_refreshed_away(tmp_path: Path) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "bad-config-k3-aggregate"
    _write_payload(output_dir, snapshots)
    config_path = output_dir / "config.json"
    config_path.write_bytes(config_path.read_bytes() + b"\n")
    manifest = {
        "schema_version": 1,
        "files": {
            name: {
                "bytes": (output_dir / name).stat().st_size,
                "sha256": hashlib.sha256((output_dir / name).read_bytes()).hexdigest(),
            }
            for name in ("config.json", "summary.json")
        },
    }
    (output_dir / "artifacts.json").write_bytes(_canonical_json_bytes(manifest))

    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(EXPECTED_GIT),
    )

    assert report.passed is False
    assert report.failures == ("aggregate config artifact SHA-256 is not canonical",)


def test_symlinked_payload_file_is_rejected(tmp_path: Path) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "symlink-k3-aggregate"
    _write_payload(output_dir, snapshots)
    summary_path = output_dir / "summary.json"
    displaced = tmp_path / "summary-target.json"
    summary_path.rename(displaced)
    summary_path.symlink_to(displaced)

    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=snapshots,
        expected_git=dict(EXPECTED_GIT),
    )

    assert report.passed is False
    assert report.failures == ("summary.json is not a regular non-symlink file",)


def test_final_byte_reread_detects_mid_verification_mutation(tmp_path: Path) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "mutated-k3-aggregate"
    _write_payload(output_dir, snapshots)
    mutated = False

    class MutatingSnapshot:
        def __init__(self, wrapped: _SyntheticSnapshot) -> None:
            self._wrapped = wrapped

        @property
        def source_id(self) -> str:
            nonlocal mutated
            if not mutated:
                (output_dir / "summary.json").write_bytes(b"mutated after initial read")
                mutated = True
            return self._wrapped.source_id

        def __getattr__(self, name: str) -> object:
            return getattr(self._wrapped, name)

    supplied: tuple[object, ...] = (
        MutatingSnapshot(snapshots[0]),
        *snapshots[1:],
    )
    report = _verify_k3_aggregate_payload(
        output_dir,
        snapshots=supplied,
        expected_git=dict(EXPECTED_GIT),
    )

    assert mutated is True
    assert report.passed is False
    assert report.failures == (
        "aggregate artifact changed during verification: summary.json",
    )


def test_descriptor_entrypoints_verify_candidate_and_persisted_payload(
    tmp_path: Path,
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "fd-k3-aggregate"
    _write_payload(output_dir, snapshots)
    marker = output_dir / verifier_module.K3_AGGREGATE_INCOMPLETE_MARKER
    marker.write_bytes(b"K3 aggregate transaction incomplete\n")
    os.chmod(marker, 0o600)
    directory_fd = os.open(output_dir, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        candidate_report = getattr(
            verifier_module, "_verify_k3_candidate_aggregate_payload_at"
        )(
            directory_fd,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )
        marker.unlink()
        persisted_report = getattr(verifier_module, "_verify_k3_aggregate_payload_at")(
            directory_fd,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )
    finally:
        os.close(directory_fd)

    assert candidate_report.passed is True
    assert persisted_report.passed is True


def test_runtime_integrity_wrapper_rejects_replaced_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "replaced-core-k3-aggregate"
    _write_payload(output_dir, snapshots)
    original_report_type = verifier_module.K3AggregateVerificationReport

    def forged_core(*args: object, **kwargs: object) -> object:
        return original_report_type(
            passed=True,
            checks_passed=999,
            checks_failed=0,
            failures=(),
        )

    monkeypatch.setattr(
        verifier_module, "_verify_k3_aggregate_payload_core", forged_core
    )

    with pytest.raises(
        verifier_module.K3AggregateVerificationError,
        match="runtime integrity check failed",
    ):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )


def test_runtime_integrity_precedes_replaced_failure_sink_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "compromised-runtime-k3-aggregate"
    _write_payload(output_dir, snapshots)
    original_report_type = verifier_module.K3AggregateVerificationReport

    class DiscardingFailures(list[str]):
        def append(self, item: str) -> None:
            return None

    class FailureSink:
        def __init__(self) -> None:
            self.passed = 0
            self.failures = DiscardingFailures()

        def pass_stage(self) -> None:
            return None

    class ForgedReport:
        def __init__(self, **kwargs: object) -> None:
            self.passed = True
            self.checks_passed = 99
            self.checks_failed = 0
            self.failures = ()

    monkeypatch.setattr(verifier_module, "_Checks", FailureSink)
    monkeypatch.setattr(verifier_module, "K3AggregateVerificationReport", ForgedReport)

    original_error_type = verifier_module.K3AggregateVerificationError
    with pytest.raises(original_error_type, match="runtime integrity check failed"):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )

    assert verifier_module.K3AggregateVerificationReport is not original_report_type


def test_runtime_integrity_rejects_in_place_semantic_helper_code_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    forged_summary = _expected_summary(snapshots)
    forged_summary["primary_verdict"] = "refuted"
    output_dir = tmp_path / "compromised-semantic-helper-k3-aggregate"
    _write_payload(output_dir, snapshots, summary=forged_summary)

    def always_equal(actual: object, expected: object) -> bool:
        return True

    monkeypatch.setattr(
        verifier_module._strict_json_equal, "__code__", always_equal.__code__
    )

    with pytest.raises(
        verifier_module.K3AggregateVerificationError,
        match="runtime integrity check failed",
    ):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )


def test_runtime_integrity_rejects_forged_compiled_source_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "forged-source-map-k3-aggregate"
    _write_payload(output_dir, snapshots)
    original_compiled_map = verifier_module._compiled_code_map
    original_strict_equal = verifier_module._strict_json_equal

    def always_equal(actual: object, expected: object) -> bool:
        return True

    def forged_compiled_map(source_path: Path) -> dict[str, CodeType]:
        result = original_compiled_map(source_path)
        result["_strict_json_equal"] = always_equal.__code__
        result["_compiled_code_map"] = forged_compiled_map.__code__
        return result

    monkeypatch.setattr(original_strict_equal, "__code__", always_equal.__code__)
    monkeypatch.setattr(verifier_module, "_compiled_code_map", forged_compiled_map)

    with pytest.raises(
        verifier_module.K3AggregateVerificationError,
        match="runtime integrity check failed",
    ):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )


def test_runtime_integrity_rejects_authentic_code_with_hostile_globals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "hostile-globals-k3-aggregate"
    _write_payload(output_dir, snapshots)
    original = verifier_module._strict_json_equal
    hostile_globals = dict(original.__globals__)
    hostile_globals["_strict_json_equal"] = lambda actual, expected: True
    forged = FunctionType(
        original.__code__,
        hostile_globals,
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    forged.__qualname__ = original.__qualname__
    monkeypatch.setattr(verifier_module, "_strict_json_equal", forged)

    with pytest.raises(
        verifier_module.K3AggregateVerificationError,
        match="runtime integrity check failed",
    ):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )


def test_runtime_integrity_rechecks_guard_after_side_effectful_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "mutated-final-guard-k3-aggregate"
    _write_payload(output_dir, snapshots)
    mutated = False

    def no_op_guard() -> None:
        return None

    def always_equal(actual: object, expected: object) -> bool:
        return True

    class MutatingSnapshot:
        def __init__(self, delegate: object) -> None:
            self.delegate = delegate

        def __getattr__(self, name: str) -> object:
            nonlocal mutated
            if not mutated:
                mutated = True
                monkeypatch.setattr(
                    verifier_module._assert_runtime_verifier_matches_source,
                    "__code__",
                    no_op_guard.__code__,
                )
                monkeypatch.setattr(
                    verifier_module._strict_json_equal,
                    "__code__",
                    always_equal.__code__,
                )
            return getattr(self.delegate, name)

    supplied = (MutatingSnapshot(snapshots[0]), *snapshots[1:])
    with pytest.raises(
        verifier_module.K3AggregateVerificationError,
        match="runtime integrity check failed",
    ):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=supplied,
            expected_git=dict(EXPECTED_GIT),
        )
    assert mutated is True


def test_verification_report_is_tuple_immutable() -> None:
    report = verifier_module.K3AggregateVerificationReport(
        passed=False,
        checks_passed=0,
        checks_failed=1,
        failures=("failure",),
    )

    with pytest.raises((AttributeError, TypeError)):
        object.__setattr__(report, "passed", True)
    assert report.passed is False
    assert not hasattr(verifier_module, "_RUNTIME_INTEGRITY_FAILURE_REPORT")


def test_runtime_integrity_rejects_in_place_report_descriptor_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "mutated-report-descriptor-k3-aggregate"
    _write_payload(output_dir, snapshots)
    monkeypatch.setattr(
        verifier_module.K3AggregateVerificationReport,
        "passed",
        property(lambda self: True),
    )

    with pytest.raises(
        verifier_module.K3AggregateVerificationError,
        match="runtime integrity check failed",
    ):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )


def test_runtime_integrity_rejects_one_shot_external_authority_before_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshots = _synthetic_snapshots()
    output_dir = tmp_path / "forged-external-authority-k3-aggregate"
    _write_payload(output_dir, snapshots)
    original_sha256 = verifier_module.hashlib.sha256
    invoked = False

    def forged_sha256(*args: Any, **kwargs: Any) -> object:
        nonlocal invoked
        invoked = True
        monkeypatch.setattr(verifier_module.hashlib, "sha256", original_sha256)
        return original_sha256(*args, **kwargs)

    monkeypatch.setattr(verifier_module.hashlib, "sha256", forged_sha256)
    with pytest.raises(
        verifier_module.K3AggregateVerificationError,
        match="runtime integrity check failed",
    ):
        _verify_k3_aggregate_payload(
            output_dir,
            snapshots=snapshots,
            expected_git=dict(EXPECTED_GIT),
        )
    assert invoked is False


def test_regular_reader_rejects_fifo_substitution_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_bytes(b"original")
    fifo = tmp_path / "replacement-fifo"
    os.mkfifo(fifo)
    directory_fd = os.open(tmp_path, os.O_RDONLY)
    real_open = os.open
    real_fdopen = os.fdopen
    swapped = False

    def swap_before_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal swapped
        if path == "artifact.json" and dir_fd == directory_fd and not swapped:
            artifact.unlink()
            fifo.rename(artifact)
            swapped = True
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def forbid_buffered_read(*args: object, **kwargs: object) -> object:
        raise AssertionError("non-regular descriptor reached buffered read")

    monkeypatch.setattr(verifier_module.os, "open", swap_before_open)
    monkeypatch.setattr(verifier_module.os, "fdopen", forbid_buffered_read)
    try:
        with pytest.raises(
            verifier_module.K3AggregateVerificationError,
            match="changed while it was being opened",
        ):
            verifier_module._read_regular_bytes_at(
                directory_fd, "artifact.json", "artifact.json"
            )
    finally:
        monkeypatch.setattr(verifier_module.os, "fdopen", real_fdopen)
        os.close(directory_fd)


def test_regular_reader_bounds_growth_with_one_extra_byte_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_bytes(b"abc")
    directory_fd = os.open(tmp_path, os.O_RDONLY)
    writer_fd = os.open(artifact, os.O_WRONLY | os.O_APPEND)
    real_read = os.read
    appended = False
    requested_sizes: list[int] = []

    def append_after_first_read(file_fd: int, size: int) -> bytes:
        nonlocal appended
        requested_sizes.append(size)
        content = real_read(file_fd, size)
        if content and not appended:
            os.write(writer_fd, b"x")
            appended = True
        return content

    monkeypatch.setattr(verifier_module.os, "read", append_after_first_read)
    try:
        with pytest.raises(
            verifier_module.K3AggregateVerificationError,
            match="grew while it was being read",
        ):
            verifier_module._read_regular_bytes_at(
                directory_fd, "artifact.json", "artifact.json"
            )
    finally:
        os.close(writer_fd)
        os.close(directory_fd)

    assert requested_sizes == [3, 1]
