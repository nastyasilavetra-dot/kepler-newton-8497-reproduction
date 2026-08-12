"""Authenticated snapshot reduction for the sealed K3 sensitivity extension."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kepler_newton_repro.k3_aggregate import (
    CANONICAL_TARGETS,
    K3SourceSnapshot,
    load_verified_k3_source_snapshot,
)
from kepler_newton_repro.k3_contract import (
    K3_SENSITIVITY_CONFIG_SHA256,
    load_k3_sensitivity_contract,
)
from kepler_newton_repro.k3_sensitivity_analysis import (
    assess_k3_seed_one_repeatability,
    build_k3_seed_sensitivity_report,
)

K3_SENSITIVITY_PROTOCOL_SHA256 = (
    "5d08b386060255ddb3515daa9820a0bc41d3550e9e769599bb227b38bd3c86dc"
)
_NEWTONIAN_TARGETS = ("F_magnitude", "Fx", "Fy")
_KEPLERIAN_TARGETS = ("a", "b", "LRL_x", "LRL_y")
_TARGET_INDEX = {target: index for index, target in enumerate(CANONICAL_TARGETS)}
_SOURCE_LOADER_AUTHORITY = load_verified_k3_source_snapshot
_SOURCE_LOADER_CODE = load_verified_k3_source_snapshot.__code__
_PARENT_SNAPSHOT_MARKER = "K3_PARENT_SNAPSHOT="
_SOURCE_ARTIFACT_NAMES = {
    "checkpoint.pt",
    "config.json",
    "diagnostic.png",
    "evidence.npz",
    "summary.json",
}


@dataclass(frozen=True, slots=True)
class K3SensitivityAuthenticatedSources:
    original_seed_one: dict[int, K3SourceSnapshot]
    repeated_seed_one: dict[int, K3SourceSnapshot]
    additional_seeds: dict[int, dict[int, K3SourceSnapshot]]


def _is_lower_digest(value: object) -> bool:
    return (
        type(value) is str
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _load_parent_snapshot_subprocess(
    output_dir: Path,
    *,
    block_size: int,
    parent_project_root: Path,
    parent_project_commit: str,
    extension_project_root: Path,
    prepared_dataset_root: Path,
    expected_dataset_aggregate_sha256: str,
    upstream_root: Path,
) -> K3SourceSnapshot:
    output_dir = output_dir.resolve()
    parent_project_root = parent_project_root.resolve()
    extension_project_root = extension_project_root.resolve()
    python = extension_project_root / ".venv" / "bin" / "python"
    script = extension_project_root / "scripts" / "snapshot_k3_parent_source.py"
    if not python.is_file() or not script.is_file():
        raise RuntimeError("K3 parent snapshot subprocess runtime is incomplete")
    environment = dict(os.environ)
    environment.update(
        {
            "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(parent_project_root / "src"),
        }
    )
    completed = subprocess.run(
        [
            str(python),
            str(script),
            "--output-dir",
            str(output_dir),
            "--block-size",
            str(block_size),
            "--project-root",
            str(parent_project_root),
            "--expected-project-commit",
            parent_project_commit,
            "--prepared-dataset-root",
            str(prepared_dataset_root.resolve()),
            "--dataset-sha256",
            expected_dataset_aggregate_sha256,
            "--upstream-root",
            str(upstream_root.resolve()),
        ],
        cwd=parent_project_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=900,
    )
    if completed.returncode != 0:
        diagnostic = (completed.stdout + "\n" + completed.stderr)[-12000:]
        raise RuntimeError(
            f"K3 parent snapshot subprocess failed with exit {completed.returncode}: "
            f"{diagnostic}"
        )
    marked = [
        line.removeprefix(_PARENT_SNAPSHOT_MARKER)
        for line in completed.stdout.splitlines()
        if line.startswith(_PARENT_SNAPSHOT_MARKER)
    ]
    if len(marked) != 1:
        raise RuntimeError("K3 parent snapshot subprocess emitted an invalid report count")
    report = json.loads(marked[0])
    if (
        type(report) is not dict
        or set(report)
        != {
            "mode",
            "passed",
            "project_commit",
            "snapshot",
            "supports_claim_verdict",
        }
        or report["mode"] != "authenticated-parent-snapshot"
        or report["passed"] is not True
        or report["supports_claim_verdict"] is not False
        or report["project_commit"] != parent_project_commit
    ):
        raise RuntimeError("K3 parent snapshot subprocess report identity mismatch")
    snapshot = report["snapshot"]
    if type(snapshot) is not dict or set(snapshot) != {
        "output_dir",
        "source_id",
        "block_size",
        "summary",
        "artifact_manifest_sha256",
        "artifact_sha256",
        "paper_r2_last",
        "held_out_r2_last",
    }:
        raise RuntimeError("K3 parent snapshot subprocess payload schema mismatch")
    artifact_sha256 = snapshot["artifact_sha256"]
    paper_r2_last = snapshot["paper_r2_last"]
    held_out_r2_last = snapshot["held_out_r2_last"]
    if (
        snapshot["output_dir"] != str(output_dir)
        or snapshot["source_id"] != f"k3-b{block_size}"
        or snapshot["block_size"] != block_size
        or type(snapshot["summary"]) is not dict
        or snapshot["summary"].get("run_kind") != "confirmatory"
        or not _is_lower_digest(snapshot["artifact_manifest_sha256"])
        or type(artifact_sha256) is not dict
        or set(artifact_sha256) != _SOURCE_ARTIFACT_NAMES
        or any(not _is_lower_digest(value) for value in artifact_sha256.values())
        or type(paper_r2_last) is not list
        or len(paper_r2_last) != len(CANONICAL_TARGETS)
        or any(type(value) is not float or not np.isfinite(value) for value in paper_r2_last)
        or type(held_out_r2_last) is not list
        or len(held_out_r2_last) != len(CANONICAL_TARGETS)
        or any(
            type(value) is not float or not np.isfinite(value)
            for value in held_out_r2_last
        )
    ):
        raise RuntimeError("K3 parent snapshot subprocess payload is malformed")
    return K3SourceSnapshot(
        output_dir=output_dir,
        source_id=snapshot["source_id"],
        block_size=block_size,
        summary=snapshot["summary"],
        artifact_manifest_sha256=snapshot["artifact_manifest_sha256"],
        artifact_sha256=artifact_sha256,
        paper_r2_last=tuple(paper_r2_last),
        held_out_r2_last=tuple(held_out_r2_last),
    )


def _validate_pair(
    snapshots: Mapping[int, K3SourceSnapshot], *, label: str
) -> dict[int, K3SourceSnapshot]:
    if type(snapshots) is not dict or set(snapshots) != {2, 100}:
        raise ValueError(f"{label} must contain exactly endpoints 2 and 100")
    result: dict[int, K3SourceSnapshot] = {}
    for block_size in (2, 100):
        snapshot = snapshots[block_size]
        if type(snapshot) is not K3SourceSnapshot or snapshot.block_size != block_size:
            raise ValueError(f"{label} endpoint {block_size} is not an exact source snapshot")
        result[block_size] = snapshot
    return result


def _family_pair(
    snapshots: Mapping[int, K3SourceSnapshot], *, scheme: str, label: str
) -> dict[int, tuple[float, float]]:
    pair = _validate_pair(snapshots, label=label)
    attribute = "paper_r2_last" if scheme == "paper_style" else "held_out_r2_last"
    result: dict[int, tuple[float, float]] = {}
    for block_size, snapshot in pair.items():
        values = getattr(snapshot, attribute)
        if (
            type(values) is not tuple
            or len(values) != len(CANONICAL_TARGETS)
            or any(type(value) is not float or not np.isfinite(value) for value in values)
        ):
            raise ValueError(f"{label} endpoint {block_size} has malformed {scheme} scores")
        newtonian = float(
            np.mean([values[_TARGET_INDEX[target]] for target in _NEWTONIAN_TARGETS])
        )
        keplerian = float(
            np.mean([values[_TARGET_INDEX[target]] for target in _KEPLERIAN_TARGETS])
        )
        result[block_size] = (newtonian, keplerian)
    return result


def _artifact_map(snapshot: K3SourceSnapshot) -> dict[str, str]:
    return {
        "artifacts.json": snapshot.artifact_manifest_sha256,
        **dict(snapshot.artifact_sha256),
    }


def _pair_artifacts(
    snapshots: Mapping[int, K3SourceSnapshot], *, label: str
) -> dict[str, dict[str, str]]:
    pair = _validate_pair(snapshots, label=label)
    return {str(block_size): _artifact_map(pair[block_size]) for block_size in (2, 100)}


def build_k3_sensitivity_stage1_report(
    original_seed_one: Mapping[int, K3SourceSnapshot],
    repeated_seed_one: Mapping[int, K3SourceSnapshot],
) -> dict[str, object]:
    original = _validate_pair(original_seed_one, label="original seed one")
    repeated = _validate_pair(repeated_seed_one, label="repeated seed one")
    primary = assess_k3_seed_one_repeatability(
        _family_pair(original, scheme="paper_style", label="original seed one"),
        _family_pair(repeated, scheme="paper_style", label="repeated seed one"),
    )
    held_out = assess_k3_seed_one_repeatability(
        _family_pair(original, scheme="held_out", label="original seed one"),
        _family_pair(repeated, scheme="held_out", label="repeated seed one"),
    )
    held_out["affects_gate"] = False
    passed = primary["passed"]
    if type(passed) is not bool:
        raise AssertionError("internal K3 sensitivity gate result is malformed")
    checkpoint_identity = {
        str(block_size): (
            original[block_size].artifact_sha256["checkpoint.pt"]
            == repeated[block_size].artifact_sha256["checkpoint.pt"]
        )
        for block_size in (2, 100)
    }
    return {
        "schema_version": 1,
        "claim_id": "K3-S",
        "report_kind": "stage1-repeatability",
        "config_sha256": K3_SENSITIVITY_CONFIG_SHA256,
        "protocol_sha256": K3_SENSITIVITY_PROTOCOL_SHA256,
        "stage1_outcome": "pass" if passed else "execution_unstable",
        "additional_seeds_authorized": passed,
        "repeatability": primary,
        "held_out_repeatability": held_out,
        "checkpoint_byte_identity": checkpoint_identity,
        "source_artifact_sha256": {
            "original": _pair_artifacts(original, label="original seed one"),
            "repeat": _pair_artifacts(repeated, label="repeated seed one"),
        },
        "supports_claim_verdict": False,
    }


def build_k3_sensitivity_final_report(
    original_seed_one: Mapping[int, K3SourceSnapshot],
    repeated_seed_one: Mapping[int, K3SourceSnapshot],
    additional_seeds: Mapping[int, Mapping[int, K3SourceSnapshot]],
) -> dict[str, object]:
    stage1 = build_k3_sensitivity_stage1_report(
        original_seed_one, repeated_seed_one
    )
    if stage1["additional_seeds_authorized"] is not True:
        return {
            **stage1,
            "report_kind": "final-seed-sensitivity",
            "classification": "execution_unstable",
            "support_count": None,
            "refutation_count": None,
            "inconclusive_count": None,
            "seeds": [],
            "statistics": {},
            "aggregate_members": None,
        }
    if type(additional_seeds) is not dict or set(additional_seeds) != {2, 3, 4, 5}:
        raise ValueError("final K3 sensitivity report requires exactly seeds 2, 3, 4, and 5")
    additional_pairs = {
        seed: _family_pair(
            additional_seeds[seed],
            scheme="paper_style",
            label=f"seed {seed}",
        )
        for seed in (2, 3, 4, 5)
    }
    reduced = build_k3_seed_sensitivity_report(
        original_seed_one=_family_pair(
            original_seed_one,
            scheme="paper_style",
            label="original seed one",
        ),
        repeated_seed_one=_family_pair(
            repeated_seed_one,
            scheme="paper_style",
            label="repeated seed one",
        ),
        additional_seeds=additional_pairs,
    )
    return {
        **stage1,
        **reduced,
        "report_kind": "final-seed-sensitivity",
        "aggregate_members": "original seed 1 plus new seeds 2, 3, 4, 5",
        "supports_claim_verdict": True,
        "additional_source_artifact_sha256": {
            str(seed): _pair_artifacts(additional_seeds[seed], label=f"seed {seed}")
            for seed in (2, 3, 4, 5)
        },
    }


def load_authenticated_k3_sensitivity_sources(
    *,
    mode: str,
    parent_run_root: Path,
    sensitivity_run_root: Path,
    parent_project_root: Path,
    extension_project_root: Path,
    prepared_dataset_root: Path,
    expected_dataset_aggregate_sha256: str,
    upstream_root: Path,
    probe_sample_size: int = 1000,
) -> K3SensitivityAuthenticatedSources:
    if mode not in {"stage1", "final"}:
        raise ValueError("K3 sensitivity source mode must be 'stage1' or 'final'")
    if (
        load_verified_k3_source_snapshot is not _SOURCE_LOADER_AUTHORITY
        or getattr(_SOURCE_LOADER_AUTHORITY, "__code__", None) is not _SOURCE_LOADER_CODE
    ):
        raise RuntimeError("K3 sensitivity source-loader authority changed")
    sensitivity_contract = load_k3_sensitivity_contract(
        extension_project_root / "configs" / "k3_seed_sensitivity.json"
    )
    parent_expected_artifacts = {
        block_size: dict(artifacts)
        for block_size, artifacts in sensitivity_contract.parent_endpoint_artifact_sha256
    }

    def load_parent(block_size: int) -> K3SourceSnapshot:
        snapshot = _load_parent_snapshot_subprocess(
            parent_run_root / f"k3-b{block_size}",
            block_size=block_size,
            parent_project_root=parent_project_root,
            parent_project_commit=sensitivity_contract.parent_project_commit,
            extension_project_root=extension_project_root,
            prepared_dataset_root=prepared_dataset_root,
            expected_dataset_aggregate_sha256=expected_dataset_aggregate_sha256,
            upstream_root=upstream_root,
        )
        if _artifact_map(snapshot) != parent_expected_artifacts[block_size]:
            raise ValueError(
                f"authenticated parent endpoint B={block_size} differs from sealed artifact map"
            )
        return snapshot

    def load_sensitivity(seed: int, block_size: int) -> K3SourceSnapshot:
        snapshot = _SOURCE_LOADER_AUTHORITY(
            sensitivity_run_root / f"k3-s{seed}-b{block_size}",
            run_config=sensitivity_contract.sensitivity_run(
                block_size=block_size, seed=seed, device="cuda"
            ),
            source_config_path=(
                extension_project_root / "configs" / "k3_seed_sensitivity.json"
            ),
            prepared_dataset_root=prepared_dataset_root,
            expected_dataset_aggregate_sha256=expected_dataset_aggregate_sha256,
            project_root=extension_project_root,
            upstream_root=upstream_root,
            manifest_path=extension_project_root / "references" / "upstream.json",
            probe_sample_size=probe_sample_size,
        )
        if (
            snapshot.summary.get("run_kind") != "sensitivity"
            or snapshot.summary.get("block_size") != block_size
        ):
            raise ValueError("authenticated sensitivity source selector mismatch")
        return snapshot

    original = {block_size: load_parent(block_size) for block_size in (2, 100)}
    repeated = {
        block_size: load_sensitivity(1, block_size) for block_size in (2, 100)
    }
    additional = (
        {
            seed: {
                block_size: load_sensitivity(seed, block_size)
                for block_size in (2, 100)
            }
            for seed in (2, 3, 4, 5)
        }
        if mode == "final"
        else {}
    )
    return K3SensitivityAuthenticatedSources(
        original_seed_one=original,
        repeated_seed_one=repeated,
        additional_seeds=additional,
    )


def execute_k3_sensitivity_report(
    *,
    mode: str,
    output_path: Path,
    parent_run_root: Path,
    sensitivity_run_root: Path,
    parent_project_root: Path,
    extension_project_root: Path,
    prepared_dataset_root: Path,
    expected_dataset_aggregate_sha256: str,
    upstream_root: Path,
) -> dict[str, object]:
    sources = load_authenticated_k3_sensitivity_sources(
        mode=mode,
        parent_run_root=parent_run_root,
        sensitivity_run_root=sensitivity_run_root,
        parent_project_root=parent_project_root,
        extension_project_root=extension_project_root,
        prepared_dataset_root=prepared_dataset_root,
        expected_dataset_aggregate_sha256=expected_dataset_aggregate_sha256,
        upstream_root=upstream_root,
    )
    if mode == "stage1":
        report = build_k3_sensitivity_stage1_report(
            sources.original_seed_one, sources.repeated_seed_one
        )
    else:
        report = build_k3_sensitivity_final_report(
            sources.original_seed_one,
            sources.repeated_seed_one,
            sources.additional_seeds,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return report
