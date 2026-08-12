from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import json
import os
import stat
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import CodeType
from typing import Any
from zipfile import BadZipFile

import numpy as np

import kepler_newton_repro.k2_verify as k2_verify_module
from kepler_newton_repro.k2 import (
    CANONICAL_K2_CONFIG_SHA256,
    load_k2_experiment_config,
)
from kepler_newton_repro.k2_runner import CANONICAL_PROJECT_ROOT, _git_provenance
from kepler_newton_repro.k2_verify import verify_k2_run

CANONICAL_NOISE_SCALES = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
PRIMARY_NOISE_SCALE = 0.1
COMPARATOR_NOISE_SCALES = (0.0, 1.0)
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 8497
HELD_OUT_TRAJECTORIES = 1_000
CONFIDENCE_LEVEL = 0.95
MATERIAL_RELATIVE_REDUCTION = 0.10
AGGREGATE_INCOMPLETE_MARKER = ".k2-aggregate-incomplete"
EXPECTED_AGGREGATE_ENTRIES = {
    "aggregate.npz",
    "artifacts.json",
    "config.json",
    "summary.json",
}
EXPECTED_AGGREGATE_ARRAYS = {
    "noise_scales",
    "held_out_ids",
    "per_trajectory_errors",
    "bootstrap_means",
}
AGGREGATE_HARNESS_RELATIVE_PATHS = (
    "configs/k2_noise.json",
    "references/k2_aggregate_protocol.md",
    "scripts/aggregate_k2.py",
    "scripts/run_k2.py",
    "scripts/verify_k2_aggregate.py",
    "scripts/verify_k2_run.py",
    "src/kepler_newton_repro/k2.py",
    "src/kepler_newton_repro/k2_aggregate.py",
    "src/kepler_newton_repro/k2_runner.py",
    "src/kepler_newton_repro/k2_verify.py",
    "src/kepler_newton_repro/upstream.py",
)


class K2AggregateError(RuntimeError):
    """Raised when six K2 conditions cannot form eligible aggregate evidence."""


@dataclass(frozen=True)
class K2SourceSnapshot:
    output_dir: Path
    run_id: str
    noise_scale: float
    summary: dict[str, Any]
    artifact_manifest_sha256: str
    artifact_sha256: dict[str, str]
    held_out_ids: np.ndarray
    held_out_per_trajectory_error: np.ndarray


@dataclass(frozen=True)
class K2AggregateResult:
    output_dir: Path
    config_path: Path
    summary_path: Path
    evidence_path: Path
    manifest_path: Path


@dataclass(frozen=True)
class K2AggregateVerificationReport:
    passed: bool
    checks_passed: int
    checks_failed: int
    failures: tuple[str, ...]


@dataclass(frozen=True)
class _VerifierProtocol:
    config_sha256: str
    raw_config: dict[str, Any]
    noise_scales: tuple[float, ...]
    primary_noise_scale: float
    comparator_noise_scales: tuple[float, ...]
    training_trajectories: int
    held_out_trajectories: int
    num_points_per_trajectory: int
    conditioning_points: int
    generated_points: int
    bootstrap_replicates: int
    bootstrap_seed: int
    resample_size: int
    confidence_level: float
    material_relative_reduction: float
    expected_run_configs: dict[float, dict[str, object]]


class _Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def require(self, condition: bool, message: str) -> None:
        if condition:
            self.passed += 1
        else:
            self.failures.append(message)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _read_regular_bytes(path: Path, label: str) -> bytes:
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise K2AggregateError(f"{label} is not a regular non-symlink file")
    no_follow = getattr(os, "O_NOFOLLOW", 0)

    def opener(raw_path: str, flags: int) -> int:
        return os.open(raw_path, flags | no_follow)

    with open(path, "rb", opener=opener) as handle:
        opened = os.fstat(handle.fileno())
        content = handle.read()
    after = path.lstat()
    identities = {
        (before.st_dev, before.st_ino),
        (opened.st_dev, opened.st_ino),
        (after.st_dev, after.st_ino),
    }
    if len(identities) != 1 or not stat.S_ISREG(opened.st_mode):
        raise K2AggregateError(f"{label} changed while it was being read")
    return content


def _atomic_promote_directory_no_replace(source: Path, destination: Path) -> None:
    """Atomically rename one directory while refusing any destination identity."""
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    result: int
    if sys.platform == "darwin":
        rename_exclusive = libc.renamex_np
        rename_exclusive.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename_exclusive.restype = ctypes.c_int
        result = rename_exclusive(source_bytes, destination_bytes, 0x00000004)
    elif sys.platform.startswith("linux"):
        rename_no_replace = getattr(libc, "renameat2", None)
        if rename_no_replace is None:
            raise K2AggregateError(
                "atomic no-replace directory promotion is unavailable on this Linux"
            )
        rename_no_replace.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename_no_replace.restype = ctypes.c_int
        result = rename_no_replace(-100, source_bytes, -100, destination_bytes, 1)
    elif os.name == "nt":
        os.rename(source, destination)
        return
    else:
        raise K2AggregateError(
            f"atomic no-replace directory promotion is unsupported on {sys.platform}"
        )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(
            error_number,
            f"refusing to overwrite K2 aggregate {destination}",
            destination,
        )
    raise OSError(error_number, os.strerror(error_number), destination)


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _harness_hashes(project_root: Path) -> dict[str, str]:
    return {
        relative_path: _sha256_bytes(
            _read_regular_bytes(project_root / relative_path, relative_path)
        )
        for relative_path in AGGREGATE_HARNESS_RELATIVE_PATHS
    }


def _load_json_bytes(content: bytes, label: str) -> dict[str, Any]:
    try:
        parsed = json.loads(content.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise K2AggregateError(f"cannot parse {label}: {exc}") from exc
    if type(parsed) is not dict:
        raise K2AggregateError(f"{label} must contain a JSON object")
    return parsed


def load_verified_k2_source_snapshot(output_dir: Path) -> K2SourceSnapshot:
    """Verify one confirmatory run and snapshot the exact bytes used by aggregation."""
    output_dir = Path(os.path.abspath(output_dir))
    report = verify_k2_run(output_dir)
    if not report.passed:
        detail = "; ".join(report.failures) or "unknown verification failure"
        raise K2AggregateError(f"source run {output_dir.name} did not verify: {detail}")

    directory_stat = output_dir.lstat()
    if stat.S_ISLNK(directory_stat.st_mode) or not stat.S_ISDIR(directory_stat.st_mode):
        raise K2AggregateError(
            "K2 source output must be a regular non-symlink directory"
        )
    actual_entries = {entry.name for entry in output_dir.iterdir()}
    expected_entries = {
        "artifacts.json",
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    }
    if actual_entries != expected_entries:
        raise K2AggregateError(
            f"source run {output_dir.name} entries are incomplete or unexpected"
        )

    manifest_bytes = _read_regular_bytes(
        output_dir / "artifacts.json", "artifacts.json"
    )
    manifest = _load_json_bytes(manifest_bytes, "artifacts.json")
    if (
        set(manifest) != {"schema_version", "files"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
    ):
        raise K2AggregateError("source artifact manifest schema is not exact version 1")
    files = manifest["files"]
    expected_files = {
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    }
    if type(files) is not dict or set(files) != expected_files:
        raise K2AggregateError("source artifact manifest file set is not exact")

    artifact_bytes: dict[str, bytes] = {}
    artifact_sha256: dict[str, str] = {}
    for name in sorted(expected_files):
        metadata = files[name]
        if type(metadata) is not dict or set(metadata) != {"sha256", "bytes"}:
            raise K2AggregateError(
                f"source artifact metadata schema mismatch for {name}"
            )
        content = _read_regular_bytes(output_dir / name, name)
        digest = _sha256_bytes(content)
        if (
            type(metadata["bytes"]) is not int
            or metadata["bytes"] != len(content)
            or type(metadata["sha256"]) is not str
            or metadata["sha256"] != digest
        ):
            raise K2AggregateError(
                f"source artifact bytes do not match manifest for {name}"
            )
        artifact_bytes[name] = content
        artifact_sha256[name] = digest

    summary = _load_json_bytes(artifact_bytes["summary.json"], "summary.json")
    if summary.get("run_kind") != "confirmatory":
        raise K2AggregateError(f"source run {output_dir.name} is not confirmatory")
    if summary.get("eligible_for_confirmatory_aggregate") is not True:
        raise K2AggregateError(
            f"source run {output_dir.name} is not aggregate-eligible"
        )
    if summary.get("supports_claim_verdict") is not False:
        raise K2AggregateError(
            f"source run {output_dir.name} claims an individual verdict"
        )
    noise_scale = summary.get("config", {}).get("noise_scale")
    if type(noise_scale) is not float:
        raise K2AggregateError(
            f"source run {output_dir.name} noise scale is not exact float"
        )

    with np.load(
        io.BytesIO(artifact_bytes["evidence.npz"]), allow_pickle=False
    ) as archive:
        required_aggregate_evidence = {
            "held_out_ids",
            "held_out_trajectories",
            "held_out_generated",
            "held_out_per_trajectory_error",
        }
        if not required_aggregate_evidence.issubset(archive.files):
            raise K2AggregateError(
                f"source run {output_dir.name} lacks aggregate evidence"
            )
        held_out_ids = np.array(archive["held_out_ids"], copy=True)
        held_out_truth = np.array(archive["held_out_trajectories"], copy=True)
        held_out_generated = np.array(archive["held_out_generated"], copy=True)
        saved_errors = np.array(archive["held_out_per_trajectory_error"], copy=True)
    if held_out_ids.dtype != np.int64 or held_out_ids.shape != (HELD_OUT_TRAJECTORIES,):
        raise K2AggregateError(
            f"source run {output_dir.name} held-out IDs are malformed"
        )
    trajectory_points = summary["config"]["num_points_per_trajectory"]
    conditioning_points = summary["config"]["conditioning_points"]
    expected_trajectory_shape = (
        HELD_OUT_TRAJECTORIES,
        trajectory_points,
        2,
    )
    if (
        held_out_truth.shape != expected_trajectory_shape
        or held_out_generated.shape != expected_trajectory_shape
    ):
        raise K2AggregateError(
            f"source run {output_dir.name} generated/truth arrays are malformed"
        )
    generated_suffix = np.asarray(held_out_generated, dtype=np.float64)[
        :, conditioning_points:
    ]
    truth_suffix = np.asarray(held_out_truth, dtype=np.float64)[:, conditioning_points:]
    errors = np.linalg.norm(generated_suffix - truth_suffix, axis=2).mean(axis=1)
    if saved_errors.dtype != np.float64 or saved_errors.shape != (
        HELD_OUT_TRAJECTORIES,
    ):
        raise K2AggregateError(
            f"source run {output_dir.name} saved error vector is malformed"
        )
    if not np.array_equal(saved_errors, errors):
        raise K2AggregateError(
            f"source run {output_dir.name} error vector does not recompute"
        )
    if errors.dtype != np.float64 or errors.shape != (HELD_OUT_TRAJECTORIES,):
        raise K2AggregateError(
            f"source run {output_dir.name} error vector is malformed"
        )
    if not np.isfinite(errors).all() or bool(np.any(errors < 0.0)):
        raise K2AggregateError(
            f"source run {output_dir.name} error vector is ineligible"
        )

    final_report = verify_k2_run(output_dir)
    if not final_report.passed:
        detail = "; ".join(final_report.failures) or "unknown verification failure"
        raise K2AggregateError(
            f"source run {output_dir.name} changed during aggregate snapshot: {detail}"
        )
    final_manifest_bytes = _read_regular_bytes(
        output_dir / "artifacts.json", "artifacts.json"
    )
    if final_manifest_bytes != manifest_bytes:
        raise K2AggregateError(
            f"source run {output_dir.name} manifest changed during aggregate snapshot"
        )
    for name, expected_digest in artifact_sha256.items():
        final_content = _read_regular_bytes(output_dir / name, name)
        if _sha256_bytes(final_content) != expected_digest:
            raise K2AggregateError(
                f"source run {output_dir.name} artifact changed during snapshot: {name}"
            )

    return K2SourceSnapshot(
        output_dir=output_dir,
        run_id=output_dir.name,
        noise_scale=noise_scale,
        summary=summary,
        artifact_manifest_sha256=_sha256_bytes(manifest_bytes),
        artifact_sha256=artifact_sha256,
        held_out_ids=held_out_ids,
        held_out_per_trajectory_error=errors,
    )


def _shared_invariants(snapshot: K2SourceSnapshot) -> dict[str, object]:
    summary = snapshot.summary
    provenance = summary["provenance"]
    data_manifest = summary["data_manifest"]
    return {
        "source_config_sha256": provenance["source_config_sha256"],
        "source_commit": provenance["source_commit"],
        "upstream_manifest_sha256": provenance["upstream_manifest_sha256"],
        "git": provenance["git"],
        "harness_files_sha256": provenance["harness_files_sha256"],
        "pinned_source_sha256": provenance["pinned_source_sha256"],
        "data_manifest": data_manifest,
        "orbital_parameters_sha256": data_manifest["orbital_parameters"]["sha256"],
        "all_trajectories_sha256": data_manifest["all_trajectories"]["sha256"],
        "train_ids_sha256": data_manifest["train_ids"]["sha256"],
        "held_out_ids_sha256": data_manifest["held_out_ids"]["sha256"],
        "initial_model_state_sha256": summary["model_state"]["initial_sha256"],
    }


def validate_k2_source_snapshots(
    snapshots: Sequence[K2SourceSnapshot],
    *,
    project_root: Path = CANONICAL_PROJECT_ROOT,
) -> tuple[tuple[K2SourceSnapshot, ...], dict[str, object]]:
    """Require one eligible, identity-matched source for every sealed sigma."""
    if len(snapshots) != len(CANONICAL_NOISE_SCALES):
        raise K2AggregateError("K2 aggregate requires exactly six source runs")
    if len({snapshot.run_id for snapshot in snapshots}) != len(snapshots):
        raise K2AggregateError("K2 aggregate source run identities must be unique")
    by_sigma: dict[float, K2SourceSnapshot] = {}
    for snapshot in snapshots:
        if type(snapshot.noise_scale) is not float:
            raise K2AggregateError("source noise scales must be exact floats")
        if snapshot.noise_scale not in CANONICAL_NOISE_SCALES:
            raise K2AggregateError(
                f"source noise scale {snapshot.noise_scale!r} is outside the sealed grid"
            )
        if snapshot.noise_scale in by_sigma:
            raise K2AggregateError(
                f"duplicate source for noise scale {snapshot.noise_scale:g}"
            )
        by_sigma[snapshot.noise_scale] = snapshot
    if set(by_sigma) != set(CANONICAL_NOISE_SCALES):
        raise K2AggregateError("K2 aggregate source grid is incomplete")
    ordered = tuple(by_sigma[scale] for scale in CANONICAL_NOISE_SCALES)

    project_root = project_root.resolve()
    experiment = load_k2_experiment_config(project_root / "configs" / "k2_noise.json")
    if experiment.source_config_sha256 != CANONICAL_K2_CONFIG_SHA256:
        raise K2AggregateError("executing K2 aggregate config is not canonical")
    for scale, snapshot in zip(CANONICAL_NOISE_SCALES, ordered, strict=True):
        expected_config = experiment.confirmatory_run(noise_scale=scale, device="cuda")
        if _canonical_json(snapshot.summary.get("config")) != _canonical_json(
            expected_config.to_dict()
        ):
            raise K2AggregateError(
                f"source run {snapshot.run_id} config is not the sealed sigma={scale:g} run"
            )
        if snapshot.summary.get("run_kind") != "confirmatory":
            raise K2AggregateError(f"source run {snapshot.run_id} is not confirmatory")
        if snapshot.summary.get("eligible_for_confirmatory_aggregate") is not True:
            raise K2AggregateError(
                f"source run {snapshot.run_id} is not aggregate-eligible"
            )
        if snapshot.summary.get("supports_claim_verdict") is not False:
            raise K2AggregateError(f"source run {snapshot.run_id} claims a verdict")
        if not np.array_equal(
            snapshot.held_out_ids,
            np.arange(HELD_OUT_TRAJECTORIES, dtype=np.int64)
            + expected_config.training_trajectories,
        ):
            raise K2AggregateError(
                f"source run {snapshot.run_id} held-out identities are not canonical"
            )
        errors = snapshot.held_out_per_trajectory_error
        if errors.dtype != np.float64 or errors.shape != (HELD_OUT_TRAJECTORIES,):
            raise K2AggregateError(f"source run {snapshot.run_id} errors are malformed")
        if not np.isfinite(errors).all() or bool(np.any(errors < 0.0)):
            raise K2AggregateError(
                f"source run {snapshot.run_id} errors are ineligible"
            )

    shared = _shared_invariants(ordered[0])
    if shared["source_config_sha256"] != CANONICAL_K2_CONFIG_SHA256:
        raise K2AggregateError("source config digest is not canonical")
    git = shared["git"]
    if (
        type(git) is not dict
        or git.get("dirty") is not False
        or git.get("status") != []
    ):
        raise K2AggregateError("aggregate sources must come from one clean Git state")
    for snapshot in ordered[1:]:
        if _canonical_json(_shared_invariants(snapshot)) != _canonical_json(shared):
            raise K2AggregateError(
                f"source run {snapshot.run_id} differs on a required shared identity"
            )
        if not np.array_equal(snapshot.held_out_ids, ordered[0].held_out_ids):
            raise K2AggregateError(
                f"source run {snapshot.run_id} held-out identity order differs"
            )
    return ordered, shared


def _new_bootstrap_rng() -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))


def _bootstrap_means_batched(errors: np.ndarray) -> tuple[np.ndarray, str]:
    rng = _new_bootstrap_rng()
    index_digest = hashlib.sha256()
    means = np.empty(
        (BOOTSTRAP_REPLICATES, len(CANONICAL_NOISE_SCALES)), dtype=np.float64
    )
    batch_size = 250
    for start in range(0, BOOTSTRAP_REPLICATES, batch_size):
        stop = min(start + batch_size, BOOTSTRAP_REPLICATES)
        indices = rng.integers(
            0,
            HELD_OUT_TRAJECTORIES,
            size=(stop - start, HELD_OUT_TRAJECTORIES),
            dtype=np.int64,
        )
        index_digest.update(np.ascontiguousarray(indices).tobytes(order="C"))
        for condition in range(len(CANONICAL_NOISE_SCALES)):
            means[start:stop, condition] = errors[condition][indices].mean(axis=1)
    return means, index_digest.hexdigest()


def _bootstrap_means_reference(errors: np.ndarray) -> tuple[np.ndarray, str]:
    rng = _new_bootstrap_rng()
    means = np.empty(
        (BOOTSTRAP_REPLICATES, len(CANONICAL_NOISE_SCALES)), dtype=np.float64
    )
    indices = rng.integers(
        0,
        HELD_OUT_TRAJECTORIES,
        size=(BOOTSTRAP_REPLICATES, HELD_OUT_TRAJECTORIES),
        dtype=np.int64,
    )
    for condition in range(len(CANONICAL_NOISE_SCALES)):
        means[:, condition] = np.mean(errors[condition][indices], axis=1)
    index_digest = hashlib.sha256(
        np.ascontiguousarray(indices).tobytes(order="C")
    ).hexdigest()
    return means, index_digest


def summarize_k2_aggregate_statistics(
    errors: np.ndarray,
    bootstrap_means: np.ndarray,
) -> dict[str, object]:
    if errors.shape != (len(CANONICAL_NOISE_SCALES), HELD_OUT_TRAJECTORIES):
        raise K2AggregateError("aggregate error matrix has the wrong shape")
    if bootstrap_means.shape != (
        BOOTSTRAP_REPLICATES,
        len(CANONICAL_NOISE_SCALES),
    ):
        raise K2AggregateError("bootstrap mean matrix has the wrong shape")
    if not np.isfinite(errors).all() or not np.isfinite(bootstrap_means).all():
        raise K2AggregateError("aggregate statistics contain nonfinite values")

    point_means = errors.mean(axis=1)
    mean_ci = np.quantile(bootstrap_means, [0.025, 0.975], axis=0, method="linear")
    minimum = bootstrap_means.min(axis=1, keepdims=True)
    ties = bootstrap_means == minimum
    tie_mass = ties / ties.sum(axis=1, keepdims=True)
    optimum_frequency = tie_mass.mean(axis=0)
    observed_minimum = point_means.min()
    observed_optimum = [
        float(scale)
        for scale, value in zip(CANONICAL_NOISE_SCALES, point_means, strict=True)
        if value == observed_minimum
    ]

    primary_index = CANONICAL_NOISE_SCALES.index(PRIMARY_NOISE_SCALE)
    comparisons: list[dict[str, object]] = []
    support_checks: list[bool] = []
    refute_checks: list[bool] = []
    for comparator_scale in COMPARATOR_NOISE_SCALES:
        comparator_index = CANONICAL_NOISE_SCALES.index(comparator_scale)
        point_difference = point_means[primary_index] - point_means[comparator_index]
        bootstrap_difference = (
            bootstrap_means[:, primary_index] - bootstrap_means[:, comparator_index]
        )
        difference_ci = np.quantile(
            bootstrap_difference, [0.025, 0.975], method="linear"
        )
        if point_means[comparator_index] <= 0.0 or bool(
            np.any(bootstrap_means[:, comparator_index] <= 0.0)
        ):
            raise K2AggregateError(
                f"relative reduction is undefined against sigma={comparator_scale:g}"
            )
        point_reduction = 1.0 - (
            point_means[primary_index] / point_means[comparator_index]
        )
        bootstrap_reduction = 1.0 - (
            bootstrap_means[:, primary_index] / bootstrap_means[:, comparator_index]
        )
        reduction_ci = np.quantile(bootstrap_reduction, [0.025, 0.975], method="linear")
        statistical_superiority = bool(difference_ci[1] < 0.0)
        material_reduction = bool(reduction_ci[0] > MATERIAL_RELATIVE_REDUCTION)
        materially_negative_reduction = bool(
            reduction_ci[1] < -MATERIAL_RELATIVE_REDUCTION
        )
        refute_against_comparator = bool(
            (point_difference > 0.0 and difference_ci[0] > 0.0)
            or materially_negative_reduction
        )
        support_checks.append(statistical_superiority and material_reduction)
        refute_checks.append(refute_against_comparator)
        comparisons.append(
            {
                "comparator_noise_scale": float(comparator_scale),
                "mean_difference_primary_minus_comparator": float(point_difference),
                "mean_difference_ci95": [
                    float(difference_ci[0]),
                    float(difference_ci[1]),
                ],
                "relative_reduction": float(point_reduction),
                "relative_reduction_ci95": [
                    float(reduction_ci[0]),
                    float(reduction_ci[1]),
                ],
                "statistical_superiority": statistical_superiority,
                "material_reduction": material_reduction,
                "materially_negative_reduction": materially_negative_reduction,
                "refute_against_comparator": refute_against_comparator,
            }
        )

    support_rule_met = all(support_checks)
    refute_rule_met = any(refute_checks)
    if support_rule_met and refute_rule_met:
        raise K2AggregateError("K2 decision rules are contradictory")
    verdict = (
        "support"
        if support_rule_met
        else "refute"
        if refute_rule_met
        else "inconclusive"
    )
    return {
        "point_mean_position_error": [float(value) for value in point_means],
        "mean_position_error_ci95": [
            [float(mean_ci[0, index]), float(mean_ci[1, index])]
            for index in range(len(CANONICAL_NOISE_SCALES))
        ],
        "observed_optimum_noise_scales": observed_optimum,
        "bootstrap_optimum_frequency": [float(value) for value in optimum_frequency],
        "comparisons": comparisons,
        "support_rule_met": support_rule_met,
        "refute_rule_met": refute_rule_met,
        "verdict": verdict,
    }


def compute_k2_aggregate_statistics(
    errors: np.ndarray,
) -> tuple[np.ndarray, dict[str, object], str]:
    errors = np.asarray(errors)
    if errors.dtype != np.float64:
        raise K2AggregateError("aggregate error matrix must have dtype float64")
    bootstrap_means, index_digest = _bootstrap_means_batched(errors)
    return (
        bootstrap_means,
        summarize_k2_aggregate_statistics(errors, bootstrap_means),
        index_digest,
    )


def _aggregate_config() -> dict[str, object]:
    return {
        "source_config_sha256": CANONICAL_K2_CONFIG_SHA256,
        "noise_scales": list(CANONICAL_NOISE_SCALES),
        "primary_noise_scale": PRIMARY_NOISE_SCALE,
        "comparator_noise_scales": list(COMPARATOR_NOISE_SCALES),
        "held_out_trajectories": HELD_OUT_TRAJECTORIES,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_rng": "numpy.random.Generator",
        "bootstrap_bit_generator": "PCG64",
        "resample_size": HELD_OUT_TRAJECTORIES,
        "confidence_level": CONFIDENCE_LEVEL,
        "quantile_method": "linear",
        "tie_policy": "split one unit of mass equally among exact tied minima",
        "observed_optimum_role": "descriptive_only_not_used_in_primary_tests",
        "random500_endpoint_role": "excluded_from_aggregate",
        "multiplicity_adjustment": "none",
        "minimum_material_relative_reduction": MATERIAL_RELATIVE_REDUCTION,
        "support_rule": (
            "for both comparators: upper difference CI < 0 and "
            "lower relative-reduction CI > 0.10"
        ),
        "refute_rule": (
            "for any comparator: point difference > 0 with lower difference CI > 0, "
            "or upper relative-reduction CI < -0.10"
        ),
        "source_attempt_policy": (
            "exactly one supplied verified success per sigma; any retry selection must "
            "be predeclared and metric-independent"
        ),
        "fresh_process_invariant_status": "unverified_by_source_artifact_schema",
        "conditional_on_single_training_seed": True,
    }


def _source_records(snapshots: Sequence[K2SourceSnapshot]) -> list[dict[str, object]]:
    return [
        {
            "run_id": snapshot.run_id,
            "noise_scale": snapshot.noise_scale,
            "artifact_manifest_sha256": snapshot.artifact_manifest_sha256,
            "summary_sha256": snapshot.artifact_sha256["summary.json"],
            "evidence_sha256": snapshot.artifact_sha256["evidence.npz"],
            "checkpoint_sha256": snapshot.artifact_sha256["checkpoint.pt"],
            "final_model_state_sha256": snapshot.summary["model_state"]["final_sha256"],
        }
        for snapshot in snapshots
    ]


def _assert_runtime_aggregate_matches_source() -> None:
    """Detect ordinary stale or replaced aggregate bytecode before evidence work."""
    module = sys.modules[__name__]
    module_path = getattr(module, "__file__", None)
    if not isinstance(module_path, str):
        raise TypeError("K2 aggregate module has no source path")

    def compiled_code_map(source_path: Path) -> dict[str, CodeType]:
        source_bytes = source_path.read_bytes()
        root_code = compile(
            source_bytes,
            str(source_path),
            "exec",
            dont_inherit=True,
            optimize=sys.flags.optimize,
        )
        result: dict[str, CodeType] = {}

        def collect(code: CodeType) -> None:
            result[code.co_qualname] = code
            for constant in code.co_consts:
                if isinstance(constant, CodeType):
                    collect(constant)

        collect(root_code)
        return result

    aggregate_source_path = Path(module_path)
    local_codes = compiled_code_map(aggregate_source_path)
    if _Checks.__init__.__code__ != local_codes.get("_Checks.__init__"):
        raise K2AggregateError(
            "executing aggregate bytecode differs from source for _Checks.__init__"
        )
    local_callables = (
        _Checks.require,
        _canonical_json,
        _read_regular_bytes,
        _atomic_promote_directory_no_replace,
        _sha256_bytes,
        _harness_hashes,
        _load_json_bytes,
        load_verified_k2_source_snapshot,
        _shared_invariants,
        validate_k2_source_snapshots,
        _new_bootstrap_rng,
        _bootstrap_means_batched,
        _bootstrap_means_reference,
        summarize_k2_aggregate_statistics,
        compute_k2_aggregate_statistics,
        _aggregate_config,
        _source_records,
        _write_aggregate_body,
        execute_k2_aggregate,
        _load_aggregate_artifact_bytes,
        _verifier_protocol_from_config_bytes,
        _verifier_expected_aggregate_config,
        _verifier_load_source_snapshot,
        _verifier_shared_invariants,
        _verifier_validate_sources,
        _verifier_source_records,
        _verifier_replay_statistics,
        _verify_k2_aggregate_core,
        verify_k2_aggregate,
    )
    for callable_object in local_callables:
        expected_code = local_codes.get(callable_object.__qualname__)
        if callable_object.__code__ != expected_code:
            raise K2AggregateError(
                "executing aggregate bytecode differs from source for "
                f"{callable_object.__qualname__}"
            )

    source_directory = aggregate_source_path.parent
    k2_verify_source_path = source_directory / "k2_verify.py"
    k2_verify_codes = compiled_code_map(k2_verify_source_path)
    k2_verify_local_callables = (
        k2_verify_module._Checks.__init__,
        k2_verify_module._Checks.require,
        k2_verify_module._read_regular_bytes,
        k2_verify_module._sha256,
        k2_verify_module._array_hash,
        k2_verify_module._state_hash,
        k2_verify_module._independent_metrics,
        k2_verify_module._as_float,
        k2_verify_module._check_metric_endpoint,
        k2_verify_module.verify_k2_run,
    )
    for callable_object in k2_verify_local_callables:
        expected_code = k2_verify_codes.get(callable_object.__qualname__)
        if callable_object.__code__ != expected_code:
            raise K2AggregateError(
                "executing source-verifier bytecode differs from source for "
                f"{callable_object.__qualname__}"
            )

    imported_callables = (
        (
            load_k2_experiment_config,
            source_directory / "k2.py",
            "load_k2_experiment_config",
        ),
        (_git_provenance, source_directory / "k2_runner.py", "_git_provenance"),
        (verify_k2_run, source_directory / "k2_verify.py", "verify_k2_run"),
        (
            k2_verify_module.generate_position_trajectories,
            source_directory / "k2.py",
            "generate_position_trajectories",
        ),
        (
            k2_verify_module.load_k2_experiment_config,
            source_directory / "k2.py",
            "load_k2_experiment_config",
        ),
        (
            k2_verify_module.sample_orbital_parameters,
            source_directory / "k2.py",
            "sample_orbital_parameters",
        ),
        (
            k2_verify_module._git_provenance,
            source_directory / "k2_runner.py",
            "_git_provenance",
        ),
        (
            k2_verify_module.create_k2_model,
            source_directory / "k2_runner.py",
            "create_k2_model",
        ),
        (
            k2_verify_module.generate_k2_predictions,
            source_directory / "k2_runner.py",
            "generate_k2_predictions",
        ),
        (
            k2_verify_module.load_verified_k2_sources,
            source_directory / "k2_runner.py",
            "load_verified_k2_sources",
        ),
    )
    for callable_object, source_path, expected_qualname in imported_callables:
        expected_code = compiled_code_map(source_path).get(expected_qualname)
        if callable_object.__code__ != expected_code:
            raise K2AggregateError(
                "executing dependency bytecode differs from source for "
                f"{expected_qualname}"
            )


def _write_aggregate_body(
    *,
    snapshots: Sequence[K2SourceSnapshot],
    output_dir: Path,
    project_root: Path,
    config_bytes: bytes,
    git: dict[str, object],
) -> K2AggregateResult:
    ordered, shared = validate_k2_source_snapshots(
        snapshots,
        project_root=project_root,
    )
    source_git = shared["git"]
    if _canonical_json(source_git) != _canonical_json(git):
        raise K2AggregateError(
            "aggregate harness Git identity differs from producing source runs"
        )
    errors = np.stack(
        [snapshot.held_out_per_trajectory_error for snapshot in ordered], axis=0
    )
    held_out_ids = np.array(ordered[0].held_out_ids, copy=True)
    bootstrap_means, statistics, bootstrap_index_sha256 = (
        compute_k2_aggregate_statistics(errors)
    )

    config_path = output_dir / "config.json"
    evidence_path = output_dir / "aggregate.npz"
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "artifacts.json"
    config_path.write_bytes(config_bytes)
    np.savez(
        evidence_path,
        noise_scales=np.asarray(CANONICAL_NOISE_SCALES, dtype=np.float64),
        held_out_ids=held_out_ids,
        per_trajectory_errors=errors.T,
        bootstrap_means=bootstrap_means,
    )
    summary = {
        "schema_version": 1,
        "claim_id": "K2",
        "artifact_kind": "six_condition_paired_bootstrap_aggregate",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "supports_claim_verdict": True,
        "source_run_count": len(ordered),
        "config": _aggregate_config(),
        "source_runs": _source_records(ordered),
        "shared_invariants": shared,
        "bootstrap_index_sha256": bootstrap_index_sha256,
        "statistics": statistics,
        "provenance": {
            "git": git,
            "process_argv": list(sys.argv),
            "harness_files_sha256": _harness_hashes(project_root),
        },
        "artifacts": {
            "config": "config.json",
            "evidence": "aggregate.npz",
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    artifact_files = (config_path, evidence_path, summary_path)
    manifest = {
        "schema_version": 1,
        "files": {
            path.name: {
                "sha256": _sha256_bytes(_read_regular_bytes(path, path.name)),
                "bytes": path.stat().st_size,
            }
            for path in artifact_files
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return K2AggregateResult(
        output_dir=output_dir,
        config_path=config_path,
        summary_path=summary_path,
        evidence_path=evidence_path,
        manifest_path=manifest_path,
    )


def execute_k2_aggregate(
    *,
    run_dirs: Sequence[Path],
    output_dir: Path,
    project_root: Path = CANONICAL_PROJECT_ROOT,
) -> K2AggregateResult:
    """Transactionally build one six-run K2 aggregate from verified sources."""
    _assert_runtime_aggregate_matches_source()
    project_root = project_root.resolve()
    if project_root != CANONICAL_PROJECT_ROOT:
        raise K2AggregateError(
            f"K2 aggregate project root must be {CANONICAL_PROJECT_ROOT}"
        )
    config_path = project_root / "configs" / "k2_noise.json"
    config_bytes = _read_regular_bytes(config_path, "configs/k2_noise.json")
    if _sha256_bytes(config_bytes) != CANONICAL_K2_CONFIG_SHA256:
        raise K2AggregateError("K2 aggregate config bytes are not canonical")
    git = _git_provenance(project_root)
    if git["dirty"] is not False or git["status"] != []:
        raise K2AggregateError("K2 aggregate execution requires a clean Git state")
    if len(run_dirs) != len(CANONICAL_NOISE_SCALES):
        raise K2AggregateError("K2 aggregate requires exactly six run directories")
    output_dir = Path(os.path.abspath(output_dir))
    if output_dir.name.startswith(".") or ".partial-" in output_dir.name:
        raise K2AggregateError(
            "partial aggregate directory identities cannot be produced"
        )
    if os.path.lexists(output_dir):
        raise FileExistsError(f"refusing to overwrite K2 aggregate {output_dir}")
    snapshots = tuple(load_verified_k2_source_snapshot(path) for path in run_dirs)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    partial_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.partial-",
            dir=output_dir.parent,
        )
    )
    marker = partial_dir / AGGREGATE_INCOMPLETE_MARKER
    try:
        marker.write_text("K2 aggregate transaction incomplete\n")
        _write_aggregate_body(
            snapshots=snapshots,
            output_dir=partial_dir,
            project_root=project_root,
            config_bytes=config_bytes,
            git=git,
        )
        self_verification = _verify_k2_aggregate_core(
            partial_dir,
            source_snapshots=snapshots,
            project_root=project_root,
            allow_partial_identity=True,
        )
        if not self_verification.passed:
            detail = (
                "; ".join(self_verification.failures) or "unknown verification failure"
            )
            raise K2AggregateError(
                f"K2 aggregate pre-promotion verification failed: {detail}"
            )
        if _git_provenance(project_root) != git:
            raise K2AggregateError("K2 aggregate Git state changed during execution")
        marker.unlink()
        try:
            _atomic_promote_directory_no_replace(partial_dir, output_dir)
        except BaseException as promotion_exc:
            try:
                marker.write_text("K2 aggregate transaction incomplete\n")
            except OSError as marker_exc:
                raise BaseExceptionGroup(
                    "K2 aggregate promotion and marker restoration both failed",
                    [promotion_exc, marker_exc],
                ) from None
            raise
    except BaseException as exc:
        failure = {
            "schema_version": 1,
            "claim_id": "K2",
            "artifact_kind": "six_condition_paired_bootstrap_aggregate",
            "failed_at_utc": datetime.now(UTC).isoformat(),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "supports_claim_verdict": False,
        }
        try:
            (partial_dir / "failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        except OSError:
            pass
        raise
    return K2AggregateResult(
        output_dir=output_dir,
        config_path=output_dir / "config.json",
        summary_path=output_dir / "summary.json",
        evidence_path=output_dir / "aggregate.npz",
        manifest_path=output_dir / "artifacts.json",
    )


def _load_aggregate_artifact_bytes(
    output_dir: Path,
) -> tuple[dict[str, bytes], dict[str, Any], bytes]:
    manifest_bytes = _read_regular_bytes(
        output_dir / "artifacts.json", "artifacts.json"
    )
    manifest = _load_json_bytes(manifest_bytes, "artifacts.json")
    if (
        set(manifest) != {"schema_version", "files"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
    ):
        raise K2AggregateError("aggregate manifest schema is not exact version 1")
    expected_files = {"aggregate.npz", "config.json", "summary.json"}
    files = manifest["files"]
    if type(files) is not dict or set(files) != expected_files:
        raise K2AggregateError(
            "aggregate manifest file set is incomplete or unexpected"
        )
    artifact_bytes: dict[str, bytes] = {}
    for name in sorted(expected_files):
        metadata = files[name]
        if type(metadata) is not dict or set(metadata) != {"sha256", "bytes"}:
            raise K2AggregateError(f"aggregate metadata schema mismatch for {name}")
        content = _read_regular_bytes(output_dir / name, name)
        if (
            type(metadata["bytes"]) is not int
            or metadata["bytes"] != len(content)
            or type(metadata["sha256"]) is not str
            or metadata["sha256"] != _sha256_bytes(content)
        ):
            raise K2AggregateError(
                f"aggregate artifact does not match manifest for {name}"
            )
        artifact_bytes[name] = content
    return artifact_bytes, manifest, manifest_bytes


def _verifier_protocol_from_config_bytes(config_bytes: bytes) -> _VerifierProtocol:
    """Parse verifier semantics directly from the authenticated sealed JSON bytes."""
    digest = hashlib.sha256(config_bytes).hexdigest()
    sealed_digest = "eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26"
    if digest != sealed_digest:
        raise K2AggregateError("aggregate config artifact is not canonical")
    try:
        parsed = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise K2AggregateError(f"cannot parse sealed aggregate config: {exc}") from exc
    if type(parsed) is not dict:
        raise K2AggregateError("sealed aggregate config must be a JSON object")

    def object_value(parent: dict[str, Any], key: str, path: str) -> dict[str, Any]:
        value = parent.get(key)
        if type(value) is not dict:
            raise K2AggregateError(f"sealed config {path}.{key} must be an object")
        return value

    def integer_value(parent: dict[str, Any], key: str, path: str) -> int:
        value = parent.get(key)
        if type(value) is not int:
            raise K2AggregateError(f"sealed config {path}.{key} must be an integer")
        return value

    def number_value(parent: dict[str, Any], key: str, path: str) -> float:
        value = parent.get(key)
        if type(value) not in (int, float):
            raise K2AggregateError(f"sealed config {path}.{key} must be numeric")
        result = float(value)
        if not np.isfinite(result):
            raise K2AggregateError(f"sealed config {path}.{key} must be finite")
        return result

    common = object_value(parsed, "common", "root")
    confirmatory = object_value(parsed, "confirmatory", "root")
    uncertainty = object_value(parsed, "uncertainty", "root")
    decision = object_value(parsed, "decision_rule", "root")
    schedule = object_value(common, "lr_schedule", "common")

    raw_scales = confirmatory.get("noise_scale")
    if type(raw_scales) is not list or any(
        type(value) not in (int, float) for value in raw_scales
    ):
        raise K2AggregateError("sealed config confirmatory.noise_scale is malformed")
    noise_scales = tuple(float(value) for value in raw_scales)
    raw_comparators = decision.get("comparators")
    if type(raw_comparators) is not list or any(
        type(value) not in (int, float) for value in raw_comparators
    ):
        raise K2AggregateError("sealed config decision_rule.comparators is malformed")
    comparator_scales = tuple(float(value) for value in raw_comparators)
    primary_scale = number_value(decision, "primary_noise_scale", "decision_rule")
    training_trajectories = integer_value(
        confirmatory, "training_trajectories", "confirmatory"
    )
    held_out_trajectories = integer_value(
        confirmatory, "held_out_trajectories", "confirmatory"
    )
    num_points = integer_value(common, "num_points_per_trajectory", "common")
    conditioning_points = integer_value(common, "conditioning_points", "common")
    generated_points = integer_value(common, "generated_points", "common")
    bootstrap_replicates = integer_value(
        uncertainty, "bootstrap_replicates", "uncertainty"
    )
    bootstrap_seed = integer_value(uncertainty, "bootstrap_seed", "uncertainty")
    resample_size = integer_value(uncertainty, "resample_size", "uncertainty")
    confidence_level = number_value(uncertainty, "confidence_level", "uncertainty")
    material_reduction = number_value(
        decision, "minimum_material_relative_reduction", "decision_rule"
    )
    if (
        not noise_scales
        or primary_scale not in noise_scales
        or any(scale not in noise_scales for scale in comparator_scales)
        or held_out_trajectories <= 0
        or resample_size <= 0
        or bootstrap_replicates <= 0
        or not 0.0 < confidence_level < 1.0
        or material_reduction <= 0.0
        or conditioning_points + generated_points != num_points
    ):
        raise K2AggregateError("sealed aggregate protocol values are inconsistent")

    betas = common.get("optimizer_betas")
    if (
        type(betas) is not list
        or len(betas) != 2
        or any(type(value) not in (int, float) for value in betas)
    ):
        raise K2AggregateError("sealed config common.optimizer_betas is malformed")
    claim_id = parsed.get("claim_id")
    source_entrypoint = parsed.get("source_entrypoint")
    device = confirmatory.get("device")
    if claim_id != "K2" or type(source_entrypoint) is not str or device != "cuda":
        raise K2AggregateError("sealed aggregate protocol identity is malformed")

    common_run_config: dict[str, object] = {
        "claim_id": claim_id,
        "source_entrypoint": source_entrypoint,
        "source_config_sha256": digest,
        "is_canonical_protocol": True,
        "run_kind": "confirmatory",
        "supports_claim_verdict": False,
        "eligible_for_confirmatory_aggregate": True,
        "training_trajectories": training_trajectories,
        "held_out_trajectories": held_out_trajectories,
        "n_layer": integer_value(common, "n_layer", "common"),
        "n_head": integer_value(common, "n_head", "common"),
        "n_embd": integer_value(common, "n_embd", "common"),
        "num_points_per_trajectory": num_points,
        "dt": number_value(common, "nominal_dt_argument", "common"),
        "n_steps": integer_value(common, "n_steps", "common"),
        "batch_size": integer_value(common, "batch_size", "common"),
        "seed": integer_value(common, "seed", "common"),
        "optimizer_beta1": float(betas[0]),
        "optimizer_beta2": float(betas[1]),
        "optimizer_epsilon": number_value(common, "optimizer_epsilon", "common"),
        "weight_decay": number_value(common, "weight_decay", "common"),
        "initial_lr": number_value(schedule, "initial_lr", "common.lr_schedule"),
        "lr_multiplier": number_value(schedule, "multiply_by", "common.lr_schedule"),
        "lr_drop_step": integer_value(schedule, "at_step", "common.lr_schedule"),
        "evaluation_frequency_steps": integer_value(
            common, "released_evaluation_frequency_steps", "common"
        ),
        "conditioning_points": conditioning_points,
        "generated_points": generated_points,
        "device": device,
    }
    expected_run_configs: dict[float, dict[str, object]] = {}
    for scale in noise_scales:
        run_config = dict(common_run_config)
        run_config["noise_scale"] = scale
        expected_run_configs[scale] = run_config

    return _VerifierProtocol(
        config_sha256=digest,
        raw_config=parsed,
        noise_scales=noise_scales,
        primary_noise_scale=primary_scale,
        comparator_noise_scales=comparator_scales,
        training_trajectories=training_trajectories,
        held_out_trajectories=held_out_trajectories,
        num_points_per_trajectory=num_points,
        conditioning_points=conditioning_points,
        generated_points=generated_points,
        bootstrap_replicates=bootstrap_replicates,
        bootstrap_seed=bootstrap_seed,
        resample_size=resample_size,
        confidence_level=confidence_level,
        material_relative_reduction=material_reduction,
        expected_run_configs=expected_run_configs,
    )


def _verifier_expected_aggregate_config(
    protocol: _VerifierProtocol,
) -> dict[str, object]:
    """Construct expected aggregate metadata without calling the producer builder."""
    return {
        "source_config_sha256": protocol.config_sha256,
        "noise_scales": list(protocol.noise_scales),
        "primary_noise_scale": protocol.primary_noise_scale,
        "comparator_noise_scales": list(protocol.comparator_noise_scales),
        "held_out_trajectories": protocol.held_out_trajectories,
        "bootstrap_replicates": protocol.bootstrap_replicates,
        "bootstrap_seed": protocol.bootstrap_seed,
        "bootstrap_rng": "numpy.random.Generator",
        "bootstrap_bit_generator": "PCG64",
        "resample_size": protocol.resample_size,
        "confidence_level": protocol.confidence_level,
        "quantile_method": "linear",
        "tie_policy": "split one unit of mass equally among exact tied minima",
        "observed_optimum_role": "descriptive_only_not_used_in_primary_tests",
        "random500_endpoint_role": "excluded_from_aggregate",
        "multiplicity_adjustment": "none",
        "minimum_material_relative_reduction": protocol.material_relative_reduction,
        "support_rule": (
            "for both comparators: upper difference CI < 0 and "
            "lower relative-reduction CI > 0.10"
        ),
        "refute_rule": (
            "for any comparator: point difference > 0 with lower difference CI > 0, "
            "or upper relative-reduction CI < -0.10"
        ),
        "source_attempt_policy": (
            "exactly one supplied verified success per sigma; any retry selection must "
            "be predeclared and metric-independent"
        ),
        "fresh_process_invariant_status": "unverified_by_source_artifact_schema",
        "conditional_on_single_training_seed": True,
    }


def _verifier_load_source_snapshot(
    output_dir: Path,
    protocol: _VerifierProtocol,
) -> K2SourceSnapshot:
    """Independently admit, snapshot, and recompute one source bundle."""
    output_dir = Path(os.path.abspath(output_dir))
    report = verify_k2_run(output_dir)
    if not report.passed:
        detail = "; ".join(report.failures) or "unknown verification failure"
        raise K2AggregateError(f"source run {output_dir.name} did not verify: {detail}")

    directory_stat = output_dir.lstat()
    if stat.S_ISLNK(directory_stat.st_mode) or not stat.S_ISDIR(directory_stat.st_mode):
        raise K2AggregateError(
            "K2 source output must be a regular non-symlink directory"
        )
    expected_entries = {
        "artifacts.json",
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    }
    if {entry.name for entry in output_dir.iterdir()} != expected_entries:
        raise K2AggregateError(
            f"source run {output_dir.name} entries are incomplete or unexpected"
        )

    manifest_bytes = _read_regular_bytes(
        output_dir / "artifacts.json", "artifacts.json"
    )
    manifest = _load_json_bytes(manifest_bytes, "artifacts.json")
    if (
        set(manifest) != {"schema_version", "files"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
    ):
        raise K2AggregateError("source artifact manifest schema is not exact version 1")
    expected_files = {
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    }
    files = manifest["files"]
    if type(files) is not dict or set(files) != expected_files:
        raise K2AggregateError("source artifact manifest file set is not exact")

    artifact_bytes: dict[str, bytes] = {}
    artifact_sha256: dict[str, str] = {}
    for name in sorted(expected_files):
        metadata = files[name]
        if type(metadata) is not dict or set(metadata) != {"sha256", "bytes"}:
            raise K2AggregateError(
                f"source artifact metadata schema mismatch for {name}"
            )
        content = _read_regular_bytes(output_dir / name, name)
        digest = hashlib.sha256(content).hexdigest()
        if (
            type(metadata["bytes"]) is not int
            or metadata["bytes"] != len(content)
            or type(metadata["sha256"]) is not str
            or metadata["sha256"] != digest
        ):
            raise K2AggregateError(
                f"source artifact bytes do not match manifest for {name}"
            )
        artifact_bytes[name] = content
        artifact_sha256[name] = digest

    summary = _load_json_bytes(artifact_bytes["summary.json"], "summary.json")
    if summary.get("run_kind") != "confirmatory":
        raise K2AggregateError(f"source run {output_dir.name} is not confirmatory")
    if summary.get("eligible_for_confirmatory_aggregate") is not True:
        raise K2AggregateError(
            f"source run {output_dir.name} is not aggregate-eligible"
        )
    if summary.get("supports_claim_verdict") is not False:
        raise K2AggregateError(
            f"source run {output_dir.name} claims an individual verdict"
        )
    source_config = summary.get("config")
    if type(source_config) is not dict:
        raise K2AggregateError(f"source run {output_dir.name} config is malformed")
    noise_scale = source_config.get("noise_scale")
    if type(noise_scale) is not float or noise_scale not in protocol.noise_scales:
        raise K2AggregateError(
            f"source run {output_dir.name} noise scale is not a sealed float"
        )
    expected_config = protocol.expected_run_configs[noise_scale]
    if json.dumps(source_config, sort_keys=True, separators=(",", ":")) != json.dumps(
        expected_config, sort_keys=True, separators=(",", ":")
    ):
        raise K2AggregateError(
            f"source run {output_dir.name} config is not the sealed sigma={noise_scale:g} run"
        )

    with np.load(
        io.BytesIO(artifact_bytes["evidence.npz"]), allow_pickle=False
    ) as archive:
        required = {
            "held_out_ids",
            "held_out_trajectories",
            "held_out_generated",
            "held_out_per_trajectory_error",
        }
        if not required.issubset(archive.files):
            raise K2AggregateError(
                f"source run {output_dir.name} lacks aggregate evidence"
            )
        held_out_ids = np.array(archive["held_out_ids"], copy=True)
        truth = np.array(archive["held_out_trajectories"], copy=True)
        generated = np.array(archive["held_out_generated"], copy=True)
        saved_errors = np.array(archive["held_out_per_trajectory_error"], copy=True)
    expected_ids = np.arange(
        protocol.training_trajectories,
        protocol.training_trajectories + protocol.held_out_trajectories,
        dtype=np.int64,
    )
    if held_out_ids.dtype != np.int64 or not np.array_equal(held_out_ids, expected_ids):
        raise K2AggregateError(
            f"source run {output_dir.name} held-out IDs are not canonical"
        )
    expected_shape = (
        protocol.held_out_trajectories,
        protocol.num_points_per_trajectory,
        2,
    )
    if truth.shape != expected_shape or generated.shape != expected_shape:
        raise K2AggregateError(
            f"source run {output_dir.name} generated/truth arrays are malformed"
        )
    if not np.isfinite(truth).all() or not np.isfinite(generated).all():
        raise K2AggregateError(
            f"source run {output_dir.name} generated/truth arrays are nonfinite"
        )
    truth_suffix = np.asarray(truth, dtype=np.float64)[
        :, protocol.conditioning_points :
    ]
    generated_suffix = np.asarray(generated, dtype=np.float64)[
        :, protocol.conditioning_points :
    ]
    errors = np.linalg.norm(generated_suffix - truth_suffix, axis=2).mean(axis=1)
    if saved_errors.dtype != np.float64 or saved_errors.shape != (
        protocol.held_out_trajectories,
    ):
        raise K2AggregateError(
            f"source run {output_dir.name} saved error vector is malformed"
        )
    if not np.array_equal(saved_errors, errors):
        raise K2AggregateError(
            f"source run {output_dir.name} error vector does not recompute"
        )
    if not np.isfinite(errors).all() or bool(np.any(errors < 0.0)):
        raise K2AggregateError(
            f"source run {output_dir.name} error vector is ineligible"
        )

    final_report = verify_k2_run(output_dir)
    if not final_report.passed:
        detail = "; ".join(final_report.failures) or "unknown verification failure"
        raise K2AggregateError(
            f"source run {output_dir.name} changed during aggregate snapshot: {detail}"
        )
    if (
        _read_regular_bytes(output_dir / "artifacts.json", "artifacts.json")
        != manifest_bytes
    ):
        raise K2AggregateError(
            f"source run {output_dir.name} manifest changed during aggregate snapshot"
        )
    for name, expected_digest in artifact_sha256.items():
        final_content = _read_regular_bytes(output_dir / name, name)
        if hashlib.sha256(final_content).hexdigest() != expected_digest:
            raise K2AggregateError(
                f"source run {output_dir.name} artifact changed during snapshot: {name}"
            )

    return K2SourceSnapshot(
        output_dir=output_dir,
        run_id=output_dir.name,
        noise_scale=noise_scale,
        summary=summary,
        artifact_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        artifact_sha256=artifact_sha256,
        held_out_ids=held_out_ids,
        held_out_per_trajectory_error=errors,
    )


def _verifier_shared_invariants(snapshot: K2SourceSnapshot) -> dict[str, object]:
    """Reconstruct shared identities without calling the producer helper."""
    summary = snapshot.summary
    provenance = summary["provenance"]
    data_manifest = summary["data_manifest"]
    return {
        "source_config_sha256": provenance["source_config_sha256"],
        "source_commit": provenance["source_commit"],
        "upstream_manifest_sha256": provenance["upstream_manifest_sha256"],
        "git": provenance["git"],
        "harness_files_sha256": provenance["harness_files_sha256"],
        "pinned_source_sha256": provenance["pinned_source_sha256"],
        "data_manifest": data_manifest,
        "orbital_parameters_sha256": data_manifest["orbital_parameters"]["sha256"],
        "all_trajectories_sha256": data_manifest["all_trajectories"]["sha256"],
        "train_ids_sha256": data_manifest["train_ids"]["sha256"],
        "held_out_ids_sha256": data_manifest["held_out_ids"]["sha256"],
        "initial_model_state_sha256": summary["model_state"]["initial_sha256"],
    }


def _verifier_validate_sources(
    snapshots: Sequence[K2SourceSnapshot],
    protocol: _VerifierProtocol,
) -> tuple[tuple[K2SourceSnapshot, ...], dict[str, object]]:
    """Independently enforce the six-source grid and shared identities."""
    if len(snapshots) != len(protocol.noise_scales):
        raise K2AggregateError("K2 aggregate requires exactly six source runs")
    if len({snapshot.run_id for snapshot in snapshots}) != len(snapshots):
        raise K2AggregateError("K2 aggregate source run identities must be unique")
    by_sigma: dict[float, K2SourceSnapshot] = {}
    for snapshot in snapshots:
        if type(snapshot.noise_scale) is not float:
            raise K2AggregateError("source noise scales must be exact floats")
        if snapshot.noise_scale not in protocol.noise_scales:
            raise K2AggregateError(
                f"source noise scale {snapshot.noise_scale!r} is outside the sealed grid"
            )
        if snapshot.noise_scale in by_sigma:
            raise K2AggregateError(
                f"duplicate source for noise scale {snapshot.noise_scale:g}"
            )
        by_sigma[snapshot.noise_scale] = snapshot
    if set(by_sigma) != set(protocol.noise_scales):
        raise K2AggregateError("K2 aggregate source grid is incomplete")
    ordered = tuple(by_sigma[scale] for scale in protocol.noise_scales)
    expected_ids = np.arange(
        protocol.training_trajectories,
        protocol.training_trajectories + protocol.held_out_trajectories,
        dtype=np.int64,
    )
    for scale, snapshot in zip(protocol.noise_scales, ordered, strict=True):
        expected_config = protocol.expected_run_configs[scale]
        if json.dumps(
            snapshot.summary.get("config"), sort_keys=True, separators=(",", ":")
        ) != json.dumps(expected_config, sort_keys=True, separators=(",", ":")):
            raise K2AggregateError(
                f"source run {snapshot.run_id} config is not the sealed sigma={scale:g} run"
            )
        if snapshot.summary.get("run_kind") != "confirmatory":
            raise K2AggregateError(f"source run {snapshot.run_id} is not confirmatory")
        if snapshot.summary.get("eligible_for_confirmatory_aggregate") is not True:
            raise K2AggregateError(
                f"source run {snapshot.run_id} is not aggregate-eligible"
            )
        if snapshot.summary.get("supports_claim_verdict") is not False:
            raise K2AggregateError(f"source run {snapshot.run_id} claims a verdict")
        if not np.array_equal(snapshot.held_out_ids, expected_ids):
            raise K2AggregateError(
                f"source run {snapshot.run_id} held-out identities are not canonical"
            )
        errors = snapshot.held_out_per_trajectory_error
        if errors.dtype != np.float64 or errors.shape != (
            protocol.held_out_trajectories,
        ):
            raise K2AggregateError(f"source run {snapshot.run_id} errors are malformed")
        if not np.isfinite(errors).all() or bool(np.any(errors < 0.0)):
            raise K2AggregateError(
                f"source run {snapshot.run_id} errors are ineligible"
            )

    shared = _verifier_shared_invariants(ordered[0])
    if shared["source_config_sha256"] != protocol.config_sha256:
        raise K2AggregateError("source config digest is not canonical")
    git = shared["git"]
    if (
        type(git) is not dict
        or git.get("dirty") is not False
        or git.get("status") != []
    ):
        raise K2AggregateError("aggregate sources must come from one clean Git state")
    first_shared_json = json.dumps(shared, sort_keys=True, separators=(",", ":"))
    for snapshot in ordered[1:]:
        candidate_shared = _verifier_shared_invariants(snapshot)
        if (
            json.dumps(candidate_shared, sort_keys=True, separators=(",", ":"))
            != first_shared_json
        ):
            raise K2AggregateError(
                f"source run {snapshot.run_id} differs on a required shared identity"
            )
        if not np.array_equal(snapshot.held_out_ids, ordered[0].held_out_ids):
            raise K2AggregateError(
                f"source run {snapshot.run_id} held-out identity order differs"
            )
    return ordered, shared


def _verifier_source_records(
    snapshots: Sequence[K2SourceSnapshot],
) -> list[dict[str, object]]:
    """Reconstruct source-record claims without calling the producer helper."""
    records: list[dict[str, object]] = []
    for snapshot in snapshots:
        records.append(
            {
                "run_id": snapshot.run_id,
                "noise_scale": snapshot.noise_scale,
                "artifact_manifest_sha256": snapshot.artifact_manifest_sha256,
                "summary_sha256": snapshot.artifact_sha256["summary.json"],
                "evidence_sha256": snapshot.artifact_sha256["evidence.npz"],
                "checkpoint_sha256": snapshot.artifact_sha256["checkpoint.pt"],
                "final_model_state_sha256": snapshot.summary["model_state"][
                    "final_sha256"
                ],
            }
        )
    return records


def _verifier_replay_statistics(
    errors: np.ndarray,
    protocol: _VerifierProtocol,
) -> tuple[np.ndarray, str, dict[str, object]]:
    """Replay paired bootstrap and claim semantics independently of producer helpers."""
    expected_shape = (len(protocol.noise_scales), protocol.held_out_trajectories)
    if errors.dtype != np.float64 or errors.shape != expected_shape:
        raise K2AggregateError("verifier aggregate error matrix is malformed")
    if not np.isfinite(errors).all() or bool(np.any(errors < 0.0)):
        raise K2AggregateError("verifier aggregate error matrix is ineligible")
    rng = np.random.Generator(np.random.PCG64(protocol.bootstrap_seed))
    indices = rng.integers(
        0,
        protocol.held_out_trajectories,
        size=(protocol.bootstrap_replicates, protocol.resample_size),
        dtype=np.int64,
    )
    bootstrap_means = np.empty(
        (protocol.bootstrap_replicates, len(protocol.noise_scales)),
        dtype=np.float64,
    )
    for condition in range(len(protocol.noise_scales)):
        bootstrap_means[:, condition] = errors[condition][indices].mean(axis=1)
    index_sha256 = hashlib.sha256(
        np.ascontiguousarray(indices).tobytes(order="C")
    ).hexdigest()

    point_means = errors.mean(axis=1)
    mean_ci = np.quantile(bootstrap_means, [0.025, 0.975], axis=0, method="linear")
    minimum = bootstrap_means.min(axis=1, keepdims=True)
    ties = bootstrap_means == minimum
    optimum_frequency = (ties / ties.sum(axis=1, keepdims=True)).mean(axis=0)
    observed_minimum = point_means.min()
    observed_optimum = [
        float(scale)
        for scale, value in zip(protocol.noise_scales, point_means, strict=True)
        if value == observed_minimum
    ]

    primary_index = protocol.noise_scales.index(protocol.primary_noise_scale)
    comparisons: list[dict[str, object]] = []
    support_checks: list[bool] = []
    refute_checks: list[bool] = []
    for comparator_scale in protocol.comparator_noise_scales:
        comparator_index = protocol.noise_scales.index(comparator_scale)
        point_difference = point_means[primary_index] - point_means[comparator_index]
        bootstrap_difference = (
            bootstrap_means[:, primary_index] - bootstrap_means[:, comparator_index]
        )
        difference_ci = np.quantile(
            bootstrap_difference, [0.025, 0.975], method="linear"
        )
        if point_means[comparator_index] <= 0.0 or bool(
            np.any(bootstrap_means[:, comparator_index] <= 0.0)
        ):
            raise K2AggregateError(
                f"relative reduction is undefined against sigma={comparator_scale:g}"
            )
        point_reduction = 1.0 - (
            point_means[primary_index] / point_means[comparator_index]
        )
        bootstrap_reduction = 1.0 - (
            bootstrap_means[:, primary_index] / bootstrap_means[:, comparator_index]
        )
        reduction_ci = np.quantile(bootstrap_reduction, [0.025, 0.975], method="linear")
        statistical_superiority = bool(difference_ci[1] < 0.0)
        material_reduction = bool(
            reduction_ci[0] > protocol.material_relative_reduction
        )
        materially_negative_reduction = bool(
            reduction_ci[1] < -protocol.material_relative_reduction
        )
        refute_against_comparator = bool(
            (point_difference > 0.0 and difference_ci[0] > 0.0)
            or materially_negative_reduction
        )
        support_checks.append(statistical_superiority and material_reduction)
        refute_checks.append(refute_against_comparator)
        comparisons.append(
            {
                "comparator_noise_scale": float(comparator_scale),
                "mean_difference_primary_minus_comparator": float(point_difference),
                "mean_difference_ci95": [
                    float(difference_ci[0]),
                    float(difference_ci[1]),
                ],
                "relative_reduction": float(point_reduction),
                "relative_reduction_ci95": [
                    float(reduction_ci[0]),
                    float(reduction_ci[1]),
                ],
                "statistical_superiority": statistical_superiority,
                "material_reduction": material_reduction,
                "materially_negative_reduction": materially_negative_reduction,
                "refute_against_comparator": refute_against_comparator,
            }
        )
    support_rule_met = all(support_checks)
    refute_rule_met = any(refute_checks)
    if support_rule_met and refute_rule_met:
        raise K2AggregateError("verifier K2 decision rules are contradictory")
    verdict = (
        "support"
        if support_rule_met
        else "refute"
        if refute_rule_met
        else "inconclusive"
    )
    statistics: dict[str, object] = {
        "point_mean_position_error": [float(value) for value in point_means],
        "mean_position_error_ci95": [
            [float(mean_ci[0, index]), float(mean_ci[1, index])]
            for index in range(len(protocol.noise_scales))
        ],
        "observed_optimum_noise_scales": observed_optimum,
        "bootstrap_optimum_frequency": [float(value) for value in optimum_frequency],
        "comparisons": comparisons,
        "support_rule_met": support_rule_met,
        "refute_rule_met": refute_rule_met,
        "verdict": verdict,
    }
    return bootstrap_means, index_sha256, statistics


def _verify_k2_aggregate_core(
    output_dir: Path,
    *,
    run_dirs: Sequence[Path] | None = None,
    source_snapshots: Sequence[K2SourceSnapshot] | None = None,
    project_root: Path = CANONICAL_PROJECT_ROOT,
    allow_partial_identity: bool = False,
) -> K2AggregateVerificationReport:
    """Replay a final aggregate or a producer's still-marked hidden partial."""
    try:
        _assert_runtime_aggregate_matches_source()
    except Exception as exc:
        return K2AggregateVerificationReport(
            passed=False,
            checks_passed=0,
            checks_failed=1,
            failures=(str(exc),),
        )
    checks = _Checks()
    try:
        supplied_output_dir = output_dir
        output_dir = Path(os.path.abspath(output_dir))
        if not allow_partial_identity and (
            supplied_output_dir.name.startswith(".")
            or ".partial-" in supplied_output_dir.name
        ):
            raise K2AggregateError(
                "partial aggregate directory identities are not verifiable"
            )
        directory_stat = output_dir.lstat()
        if stat.S_ISLNK(directory_stat.st_mode) or not stat.S_ISDIR(
            directory_stat.st_mode
        ):
            raise K2AggregateError(
                "aggregate output must be a regular non-symlink directory"
            )
        entries = {entry.name for entry in output_dir.iterdir()}
        expected_entries = {
            "aggregate.npz",
            "artifacts.json",
            "config.json",
            "summary.json",
        }
        if allow_partial_identity:
            expected_entries.add(AGGREGATE_INCOMPLETE_MARKER)
        if entries != expected_entries:
            raise K2AggregateError(
                "aggregate output entries are incomplete or unexpected"
            )
        marker_bytes: bytes | None = None
        if allow_partial_identity:
            marker_bytes = _read_regular_bytes(
                output_dir / AGGREGATE_INCOMPLETE_MARKER,
                AGGREGATE_INCOMPLETE_MARKER,
            )
            if marker_bytes != b"K2 aggregate transaction incomplete\n":
                raise K2AggregateError("aggregate incomplete marker is malformed")
        artifact_bytes, _, manifest_bytes = _load_aggregate_artifact_bytes(output_dir)
        config_bytes = artifact_bytes["config.json"]
        protocol = _verifier_protocol_from_config_bytes(config_bytes)
        checks.require(
            protocol.config_sha256
            == "eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26",
            "aggregate config artifact is not canonical",
        )
        summary = _load_json_bytes(artifact_bytes["summary.json"], "summary.json")
        expected_summary_keys = {
            "schema_version",
            "claim_id",
            "artifact_kind",
            "created_at_utc",
            "supports_claim_verdict",
            "source_run_count",
            "config",
            "source_runs",
            "shared_invariants",
            "bootstrap_index_sha256",
            "statistics",
            "provenance",
            "artifacts",
        }
        if set(summary) != expected_summary_keys:
            raise K2AggregateError(
                "aggregate summary schema is incomplete or unexpected"
            )
        if type(summary["schema_version"]) is not int or summary["schema_version"] != 1:
            raise K2AggregateError("aggregate schema_version must be exact integer 1")
        if summary["claim_id"] != "K2":
            raise K2AggregateError("aggregate claim_id is not K2")
        if summary["artifact_kind"] != "six_condition_paired_bootstrap_aggregate":
            raise K2AggregateError("aggregate artifact kind is not canonical")
        if type(summary["created_at_utc"]) is not str or not summary["created_at_utc"]:
            raise K2AggregateError("aggregate creation timestamp is malformed")
        if summary["supports_claim_verdict"] is not True:
            raise K2AggregateError(
                "aggregate does not explicitly support claim verdicts"
            )
        if type(summary["source_run_count"]) is not int or summary[
            "source_run_count"
        ] != len(protocol.noise_scales):
            raise K2AggregateError("aggregate source_run_count is not exact integer 6")
        expected_aggregate_config = _verifier_expected_aggregate_config(protocol)
        if json.dumps(
            summary["config"], sort_keys=True, separators=(",", ":")
        ) != json.dumps(
            expected_aggregate_config, sort_keys=True, separators=(",", ":")
        ):
            raise K2AggregateError("aggregate config summary is not canonical")
        if summary["artifacts"] != {
            "config": "config.json",
            "evidence": "aggregate.npz",
        }:
            raise K2AggregateError("aggregate artifact path map is not exact")

        with np.load(
            io.BytesIO(artifact_bytes["aggregate.npz"]), allow_pickle=False
        ) as archive:
            expected_arrays = {
                "noise_scales",
                "held_out_ids",
                "per_trajectory_errors",
                "bootstrap_means",
            }
            if set(archive.files) != expected_arrays:
                raise K2AggregateError(
                    "aggregate evidence members are incomplete or unexpected"
                )
            arrays = {
                name: np.array(archive[name], copy=True) for name in archive.files
            }
        expected_array_specs = {
            "noise_scales": (
                np.dtype("float64"),
                (len(protocol.noise_scales),),
            ),
            "held_out_ids": (
                np.dtype("int64"),
                (protocol.held_out_trajectories,),
            ),
            "per_trajectory_errors": (
                np.dtype("float64"),
                (protocol.held_out_trajectories, len(protocol.noise_scales)),
            ),
            "bootstrap_means": (
                np.dtype("float64"),
                (protocol.bootstrap_replicates, len(protocol.noise_scales)),
            ),
        }
        for name, (dtype, shape) in expected_array_specs.items():
            checks.require(
                arrays[name].dtype == dtype, f"aggregate {name} dtype mismatch"
            )
            checks.require(
                arrays[name].shape == shape, f"aggregate {name} shape mismatch"
            )
            checks.require(
                bool(np.isfinite(arrays[name]).all()),
                f"aggregate {name} contains nonfinite values",
            )
        checks.require(
            np.array_equal(
                arrays["noise_scales"],
                np.asarray(protocol.noise_scales, dtype=np.float64),
            ),
            "aggregate noise-scale order is not canonical",
        )

        if source_snapshots is None:
            if run_dirs is None:
                raise K2AggregateError("aggregate verification requires source runs")
            snapshots = tuple(
                _verifier_load_source_snapshot(path, protocol) for path in run_dirs
            )
        else:
            if run_dirs is not None:
                raise K2AggregateError(
                    "aggregate verification received duplicate source inputs"
                )
            snapshots = tuple(source_snapshots)
        ordered, shared = _verifier_validate_sources(snapshots, protocol)
        expected_errors = np.stack(
            [snapshot.held_out_per_trajectory_error for snapshot in ordered], axis=0
        )
        checks.require(
            np.array_equal(arrays["held_out_ids"], ordered[0].held_out_ids),
            "aggregate held-out identities differ from verified sources",
        )
        checks.require(
            np.array_equal(arrays["per_trajectory_errors"], expected_errors.T),
            "aggregate per-trajectory errors differ from verified sources",
        )
        reference_bootstrap, reference_index_sha256, expected_statistics = (
            _verifier_replay_statistics(expected_errors, protocol)
        )
        checks.require(
            np.array_equal(arrays["bootstrap_means"], reference_bootstrap),
            "aggregate bootstrap means do not replay exactly",
        )
        checks.require(
            summary["bootstrap_index_sha256"] == reference_index_sha256,
            "aggregate bootstrap index digest does not replay exactly",
        )
        checks.require(
            json.dumps(summary["statistics"], sort_keys=True, separators=(",", ":"))
            == json.dumps(expected_statistics, sort_keys=True, separators=(",", ":")),
            "aggregate statistics or verdict do not recompute",
        )
        checks.require(
            json.dumps(summary["source_runs"], sort_keys=True, separators=(",", ":"))
            == json.dumps(
                _verifier_source_records(ordered),
                sort_keys=True,
                separators=(",", ":"),
            ),
            "aggregate source records differ from verified source artifacts",
        )
        checks.require(
            json.dumps(
                summary["shared_invariants"], sort_keys=True, separators=(",", ":")
            )
            == json.dumps(shared, sort_keys=True, separators=(",", ":")),
            "aggregate shared invariants differ from verified sources",
        )

        project_root = project_root.resolve()
        current_git = _git_provenance(project_root)
        provenance = summary["provenance"]
        if type(provenance) is not dict or set(provenance) != {
            "git",
            "process_argv",
            "harness_files_sha256",
        }:
            raise K2AggregateError(
                "aggregate provenance schema is incomplete or unexpected"
            )
        if type(provenance["process_argv"]) is not list or not all(
            type(argument) is str for argument in provenance["process_argv"]
        ):
            raise K2AggregateError("aggregate process_argv must be a string array")
        checks.require(
            _canonical_json(current_git) == _canonical_json(provenance["git"]),
            "current Git state differs from aggregate producer",
        )
        checks.require(
            current_git.get("dirty") is False and current_git.get("status") == [],
            "aggregate verification requires a clean Git state",
        )
        checks.require(
            _canonical_json(current_git) == _canonical_json(shared["git"]),
            "aggregate Git identity differs from source-run Git identity",
        )
        checks.require(
            provenance["harness_files_sha256"] == _harness_hashes(project_root),
            "aggregate harness bytes differ from producer provenance",
        )
        final_directory_stat = output_dir.lstat()
        checks.require(
            not stat.S_ISLNK(final_directory_stat.st_mode)
            and stat.S_ISDIR(final_directory_stat.st_mode)
            and (final_directory_stat.st_dev, final_directory_stat.st_ino)
            == (directory_stat.st_dev, directory_stat.st_ino),
            "aggregate directory identity changed during verification",
        )
        checks.require(
            {entry.name for entry in output_dir.iterdir()} == expected_entries,
            "aggregate output entries changed during verification",
        )
        checks.require(
            _read_regular_bytes(output_dir / "artifacts.json", "artifacts.json")
            == manifest_bytes,
            "aggregate manifest changed during verification",
        )
        for name, expected_content in artifact_bytes.items():
            checks.require(
                _read_regular_bytes(output_dir / name, name) == expected_content,
                f"aggregate artifact changed during verification: {name}",
            )
        if marker_bytes is not None:
            checks.require(
                _read_regular_bytes(
                    output_dir / AGGREGATE_INCOMPLETE_MARKER,
                    AGGREGATE_INCOMPLETE_MARKER,
                )
                == marker_bytes,
                "aggregate incomplete marker changed during verification",
            )
    except (
        K2AggregateError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        AttributeError,
        EOFError,
        BadZipFile,
    ) as exc:
        checks.failures.append(str(exc))
    return K2AggregateVerificationReport(
        passed=not checks.failures,
        checks_passed=checks.passed,
        checks_failed=len(checks.failures),
        failures=tuple(checks.failures),
    )


def verify_k2_aggregate(
    output_dir: Path,
    *,
    run_dirs: Sequence[Path],
    project_root: Path = CANONICAL_PROJECT_ROOT,
) -> K2AggregateVerificationReport:
    """Independently replay one promoted six-condition paired-bootstrap aggregate."""
    return _verify_k2_aggregate_core(
        output_dir,
        run_dirs=run_dirs,
        project_root=project_root,
    )
