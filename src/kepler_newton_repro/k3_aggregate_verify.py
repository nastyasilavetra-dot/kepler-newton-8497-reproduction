"""Independent verification of sealed K3 aggregate payloads.

The caller owns source-bundle authentication.  This module treats the supplied
snapshot objects as the only source authority and deliberately does not import
the K3 aggregate producer or any of its reduction/decision helpers.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from types import BuiltinMethodType, CodeType, FunctionType, MethodType
from typing import Any, NamedTuple, cast

import kepler_newton_repro.k3_contract as k3_contract_module
from kepler_newton_repro.k3_contract import (
    CANONICAL_ABSENCE_THRESHOLD,
    CANONICAL_ATTENTION_ALPHA,
    CANONICAL_BASE_BATCH_SIZE,
    CANONICAL_BIAS,
    CANONICAL_BLOCK_SIZES,
    CANONICAL_CONFIG_SHA256,
    CANONICAL_CROSSOVER_GAP_THRESHOLD,
    CANONICAL_DROPOUT,
    CANONICAL_HIGH_THRESHOLD,
    CANONICAL_INPUT_DIM,
    CANONICAL_KEPLERIAN_ENDPOINT,
    CANONICAL_LEARNING_RATE,
    CANONICAL_LOSS_MASK,
    CANONICAL_LR_DROP_STEP,
    CANONICAL_LR_MULTIPLIER,
    CANONICAL_N_EMBD,
    CANONICAL_N_HEAD,
    CANONICAL_N_LAYER,
    CANONICAL_NEWTONIAN_ENDPOINT,
    CANONICAL_NOISE_SCALE,
    CANONICAL_NUM_POINTS_PER_TRAJECTORY,
    CANONICAL_NUM_TRAJECTORIES,
    CANONICAL_N_STEPS,
    CANONICAL_OPTIMIZER,
    CANONICAL_OPTIMIZER_BETAS,
    CANONICAL_OPTIMIZER_EPSILON,
    CANONICAL_PROBE_FREQUENCY,
    CANONICAL_SEED,
    CANONICAL_WEIGHT_DECAY,
    K3RunConfig,
    canonical_k3_run_config_sha256,
)


def _runtime_authority_equal(left: object, right: object) -> bool:
    """Compare captured runtime authorities without invoking mutable equality hooks."""
    if type(left) is not type(right):
        return False
    if isinstance(left, MethodType):
        right_method = cast(MethodType, right)
        return (
            left.__self__ is right_method.__self__
            and left.__func__ is right_method.__func__
        )
    if isinstance(left, BuiltinMethodType):
        right_method = cast(BuiltinMethodType, right)
        return (
            left.__self__ is right_method.__self__
            and left.__name__ == right_method.__name__
            and left.__qualname__ == right_method.__qualname__
        )
    if isinstance(left, (str, bytes, int, float, bool, type(None))):
        return left == right
    if isinstance(left, tuple):
        return left == right
    if isinstance(left, (set, frozenset)):
        return left == right
    return left is right


def _capture_external_runtime_authorities() -> tuple[
    tuple[str, object, tuple[str, ...], object], ...
]:
    """Snapshot every referenced external root and attribute chain."""
    roots: dict[str, object] = {
        "BuiltinMethodType": BuiltinMethodType,
        "CodeType": CodeType,
        "FunctionType": FunctionType,
        "K3RunConfig": K3RunConfig,
        "Mapping": Mapping,
        "MethodType": MethodType,
        "NamedTuple": NamedTuple,
        "Path": Path,
        "Sequence": Sequence,
        "ast": ast,
        "canonical_k3_run_config_sha256": canonical_k3_run_config_sha256,
        "cast": cast,
        "dataclass": dataclass,
        "hashlib": hashlib,
        "json": json,
        "k3_contract_module": k3_contract_module,
        "math": math,
        "os": os,
        "re": re,
        "stat": stat,
        "sys": sys,
    }
    source_path = Path(sys._getframe().f_code.co_filename).resolve()
    source_tree = ast.parse(source_path.read_bytes(), filename=str(source_path))
    chains: set[tuple[str, tuple[str, ...]]] = set()

    def attribute_chain(node: ast.AST) -> tuple[str, tuple[str, ...]] | None:
        attributes: list[str] = []
        while isinstance(node, ast.Attribute):
            attributes.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in roots:
            return None
        return node.id, tuple(reversed(attributes))

    for node in ast.walk(source_tree):
        if isinstance(node, ast.Name) and node.id in roots:
            chains.add((node.id, ()))
        elif isinstance(node, ast.Attribute):
            chain = attribute_chain(node)
            if chain is not None:
                chains.add(chain)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id in roots
            and isinstance(node.args[1], ast.Constant)
            and type(node.args[1].value) is str
        ):
            chains.add((node.args[0].id, (node.args[1].value,)))

    captured: list[tuple[str, object, tuple[str, ...], object]] = []
    for root_name, attributes in sorted(chains):
        current = roots[root_name]
        for attribute in attributes:
            current = getattr(current, attribute)
        captured.append(
            (".".join((root_name, *attributes)), roots[root_name], attributes, current)
        )
    return tuple(captured)


_EXTERNAL_RUNTIME_AUTHORITIES = _capture_external_runtime_authorities()

K3_AGGREGATE_INCOMPLETE_MARKER = ".k3-aggregate-incomplete"
_K3_AGGREGATE_INCOMPLETE_BYTES = b"K3 aggregate transaction incomplete\n"
_AGGREGATE_ARTIFACTS = frozenset({"config.json", "summary.json"})
_PERSISTED_ENTRIES = _AGGREGATE_ARTIFACTS | {"artifacts.json"}
_SOURCE_ARTIFACTS = frozenset(
    {
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    }
)
_TARGETS = (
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
_NEWTONIAN_TARGETS = ("F_magnitude", "Fx", "Fy")
_KEPLERIAN_TARGETS = ("a", "b", "LRL_x", "LRL_y")
_ONE_SEED_LIMITATION = (
    "All seven source runs use one shared seed and have no training or seed "
    "replicates; this aggregate does not estimate run-to-run or seed-to-seed "
    "uncertainty."
)


class K3AggregateVerificationError(RuntimeError):
    """Raised internally when an aggregate payload does not verify."""


class K3AggregateVerificationReport(NamedTuple):
    """Failure-safe immutable result for one complete K3 aggregate payload."""

    passed: bool
    checks_passed: int
    checks_failed: int
    failures: tuple[str, ...]


_MAX_AGGREGATE_ARTIFACT_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class _SnapshotView:
    source_id: str
    block_size: int
    summary: dict[str, Any]
    artifact_manifest_sha256: str
    artifact_sha256: dict[str, str]
    paper_r2_last: tuple[float, ...]
    held_out_r2_last: tuple[float, ...]


class _Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def pass_stage(self) -> None:
        self.passed += 1


def _is_digest(value: object, length: int) -> bool:
    return (
        type(value) is str and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None
    )


def _require_digest(value: object, length: int, label: str) -> str:
    if not _is_digest(value, length):
        raise K3AggregateVerificationError(
            f"{label} must be a lowercase {length}-character hexadecimal digest"
        )
    return cast(str, value)


def _strict_json_equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(expected) is float:
        return cast(float, actual).hex() == cast(float, expected).hex()
    if type(expected) is dict:
        actual_map = cast(dict[object, object], actual)
        expected_map = cast(dict[object, object], expected)
        return actual_map.keys() == expected_map.keys() and all(
            _strict_json_equal(actual_map[key], expected_value)
            for key, expected_value in expected_map.items()
        )
    if type(expected) is list:
        actual_list = cast(list[object], actual)
        expected_list = cast(list[object], expected)
        return len(actual_list) == len(expected_list) and all(
            _strict_json_equal(actual_value, expected_value)
            for actual_value, expected_value in zip(
                actual_list, expected_list, strict=True
            )
        )
    return bool(actual == expected)


def _load_json_object(content: bytes, label: str) -> dict[str, Any]:
    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite constant {value}")

    def finite_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"non-finite float {value}")
        return parsed

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        parsed: dict[str, object] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError(f"duplicate key {key!r}")
            parsed[key] = value
        return parsed

    try:
        parsed = json.loads(
            content.decode("utf-8"),
            parse_constant=reject_constant,
            parse_float=finite_float,
            object_pairs_hook=unique_object,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise K3AggregateVerificationError(f"cannot parse {label}: {exc}") from exc
    if type(parsed) is not dict:
        raise K3AggregateVerificationError(f"{label} must contain an exact JSON object")
    return cast(dict[str, Any], parsed)


def _stat_identity(value: os.stat_result) -> tuple[int, int]:
    return value.st_dev, value.st_ino


def _stat_content_signature(value: os.stat_result) -> tuple[int, int, int]:
    return value.st_size, value.st_mtime_ns, value.st_ctime_ns


def _open_pinned_directory(path: Path) -> tuple[int, os.stat_result]:
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(before.st_mode):
        raise K3AggregateVerificationError(
            "aggregate output must be a regular non-symlink directory"
        )
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    directory_fd = os.open(path, flags)
    try:
        opened = os.fstat(directory_fd)
        after = path.lstat()
        if (
            not stat.S_ISDIR(opened.st_mode)
            or not stat.S_ISDIR(after.st_mode)
            or len(
                {
                    _stat_identity(before),
                    _stat_identity(opened),
                    _stat_identity(after),
                }
            )
            != 1
        ):
            raise K3AggregateVerificationError(
                "aggregate directory changed while it was being opened"
            )
        return directory_fd, opened
    except BaseException:
        os.close(directory_fd)
        raise


def _read_regular_bytes_at(directory_fd: int, name: str, label: str) -> bytes:
    if type(name) is not str or not name or "/" in name or name in {".", ".."}:
        raise K3AggregateVerificationError(f"{label} has an unsafe artifact name")
    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise K3AggregateVerificationError(f"{label} is not a regular non-symlink file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    file_fd = os.open(name, flags, dir_fd=directory_fd)
    try:
        opened = os.fstat(file_fd)
        if (
            not stat.S_ISREG(opened.st_mode)
            or _stat_identity(opened) != _stat_identity(before)
            or _stat_content_signature(opened) != _stat_content_signature(before)
        ):
            raise K3AggregateVerificationError(
                f"{label} changed while it was being opened"
            )
        if opened.st_size > _MAX_AGGREGATE_ARTIFACT_BYTES:
            raise K3AggregateVerificationError(
                f"{label} exceeds the aggregate artifact size limit"
            )
        remaining = opened.st_size
        chunks: list[bytes] = []
        while remaining:
            chunk = os.read(file_fd, min(remaining, 1024 * 1024))
            if not chunk:
                raise K3AggregateVerificationError(
                    f"{label} was truncated while it was being read"
                )
            chunks.append(chunk)
            remaining -= len(chunk)
        if os.read(file_fd, 1):
            raise K3AggregateVerificationError(f"{label} grew while it was being read")
        content = b"".join(chunks)
        opened_after = os.fstat(file_fd)
        after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    finally:
        os.close(file_fd)
    observations = (before, opened, opened_after, after)
    if (
        any(not stat.S_ISREG(observation.st_mode) for observation in observations)
        or len({_stat_identity(observation) for observation in observations}) != 1
        or len({_stat_content_signature(observation) for observation in observations})
        != 1
        or opened_after.st_size != len(content)
    ):
        raise K3AggregateVerificationError(f"{label} changed while it was being read")
    return content


def _validate_git(value: object, label: str) -> dict[str, object]:
    if type(value) is not dict or set(value) != {"commit", "dirty", "status"}:
        raise K3AggregateVerificationError(f"{label} schema is not exact")
    git = cast(dict[str, object], value)
    _require_digest(git["commit"], 40, f"{label}.commit")
    if git["dirty"] is not False or type(git["status"]) is not list or git["status"]:
        raise K3AggregateVerificationError(f"{label} must identify one clean Git state")
    return {
        "commit": cast(str, git["commit"]),
        "dirty": False,
        "status": [],
    }


def _validate_digest_map(value: object, label: str) -> dict[str, str]:
    if type(value) is not dict or not value:
        raise K3AggregateVerificationError(f"{label} must be a non-empty digest map")
    result: dict[str, str] = {}
    for name, digest in cast(dict[object, object], value).items():
        if type(name) is not str or not name:
            raise K3AggregateVerificationError(
                f"{label} keys must be non-empty exact strings"
            )
        result[name] = _require_digest(digest, 64, f"{label}[{name!r}]")
    return result


def _expected_run_config(block_size: int) -> K3RunConfig:
    return K3RunConfig(
        source_config_sha256=CANONICAL_CONFIG_SHA256,
        run_kind="confirmatory",
        block_size=block_size,
        device="cuda",
        num_trajectories=CANONICAL_NUM_TRAJECTORIES,
        num_points_per_trajectory=CANONICAL_NUM_POINTS_PER_TRAJECTORY,
        noise_scale=CANONICAL_NOISE_SCALE,
        n_layer=CANONICAL_N_LAYER,
        n_head=CANONICAL_N_HEAD,
        n_embd=CANONICAL_N_EMBD,
        input_dim=CANONICAL_INPUT_DIM,
        attention_alpha=CANONICAL_ATTENTION_ALPHA,
        bias=CANONICAL_BIAS,
        dropout=CANONICAL_DROPOUT,
        n_steps=CANONICAL_N_STEPS,
        learning_rate=CANONICAL_LEARNING_RATE,
        lr_drop_step=CANONICAL_LR_DROP_STEP,
        lr_multiplier=CANONICAL_LR_MULTIPLIER,
        probe_frequency=CANONICAL_PROBE_FREQUENCY,
        loss_mask=CANONICAL_LOSS_MASK,
        base_batch_size=CANONICAL_BASE_BATCH_SIZE,
        effective_batch_size=CANONICAL_BASE_BATCH_SIZE * 100 // block_size,
        optimizer=CANONICAL_OPTIMIZER,
        optimizer_betas=CANONICAL_OPTIMIZER_BETAS,
        optimizer_epsilon=CANONICAL_OPTIMIZER_EPSILON,
        weight_decay=CANONICAL_WEIGHT_DECAY,
        seed=CANONICAL_SEED,
    )


def _normalize_scores(
    value: object,
    *,
    saved: object,
    source_id: str,
    scheme: str,
) -> tuple[float, ...]:
    if (
        type(value) is not tuple
        or len(value) != len(_TARGETS)
        or any(type(score) is not float or not math.isfinite(score) for score in value)
    ):
        raise K3AggregateVerificationError(
            f"source run {source_id} has malformed {scheme} target values"
        )
    scores = cast(tuple[float, ...], value)
    if (
        type(saved) is not dict
        or saved.get("target_labels") != list(_TARGETS)
        or type(saved.get("target_labels")) is not list
        or type(saved.get("r2_last")) is not list
        or not _strict_json_equal(saved["r2_last"], list(scores))
    ):
        raise K3AggregateVerificationError(
            f"source run {source_id} {scheme} values differ from its summary"
        )
    return scores


def _normalize_source_snapshots(
    snapshots: Sequence[object], expected_git: dict[str, object]
) -> tuple[tuple[_SnapshotView, ...], dict[str, object]]:
    if isinstance(snapshots, (str, bytes, bytearray)):
        raise K3AggregateVerificationError(
            "K3 aggregate verification requires a source snapshot sequence"
        )
    supplied = tuple(snapshots)
    if len(supplied) != len(CANONICAL_BLOCK_SIZES):
        raise K3AggregateVerificationError(
            "K3 aggregate verification requires exactly seven source snapshots"
        )
    by_block: dict[int, _SnapshotView] = {}
    source_ids: set[str] = set()
    for supplied_snapshot in supplied:
        try:
            source_id = supplied_snapshot.source_id
            block_size = supplied_snapshot.block_size
            summary = supplied_snapshot.summary
            manifest_digest = supplied_snapshot.artifact_manifest_sha256
            artifact_digests = supplied_snapshot.artifact_sha256
            paper_values = supplied_snapshot.paper_r2_last
            held_out_values = supplied_snapshot.held_out_r2_last
        except AttributeError as exc:
            raise K3AggregateVerificationError(
                "K3 aggregate source snapshot shape is malformed"
            ) from exc
        if type(source_id) is not str or not source_id:
            raise K3AggregateVerificationError(
                "K3 aggregate source IDs must be non-empty exact strings"
            )
        if source_id in source_ids:
            raise K3AggregateVerificationError("K3 aggregate source IDs must be unique")
        source_ids.add(source_id)
        if type(block_size) is not int or block_size not in CANONICAL_BLOCK_SIZES:
            raise K3AggregateVerificationError(
                f"source run {source_id} has a block size outside the sealed grid"
            )
        if block_size in by_block:
            raise K3AggregateVerificationError(
                f"duplicate K3 source for block size {block_size}"
            )
        if type(summary) is not dict:
            raise K3AggregateVerificationError(
                f"source run {source_id} summary must be an exact object"
            )
        if (
            type(summary.get("schema_version")) is not int
            or summary["schema_version"] != 1
            or summary.get("claim_id") != "K3"
            or summary.get("run_kind") != "confirmatory"
            or type(summary.get("block_size")) is not int
            or summary["block_size"] != block_size
            or summary.get("supports_claim_verdict") is not False
            or summary.get("eligible_for_confirmatory_aggregate") is not True
        ):
            raise K3AggregateVerificationError(
                f"source run {source_id} is not an eligible canonical K3 source"
            )
        expected_run_digest = canonical_k3_run_config_sha256(
            _expected_run_config(block_size)
        )
        if summary.get("run_config_sha256") != expected_run_digest:
            raise K3AggregateVerificationError(
                f"source run {source_id} is not the sealed block-{block_size} run"
            )
        if summary.get("source_config_sha256") != CANONICAL_CONFIG_SHA256:
            raise K3AggregateVerificationError(
                f"source run {source_id} config identity is not canonical"
            )
        _require_digest(
            summary.get("dataset_aggregate_sha256"),
            64,
            f"source run {source_id} dataset identity",
        )
        _require_digest(
            summary.get("sequence_content_sha256"),
            64,
            f"source run {source_id} sequence identity",
        )
        provenance = summary.get("provenance")
        if type(provenance) is not dict or set(provenance) != {
            "source_commit",
            "upstream_manifest_sha256",
            "pinned_source_sha256",
            "harness_files_sha256",
            "git",
        }:
            raise K3AggregateVerificationError(
                f"source run {source_id} provenance schema is not exact"
            )
        _require_digest(
            provenance["source_commit"], 40, f"source run {source_id} source commit"
        )
        _require_digest(
            provenance["upstream_manifest_sha256"],
            64,
            f"source run {source_id} upstream manifest",
        )
        _validate_digest_map(
            provenance["pinned_source_sha256"],
            f"source run {source_id} pinned source",
        )
        _validate_digest_map(
            provenance["harness_files_sha256"],
            f"source run {source_id} harness files",
        )
        source_git = _validate_git(
            provenance["git"], f"source run {source_id} Git identity"
        )
        if not _strict_json_equal(source_git, expected_git):
            raise K3AggregateVerificationError(
                f"source run {source_id} Git identity differs from expected Git"
            )
        model_state = summary.get("model_state")
        if type(model_state) is not dict or set(model_state) != {
            "initial_sha256",
            "final_sha256",
        }:
            raise K3AggregateVerificationError(
                f"source run {source_id} model identity schema is not exact"
            )
        _require_digest(
            model_state["initial_sha256"],
            64,
            f"source run {source_id} initial model",
        )
        _require_digest(
            model_state["final_sha256"], 64, f"source run {source_id} final model"
        )
        metrics = summary.get("metrics")
        if type(metrics) is not dict:
            raise K3AggregateVerificationError(
                f"source run {source_id} metrics must be an exact object"
            )
        paper = _normalize_scores(
            paper_values,
            saved=metrics.get("paper_style"),
            source_id=source_id,
            scheme="paper_style",
        )
        held_out = _normalize_scores(
            held_out_values,
            saved=metrics.get("held_out"),
            source_id=source_id,
            scheme="held_out",
        )
        manifest_sha256 = _require_digest(
            manifest_digest, 64, f"source run {source_id} artifact manifest"
        )
        if type(artifact_digests) is not dict or set(artifact_digests) != set(
            _SOURCE_ARTIFACTS
        ):
            raise K3AggregateVerificationError(
                f"source run {source_id} artifact digest set is not exact"
            )
        normalized_artifacts = {
            name: _require_digest(
                artifact_digests[name],
                64,
                f"source run {source_id} artifact {name}",
            )
            for name in _SOURCE_ARTIFACTS
        }
        by_block[block_size] = _SnapshotView(
            source_id=source_id,
            block_size=block_size,
            summary=summary,
            artifact_manifest_sha256=manifest_sha256,
            artifact_sha256=normalized_artifacts,
            paper_r2_last=paper,
            held_out_r2_last=held_out,
        )
    if set(by_block) != set(CANONICAL_BLOCK_SIZES):
        raise K3AggregateVerificationError("K3 aggregate source grid is incomplete")
    ordered = tuple(by_block[block_size] for block_size in CANONICAL_BLOCK_SIZES)
    first_summary = ordered[0].summary
    first_provenance = first_summary["provenance"]
    shared = {
        "source_config_sha256": first_summary["source_config_sha256"],
        "dataset_aggregate_sha256": first_summary["dataset_aggregate_sha256"],
        "source_commit": first_provenance["source_commit"],
        "upstream_manifest_sha256": first_provenance["upstream_manifest_sha256"],
        "pinned_source_sha256": dict(first_provenance["pinned_source_sha256"]),
        "harness_files_sha256": dict(first_provenance["harness_files_sha256"]),
        "git": {
            "commit": expected_git["commit"],
            "dirty": False,
            "status": [],
        },
    }
    for snapshot in ordered[1:]:
        summary = snapshot.summary
        provenance = summary["provenance"]
        candidate_shared = {
            "source_config_sha256": summary["source_config_sha256"],
            "dataset_aggregate_sha256": summary["dataset_aggregate_sha256"],
            "source_commit": provenance["source_commit"],
            "upstream_manifest_sha256": provenance["upstream_manifest_sha256"],
            "pinned_source_sha256": provenance["pinned_source_sha256"],
            "harness_files_sha256": provenance["harness_files_sha256"],
            "git": provenance["git"],
        }
        if not _strict_json_equal(candidate_shared, shared):
            raise K3AggregateVerificationError(
                f"source run {snapshot.source_id} differs on a required shared identity"
            )
    return ordered, shared


def _decide_verdict(
    *,
    newton_short: float,
    newton_long: float,
    kepler_short: float,
    kepler_long: float,
) -> str:
    values = (newton_short, newton_long, kepler_short, kepler_long)
    if any(type(value) is not float or not math.isfinite(value) for value in values):
        raise K3AggregateVerificationError(
            "K3 endpoint scores must be exact finite floats"
        )
    if (
        newton_short >= CANONICAL_HIGH_THRESHOLD
        and kepler_long >= CANONICAL_HIGH_THRESHOLD
        and newton_short - newton_long >= CANONICAL_CROSSOVER_GAP_THRESHOLD
        and kepler_long - kepler_short >= CANONICAL_CROSSOVER_GAP_THRESHOLD
    ):
        return "verified"
    if (
        newton_short < CANONICAL_ABSENCE_THRESHOLD
        or kepler_long < CANONICAL_ABSENCE_THRESHOLD
        or newton_long - newton_short >= CANONICAL_CROSSOVER_GAP_THRESHOLD
        or kepler_short - kepler_long >= CANONICAL_CROSSOVER_GAP_THRESHOLD
    ):
        return "refuted"
    return "inconclusive"


def _expected_scheme(
    snapshots: tuple[_SnapshotView, ...], *, held_out: bool
) -> dict[str, object]:
    rows = [
        snapshot.held_out_r2_last if held_out else snapshot.paper_r2_last
        for snapshot in snapshots
    ]
    target_indices = {target: index for index, target in enumerate(_TARGETS)}

    def family_curve(targets: tuple[str, ...]) -> list[float]:
        return [
            math.fsum(row[target_indices[target]] for target in targets) / len(targets)
            for row in rows
        ]

    def minimum_curve(targets: tuple[str, ...]) -> list[float]:
        return [min(row[target_indices[target]] for target in targets) for row in rows]

    newtonian = family_curve(_NEWTONIAN_TARGETS)
    keplerian = family_curve(_KEPLERIAN_TARGETS)
    newtonian_minimum = minimum_curve(_NEWTONIAN_TARGETS)
    keplerian_minimum = minimum_curve(_KEPLERIAN_TARGETS)
    short_index = CANONICAL_BLOCK_SIZES.index(CANONICAL_NEWTONIAN_ENDPOINT)
    long_index = CANONICAL_BLOCK_SIZES.index(CANONICAL_KEPLERIAN_ENDPOINT)
    endpoint_scores = {
        "N2": newtonian[short_index],
        "K2": keplerian[short_index],
        "N100": newtonian[long_index],
        "K100": keplerian[long_index],
    }
    directional_result = _decide_verdict(
        newton_short=endpoint_scores["N2"],
        newton_long=endpoint_scores["N100"],
        kepler_short=endpoint_scores["K2"],
        kepler_long=endpoint_scores["K100"],
    )
    return {
        "curves": {"newtonian": newtonian, "keplerian": keplerian},
        "endpoint_scores": endpoint_scores,
        "signed_endpoint_gaps": {
            "N2-N100": endpoint_scores["N2"] - endpoint_scores["N100"],
            "K100-K2": endpoint_scores["K100"] - endpoint_scores["K2"],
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
            target: [row[index] for row in rows]
            for index, target in enumerate(_TARGETS)
        },
        "directional_result": directional_result,
    }


def _expected_summary(
    snapshots: tuple[_SnapshotView, ...],
    shared: dict[str, object],
    expected_git: dict[str, object],
) -> dict[str, object]:
    paper = _expected_scheme(snapshots, held_out=False)
    held_out = _expected_scheme(snapshots, held_out=True)
    primary_verdict = paper["directional_result"]
    held_out_result = held_out["directional_result"]
    display_conclusion = primary_verdict
    if primary_verdict == "verified" and held_out_result != "verified":
        display_conclusion = "verified (in-sample) / not-replicated (held-out)"
    return {
        "schema_version": 1,
        "claim_id": "K3",
        "artifact_kind": "seven_source_crossover_aggregate",
        "supports_claim_verdict": True,
        "source_run_count": len(snapshots),
        "block_sizes": list(CANONICAL_BLOCK_SIZES),
        "source_ids": [snapshot.source_id for snapshot in snapshots],
        "schemes": {"paper_style": paper, "held_out": held_out},
        "primary_verdict": primary_verdict,
        "held_out_directional_result": held_out_result,
        "display_conclusion": display_conclusion,
        "one_seed_limitation": _ONE_SEED_LIMITATION,
        "source_runs": [
            {
                "source_id": snapshot.source_id,
                "block_size": snapshot.block_size,
                "artifact_manifest_sha256": snapshot.artifact_manifest_sha256,
                "artifact_sha256": dict(snapshot.artifact_sha256),
            }
            for snapshot in snapshots
        ],
        "shared_invariants": shared,
        "provenance": {"git": expected_git},
        "artifacts": {"config": "config.json"},
    }


def _validate_manifest_and_read_artifacts(
    directory_fd: int,
) -> tuple[dict[str, bytes], bytes]:
    manifest_bytes = _read_regular_bytes_at(
        directory_fd, "artifacts.json", "artifacts.json"
    )
    manifest = _load_json_object(manifest_bytes, "artifacts.json")
    if (
        set(manifest) != {"schema_version", "files"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
    ):
        raise K3AggregateVerificationError(
            "aggregate artifact manifest schema is not exact version 1"
        )
    files = manifest["files"]
    if type(files) is not dict or set(files) != set(_AGGREGATE_ARTIFACTS):
        raise K3AggregateVerificationError(
            "aggregate artifact manifest file set is not exact"
        )
    artifacts: dict[str, bytes] = {}
    for name in sorted(_AGGREGATE_ARTIFACTS):
        metadata = files[name]
        if type(metadata) is not dict or set(metadata) != {"bytes", "sha256"}:
            raise K3AggregateVerificationError(
                f"aggregate artifact metadata schema mismatch for {name}"
            )
        if type(metadata["bytes"]) is not int or metadata["bytes"] < 0:
            raise K3AggregateVerificationError(
                f"aggregate artifact byte count is malformed for {name}"
            )
        expected_digest = _require_digest(
            metadata["sha256"], 64, f"aggregate artifact {name} SHA-256"
        )
        content = _read_regular_bytes_at(directory_fd, name, name)
        if (
            metadata["bytes"] != len(content)
            or expected_digest != hashlib.sha256(content).hexdigest()
        ):
            raise K3AggregateVerificationError(
                f"aggregate artifact bytes do not match manifest for {name}"
            )
        artifacts[name] = content
    return artifacts, manifest_bytes


def _compiled_code_map(source_path: Path) -> dict[str, CodeType]:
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


_LOCAL_RUNTIME_FUNCTION_AUTHORITIES: tuple[tuple[str, FunctionType], ...] = (
    ("_runtime_authority_equal", _runtime_authority_equal),
    ("_Checks.__init__", _Checks.__init__),
    ("_Checks.pass_stage", _Checks.pass_stage),
    ("_is_digest", _is_digest),
    ("_require_digest", _require_digest),
    ("_strict_json_equal", _strict_json_equal),
    ("_load_json_object", _load_json_object),
    ("_stat_identity", _stat_identity),
    ("_stat_content_signature", _stat_content_signature),
    ("_open_pinned_directory", _open_pinned_directory),
    ("_read_regular_bytes_at", _read_regular_bytes_at),
    ("_validate_git", _validate_git),
    ("_validate_digest_map", _validate_digest_map),
    ("_expected_run_config", _expected_run_config),
    ("_normalize_scores", _normalize_scores),
    ("_normalize_source_snapshots", _normalize_source_snapshots),
    ("_decide_verdict", _decide_verdict),
    ("_expected_scheme", _expected_scheme),
    ("_expected_summary", _expected_summary),
    ("_validate_manifest_and_read_artifacts", _validate_manifest_and_read_artifacts),
    ("_compiled_code_map", _compiled_code_map),
)
_RUNTIME_CLASS_AUTHORITIES: tuple[tuple[str, type], ...] = (
    ("K3AggregateVerificationError", K3AggregateVerificationError),
    ("K3AggregateVerificationReport", K3AggregateVerificationReport),
    ("_SnapshotView", _SnapshotView),
    ("_Checks", _Checks),
)
_REPORT_NEW_AUTHORITY = K3AggregateVerificationReport.__new__
_REPORT_NEW_CODE_AUTHORITY = K3AggregateVerificationReport.__new__.__code__
_REPORT_FIELD_AUTHORITIES = tuple(
    (name, K3AggregateVerificationReport.__dict__[name])
    for name in K3AggregateVerificationReport._fields
)
_SNAPSHOT_INIT_AUTHORITY = _SnapshotView.__init__
_SNAPSHOT_INIT_CODE_AUTHORITY = _SnapshotView.__init__.__code__
_SNAPSHOT_FIELD_AUTHORITIES = tuple(
    (name, _SnapshotView.__dict__[name]) for name in _SnapshotView.__slots__
)
_CONTRACT_CONSTANT_AUTHORITIES: tuple[tuple[str, object], ...] = (
    ("CANONICAL_ABSENCE_THRESHOLD", CANONICAL_ABSENCE_THRESHOLD),
    ("CANONICAL_ATTENTION_ALPHA", CANONICAL_ATTENTION_ALPHA),
    ("CANONICAL_BASE_BATCH_SIZE", CANONICAL_BASE_BATCH_SIZE),
    ("CANONICAL_BIAS", CANONICAL_BIAS),
    ("CANONICAL_BLOCK_SIZES", CANONICAL_BLOCK_SIZES),
    ("CANONICAL_CONFIG_SHA256", CANONICAL_CONFIG_SHA256),
    ("CANONICAL_CROSSOVER_GAP_THRESHOLD", CANONICAL_CROSSOVER_GAP_THRESHOLD),
    ("CANONICAL_DROPOUT", CANONICAL_DROPOUT),
    ("CANONICAL_HIGH_THRESHOLD", CANONICAL_HIGH_THRESHOLD),
    ("CANONICAL_INPUT_DIM", CANONICAL_INPUT_DIM),
    ("CANONICAL_KEPLERIAN_ENDPOINT", CANONICAL_KEPLERIAN_ENDPOINT),
    ("CANONICAL_LEARNING_RATE", CANONICAL_LEARNING_RATE),
    ("CANONICAL_LOSS_MASK", CANONICAL_LOSS_MASK),
    ("CANONICAL_LR_DROP_STEP", CANONICAL_LR_DROP_STEP),
    ("CANONICAL_LR_MULTIPLIER", CANONICAL_LR_MULTIPLIER),
    ("CANONICAL_N_EMBD", CANONICAL_N_EMBD),
    ("CANONICAL_N_HEAD", CANONICAL_N_HEAD),
    ("CANONICAL_N_LAYER", CANONICAL_N_LAYER),
    ("CANONICAL_NEWTONIAN_ENDPOINT", CANONICAL_NEWTONIAN_ENDPOINT),
    ("CANONICAL_NOISE_SCALE", CANONICAL_NOISE_SCALE),
    ("CANONICAL_NUM_POINTS_PER_TRAJECTORY", CANONICAL_NUM_POINTS_PER_TRAJECTORY),
    ("CANONICAL_NUM_TRAJECTORIES", CANONICAL_NUM_TRAJECTORIES),
    ("CANONICAL_N_STEPS", CANONICAL_N_STEPS),
    ("CANONICAL_OPTIMIZER", CANONICAL_OPTIMIZER),
    ("CANONICAL_OPTIMIZER_BETAS", CANONICAL_OPTIMIZER_BETAS),
    ("CANONICAL_OPTIMIZER_EPSILON", CANONICAL_OPTIMIZER_EPSILON),
    ("CANONICAL_PROBE_FREQUENCY", CANONICAL_PROBE_FREQUENCY),
    ("CANONICAL_SEED", CANONICAL_SEED),
    ("CANONICAL_WEIGHT_DECAY", CANONICAL_WEIGHT_DECAY),
)
_LOCAL_CONSTANT_AUTHORITIES: tuple[tuple[str, object], ...] = (
    ("K3_AGGREGATE_INCOMPLETE_MARKER", K3_AGGREGATE_INCOMPLETE_MARKER),
    ("_K3_AGGREGATE_INCOMPLETE_BYTES", _K3_AGGREGATE_INCOMPLETE_BYTES),
    ("_AGGREGATE_ARTIFACTS", _AGGREGATE_ARTIFACTS),
    ("_PERSISTED_ENTRIES", _PERSISTED_ENTRIES),
    ("_SOURCE_ARTIFACTS", _SOURCE_ARTIFACTS),
    ("_TARGETS", _TARGETS),
    ("_NEWTONIAN_TARGETS", _NEWTONIAN_TARGETS),
    ("_KEPLERIAN_TARGETS", _KEPLERIAN_TARGETS),
    ("_ONE_SEED_LIMITATION", _ONE_SEED_LIMITATION),
    ("_MAX_AGGREGATE_ARTIFACT_BYTES", _MAX_AGGREGATE_ARTIFACT_BYTES),
)


def _assert_runtime_verifier_matches_source(
    *,
    _local_functions: tuple[
        tuple[str, FunctionType], ...
    ] = _LOCAL_RUNTIME_FUNCTION_AUTHORITIES,
    _runtime_classes: tuple[tuple[str, type], ...] = _RUNTIME_CLASS_AUTHORITIES,
    _external_authorities: tuple[
        tuple[str, object, tuple[str, ...], object], ...
    ] = _EXTERNAL_RUNTIME_AUTHORITIES,
    _contract_constants: tuple[
        tuple[str, object], ...
    ] = _CONTRACT_CONSTANT_AUTHORITIES,
    _local_constants: tuple[tuple[str, object], ...] = _LOCAL_CONSTANT_AUTHORITIES,
    _authority_equal: FunctionType = _runtime_authority_equal,
    _authority_equal_code: CodeType = _runtime_authority_equal.__code__,
    _compiled_map: FunctionType = _compiled_code_map,
    _compiled_map_code: CodeType = _compiled_code_map.__code__,
    _report_new: object = _REPORT_NEW_AUTHORITY,
    _report_new_code: CodeType = _REPORT_NEW_CODE_AUTHORITY,
    _report_fields: tuple[tuple[str, object], ...] = _REPORT_FIELD_AUTHORITIES,
    _snapshot_init: object = _SNAPSHOT_INIT_AUTHORITY,
    _snapshot_init_code: CodeType = _SNAPSHOT_INIT_CODE_AUTHORITY,
    _snapshot_fields: tuple[tuple[str, object], ...] = _SNAPSHOT_FIELD_AUTHORITIES,
    _path_type: type[Path] = Path,
    _sys_module: Any = sys,
    _function_type: type[FunctionType] = FunctionType,
    _contract_module: Any = k3_contract_module,
    _contract_type: type[K3RunConfig] = K3RunConfig,
    _contract_hash: FunctionType = canonical_k3_run_config_sha256,
) -> None:
    """Reject any live authority divergence before evidence semantics execute."""
    live_globals = globals()
    if (
        _LOCAL_RUNTIME_FUNCTION_AUTHORITIES is not _local_functions
        or _RUNTIME_CLASS_AUTHORITIES is not _runtime_classes
        or _EXTERNAL_RUNTIME_AUTHORITIES is not _external_authorities
        or _CONTRACT_CONSTANT_AUTHORITIES is not _contract_constants
        or _LOCAL_CONSTANT_AUTHORITIES is not _local_constants
        or _REPORT_NEW_AUTHORITY is not _report_new
        or _REPORT_NEW_CODE_AUTHORITY is not _report_new_code
        or _REPORT_FIELD_AUTHORITIES is not _report_fields
        or _SNAPSHOT_INIT_AUTHORITY is not _snapshot_init
        or _SNAPSHOT_INIT_CODE_AUTHORITY is not _snapshot_init_code
        or _SNAPSHOT_FIELD_AUTHORITIES is not _snapshot_fields
        or _runtime_authority_equal is not _authority_equal
        or type(_authority_equal) is not _function_type
        or _authority_equal.__code__ is not _authority_equal_code
        or _compiled_code_map is not _compiled_map
        or type(_compiled_map) is not _function_type
        or _compiled_map.__code__ is not _compiled_map_code
        or Path is not _path_type
        or sys is not _sys_module
        or k3_contract_module is not _contract_module
        or K3RunConfig is not _contract_type
        or canonical_k3_run_config_sha256 is not _contract_hash
    ):
        raise K3AggregateVerificationError(
            "K3 aggregate verifier runtime integrity check failed"
        )

    for label, root, attributes, expected in _external_authorities:
        root_name = label.partition(".")[0]
        current = live_globals.get(root_name)
        if current is not root:
            raise K3AggregateVerificationError(
                "K3 aggregate verifier runtime integrity check failed"
            )
        try:
            for attribute in attributes:
                current = getattr(current, attribute)
        except AttributeError as exc:
            raise K3AggregateVerificationError(
                "K3 aggregate verifier runtime integrity check failed"
            ) from exc
        if not _authority_equal(current, expected):
            raise K3AggregateVerificationError(
                "K3 aggregate verifier runtime integrity check failed"
            )

    for name, authority in _runtime_classes:
        if live_globals.get(name) is not authority:
            raise K3AggregateVerificationError(
                "K3 aggregate verifier runtime integrity check failed"
            )
    if (
        K3AggregateVerificationReport.__new__ is not _report_new
        or K3AggregateVerificationReport.__new__.__code__ is not _report_new_code
        or K3AggregateVerificationReport._fields
        != ("passed", "checks_passed", "checks_failed", "failures")
        or any(
            K3AggregateVerificationReport.__dict__.get(name) is not authority
            for name, authority in _report_fields
        )
        or _SnapshotView.__init__ is not _snapshot_init
        or _SnapshotView.__init__.__code__ is not _snapshot_init_code
        or _SnapshotView.__slots__
        != (
            "source_id",
            "block_size",
            "summary",
            "artifact_manifest_sha256",
            "artifact_sha256",
            "paper_r2_last",
            "held_out_r2_last",
        )
        or any(
            _SnapshotView.__dict__.get(name) is not authority
            for name, authority in _snapshot_fields
        )
    ):
        raise K3AggregateVerificationError(
            "K3 aggregate verifier runtime integrity check failed"
        )

    module = _sys_module.modules[__name__]
    module_path = getattr(module, "__file__", None)
    if type(module_path) is not str:
        raise K3AggregateVerificationError(
            "K3 aggregate verifier runtime integrity check failed"
        )
    local_codes = _compiled_map(_path_type(module_path))
    if (
        _compiled_code_map is not _compiled_map
        or _compiled_map.__code__ is not _compiled_map_code
    ):
        raise K3AggregateVerificationError(
            "K3 aggregate verifier runtime integrity check failed"
        )
    for qualname, authority in _local_functions:
        if "." in qualname:
            class_name, _, attribute_name = qualname.partition(".")
            live_class = live_globals.get(class_name)
            current = (
                live_class.__dict__.get(attribute_name)
                if type(live_class) is type
                else None
            )
        else:
            current = live_globals.get(qualname)
        if (
            current is not authority
            or type(authority) is not _function_type
            or authority.__globals__ is not live_globals
            or authority.__qualname__ != qualname
            or authority.__code__ != local_codes.get(qualname)
        ):
            raise K3AggregateVerificationError(
                "K3 aggregate verifier runtime integrity check failed"
            )

    contract_path_value = getattr(_contract_module, "__file__", None)
    if type(contract_path_value) is not str:
        raise K3AggregateVerificationError(
            "K3 aggregate verifier runtime integrity check failed"
        )
    contract_codes = _compiled_map(_path_type(contract_path_value))
    if (
        K3RunConfig is not _contract_type
        or _contract_module.K3RunConfig is not _contract_type
        or canonical_k3_run_config_sha256 is not _contract_hash
        or _contract_module.canonical_k3_run_config_sha256 is not _contract_hash
        or _contract_hash.__code__
        != contract_codes.get("canonical_k3_run_config_sha256")
    ):
        raise K3AggregateVerificationError(
            "K3 aggregate verifier runtime integrity check failed"
        )
    for name, expected in _contract_constants:
        current = live_globals.get(name)
        module_current = getattr(_contract_module, name, None)
        if (
            type(current) is not type(expected)
            or current != expected
            or type(module_current) is not type(expected)
            or module_current != expected
        ):
            raise K3AggregateVerificationError(
                "K3 aggregate verifier runtime integrity check failed"
            )
    for name, expected in _local_constants:
        current = live_globals.get(name)
        if type(current) is not type(expected) or current != expected:
            raise K3AggregateVerificationError(
                "K3 aggregate verifier runtime integrity check failed"
            )


def _verify_k3_aggregate_payload_core(
    output_dir: Path | None,
    *,
    snapshots: Sequence[object],
    expected_git: dict[str, object],
    candidate: bool,
    pinned_directory_fd: int | None = None,
    _integrity_guard: FunctionType = _assert_runtime_verifier_matches_source,
    _integrity_guard_code: CodeType = _assert_runtime_verifier_matches_source.__code__,
    _integrity_error_type: type[K3AggregateVerificationError] = (
        K3AggregateVerificationError
    ),
    _report_type: type[K3AggregateVerificationReport] = K3AggregateVerificationReport,
    _function_type: type[FunctionType] = FunctionType,
) -> K3AggregateVerificationReport:
    def require_runtime_integrity() -> None:
        if (
            _assert_runtime_verifier_matches_source is not _integrity_guard
            or type(_integrity_guard) is not _function_type
            or _integrity_guard.__code__ is not _integrity_guard_code
            or K3AggregateVerificationError is not _integrity_error_type
            or K3AggregateVerificationReport is not _report_type
        ):
            raise _integrity_error_type(
                "K3 aggregate verifier runtime integrity check failed"
            )
        try:
            _integrity_guard()
        except BaseException:
            raise _integrity_error_type(
                "K3 aggregate verifier runtime integrity check failed"
            ) from None
        if (
            _assert_runtime_verifier_matches_source is not _integrity_guard
            or _integrity_guard.__code__ is not _integrity_guard_code
            or K3AggregateVerificationError is not _integrity_error_type
            or K3AggregateVerificationReport is not _report_type
        ):
            raise _integrity_error_type(
                "K3 aggregate verifier runtime integrity check failed"
            )

    require_runtime_integrity()
    checks = _Checks()
    directory_fd: int | None = None
    try:
        normalized_git = _validate_git(expected_git, "expected Git identity")
        output_path: Path | None
        if pinned_directory_fd is None:
            if output_dir is None:
                raise K3AggregateVerificationError(
                    "aggregate verifier requires a path or pinned directory descriptor"
                )
            output_path = Path(os.path.abspath(output_dir))
            directory_fd, directory_stat = _open_pinned_directory(output_path)
        else:
            if type(pinned_directory_fd) is not int or pinned_directory_fd < 0:
                raise K3AggregateVerificationError(
                    "aggregate directory descriptor is malformed"
                )
            output_path = None
            directory_fd = os.dup(pinned_directory_fd)
            directory_stat = os.fstat(directory_fd)
            if not stat.S_ISDIR(directory_stat.st_mode):
                raise K3AggregateVerificationError(
                    "aggregate directory descriptor is not a directory"
                )
        expected_entries = set(_PERSISTED_ENTRIES)
        marker_bytes: bytes | None = None
        if candidate:
            expected_entries.add(K3_AGGREGATE_INCOMPLETE_MARKER)
        entries = set(os.listdir(directory_fd))
        if "failure.json" in entries:
            raise K3AggregateVerificationError(
                "failed aggregate payloads are not verifiable"
            )
        if entries != expected_entries:
            raise K3AggregateVerificationError(
                "aggregate output entries are incomplete or unexpected"
            )
        if candidate:
            marker_bytes = _read_regular_bytes_at(
                directory_fd,
                K3_AGGREGATE_INCOMPLETE_MARKER,
                K3_AGGREGATE_INCOMPLETE_MARKER,
            )
            if marker_bytes != _K3_AGGREGATE_INCOMPLETE_BYTES:
                raise K3AggregateVerificationError(
                    "aggregate incomplete marker is malformed"
                )
        checks.pass_stage()

        artifacts, manifest_bytes = _validate_manifest_and_read_artifacts(directory_fd)
        checks.pass_stage()

        if (
            hashlib.sha256(artifacts["config.json"]).hexdigest()
            != CANONICAL_CONFIG_SHA256
        ):
            raise K3AggregateVerificationError(
                "aggregate config artifact SHA-256 is not canonical"
            )
        checks.pass_stage()

        ordered, shared = _normalize_source_snapshots(snapshots, normalized_git)
        require_runtime_integrity()
        checks.pass_stage()

        expected_summary = _expected_summary(ordered, shared, normalized_git)
        checks.pass_stage()

        observed_summary = _load_json_object(artifacts["summary.json"], "summary.json")
        if not _strict_json_equal(observed_summary, expected_summary):
            raise K3AggregateVerificationError(
                "aggregate summary does not match independently reconstructed semantics"
            )
        checks.pass_stage()

        expected_bytes = {"artifacts.json": manifest_bytes, **artifacts}
        if marker_bytes is not None:
            expected_bytes[K3_AGGREGATE_INCOMPLETE_MARKER] = marker_bytes
        for name, initial_content in expected_bytes.items():
            if _read_regular_bytes_at(directory_fd, name, name) != initial_content:
                raise K3AggregateVerificationError(
                    f"aggregate artifact changed during verification: {name}"
                )
        if set(os.listdir(directory_fd)) != expected_entries:
            raise K3AggregateVerificationError(
                "aggregate output entries changed during verification"
            )
        opened_final = os.fstat(directory_fd)
        directory_changed = not stat.S_ISDIR(opened_final.st_mode) or _stat_identity(
            opened_final
        ) != _stat_identity(directory_stat)
        if output_path is not None:
            path_final = output_path.lstat()
            directory_changed = directory_changed or (
                stat.S_ISLNK(path_final.st_mode)
                or not stat.S_ISDIR(path_final.st_mode)
                or _stat_identity(path_final) != _stat_identity(directory_stat)
            )
        if directory_changed:
            raise K3AggregateVerificationError(
                "aggregate directory identity changed during verification"
            )
        checks.pass_stage()
    except Exception as exc:
        checks.failures.append(str(exc))
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
    require_runtime_integrity()
    return _report_type(
        passed=not checks.failures,
        checks_passed=checks.passed,
        checks_failed=len(checks.failures),
        failures=tuple(checks.failures),
    )


def _verify_k3_candidate_aggregate_payload_at(
    directory_fd: int,
    *,
    snapshots: Sequence[object],
    expected_git: dict[str, object],
    _core: FunctionType = _verify_k3_aggregate_payload_core,
    _core_code: CodeType = _verify_k3_aggregate_payload_core.__code__,
    _guard: FunctionType = _assert_runtime_verifier_matches_source,
    _guard_code: CodeType = _assert_runtime_verifier_matches_source.__code__,
    _error_type: type[K3AggregateVerificationError] = K3AggregateVerificationError,
    _report_type: type[K3AggregateVerificationReport] = K3AggregateVerificationReport,
    _function_type: type[FunctionType] = FunctionType,
) -> K3AggregateVerificationReport:
    """Verify a still-marked candidate through its retained directory descriptor."""
    if (
        type(_core) is not _function_type
        or _core.__code__ is not _core_code
        or _verify_k3_aggregate_payload_core is not _core
        or _assert_runtime_verifier_matches_source is not _guard
        or _guard.__code__ is not _guard_code
        or K3AggregateVerificationError is not _error_type
        or K3AggregateVerificationReport is not _report_type
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    report = _core(
        None,
        snapshots=snapshots,
        expected_git=expected_git,
        candidate=True,
        pinned_directory_fd=directory_fd,
        _integrity_guard=_guard,
        _integrity_guard_code=_guard_code,
        _integrity_error_type=_error_type,
        _report_type=_report_type,
        _function_type=_function_type,
    )
    if (
        _verify_k3_aggregate_payload_core is not _core
        or _core.__code__ is not _core_code
        or type(report) is not _report_type
        or type(report.passed) is not bool
        or type(report.checks_passed) is not int
        or report.checks_passed < 0
        or type(report.checks_failed) is not int
        or report.checks_failed < 0
        or type(report.failures) is not tuple
        or any(type(failure) is not str for failure in report.failures)
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    return report


def _verify_k3_aggregate_payload_at(
    directory_fd: int,
    *,
    snapshots: Sequence[object],
    expected_git: dict[str, object],
    _core: FunctionType = _verify_k3_aggregate_payload_core,
    _core_code: CodeType = _verify_k3_aggregate_payload_core.__code__,
    _guard: FunctionType = _assert_runtime_verifier_matches_source,
    _guard_code: CodeType = _assert_runtime_verifier_matches_source.__code__,
    _error_type: type[K3AggregateVerificationError] = K3AggregateVerificationError,
    _report_type: type[K3AggregateVerificationReport] = K3AggregateVerificationReport,
    _function_type: type[FunctionType] = FunctionType,
) -> K3AggregateVerificationReport:
    """Verify a persisted payload through its retained directory descriptor."""
    if (
        type(_core) is not _function_type
        or _core.__code__ is not _core_code
        or _verify_k3_aggregate_payload_core is not _core
        or _assert_runtime_verifier_matches_source is not _guard
        or _guard.__code__ is not _guard_code
        or K3AggregateVerificationError is not _error_type
        or K3AggregateVerificationReport is not _report_type
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    report = _core(
        None,
        snapshots=snapshots,
        expected_git=expected_git,
        candidate=False,
        pinned_directory_fd=directory_fd,
        _integrity_guard=_guard,
        _integrity_guard_code=_guard_code,
        _integrity_error_type=_error_type,
        _report_type=_report_type,
        _function_type=_function_type,
    )
    if (
        _verify_k3_aggregate_payload_core is not _core
        or _core.__code__ is not _core_code
        or type(report) is not _report_type
        or type(report.passed) is not bool
        or type(report.checks_passed) is not int
        or report.checks_passed < 0
        or type(report.checks_failed) is not int
        or report.checks_failed < 0
        or type(report.failures) is not tuple
        or any(type(failure) is not str for failure in report.failures)
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    return report


def _verify_k3_candidate_aggregate_payload(
    output_dir: Path,
    *,
    snapshots: Sequence[object],
    expected_git: dict[str, object],
    _core: FunctionType = _verify_k3_aggregate_payload_core,
    _core_code: CodeType = _verify_k3_aggregate_payload_core.__code__,
    _guard: FunctionType = _assert_runtime_verifier_matches_source,
    _guard_code: CodeType = _assert_runtime_verifier_matches_source.__code__,
    _error_type: type[K3AggregateVerificationError] = K3AggregateVerificationError,
    _report_type: type[K3AggregateVerificationReport] = K3AggregateVerificationReport,
    _function_type: type[FunctionType] = FunctionType,
) -> K3AggregateVerificationReport:
    """Verify one still-marked hidden candidate before atomic promotion."""
    if (
        type(_core) is not _function_type
        or _core.__code__ is not _core_code
        or _verify_k3_aggregate_payload_core is not _core
        or _assert_runtime_verifier_matches_source is not _guard
        or _guard.__code__ is not _guard_code
        or K3AggregateVerificationError is not _error_type
        or K3AggregateVerificationReport is not _report_type
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    report = _core(
        output_dir,
        snapshots=snapshots,
        expected_git=expected_git,
        candidate=True,
        _integrity_guard=_guard,
        _integrity_guard_code=_guard_code,
        _integrity_error_type=_error_type,
        _report_type=_report_type,
        _function_type=_function_type,
    )
    if (
        _verify_k3_aggregate_payload_core is not _core
        or _core.__code__ is not _core_code
        or type(report) is not _report_type
        or type(report.passed) is not bool
        or type(report.checks_passed) is not int
        or report.checks_passed < 0
        or type(report.checks_failed) is not int
        or report.checks_failed < 0
        or type(report.failures) is not tuple
        or any(type(failure) is not str for failure in report.failures)
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    return report


def _verify_k3_aggregate_payload(
    output_dir: Path,
    *,
    snapshots: Sequence[object],
    expected_git: dict[str, object],
    _core: FunctionType = _verify_k3_aggregate_payload_core,
    _core_code: CodeType = _verify_k3_aggregate_payload_core.__code__,
    _guard: FunctionType = _assert_runtime_verifier_matches_source,
    _guard_code: CodeType = _assert_runtime_verifier_matches_source.__code__,
    _error_type: type[K3AggregateVerificationError] = K3AggregateVerificationError,
    _report_type: type[K3AggregateVerificationReport] = K3AggregateVerificationReport,
    _function_type: type[FunctionType] = FunctionType,
) -> K3AggregateVerificationReport:
    """Verify a persisted exact-three-file K3 aggregate payload."""
    if (
        type(_core) is not _function_type
        or _core.__code__ is not _core_code
        or _verify_k3_aggregate_payload_core is not _core
        or _assert_runtime_verifier_matches_source is not _guard
        or _guard.__code__ is not _guard_code
        or K3AggregateVerificationError is not _error_type
        or K3AggregateVerificationReport is not _report_type
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    report = _core(
        output_dir,
        snapshots=snapshots,
        expected_git=expected_git,
        candidate=False,
        _integrity_guard=_guard,
        _integrity_guard_code=_guard_code,
        _integrity_error_type=_error_type,
        _report_type=_report_type,
        _function_type=_function_type,
    )
    if (
        _verify_k3_aggregate_payload_core is not _core
        or _core.__code__ is not _core_code
        or type(report) is not _report_type
        or type(report.passed) is not bool
        or type(report.checks_passed) is not int
        or report.checks_passed < 0
        or type(report.checks_failed) is not int
        or report.checks_failed < 0
        or type(report.failures) is not tuple
        or any(type(failure) is not str for failure in report.failures)
    ):
        raise _error_type("K3 aggregate verifier runtime integrity check failed")
    return report
