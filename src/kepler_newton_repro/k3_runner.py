"""Authenticated model and training adapter for the K3 context-length sweep."""

from __future__ import annotations

import ast
import ctypes
from dataclasses import dataclass, field, fields, replace
import errno
import hashlib
import hmac
import io
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import threading
from types import BuiltinMethodType, CodeType, MethodType, ModuleType
from typing import Any, Callable, Mapping, Sequence, cast
import zipfile

import numpy as np
from matplotlib import image as matplotlib_image
from matplotlib import pyplot as plt
import torch
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

import kepler_newton_repro.k3_contract as k3_contract_module
import kepler_newton_repro.k3_dataset as k3_dataset_module
import kepler_newton_repro.k3_source as k3_source
import kepler_newton_repro.upstream as upstream
from kepler_newton_repro.k3_contract import (
    CANONICAL_HOOK_INVENTORY,
    CANONICAL_SEED,
    K3RunConfig,
    authenticate_k3_run_config,
    canonical_k3_run_config_json,
    canonical_k3_run_config_sha256,
)
from kepler_newton_repro.k3_dataset import (
    K3Dataset,
    K3DatasetExpectations,
    authenticate_k3_dataset,
    load_k3_dataset,
)


# Stabilize Torch's lazy runtime wrappers before capturing verifier authorities.
importlib.import_module("torch._dynamo")


def _capture_k3_external_runtime_authorities() -> tuple[
    tuple[str, object, tuple[str, ...], object], ...
]:
    """Snapshot external attribute chains referenced by runner and verifier."""
    runner_path = Path(sys._getframe().f_code.co_filename).resolve()
    source_paths = (runner_path, runner_path.with_name("k3_verify.py"))
    roots: dict[str, object] = {
        "BuiltinMethodType": BuiltinMethodType,
        "CANONICAL_HOOK_INVENTORY": CANONICAL_HOOK_INVENTORY,
        "CANONICAL_SEED": CANONICAL_SEED,
        "CodeType": CodeType,
        "K3Dataset": K3Dataset,
        "K3DatasetExpectations": K3DatasetExpectations,
        "K3RunConfig": K3RunConfig,
        "LinearRegression": LinearRegression,
        "Mapping": Mapping,
        "MethodType": MethodType,
        "ModuleType": ModuleType,
        "Path": Path,
        "ast": ast,
        "authenticate_k3_dataset": authenticate_k3_dataset,
        "authenticate_k3_run_config": authenticate_k3_run_config,
        "canonical_k3_run_config_json": canonical_k3_run_config_json,
        "canonical_k3_run_config_sha256": canonical_k3_run_config_sha256,
        "cast": cast,
        "ctypes": ctypes,
        "dataclass": dataclass,
        "errno": errno,
        "field": field,
        "fields": fields,
        "hashlib": hashlib,
        "hmac": hmac,
        "io": io,
        "importlib": importlib,
        "json": json,
        "matplotlib_image": matplotlib_image,
        "np": np,
        "os": os,
        "plt": plt,
        "replace": replace,
        "r2_score": r2_score,
        "stat": stat,
        "subprocess": subprocess,
        "sys": sys,
        "tempfile": tempfile,
        "threading": threading,
        "torch": torch,
        "version": version,
        "zipfile": zipfile,
    }
    chains: set[tuple[str, tuple[str, ...]]] = set()

    def attribute_chain(node: ast.AST) -> tuple[str, tuple[str, ...]] | None:
        attributes: list[str] = []
        while isinstance(node, ast.Attribute):
            attributes.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in roots:
            return None
        return node.id, tuple(reversed(attributes))

    for source_path in source_paths:
        source_tree = ast.parse(source_path.read_bytes(), filename=str(source_path))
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
        label = ".".join((root_name, *attributes))
        captured.append((label, roots[root_name], attributes, current))
    return tuple(captured)


_K3_EXTERNAL_RUNTIME_AUTHORITIES = _capture_k3_external_runtime_authorities()


NEWTONIAN_PROBE_TARGETS = (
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
)
GEOMETRY_PROBE_TARGETS = (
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


def _atomic_promote_directory_no_replace(source: Path, destination: Path) -> None:
    """Atomically rename a directory while refusing any destination identity."""
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    result: int
    if sys.platform == "darwin":
        rename_exclusive = getattr(libc, "renamex_np", None)
        if rename_exclusive is None:
            raise RuntimeError("atomic K3 no-replace promotion is unavailable on macOS")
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
            raise RuntimeError("atomic K3 no-replace promotion is unavailable on Linux")
        rename_no_replace.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename_no_replace.restype = ctypes.c_int
        result = rename_no_replace(-100, source_bytes, -100, destination_bytes, 1)
    else:
        raise RuntimeError(
            f"atomic K3 no-replace promotion is unsupported on {sys.platform}"
        )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(
            error_number,
            f"refusing to overwrite K3 output {destination}",
            destination,
        )
    raise OSError(error_number, os.strerror(error_number), destination)


K3_INCOMPLETE_MARKER = ".k3-incomplete"
K3_BUNDLE_FILENAMES = frozenset(
    {
        "artifacts.json",
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    }
)
K3_TRACKIO_REMOTE_ENVIRONMENT = (
    "TRACKIO_SPACE_ID",
    "TRACKIO_SERVER_URL",
    "TRACKIO_BUCKET_ID",
    "TRACKIO_DATASET_ID",
    "SPACE_REPO_NAME",
)
K3_HARNESS_RELATIVE_PATHS = (
    "configs/k3_context.json",
    "references/upstream.json",
    "scripts/run_k3.py",
    "scripts/verify_k3_run.py",
    "src/kepler_newton_repro/k3_contract.py",
    "src/kepler_newton_repro/k3_dataset.py",
    "src/kepler_newton_repro/k3_prepare.py",
    "src/kepler_newton_repro/k3_runner.py",
    "src/kepler_newton_repro/k3_source.py",
    "src/kepler_newton_repro/k3_verify.py",
)


def assert_k3_trackio_local_only(cwd: Path) -> None:
    """Reject every inherited Trackio remote or logbook publication route."""
    for name in K3_TRACKIO_REMOTE_ENVIRONMENT:
        if os.environ.get(name):
            raise RuntimeError(f"local-only K3 Trackio forbids non-empty {name}")
    resolved = Path(os.path.abspath(cwd))
    for directory in (resolved, *resolved.parents):
        if (directory / ".trackio" / "logbook" / "pages" / "index.md").is_file():
            raise RuntimeError(
                f"local-only K3 Trackio refuses discoverable logbook under {directory}"
            )


def assert_k3_trackio_process_isolated(trackio_module: Any) -> None:
    """Reject inherited Trackio runs or remote process-global destinations."""
    context = getattr(trackio_module, "context_vars", None)
    if context is None:
        raise RuntimeError("Trackio context state is unavailable")
    active: list[str] = []
    for name in (
        "current_run",
        "current_server",
        "current_space_id",
        "current_server_write_token",
    ):
        variable = getattr(context, name, None)
        if variable is None or not callable(getattr(variable, "get", None)):
            raise RuntimeError(f"Trackio context variable {name} is unavailable")
        if variable.get() is not None:
            active.append(name)
    if active:
        raise RuntimeError(
            "pre-existing process-global Trackio state is forbidden: "
            + ", ".join(active)
        )


def _cleanup_failed_k3_trackio_init(trackio_module: Any) -> None:
    context = trackio_module.context_vars
    leaked_run = context.current_run.get()
    try:
        if leaked_run is not None:
            leaked_run.finish()
    finally:
        for name in (
            "current_run",
            "current_project",
            "current_server",
            "current_space_id",
            "current_server_write_token",
        ):
            variable = getattr(context, name)
            variable.set(None)


def _initialize_k3_trackio(trackio_module: Any, **kwargs: object) -> Any:
    assert_k3_trackio_process_isolated(trackio_module)
    try:
        return trackio_module.init(**kwargs)
    except BaseException:
        _cleanup_failed_k3_trackio_init(trackio_module)
        raise


@dataclass(frozen=True, slots=True)
class K3RunResult:
    """Canonical paths for one successfully promoted K3 source bundle."""

    output_dir: Path
    config_path: Path
    checkpoint_path: Path
    evidence_path: Path
    summary_path: Path
    diagnostic_path: Path
    manifest_path: Path


def _k3_run_result(output_dir: Path) -> K3RunResult:
    return K3RunResult(
        output_dir=output_dir,
        config_path=output_dir / "config.json",
        checkpoint_path=output_dir / "checkpoint.pt",
        evidence_path=output_dir / "evidence.npz",
        summary_path=output_dir / "summary.json",
        diagnostic_path=output_dir / "diagnostic.png",
        manifest_path=output_dir / "artifacts.json",
    )


def _require_passed_k3_verification(report: Any, *, stage: str) -> None:
    if getattr(report, "passed", None) is True:
        return
    failures = getattr(report, "failures", ())
    detail = "; ".join(map(str, failures)) if failures else "unknown failure"
    raise RuntimeError(f"K3 {stage} verification failed: {detail}")


def _write_k3_transaction_text_at(
    directory_fd: int,
    name: str,
    content: str,
) -> None:
    if "/" in name or name in ("", ".", ".."):
        raise ValueError("K3 transaction filename must be one safe path component")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_TRUNC
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    file_fd = os.open(name, flags, 0o600, dir_fd=directory_fd)
    try:
        payload = content.encode("utf-8")
        offset = 0
        while offset < len(payload):
            written = os.write(file_fd, payload[offset:])
            if written <= 0:
                raise OSError("short K3 transaction forensic write")
            offset += written
        os.fsync(file_fd)
    finally:
        os.close(file_fd)


def _execute_k3_bundle_transaction(
    *,
    output_dir: Path,
    run_config: K3RunConfig,
    build_candidate: Callable[[Path], None],
    verify_bundle: Callable[[Path, bool], Any],
) -> K3RunResult:
    """Build, verify, and atomically publish one exact K3 bundle."""
    if type(run_config) is not K3RunConfig:
        raise ValueError("run_config must be exact K3RunConfig")
    if not callable(build_candidate) or not callable(verify_bundle):
        raise TypeError("K3 transaction callbacks must be callable")
    output_dir = Path(os.path.abspath(output_dir))
    if output_dir.name.startswith(".") or ".partial-" in output_dir.name:
        raise ValueError("partial K3 output identities cannot be produced")
    if os.path.lexists(output_dir):
        raise FileExistsError(f"refusing to overwrite K3 output {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    partial_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.partial-",
            dir=output_dir.parent,
        )
    )
    directory_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    partial_fd = os.open(partial_dir, directory_flags)
    try:
        try:
            _write_k3_transaction_text_at(
                partial_fd,
                K3_INCOMPLETE_MARKER,
                "K3 transaction incomplete\n",
            )
            build_candidate(partial_dir)
            _require_passed_k3_verification(
                verify_bundle(partial_dir, True), stage="pre-promotion"
            )
            os.unlink(K3_INCOMPLETE_MARKER, dir_fd=partial_fd)
            _atomic_promote_directory_no_replace(partial_dir, output_dir)
            try:
                _require_passed_k3_verification(
                    verify_bundle(output_dir, False), stage="persisted-bundle"
                )
            except BaseException as verification_exc:
                try:
                    _atomic_promote_directory_no_replace(output_dir, partial_dir)
                except BaseException as rollback_exc:
                    raise BaseExceptionGroup(
                        "K3 persisted verification and rollback both failed",
                        [verification_exc, rollback_exc],
                    ) from None
                try:
                    _write_k3_transaction_text_at(
                        partial_fd,
                        K3_INCOMPLETE_MARKER,
                        "K3 transaction incomplete\n",
                    )
                except OSError as marker_exc:
                    raise BaseExceptionGroup(
                        "K3 persisted verification and marker restoration both failed",
                        [verification_exc, marker_exc],
                    ) from None
                raise
        except BaseException as exc:
            marker_exc: OSError | None = None
            try:
                _write_k3_transaction_text_at(
                    partial_fd,
                    K3_INCOMPLETE_MARKER,
                    "K3 transaction incomplete\n",
                )
            except OSError as caught_marker_exc:
                marker_exc = caught_marker_exc
            failure = {
                "schema_version": 1,
                "claim_id": "K3",
                "attempt_id": partial_dir.name,
                "run_kind": run_config.run_kind,
                "block_size": run_config.block_size,
                "source_config_sha256": run_config.source_config_sha256,
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "supports_claim_verdict": False,
            }
            failure_record_exc: OSError | None = None
            try:
                _write_k3_transaction_text_at(
                    partial_fd,
                    "failure.json",
                    json.dumps(failure, indent=2, sort_keys=True, allow_nan=False)
                    + "\n",
                )
            except OSError as caught_failure_record_exc:
                failure_record_exc = caught_failure_record_exc
            secondary_failures = [
                secondary
                for secondary in (marker_exc, failure_record_exc)
                if secondary is not None
            ]
            if secondary_failures:
                raise BaseExceptionGroup(
                    "K3 transaction failure and forensic retention also failed",
                    [exc, *secondary_failures],
                ) from None
            raise
    finally:
        os.close(partial_fd)
    return _k3_run_result(output_dir)


def compute_k3_newtonian_targets(positions: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the exact released force and position probe targets."""
    if (
        type(positions) is not np.ndarray
        or positions.ndim != 3
        or positions.shape[-1] != 2
        or not np.issubdtype(positions.dtype, np.floating)
        or not bool(np.isfinite(positions).all())
    ):
        raise ValueError("positions must be a finite floating (sample, time, 2) array")
    x = positions[:, :, 0]
    y = positions[:, :, 1]
    radius = np.sqrt(x**2 + y**2)
    radius_cubed = radius**3
    safe_radius_cubed = np.where(radius_cubed < 1e-10, 1e-10, radius_cubed)
    force_x = -x / safe_radius_cubed
    force_y = -y / safe_radius_cubed
    force_magnitude = np.sqrt(force_x**2 + force_y**2)
    targets = {
        "F_magnitude": force_magnitude,
        "F_direction_x": force_x / force_magnitude,
        "F_direction_y": force_y / force_magnitude,
        "Fx": force_x,
        "Fy": force_y,
        "r": radius,
        "inv_r": 1.0 / np.where(radius < 1e-10, 1e-10, radius),
        "r_squared": radius**2,
        "inv_r_squared": 1.0 / np.where(radius**2 < 1e-10, 1e-10, radius**2),
        "inv_r_cubed": 1.0 / np.where(radius**3 < 1e-10, 1e-10, radius**3),
        "x": x,
        "y": y,
    }
    if tuple(targets) != NEWTONIAN_PROBE_TARGETS or any(
        not bool(np.isfinite(value).all()) for value in targets.values()
    ):
        raise ValueError("Newtonian probe targets must be finite")
    return targets


def compute_k3_geometry_targets(
    orbital_params: Sequence[Mapping[str, object]],
    orbital_identities: np.ndarray,
    *,
    time_steps: int,
) -> dict[str, np.ndarray]:
    """Map identities to the exact released orbital-geometry probe targets."""
    if (
        type(orbital_identities) is not np.ndarray
        or orbital_identities.dtype != np.int64
        or orbital_identities.ndim != 1
        or len(orbital_identities) < 1
        or type(time_steps) is not int
        or time_steps < 1
        or len(orbital_params) < 1
        or int(orbital_identities.min()) < 0
        or int(orbital_identities.max()) >= len(orbital_params)
    ):
        raise ValueError("orbital identities or time_steps are invalid")
    base_names = GEOMETRY_PROBE_TARGETS[:11]
    values: dict[str, np.ndarray] = {}
    for name in base_names:
        try:
            per_sample = np.asarray(
                [
                    orbital_params[int(identity)][name]
                    for identity in orbital_identities
                ],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"missing or invalid orbital target {name}") from exc
        values[name] = np.repeat(per_sample[:, None], time_steps, axis=1)
    values["1/a"] = 1.0 / values["a"]
    values["1/a^2"] = 1.0 / (values["a"] ** 2)
    values["1/b"] = 1.0 / values["b"]
    values["1/b^2"] = 1.0 / (values["b"] ** 2)
    if tuple(values) != GEOMETRY_PROBE_TARGETS or any(
        value.shape != (len(orbital_identities), time_steps)
        or not bool(np.isfinite(value).all())
        for value in values.values()
    ):
        raise ValueError(
            "geometry probe targets must be finite and dimensionally aligned"
        )
    return values


PINNED_K3_SOURCE_SHA256 = (
    ("model_cv.py", "8113ffcb84f6953f4939b094aee8bc6b44a5181bda359cad114c15455323337f"),
    (
        "kepler_cv_blocksize.py",
        "19a50674a99e0718ff10ad65ecf7f7e4cc48095baf5d481e893cefde1d38025d",
    ),
)
_K3_SOURCE_EXECUTION_LOCK = threading.RLock()
_K3_SOURCE_CAPABILITY_KEY = os.urandom(32)
_K3_SETTINGS_CAPABILITY_KEY = os.urandom(32)
_K3_SEQUENCE_CAPABILITY_KEY = os.urandom(32)


@dataclass(frozen=True, slots=True)
class K3Sources:
    """Authenticated pinned model/training modules and their exact identities."""

    model_module: ModuleType
    training_module: ModuleType
    commit: str
    manifest_sha256: str
    pinned_source_sha256: tuple[tuple[str, str], ...]
    hook_inventory: tuple[str, ...]
    upstream_root: Path
    manifest_path: Path
    _capability: bytes = field(repr=False)


@dataclass(frozen=True, slots=True)
class K3TrainingSettings:
    """Authenticated execution settings derived from one sealed source run."""

    source_run: K3RunConfig
    run_kind: str
    block_size: int
    device: str
    n_layer: int
    n_head: int
    n_embd: int
    input_dim: int
    attention_alpha: float
    bias: bool
    dropout: float
    n_steps: int
    learning_rate: float
    lr_drop_step: int
    lr_multiplier: float
    probe_frequency: int
    loss_mask: str
    effective_batch_size: int
    optimizer_betas: tuple[float, float]
    optimizer_epsilon: float
    weight_decay: float
    noise_scale: float
    seed: int
    _capability: bytes = field(repr=False)

    @property
    def confirmatory_eligible(self) -> bool:
        run = self.source_run
        return (
            _has_valid_settings_capability(self)
            and type(run) is K3RunConfig
            and self.run_kind in ("confirmatory", "sensitivity")
            and self.block_size == run.block_size
            and self.device == run.device == "cuda"
            and self.n_layer == run.n_layer
            and self.n_head == run.n_head
            and self.n_embd == run.n_embd
            and self.input_dim == run.input_dim
            and self.attention_alpha == run.attention_alpha
            and self.bias is run.bias
            and self.dropout == run.dropout
            and self.n_steps == run.n_steps
            and self.learning_rate == run.learning_rate
            and self.lr_drop_step == run.lr_drop_step
            and self.lr_multiplier == run.lr_multiplier
            and self.probe_frequency == run.probe_frequency
            and self.loss_mask == run.loss_mask
            and self.effective_batch_size == run.effective_batch_size
            and self.optimizer_betas == run.optimizer_betas
            and self.optimizer_epsilon == run.optimizer_epsilon
            and self.weight_decay == run.weight_decay
            and self.noise_scale == run.noise_scale
            and self.seed == run.seed
        )


@dataclass(frozen=True, slots=True)
class K3SequenceData:
    """Index-split tensors plus sequence-to-orbit provenance."""

    train_inputs: torch.Tensor
    train_targets: torch.Tensor
    test_inputs: torch.Tensor
    test_targets: torch.Tensor
    train_orbital_identities: np.ndarray
    test_orbital_identities: np.ndarray
    train_start_positions: np.ndarray
    test_start_positions: np.ndarray
    _content_sha256: str = field(repr=False)
    _capability: bytes = field(repr=False)


def _sequence_data_content_sha256(data: K3SequenceData) -> str:
    digest = hashlib.sha256()
    for name in (
        "train_inputs",
        "train_targets",
        "test_inputs",
        "test_targets",
    ):
        value = getattr(data, name)
        if type(value) is not torch.Tensor:
            raise ValueError("sequence data authentication failed")
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    for name in (
        "train_orbital_identities",
        "test_orbital_identities",
        "train_start_positions",
        "test_start_positions",
    ):
        value = getattr(data, name)
        if type(value) is not np.ndarray:
            raise ValueError("sequence data authentication failed")
        array = np.ascontiguousarray(value)
        digest.update(name.encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(repr(array.shape).encode("ascii"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _sequence_data_capability(data: K3SequenceData, content_sha256: str) -> bytes:
    payload = (
        content_sha256,
        tuple(
            id(getattr(data, name))
            for name in (
                "train_inputs",
                "train_targets",
                "test_inputs",
                "test_targets",
                "train_orbital_identities",
                "test_orbital_identities",
                "train_start_positions",
                "test_start_positions",
            )
        ),
    )
    return hmac.new(
        _K3_SEQUENCE_CAPABILITY_KEY,
        repr(payload).encode("utf-8"),
        hashlib.sha256,
    ).digest()


def _issue_sequence_data(data: K3SequenceData) -> K3SequenceData:
    content_sha256 = _sequence_data_content_sha256(data)
    return replace(
        data,
        _content_sha256=content_sha256,
        _capability=_sequence_data_capability(data, content_sha256),
    )


def _authenticate_sequence_data(data: K3SequenceData) -> K3SequenceData:
    if type(data) is not K3SequenceData:
        raise ValueError("sequence data authentication requires exact K3SequenceData")
    observed_sha256 = _sequence_data_content_sha256(data)
    if (
        type(data._content_sha256) is not str
        or observed_sha256 != data._content_sha256
        or type(data._capability) is not bytes
        or not hmac.compare_digest(
            data._capability,
            _sequence_data_capability(data, observed_sha256),
        )
    ):
        raise ValueError("sequence data authentication failed")
    return data


def authenticate_k3_sequence_data(data: K3SequenceData) -> K3SequenceData:
    """Reject sequence data not issued intact by ``prepare_k3_sequence_data``."""
    return _authenticate_sequence_data(data)


def _clone_sequence_data(data: K3SequenceData) -> K3SequenceData:
    clone = K3SequenceData(
        train_inputs=data.train_inputs.clone(),
        train_targets=data.train_targets.clone(),
        test_inputs=data.test_inputs.clone(),
        test_targets=data.test_targets.clone(),
        train_orbital_identities=data.train_orbital_identities.copy(),
        test_orbital_identities=data.test_orbital_identities.copy(),
        train_start_positions=data.train_start_positions.copy(),
        test_start_positions=data.test_start_positions.copy(),
        _content_sha256="",
        _capability=b"",
    )
    return _issue_sequence_data(clone)


@dataclass(frozen=True, slots=True)
class K3TrainingResult:
    """Deterministic update trace and the exact initial/final checkpoint states."""

    train_losses: np.ndarray
    test_losses: np.ndarray
    learning_rates: np.ndarray
    final_train_batch_indices: np.ndarray
    final_test_batch_indices: np.ndarray
    initial_state_sha256: str
    final_state_sha256: str
    initial_model_state: dict[str, torch.Tensor]
    final_model_state: dict[str, torch.Tensor]


@dataclass(frozen=True, slots=True)
class K3ProbeSplitEvidence:
    """Raw split inputs sufficient to replay every final probe score."""

    sample_indices: np.ndarray
    orbital_identities: np.ndarray
    start_positions: np.ndarray
    activations: dict[str, np.ndarray]
    targets: dict[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class K3ProbeEvidence:
    """Complete paper-style and held-out tables plus their replay inputs."""

    step: int
    step_index: int
    update_count: int
    layer_labels: tuple[str, ...]
    target_labels: tuple[str, ...]
    scheme_labels: dict[str, str]
    estimator_settings: dict[str, object]
    train: K3ProbeSplitEvidence
    test: K3ProbeSplitEvidence
    paper_style: dict[str, dict[str, dict[str, float]]]
    held_out: dict[str, dict[str, dict[str, float]]]
    diagnostic_train_indices: np.ndarray
    diagnostic_test_indices: np.ndarray


@dataclass(frozen=True, slots=True)
class K3ProbeCurvePoint:
    """Historical scores and provenance without retaining raw activations."""

    step_index: int
    update_count: int
    train_sample_indices: np.ndarray
    train_orbital_identities: np.ndarray
    train_start_positions: np.ndarray
    test_sample_indices: np.ndarray
    test_orbital_identities: np.ndarray
    test_start_positions: np.ndarray
    diagnostic_train_indices: np.ndarray
    diagnostic_test_indices: np.ndarray
    paper_style: dict[str, dict[str, dict[str, float]]]
    held_out: dict[str, dict[str, dict[str, float]]]


@dataclass(frozen=True, slots=True)
class K3EvidenceRunBinding:
    """External authority binding one evidence archive to an exact K3 run."""

    run_config: K3RunConfig
    source_config_path: Path
    probe_sample_size: int
    dataset: K3Dataset
    sequence_data: K3SequenceData


def _validated_probe_split(
    *,
    label: str,
    sample_indices: np.ndarray,
    orbital_identities: np.ndarray,
    start_positions: np.ndarray,
    activations: Mapping[str, np.ndarray],
    targets: Mapping[str, np.ndarray],
    layer_labels: tuple[str, ...],
    target_labels: tuple[str, ...],
    n_embd: int,
) -> K3ProbeSplitEvidence:
    vectors = (sample_indices, orbital_identities, start_positions)
    if any(
        type(value) is not np.ndarray
        or value.dtype != np.int64
        or value.ndim != 1
        or len(value) < 2
        for value in vectors
    ) or not (len(sample_indices) == len(orbital_identities) == len(start_positions)):
        raise ValueError(f"{label} sample provenance dimension mismatch")
    if any(int(value.min()) < 0 for value in vectors):
        raise ValueError(f"{label} sample provenance values must be non-negative")
    if set(activations) != set(layer_labels) or set(targets) != set(target_labels):
        raise ValueError(f"{label} activation or target labels are incomplete")
    sample_count = len(sample_indices)
    time_steps: int | None = None
    feature_sizes: dict[str, int] = {}
    copied_activations: dict[str, np.ndarray] = {}
    for layer in layer_labels:
        value = activations[layer]
        expected_width = 4 * n_embd if layer.endswith("_mlp_hidden") else n_embd
        if (
            type(value) is not np.ndarray
            or value.ndim != 3
            or value.shape[0] != sample_count
            or value.shape[1] < 1
            or value.shape[2] < 1
            or not np.issubdtype(value.dtype, np.number)
            or not bool(np.isfinite(value).all())
        ):
            raise ValueError(f"{label} activation dimension or finite-value mismatch")
        if value.shape[2] != expected_width:
            raise ValueError(
                f"{label} activation feature dimension mismatch for {layer}"
            )
        if time_steps is None:
            time_steps = value.shape[1]
        elif value.shape[1] != time_steps:
            raise ValueError(f"{label} activation time dimension mismatch")
        feature_sizes[layer] = value.shape[2]
        copied_activations[layer] = value.copy()
    assert time_steps is not None
    copied_targets: dict[str, np.ndarray] = {}
    for target in target_labels:
        value = targets[target]
        if (
            type(value) is not np.ndarray
            or value.shape != (sample_count, time_steps)
            or not np.issubdtype(value.dtype, np.number)
        ):
            raise ValueError(f"{label} target dimension mismatch for {target}")
        copied = np.asarray(value, dtype=np.float64).copy()
        if not bool(np.isfinite(copied).all()):
            raise ValueError(f"{label} target values must be finite")
        copied_targets[target] = copied
    return K3ProbeSplitEvidence(
        sample_indices=sample_indices.copy(),
        orbital_identities=orbital_identities.copy(),
        start_positions=start_positions.copy(),
        activations=copied_activations,
        targets=copied_targets,
    )


def fit_k3_probe_evidence(
    *,
    step: int,
    n_embd: int,
    layer_labels: Sequence[str],
    train_sample_indices: np.ndarray,
    train_orbital_identities: np.ndarray,
    train_start_positions: np.ndarray,
    train_activations: Mapping[str, np.ndarray],
    train_targets: Mapping[str, np.ndarray],
    test_sample_indices: np.ndarray,
    test_orbital_identities: np.ndarray,
    test_start_positions: np.ndarray,
    test_activations: Mapping[str, np.ndarray],
    test_targets: Mapping[str, np.ndarray],
    diagnostic_train_indices: np.ndarray | None = None,
    diagnostic_test_indices: np.ndarray | None = None,
) -> K3ProbeEvidence:
    """Fit complete replay-exact resubstitution and held-out probe tables."""
    return _fit_k3_probe_evidence(
        step=step,
        n_embd=n_embd,
        layer_labels=layer_labels,
        train_sample_indices=train_sample_indices,
        train_orbital_identities=train_orbital_identities,
        train_start_positions=train_start_positions,
        train_activations=train_activations,
        train_targets=train_targets,
        test_sample_indices=test_sample_indices,
        test_orbital_identities=test_orbital_identities,
        test_start_positions=test_start_positions,
        test_activations=test_activations,
        test_targets=test_targets,
        diagnostic_train_indices=diagnostic_train_indices,
        diagnostic_test_indices=diagnostic_test_indices,
        batch_targets=False,
    )


def _fit_k3_historical_probe_evidence(
    *,
    step: int,
    n_embd: int,
    layer_labels: Sequence[str],
    train_sample_indices: np.ndarray,
    train_orbital_identities: np.ndarray,
    train_start_positions: np.ndarray,
    train_activations: Mapping[str, np.ndarray],
    train_targets: Mapping[str, np.ndarray],
    test_sample_indices: np.ndarray,
    test_orbital_identities: np.ndarray,
    test_start_positions: np.ndarray,
    test_activations: Mapping[str, np.ndarray],
    test_targets: Mapping[str, np.ndarray],
    diagnostic_train_indices: np.ndarray | None = None,
    diagnostic_test_indices: np.ndarray | None = None,
) -> K3ProbeEvidence:
    """Fit descriptive historical curves with one multi-output solve per layer."""
    return _fit_k3_probe_evidence(
        step=step,
        n_embd=n_embd,
        layer_labels=layer_labels,
        train_sample_indices=train_sample_indices,
        train_orbital_identities=train_orbital_identities,
        train_start_positions=train_start_positions,
        train_activations=train_activations,
        train_targets=train_targets,
        test_sample_indices=test_sample_indices,
        test_orbital_identities=test_orbital_identities,
        test_start_positions=test_start_positions,
        test_activations=test_activations,
        test_targets=test_targets,
        diagnostic_train_indices=diagnostic_train_indices,
        diagnostic_test_indices=diagnostic_test_indices,
        batch_targets=True,
    )


def _fit_k3_probe_evidence(
    *,
    step: int,
    n_embd: int,
    layer_labels: Sequence[str],
    train_sample_indices: np.ndarray,
    train_orbital_identities: np.ndarray,
    train_start_positions: np.ndarray,
    train_activations: Mapping[str, np.ndarray],
    train_targets: Mapping[str, np.ndarray],
    test_sample_indices: np.ndarray,
    test_orbital_identities: np.ndarray,
    test_start_positions: np.ndarray,
    test_activations: Mapping[str, np.ndarray],
    test_targets: Mapping[str, np.ndarray],
    diagnostic_train_indices: np.ndarray | None,
    diagnostic_test_indices: np.ndarray | None,
    batch_targets: bool,
) -> K3ProbeEvidence:
    """Fit complete resubstitution and identity-disjoint held-out probe tables."""
    if type(step) is not int or step < 0:
        raise ValueError("probe step must be a non-negative exact integer")
    if type(n_embd) is not int or n_embd < 1:
        raise ValueError("probe n_embd must be a positive exact integer")
    labels = tuple(layer_labels)
    if len(labels) != len(set(labels)):
        raise ValueError("duplicate layer labels are forbidden")
    if labels != CANONICAL_HOOK_INVENTORY:
        raise ValueError(
            "all 13 authenticated layer labels are required in canonical order"
        )
    diagnostic_vectors: list[np.ndarray] = []
    for label, value in (
        ("training", diagnostic_train_indices),
        ("held-out", diagnostic_test_indices),
    ):
        if value is None:
            diagnostic_vectors.append(np.empty(0, dtype=np.int64))
        elif (
            type(value) is not np.ndarray
            or value.dtype != np.int64
            or value.ndim != 1
            or bool((value < 0).any())
        ):
            raise ValueError(f"diagnostic {label} indices are invalid")
        else:
            diagnostic_vectors.append(value.copy())
    target_labels = NEWTONIAN_PROBE_TARGETS + GEOMETRY_PROBE_TARGETS
    train = _validated_probe_split(
        label="training",
        sample_indices=train_sample_indices,
        orbital_identities=train_orbital_identities,
        start_positions=train_start_positions,
        activations=train_activations,
        targets=train_targets,
        layer_labels=labels,
        target_labels=target_labels,
        n_embd=n_embd,
    )
    test = _validated_probe_split(
        label="held-out",
        sample_indices=test_sample_indices,
        orbital_identities=test_orbital_identities,
        start_positions=test_start_positions,
        activations=test_activations,
        targets=test_targets,
        layer_labels=labels,
        target_labels=target_labels,
        n_embd=n_embd,
    )
    if set(map(int, train.orbital_identities)) & set(map(int, test.orbital_identities)):
        raise ValueError("held-out orbital identity overlap is forbidden")
    for layer in labels:
        if train.activations[layer].shape[1:] != test.activations[layer].shape[1:]:
            raise ValueError("training and held-out activation dimensions must match")

    paper_style: dict[str, dict[str, dict[str, float]]] = {}
    held_out: dict[str, dict[str, dict[str, float]]] = {}
    estimator_kwargs: dict[str, object] = {
        "fit_intercept": True,
        "copy_X": True,
        "n_jobs": None,
        "positive": False,
    }
    batched_targets: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
    if batch_targets:
        target_columns: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for target in target_labels:
            train_target = train.targets[target]
            test_target = test.targets[target]
            vectors = (
                train_target.reshape(-1),
                train_target[:, -1],
                test_target.reshape(-1),
                test_target[:, -1],
            )
            if any(float(np.ptp(vector)) == 0.0 for vector in vectors):
                raise ValueError(f"constant probe target is invalid for {target}")
            target_columns.append(vectors)
        batched_targets = tuple(
            np.column_stack([columns[index] for columns in target_columns])
            for index in range(4)
        )
    for layer in labels:
        train_activation = train.activations[layer]
        test_activation = test.activations[layer]
        train_all = train_activation.reshape(-1, train_activation.shape[-1])
        test_all = test_activation.reshape(-1, test_activation.shape[-1])
        train_last = train_activation[:, -1, :]
        test_last = test_activation[:, -1, :]
        paper_style[layer] = {}
        held_out[layer] = {}
        if batched_targets is not None:
            train_targets_all, train_targets_last, _, _ = batched_targets
            all_probe = LinearRegression(**estimator_kwargs).fit(
                train_all, train_targets_all
            )
            last_probe = LinearRegression(**estimator_kwargs).fit(
                train_last, train_targets_last
            )
            predictions = (
                all_probe.predict(train_all),
                last_probe.predict(train_last),
                all_probe.predict(test_all),
                last_probe.predict(test_last),
            )
            fitted_values = (
                np.asarray(all_probe.coef_),
                np.asarray(all_probe.intercept_),
                np.asarray(last_probe.coef_),
                np.asarray(last_probe.intercept_),
                *predictions,
            )
            if any(not bool(np.isfinite(value).all()) for value in fitted_values):
                raise ValueError("probe coefficients and predictions must be finite")
            scores = np.stack(
                tuple(
                    np.asarray(
                        r2_score(expected, observed, multioutput="raw_values"),
                        dtype=np.float64,
                    )
                    for expected, observed in zip(
                        batched_targets, predictions, strict=True
                    )
                ),
                axis=0,
            )
            if scores.shape != (4, len(target_labels)) or not bool(
                np.isfinite(scores).all()
            ):
                raise ValueError("all probe R2 values must be finite")
            for target_index, target in enumerate(target_labels):
                training_r2, training_r2_last, held_out_r2, held_out_r2_last = map(
                    float, scores[:, target_index]
                )
                paper_style[layer][target] = {
                    "r2": training_r2,
                    "r2_last": training_r2_last,
                }
                held_out[layer][target] = {
                    "training_r2": training_r2,
                    "training_r2_last": training_r2_last,
                    "held_out_r2": held_out_r2,
                    "held_out_r2_last": held_out_r2_last,
                }
            continue
        for target in target_labels:
            train_target = train.targets[target]
            test_target = test.targets[target]
            target_vectors = (
                train_target.reshape(-1),
                train_target[:, -1],
                test_target.reshape(-1),
                test_target[:, -1],
            )
            if any(float(np.ptp(vector)) == 0.0 for vector in target_vectors):
                raise ValueError(f"constant probe target is invalid for {target}")
            all_probe = LinearRegression(**estimator_kwargs).fit(
                train_all, train_target.reshape(-1)
            )
            last_probe = LinearRegression(**estimator_kwargs).fit(
                train_last, train_target[:, -1]
            )
            training_r2 = float(all_probe.score(train_all, train_target.reshape(-1)))
            training_r2_last = float(last_probe.score(train_last, train_target[:, -1]))
            held_out_r2 = float(all_probe.score(test_all, test_target.reshape(-1)))
            held_out_r2_last = float(last_probe.score(test_last, test_target[:, -1]))
            fitted_values = (
                np.asarray(all_probe.coef_),
                np.asarray(all_probe.intercept_),
                np.asarray(last_probe.coef_),
                np.asarray(last_probe.intercept_),
                all_probe.predict(train_all),
                all_probe.predict(test_all),
                last_probe.predict(train_last),
                last_probe.predict(test_last),
            )
            if any(not bool(np.isfinite(value).all()) for value in fitted_values):
                raise ValueError("probe coefficients and predictions must be finite")
            scores = (training_r2, training_r2_last, held_out_r2, held_out_r2_last)
            if not bool(np.isfinite(scores).all()):
                raise ValueError("all probe R2 values must be finite")
            paper_style[layer][target] = {
                "r2": training_r2,
                "r2_last": training_r2_last,
            }
            held_out[layer][target] = {
                "training_r2": training_r2,
                "training_r2_last": training_r2_last,
                "held_out_r2": held_out_r2,
                "held_out_r2_last": held_out_r2_last,
            }
    return K3ProbeEvidence(
        step=step,
        step_index=step,
        update_count=step + 1,
        layer_labels=labels,
        target_labels=target_labels,
        scheme_labels={
            "paper_style": "in_sample_r2_resubstitution",
            "held_out": "held_out_r2_disjoint_orbital_identities",
        },
        estimator_settings={
            "estimator": "sklearn.linear_model.LinearRegression",
            "sklearn_version": version("scikit-learn"),
            "r2_score_force_finite": True,
            **estimator_kwargs,
        },
        train=train,
        test=test,
        paper_style=paper_style,
        held_out=held_out,
        diagnostic_train_indices=diagnostic_vectors[0],
        diagnostic_test_indices=diagnostic_vectors[1],
    )


_CLAIM_FAMILIES = {
    "newtonian": ("F_magnitude", "Fx", "Fy"),
    "keplerian": ("a", "b", "LRL_x", "LRL_y"),
}


def summarize_k3_probe_evidence(evidence: K3ProbeEvidence) -> dict[str, Any]:
    """Apply sealed paper and held-out layer selection and family reductions."""
    if type(evidence) is not K3ProbeEvidence:
        raise ValueError("evidence must be exact K3ProbeEvidence")
    paper_targets: dict[str, dict[str, object]] = {}
    held_targets: dict[str, dict[str, object]] = {}
    for target in evidence.target_labels:
        paper_candidates = []
        held_candidates = []
        for layer in evidence.layer_labels:
            try:
                paper_score = float(evidence.paper_style[layer][target]["r2_last"])
                training_score = float(
                    evidence.held_out[layer][target]["training_r2_last"]
                )
                held_score = float(evidence.held_out[layer][target]["held_out_r2_last"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("probe score table is incomplete") from exc
            if not bool(np.isfinite((paper_score, training_score, held_score)).all()):
                raise ValueError("probe R2 values must be finite")
            paper_candidates.append((paper_score, layer))
            held_candidates.append((training_score, layer, held_score))
        paper_score, paper_layer = max(paper_candidates, key=lambda value: value[0])
        training_score, held_layer, held_score = max(
            held_candidates, key=lambda value: value[0]
        )
        paper_ties = tuple(
            layer for score, layer in paper_candidates if score == paper_score
        )
        held_ties = tuple(
            layer for score, layer, _ in held_candidates if score == training_score
        )
        paper_targets[target] = {
            "selected_layer": paper_layer,
            "tied_layers": paper_ties,
            "r2_last": paper_score,
        }
        held_targets[target] = {
            "selected_layer": held_layer,
            "tied_layers": held_ties,
            "training_r2_last": training_score,
            "held_out_r2_last": held_score,
        }

    def family_summaries(
        targets: Mapping[str, Mapping[str, object]], score_key: str
    ) -> dict[str, dict[str, float]]:
        summaries: dict[str, dict[str, float]] = {}
        for family, names in _CLAIM_FAMILIES.items():
            scores = np.asarray(
                [targets[name][score_key] for name in names], dtype=float
            )
            if not bool(np.isfinite(scores).all()):
                raise ValueError("family R2 values must be finite")
            summaries[family] = {
                "mean_r2_last": float(np.mean(scores)),
                "minimum_r2_last": float(np.min(scores)),
            }
        return summaries

    return {
        "paper_style": {
            "selection": "best_layer_maximum_r2_last_per_target",
            "targets": paper_targets,
            "families": family_summaries(paper_targets, "r2_last"),
        },
        "held_out": {
            "selection": "training_r2_last_selected_layer",
            "targets": held_targets,
            "families": family_summaries(held_targets, "held_out_r2_last"),
        },
    }


K3_EVIDENCE_SCHEMA_VERSION = 1
_K3_PAPER_SCORE_NAMES = ("r2", "r2_last")
_K3_HELD_SCORE_NAMES = (
    "training_r2",
    "training_r2_last",
    "held_out_r2",
    "held_out_r2_last",
)


def _authenticate_k3_evidence_binding(
    binding: K3EvidenceRunBinding,
) -> tuple[K3RunConfig, K3Dataset, K3SequenceData]:
    if type(binding) is not K3EvidenceRunBinding:
        raise ValueError("binding must be exact K3EvidenceRunBinding")
    if not isinstance(binding.source_config_path, Path):
        raise ValueError("binding source_config_path must be a Path")
    if type(binding.probe_sample_size) is not int or binding.probe_sample_size < 2:
        raise ValueError(
            "binding probe_sample_size must be an exact integer of at least two"
        )
    run_config = authenticate_k3_run_config(
        binding.run_config,
        source_config_path=binding.source_config_path,
    )
    dataset = authenticate_k3_dataset(binding.dataset)
    data = authenticate_k3_sequence_data(binding.sequence_data)
    if (
        dataset.metadata.num_trajectories
        != _expected_k3_dataset_trajectory_count(run_config)
        or dataset.metadata.num_points_per_trajectory
        != run_config.num_points_per_trajectory
    ):
        raise ValueError("authenticated dataset metadata does not match run config")
    expected_input_time = min(
        run_config.block_size, run_config.num_points_per_trajectory - 1
    )
    expected_target_time = (
        expected_input_time
        if run_config.block_size >= run_config.num_points_per_trajectory
        else 1
    )
    if any(
        tensor.ndim != 3
        or tensor.shape[1] != expected_time
        or tensor.shape[2] != run_config.input_dim
        for tensor, expected_time in (
            (data.train_inputs, expected_input_time),
            (data.test_inputs, expected_input_time),
            (data.train_targets, expected_target_time),
            (data.test_targets, expected_target_time),
        )
    ):
        raise ValueError(
            "authenticated sequence time dimension does not match run config"
        )
    canonical_sample_size = min(1000, len(data.train_inputs))
    if (
        run_config.run_kind in {"confirmatory", "sensitivity"}
        and binding.probe_sample_size != canonical_sample_size
    ):
        raise ValueError(
            "confirmatory or sensitivity probe_sample_size must equal canonical train-row sample"
        )
    return run_config, dataset, data


def _expected_k3_probe_steps(run_config: K3RunConfig) -> tuple[int, ...]:
    steps = tuple(
        range(
            0,
            run_config.n_steps,
            run_config.probe_frequency,
        )
    )
    final_step = run_config.n_steps - 1
    if not steps or steps[-1] != final_step:
        steps += (final_step,)
    return steps


def _validate_evidence_run_dimensions(
    evidence: K3ProbeEvidence,
    history: tuple[K3ProbeCurvePoint, ...],
    *,
    run_config: K3RunConfig,
    probe_sample_size: int,
) -> None:
    final_step = run_config.n_steps - 1
    if (
        type(evidence.step) is not int
        or type(evidence.step_index) is not int
        or type(evidence.update_count) is not int
        or evidence.step != final_step
        or evidence.step_index != final_step
        or evidence.update_count != run_config.n_steps
    ):
        raise ValueError("final evidence step must equal authenticated n_steps - 1")
    expected_steps = _expected_k3_probe_steps(run_config)
    if (
        len(history) != len(expected_steps)
        or tuple(point.step_index for point in history) != expected_steps
        or any(
            type(point.step_index) is not int
            or type(point.update_count) is not int
            or point.update_count != point.step_index + 1
            for point in history
        )
    ):
        raise ValueError("historical probe schedule does not match authenticated run")
    expected_time_steps = min(
        run_config.block_size,
        run_config.num_points_per_trajectory - 1,
    )
    for split in (evidence.train, evidence.test):
        if len(split.sample_indices) != probe_sample_size:
            raise ValueError(
                "final evidence sample rows do not match probe_sample_size"
            )
        for layer in evidence.layer_labels:
            activation = split.activations[layer]
            expected_width = (
                4 * run_config.n_embd
                if layer.endswith("_mlp_hidden")
                else run_config.n_embd
            )
            if activation.shape != (
                probe_sample_size,
                expected_time_steps,
                expected_width,
            ):
                raise ValueError(
                    "final evidence dimensions do not match authenticated run"
                )
        if any(
            target.shape != (probe_sample_size, expected_time_steps)
            for target in split.targets.values()
        ):
            raise ValueError("final target dimensions do not match authenticated run")


def _validate_evidence_trusted_sequence_rows(
    evidence: K3ProbeEvidence,
    history: tuple[K3ProbeCurvePoint, ...],
    *,
    sequence_data: K3SequenceData,
) -> None:
    def validate_rows(
        sample_indices: np.ndarray,
        orbital_identities: np.ndarray,
        start_positions: np.ndarray,
        *,
        split: str,
        prefix: str,
    ) -> None:
        trusted_identities = getattr(sequence_data, f"{split}_orbital_identities")
        trusted_starts = getattr(sequence_data, f"{split}_start_positions")
        if (
            bool((sample_indices < 0).any())
            or bool((sample_indices >= len(trusted_identities)).any())
            or not np.array_equal(
                orbital_identities, trusted_identities[sample_indices]
            )
            or not np.array_equal(start_positions, trusted_starts[sample_indices])
        ):
            raise ValueError(
                f"{prefix} {split} provenance does not match trusted sequence row"
            )

    for split in ("train", "test"):
        final_split = getattr(evidence, split)
        validate_rows(
            final_split.sample_indices,
            final_split.orbital_identities,
            final_split.start_positions,
            split=split,
            prefix="final",
        )
        for history_index, point in enumerate(history):
            validate_rows(
                getattr(point, f"{split}_sample_indices"),
                getattr(point, f"{split}_orbital_identities"),
                getattr(point, f"{split}_start_positions"),
                split=split,
                prefix=f"history[{history_index}]",
            )
        trusted_orbit_count = len(
            np.unique(getattr(sequence_data, f"{split}_orbital_identities"))
        )
        diagnostic_vectors = [
            ("final", getattr(evidence, f"diagnostic_{split}_indices")),
            *(
                (
                    f"history[{history_index}]",
                    getattr(point, f"diagnostic_{split}_indices"),
                )
                for history_index, point in enumerate(history)
            ),
        ]
        for prefix, diagnostic_indices in diagnostic_vectors:
            if bool((diagnostic_indices < 0).any()) or bool(
                (diagnostic_indices >= trusted_orbit_count).any()
            ):
                raise ValueError(
                    f"{prefix} {split} index exceeds trusted diagnostic orbit range"
                )


def _validate_evidence_trusted_physical_targets(
    evidence: K3ProbeEvidence,
    *,
    dataset: K3Dataset,
    sequence_data: K3SequenceData,
) -> None:
    orbital_keys = dataset.orbital_parameters.keys
    for split in ("train", "test"):
        final_split = getattr(evidence, split)
        positions = (
            getattr(sequence_data, f"{split}_inputs")[final_split.sample_indices]
            .detach()
            .cpu()
            .contiguous()
            .numpy()
        )
        expected_targets = compute_k3_newtonian_targets(positions)
        geometry: dict[str, np.ndarray] = {}
        for name in GEOMETRY_PROBE_TARGETS[:11]:
            column = orbital_keys.index(name)
            per_sample = dataset.orbital_parameters.values[
                final_split.orbital_identities,
                column,
            ]
            geometry[name] = np.repeat(per_sample[:, None], positions.shape[1], axis=1)
        geometry["1/a"] = 1.0 / geometry["a"]
        geometry["1/a^2"] = 1.0 / (geometry["a"] ** 2)
        geometry["1/b"] = 1.0 / geometry["b"]
        geometry["1/b^2"] = 1.0 / (geometry["b"] ** 2)
        expected_targets.update(geometry)
        for target in (*NEWTONIAN_PROBE_TARGETS, *GEOMETRY_PROBE_TARGETS):
            expected = np.asarray(expected_targets[target], dtype=np.float64)
            if not np.array_equal(final_split.targets[target], expected):
                raise ValueError(
                    f"final {split} {target} does not match trusted physical target"
                )


def _k3_text_array(value: str | Sequence[str]) -> np.ndarray:
    if isinstance(value, str):
        return np.asarray(value, dtype=f"<U{max(1, len(value))}")
    values = tuple(value)
    width = max((len(item) for item in values), default=1)
    return np.asarray(values, dtype=f"<U{width}")


def _k3_score_arrays(
    paper_style: Mapping[str, Mapping[str, Mapping[str, float]]],
    held_out: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    prefix: str,
    layer_labels: tuple[str, ...],
    target_labels: tuple[str, ...],
) -> dict[str, np.ndarray]:
    if set(paper_style) != set(layer_labels) or set(held_out) != set(layer_labels):
        raise ValueError("K3 evidence score layer inventory is incomplete")
    arrays = {
        f"{prefix}_paper_style_{name}": np.empty(
            (len(layer_labels), len(target_labels)), dtype=np.float64
        )
        for name in _K3_PAPER_SCORE_NAMES
    }
    arrays.update(
        {
            f"{prefix}_held_out_{name}": np.empty(
                (len(layer_labels), len(target_labels)), dtype=np.float64
            )
            for name in _K3_HELD_SCORE_NAMES
        }
    )
    for layer_index, layer in enumerate(layer_labels):
        if set(paper_style[layer]) != set(target_labels) or set(held_out[layer]) != set(
            target_labels
        ):
            raise ValueError("K3 evidence score target inventory is incomplete")
        for target_index, target in enumerate(target_labels):
            paper_scores = paper_style[layer][target]
            held_scores = held_out[layer][target]
            if set(paper_scores) != set(_K3_PAPER_SCORE_NAMES) or set(
                held_scores
            ) != set(_K3_HELD_SCORE_NAMES):
                raise ValueError("K3 evidence score metric inventory is incomplete")
            for name in _K3_PAPER_SCORE_NAMES:
                arrays[f"{prefix}_paper_style_{name}"][layer_index, target_index] = (
                    paper_scores[name]
                )
            for name in _K3_HELD_SCORE_NAMES:
                arrays[f"{prefix}_held_out_{name}"][layer_index, target_index] = (
                    held_scores[name]
                )
    if any(not bool(np.isfinite(array).all()) for array in arrays.values()):
        raise ValueError("K3 evidence score tables must be finite")
    return arrays


def _k3_summary_arrays(evidence: K3ProbeEvidence) -> dict[str, np.ndarray]:
    summary = summarize_k3_probe_evidence(evidence)
    layer_indices = {name: index for index, name in enumerate(evidence.layer_labels)}
    target_count = len(evidence.target_labels)
    paper_selected = np.empty(target_count, dtype=np.int64)
    paper_ties = np.zeros((target_count, len(evidence.layer_labels)), dtype=np.bool_)
    paper_scores = np.empty(target_count, dtype=np.float64)
    held_selected = np.empty(target_count, dtype=np.int64)
    held_ties = np.zeros((target_count, len(evidence.layer_labels)), dtype=np.bool_)
    held_training = np.empty(target_count, dtype=np.float64)
    held_scores = np.empty(target_count, dtype=np.float64)
    for target_index, target in enumerate(evidence.target_labels):
        paper = summary["paper_style"]["targets"][target]
        held = summary["held_out"]["targets"][target]
        paper_selected[target_index] = layer_indices[paper["selected_layer"]]
        held_selected[target_index] = layer_indices[held["selected_layer"]]
        for layer in paper["tied_layers"]:
            paper_ties[target_index, layer_indices[layer]] = True
        for layer in held["tied_layers"]:
            held_ties[target_index, layer_indices[layer]] = True
        paper_scores[target_index] = paper["r2_last"]
        held_training[target_index] = held["training_r2_last"]
        held_scores[target_index] = held["held_out_r2_last"]
    family_labels = ("newtonian", "keplerian")
    arrays: dict[str, np.ndarray] = {
        "summary_family_labels": _k3_text_array(family_labels),
        "summary_paper_selected_layer_index": paper_selected,
        "summary_paper_tie_mask": paper_ties,
        "summary_paper_r2_last": paper_scores,
        "summary_held_out_selected_layer_index": held_selected,
        "summary_held_out_tie_mask": held_ties,
        "summary_held_out_training_r2_last": held_training,
        "summary_held_out_r2_last": held_scores,
    }
    for scheme in ("paper_style", "held_out"):
        families = summary[scheme]["families"]
        arrays[f"summary_{scheme}_family_mean_r2_last"] = np.asarray(
            [families[name]["mean_r2_last"] for name in family_labels],
            dtype=np.float64,
        )
        arrays[f"summary_{scheme}_family_minimum_r2_last"] = np.asarray(
            [families[name]["minimum_r2_last"] for name in family_labels],
            dtype=np.float64,
        )
    return arrays


def serialize_k3_probe_evidence(
    evidence: K3ProbeEvidence,
    curve_points: Sequence[K3ProbeCurvePoint],
    *,
    binding: K3EvidenceRunBinding,
) -> bytes:
    """Return deterministic canonical NPZ bytes for one final probe and its curve."""
    run_config, dataset, data = _authenticate_k3_evidence_binding(binding)
    if type(evidence) is not K3ProbeEvidence:
        raise ValueError("evidence must be exact K3ProbeEvidence")
    expected_estimator_settings: dict[str, object] = {
        "estimator": "sklearn.linear_model.LinearRegression",
        "sklearn_version": version("scikit-learn"),
        "r2_score_force_finite": True,
        "fit_intercept": True,
        "copy_X": True,
        "n_jobs": None,
        "positive": False,
    }
    settings = evidence.estimator_settings
    if (
        type(settings) is not dict
        or set(settings) != set(expected_estimator_settings)
        or any(
            type(settings[name]) is not type(expected) or settings[name] != expected
            for name, expected in expected_estimator_settings.items()
        )
    ):
        raise ValueError("estimator settings must be exact canonical values")
    history = tuple(curve_points)
    if not history or any(type(point) is not K3ProbeCurvePoint for point in history):
        raise ValueError("curve_points must contain exact K3ProbeCurvePoint values")
    _validate_evidence_run_dimensions(
        evidence,
        history,
        run_config=run_config,
        probe_sample_size=binding.probe_sample_size,
    )
    _validate_evidence_trusted_sequence_rows(
        evidence,
        history,
        sequence_data=data,
    )
    _validate_evidence_trusted_physical_targets(
        evidence,
        dataset=dataset,
        sequence_data=data,
    )
    layers = evidence.layer_labels
    targets = evidence.target_labels
    run_config_json = canonical_k3_run_config_json(run_config)
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(K3_EVIDENCE_SCHEMA_VERSION, dtype=np.int64),
        "supports_claim_verdict": np.asarray(False, dtype=np.bool_),
        "run_config_json": _k3_text_array(run_config_json),
        "run_config_sha256": _k3_text_array(canonical_k3_run_config_sha256(run_config)),
        "source_config_sha256": _k3_text_array(run_config.source_config_sha256),
        "run_kind": _k3_text_array(run_config.run_kind),
        "block_size": np.asarray(run_config.block_size, dtype=np.int64),
        "n_steps": np.asarray(run_config.n_steps, dtype=np.int64),
        "probe_frequency": np.asarray(run_config.probe_frequency, dtype=np.int64),
        "probe_sample_size": np.asarray(binding.probe_sample_size, dtype=np.int64),
        "n_embd": np.asarray(run_config.n_embd, dtype=np.int64),
        "dataset_aggregate_sha256": _k3_text_array(dataset.manifest.aggregate_sha256),
        "sequence_content_sha256": _k3_text_array(data._content_sha256),
        "final_step": np.asarray(evidence.step, dtype=np.int64),
        "final_step_index": np.asarray(evidence.step_index, dtype=np.int64),
        "final_update_count": np.asarray(evidence.update_count, dtype=np.int64),
        "layer_labels": _k3_text_array(layers),
        "target_labels": _k3_text_array(targets),
        "scheme_keys": _k3_text_array(("paper_style", "held_out")),
        "scheme_labels": _k3_text_array(
            (
                evidence.scheme_labels.get("paper_style", ""),
                evidence.scheme_labels.get("held_out", ""),
            )
        ),
        "estimator_name": _k3_text_array(
            str(evidence.estimator_settings.get("estimator", ""))
        ),
        "estimator_sklearn_version": _k3_text_array(
            str(evidence.estimator_settings.get("sklearn_version", ""))
        ),
        "estimator_r2_score_force_finite": np.asarray(
            evidence.estimator_settings.get("r2_score_force_finite"), dtype=np.bool_
        ),
        "estimator_fit_intercept": np.asarray(
            evidence.estimator_settings.get("fit_intercept"), dtype=np.bool_
        ),
        "estimator_copy_X": np.asarray(
            evidence.estimator_settings.get("copy_X"), dtype=np.bool_
        ),
        "estimator_n_jobs_is_none": np.asarray(
            evidence.estimator_settings.get("n_jobs") is None, dtype=np.bool_
        ),
        "estimator_positive": np.asarray(
            evidence.estimator_settings.get("positive"), dtype=np.bool_
        ),
        "final_train_sample_indices": evidence.train.sample_indices,
        "final_train_orbital_identities": evidence.train.orbital_identities,
        "final_train_start_positions": evidence.train.start_positions,
        "final_test_sample_indices": evidence.test.sample_indices,
        "final_test_orbital_identities": evidence.test.orbital_identities,
        "final_test_start_positions": evidence.test.start_positions,
        "final_diagnostic_train_indices": evidence.diagnostic_train_indices,
        "final_diagnostic_test_indices": evidence.diagnostic_test_indices,
        "history_step": np.asarray(
            [point.step_index for point in history], dtype=np.int64
        ),
        "history_step_index": np.asarray(
            [point.step_index for point in history], dtype=np.int64
        ),
        "history_update_count": np.asarray(
            [point.update_count for point in history], dtype=np.int64
        ),
    }
    for split_name, split in (("train", evidence.train), ("test", evidence.test)):
        for index, layer in enumerate(layers):
            arrays[f"final_{split_name}_activation_{index:02d}"] = split.activations[
                layer
            ]
        for index, target in enumerate(targets):
            arrays[f"final_{split_name}_target_{index:02d}"] = split.targets[target]
    arrays.update(
        _k3_score_arrays(
            evidence.paper_style,
            evidence.held_out,
            prefix="final",
            layer_labels=layers,
            target_labels=targets,
        )
    )
    for name in ("sample_indices", "orbital_identities", "start_positions"):
        arrays[f"history_train_{name}"] = np.stack(
            [getattr(point, f"train_{name}") for point in history]
        )
        arrays[f"history_test_{name}"] = np.stack(
            [getattr(point, f"test_{name}") for point in history]
        )
    arrays["history_diagnostic_train_indices"] = np.stack(
        [point.diagnostic_train_indices for point in history]
    )
    arrays["history_diagnostic_test_indices"] = np.stack(
        [point.diagnostic_test_indices for point in history]
    )
    history_scores = [
        _k3_score_arrays(
            point.paper_style,
            point.held_out,
            prefix="history",
            layer_labels=layers,
            target_labels=targets,
        )
        for point in history
    ]
    for name in history_scores[0]:
        arrays[name] = np.stack([scores[name] for scores in history_scores])
    arrays.update(_k3_summary_arrays(evidence))

    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(
        archive_buffer, mode="w", compression=zipfile.ZIP_STORED
    ) as archive:
        for name in sorted(arrays):
            array = np.asarray(arrays[name])
            if array.ndim > 0:
                array = np.ascontiguousarray(array)
            if array.dtype == object:
                raise ValueError("object arrays are forbidden in K3 evidence")
            member_buffer = io.BytesIO()
            np.lib.format.write_array(member_buffer, array, allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(info, member_buffer.getvalue())
    return archive_buffer.getvalue()


def k3_crossover_direction_supported(
    *,
    newton_short: float,
    newton_long: float,
    kepler_short: float,
    kepler_long: float,
    high_threshold: float = 0.90,
    minimum_gap: float = 0.20,
) -> bool:
    """Check only the sealed positive crossover gates; no aggregate verdict is issued."""
    values = np.asarray(
        (
            newton_short,
            newton_long,
            kepler_short,
            kepler_long,
            high_threshold,
            minimum_gap,
        ),
        dtype=float,
    )
    if not bool(np.isfinite(values).all()) or high_threshold < 0 or minimum_gap < 0:
        raise ValueError(
            "crossover inputs and thresholds must be finite and non-negative"
        )
    return bool(
        newton_short >= high_threshold
        and kepler_long >= high_threshold
        and newton_short - newton_long >= minimum_gap
        and kepler_long - kepler_short >= minimum_gap
    )


def _settings_capability(settings: K3TrainingSettings) -> bytes:
    payload = tuple(
        (
            item.name,
            type(object.__getattribute__(settings, item.name)).__qualname__,
            repr(object.__getattribute__(settings, item.name)),
        )
        for item in fields(settings)
        if item.name != "_capability"
    )
    return hmac.new(
        _K3_SETTINGS_CAPABILITY_KEY,
        repr(payload).encode("utf-8"),
        hashlib.sha256,
    ).digest()


def _has_valid_settings_capability(settings: K3TrainingSettings) -> bool:
    try:
        capability = object.__getattribute__(settings, "_capability")
    except (AttributeError, TypeError):
        return False
    return type(capability) is bytes and hmac.compare_digest(
        capability, _settings_capability(settings)
    )


def _source_capability(sources: K3Sources) -> bytes:
    payload = (
        id(sources.model_module),
        id(sources.training_module),
        sources.commit,
        sources.manifest_sha256,
        sources.pinned_source_sha256,
        sources.hook_inventory,
        str(sources.upstream_root),
        str(sources.manifest_path),
    )
    return hmac.new(
        _K3_SOURCE_CAPABILITY_KEY,
        repr(payload).encode("utf-8"),
        hashlib.sha256,
    ).digest()


def _authenticate_k3_sources(sources: K3Sources) -> K3Sources:
    if (
        type(sources) is not K3Sources
        or type(sources._capability) is not bytes
        or not hmac.compare_digest(sources._capability, _source_capability(sources))
    ):
        raise ValueError("K3 source capability authentication failed")
    authenticated = load_verified_k3_sources(
        sources.upstream_root,
        sources.manifest_path,
    )
    expected_provenance = (
        sources.commit,
        sources.manifest_sha256,
        sources.pinned_source_sha256,
        sources.hook_inventory,
        sources.upstream_root,
        sources.manifest_path,
    )
    actual_provenance = (
        authenticated.commit,
        authenticated.manifest_sha256,
        authenticated.pinned_source_sha256,
        authenticated.hook_inventory,
        authenticated.upstream_root,
        authenticated.manifest_path,
    )
    if actual_provenance != expected_provenance:
        raise ValueError("K3 source capability provenance changed")
    return authenticated


def _validate_probe_sequence_provenance(
    *,
    data: K3SequenceData,
    settings: K3TrainingSettings,
    trajectories: np.ndarray,
    orbital_params: Sequence[Mapping[str, object]],
) -> None:
    """Bind every chopped sequence row back to authenticated trajectory bytes."""
    _validate_sequence_data(data, settings)
    if (
        type(trajectories) is not np.ndarray
        or trajectories.ndim != 3
        or trajectories.shape[1:] != (100, 2)
        or not np.issubdtype(trajectories.dtype, np.floating)
        or not bool(np.isfinite(trajectories).all())
        or (
            settings.confirmatory_eligible
            and len(trajectories)
            != _expected_k3_dataset_trajectory_count(settings.source_run)
        )
        or len(orbital_params) != len(trajectories)
    ):
        raise ValueError("probe trajectories or orbital rows are noncanonical")
    if len(data.train_inputs) != len(data.test_inputs):
        raise ValueError(
            "held-out probe requires equal train/test sequence-table sizes"
        )
    numpy_state = np.random.get_state()
    try:
        expected_data = prepare_k3_sequence_data(
            trajectories,
            block_size=settings.block_size,
            seed=settings.seed,
        )
    finally:
        np.random.set_state(numpy_state)
    tensor_fields = ("train_inputs", "train_targets", "test_inputs", "test_targets")
    array_fields = (
        "train_orbital_identities",
        "test_orbital_identities",
        "train_start_positions",
        "test_start_positions",
    )
    if any(
        not torch.equal(getattr(data, name), getattr(expected_data, name))
        for name in tensor_fields
    ) or any(
        not np.array_equal(getattr(data, name), getattr(expected_data, name))
        for name in array_fields
    ):
        raise ValueError(
            "sequence mapping does not match authenticated trajectory bytes"
        )

    split_identities: list[set[int]] = []
    for label, inputs, targets, identities, starts in (
        (
            "training",
            data.train_inputs,
            data.train_targets,
            data.train_orbital_identities,
            data.train_start_positions,
        ),
        (
            "held-out",
            data.test_inputs,
            data.test_targets,
            data.test_orbital_identities,
            data.test_start_positions,
        ),
    ):
        if (
            type(identities) is not np.ndarray
            or identities.dtype != np.int64
            or identities.shape != (len(inputs),)
            or type(starts) is not np.ndarray
            or starts.dtype != np.int64
            or starts.shape != (len(inputs),)
            or int(identities.min()) < 0
            or int(identities.max()) >= len(trajectories)
        ):
            raise ValueError(f"{label} sequence provenance arrays are invalid")
        pairs = set(zip(map(int, identities), map(int, starts), strict=True))
        if len(pairs) != len(inputs):
            raise ValueError(
                f"{label} base sequence identity/start mapping is duplicate"
            )
        if settings.block_size == 100:
            if not bool(np.all(starts == 0)):
                raise ValueError(f"{label} start positions are invalid")
            expected_inputs = trajectories[identities, :-1]
            expected_targets = trajectories[identities, 1:]
        else:
            if int(starts.min()) < 0 or int(starts.max()) > 99 - settings.block_size:
                raise ValueError(f"{label} start positions are invalid")
            offsets = np.arange(settings.block_size, dtype=np.int64)
            expected_inputs = trajectories[
                identities[:, None], starts[:, None] + offsets[None, :]
            ]
            expected_targets = trajectories[identities, starts + settings.block_size][
                :, None, :
            ]
        if not np.array_equal(
            inputs.numpy(), expected_inputs.astype(np.float32)
        ) or not np.array_equal(targets.numpy(), expected_targets.astype(np.float32)):
            raise ValueError(
                f"{label} sequence mapping does not match trajectory bytes"
            )
        split_identities.append(set(map(int, identities)))
    if split_identities[0] & split_identities[1]:
        raise ValueError("held-out orbital identity overlap is forbidden")


class K3ProbeCallback:
    """Callable collector for the exact post-test training boundary."""

    def __init__(
        self,
        *,
        sources: K3Sources,
        settings: K3TrainingSettings,
        source_config_path: Path,
        data: K3SequenceData,
        dataset: K3Dataset | None,
        trajectories: np.ndarray | None,
        orbital_params: Sequence[Mapping[str, object]] | None,
        sample_size: int | None,
    ) -> None:
        authenticated_sources = _authenticate_k3_sources(sources)
        authenticated_settings = _authenticate_training_settings(
            settings, source_config_path=source_config_path
        )
        if dataset is not None:
            if trajectories is not None or orbital_params is not None:
                raise ValueError(
                    "authenticated dataset cannot be mixed with loose arrays"
                )
            authenticated_dataset = authenticate_k3_dataset(dataset)
            resolved_trajectories = authenticated_dataset.trajectories
            table = authenticated_dataset.orbital_parameters
            resolved_orbital_params: Sequence[Mapping[str, object]] = tuple(
                dict(zip(table.keys, row, strict=True)) for row in table.values
            )
        elif authenticated_settings.confirmatory_eligible:
            raise ValueError("confirmatory probes require an authenticated K3Dataset")
        elif trajectories is None or orbital_params is None:
            raise ValueError("smoke probes require trajectories and orbital_params")
        else:
            resolved_trajectories = trajectories
            resolved_orbital_params = orbital_params
        _validate_probe_sequence_provenance(
            data=data,
            settings=authenticated_settings,
            trajectories=resolved_trajectories,
            orbital_params=resolved_orbital_params,
        )
        private_data = _clone_sequence_data(data)
        base_geometry_labels = GEOMETRY_PROBE_TARGETS[:11]
        private_orbital_params: Sequence[Mapping[str, object]] = tuple(
            {label: float(cast(Any, row[label])) for label in base_geometry_labels}
            for row in resolved_orbital_params
        )
        canonical_sample_size = min(1000, len(private_data.train_inputs))
        if sample_size is None:
            effective_sample_size = canonical_sample_size
        elif type(sample_size) is not int or sample_size < 2:
            raise ValueError(
                "probe sample_size must be an exact integer of at least two"
            )
        elif (
            authenticated_settings.confirmatory_eligible
            and sample_size != canonical_sample_size
        ):
            raise ValueError("confirmatory probe sample_size cannot be overridden")
        else:
            effective_sample_size = sample_size
        self._source_provenance = (
            authenticated_sources.commit,
            authenticated_sources.manifest_sha256,
            authenticated_sources.pinned_source_sha256,
            authenticated_sources.hook_inventory,
        )
        self._data = private_data
        self._orbital_params = private_orbital_params
        self._sample_size = effective_sample_size
        self._n_embd = authenticated_settings.n_embd
        self._probe_frequency = authenticated_settings.probe_frequency
        self._final_step = authenticated_settings.n_steps - 1
        self._n_train_orbits = len(set(map(int, data.train_orbital_identities)))
        self._n_test_orbits = len(set(map(int, data.test_orbital_identities)))
        self._model_id: int | None = None
        self._hooks: list[Any] = []
        self._activation_dict: dict[str, torch.Tensor] = {}
        self.evaluations: list[K3ProbeCurvePoint] = []
        self.final_evidence: K3ProbeEvidence | None = None

    def _ensure_hooks(self, model: Any) -> None:
        if self._model_id is not None:
            if id(model) != self._model_id:
                raise ValueError("probe callback cannot switch model identity")
            return
        model_sources = getattr(model, "_k3_authenticated_sources", None)
        authenticated = _authenticate_k3_sources(model_sources)
        provenance = (
            authenticated.commit,
            authenticated.manifest_sha256,
            authenticated.pinned_source_sha256,
            authenticated.hook_inventory,
        )
        if provenance != self._source_provenance:
            raise ValueError("probe callback model source provenance mismatch")
        model_config = getattr(model, "config", None)
        model_n_layer = getattr(model_config, "n_layer", None)
        if model_n_layer != 2:
            raise ValueError("probe callback requires the sealed two-layer model")
        authenticated.training_module.GPTConfigCV.n_layer = model_n_layer
        hooks, activation_dict = authenticated.training_module.setup_activation_hooks(
            model
        )
        if len(hooks) != len(CANONICAL_HOOK_INVENTORY):
            for hook in hooks:
                hook.remove()
            raise ValueError("probe callback hook count mismatch")
        self._model_id = id(model)
        self._hooks = list(hooks)
        self._activation_dict = activation_dict

    def _collect(
        self, model: Any, inputs: torch.Tensor, indices: torch.Tensor
    ) -> dict[str, np.ndarray]:
        self._activation_dict.clear()
        try:
            device = next(model.parameters()).device
        except (AttributeError, StopIteration) as exc:
            raise ValueError("probe model must expose parameters") from exc
        model.eval()
        with torch.no_grad():
            model.forward(inputs[indices].to(device), None)
        if len(self._activation_dict) != len(CANONICAL_HOOK_INVENTORY) or set(
            self._activation_dict
        ) != set(CANONICAL_HOOK_INVENTORY):
            raise ValueError("probe callback did not collect all authenticated layers")
        return {
            layer: self._activation_dict[layer].detach().cpu().numpy().copy()
            for layer in CANONICAL_HOOK_INVENTORY
        }

    def __call__(self, step: int, model: Any) -> None:
        if type(step) is not int or step < 0 or step > self._final_step:
            raise ValueError("probe callback step is outside the authenticated run")
        if step % self._probe_frequency != 0 and step != self._final_step:
            raise ValueError("probe callback step is not a sealed evaluation boundary")
        self._ensure_hooks(model)
        train_indices_tensor = torch.randint(
            0, len(self._data.train_inputs), (self._sample_size,)
        )
        test_indices_tensor = train_indices_tensor.clone()
        train_indices = train_indices_tensor.numpy().astype(np.int64, copy=True)
        test_indices = train_indices.copy()
        train_activations = self._collect(
            model, self._data.train_inputs, train_indices_tensor
        )
        test_activations = self._collect(
            model, self._data.test_inputs, test_indices_tensor
        )
        train_identities = self._data.train_orbital_identities[train_indices].copy()
        test_identities = self._data.test_orbital_identities[test_indices].copy()
        train_positions = self._data.train_inputs[train_indices].numpy()
        test_positions = self._data.test_inputs[test_indices].numpy()
        train_targets = {
            **compute_k3_newtonian_targets(train_positions),
            **compute_k3_geometry_targets(
                self._orbital_params,
                train_identities,
                time_steps=train_positions.shape[1],
            ),
        }
        test_targets = {
            **compute_k3_newtonian_targets(test_positions),
            **compute_k3_geometry_targets(
                self._orbital_params,
                test_identities,
                time_steps=test_positions.shape[1],
            ),
        }
        fit_evidence = (
            fit_k3_probe_evidence
            if step == self._final_step
            else _fit_k3_historical_probe_evidence
        )
        evidence = fit_evidence(
            step=step,
            n_embd=self._n_embd,
            layer_labels=CANONICAL_HOOK_INVENTORY,
            train_sample_indices=train_indices,
            train_orbital_identities=train_identities,
            train_start_positions=self._data.train_start_positions[
                train_indices
            ].copy(),
            train_activations=train_activations,
            train_targets=train_targets,
            test_sample_indices=test_indices,
            test_orbital_identities=test_identities,
            test_start_positions=self._data.test_start_positions[test_indices].copy(),
            test_activations=test_activations,
            test_targets=test_targets,
        )
        diagnostic_train_indices = (
            torch.randint(
                0,
                self._n_train_orbits,
                (min(500, self._n_train_orbits),),
            )
            .numpy()
            .astype(np.int64, copy=True)
        )
        diagnostic_test_indices = (
            torch.randint(
                0,
                self._n_test_orbits,
                (min(500, self._n_test_orbits),),
            )
            .numpy()
            .astype(np.int64, copy=True)
        )
        evidence = replace(
            evidence,
            diagnostic_train_indices=diagnostic_train_indices,
            diagnostic_test_indices=diagnostic_test_indices,
        )
        self.evaluations.append(
            K3ProbeCurvePoint(
                step_index=evidence.step_index,
                update_count=evidence.update_count,
                train_sample_indices=evidence.train.sample_indices.copy(),
                train_orbital_identities=evidence.train.orbital_identities.copy(),
                train_start_positions=evidence.train.start_positions.copy(),
                test_sample_indices=evidence.test.sample_indices.copy(),
                test_orbital_identities=evidence.test.orbital_identities.copy(),
                test_start_positions=evidence.test.start_positions.copy(),
                diagnostic_train_indices=diagnostic_train_indices.copy(),
                diagnostic_test_indices=diagnostic_test_indices.copy(),
                paper_style=evidence.paper_style,
                held_out=evidence.held_out,
            )
        )
        if step == self._final_step:
            self.final_evidence = evidence

    def close(self) -> None:
        """Remove authenticated hooks without discarding collected evidence."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self._activation_dict.clear()


def build_k3_probe_callback(
    *,
    sources: K3Sources,
    settings: K3TrainingSettings,
    source_config_path: Path,
    data: K3SequenceData,
    dataset: K3Dataset | None = None,
    trajectories: np.ndarray | None = None,
    orbital_params: Sequence[Mapping[str, object]] | None = None,
    sample_size: int | None = None,
) -> K3ProbeCallback:
    """Build the callable passed directly to ``train_k3_updates``."""
    return K3ProbeCallback(
        sources=sources,
        settings=settings,
        source_config_path=source_config_path,
        data=data,
        dataset=dataset,
        trajectories=trajectories,
        orbital_params=orbital_params,
        sample_size=sample_size,
    )


def _strict_value_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(actual) == len(expected) and all(
            _strict_value_equal(actual_item, expected_item)
            for actual_item, expected_item in zip(actual, expected, strict=True)
        )
    return bool(actual == expected)


def _authenticate_training_settings(
    settings: K3TrainingSettings, *, source_config_path: Path
) -> K3TrainingSettings:
    """Reconstruct settings from sealed config bytes and reject mutated instances."""
    if type(settings) is not K3TrainingSettings:
        raise ValueError(
            "K3 training settings authentication requires K3TrainingSettings"
        )
    if not _has_valid_settings_capability(settings):
        raise ValueError(
            "K3 training settings capability invalid; settings authentication failed"
        )
    run = authenticate_k3_run_config(
        settings.source_run,
        source_config_path=source_config_path,
    )
    if settings.run_kind in ("confirmatory", "sensitivity"):
        expected = build_k3_training_settings(
            run, source_config_path=source_config_path
        )
    elif settings.run_kind == "smoke":
        if run.run_kind == "smoke":
            expected = build_k3_training_settings(
                run, source_config_path=source_config_path
            )
        else:
            device_override = settings.device if settings.device != run.device else None
            n_steps_override = (
                settings.n_steps if settings.n_steps != run.n_steps else None
            )
            batch_override = (
                settings.effective_batch_size
                if settings.effective_batch_size != run.effective_batch_size
                else None
            )
            if all(
                value is None
                for value in (device_override, n_steps_override, batch_override)
            ):
                raise ValueError("K3 training settings authentication failed")
            expected = build_k3_training_settings(
                run,
                source_config_path=source_config_path,
                device_override=device_override,
                n_steps_override=n_steps_override,
                effective_batch_size_override=batch_override,
            )
    else:
        raise ValueError("K3 training settings authentication failed")
    if any(
        not _strict_value_equal(
            object.__getattribute__(settings, item.name),
            object.__getattribute__(expected, item.name),
        )
        for item in fields(expected)
    ):
        raise ValueError("K3 training settings authentication failed")
    return expected


def create_k3_model(
    sources: K3Sources,
    settings: K3TrainingSettings,
    *,
    source_config_path: Path,
) -> Any:
    """Instantiate the pinned continuous GPT from re-authenticated settings."""
    authenticated_sources = _authenticate_k3_sources(sources)
    authenticated = _authenticate_training_settings(
        settings,
        source_config_path=source_config_path,
    )
    torch.manual_seed(authenticated.seed)
    model = authenticated_sources.training_module.setup_model(
        block_size=authenticated.block_size,
        n_layer=authenticated.n_layer,
        n_embd=authenticated.n_embd,
        device=torch.device(authenticated.device),
    )
    model._k3_authenticated_sources = authenticated_sources
    return model


def _hash_state_dict(state_dict: Any) -> str:
    if not hasattr(state_dict, "items"):
        raise ValueError("model state must be a mapping")
    digest = hashlib.sha256()
    for name, tensor in sorted(state_dict.items()):
        if type(name) is not str or not isinstance(tensor, torch.Tensor):
            raise ValueError("model state must map string names to tensors")
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def hash_model_state(model: Any) -> str:
    """Hash ordered model tensors with names, dtypes, shapes, and raw bytes."""
    if not callable(getattr(model, "state_dict", None)):
        raise ValueError("model must expose state_dict()")
    return _hash_state_dict(model.state_dict())


def _clone_model_state(model: Any) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }


def _validate_sequence_data(data: K3SequenceData, settings: K3TrainingSettings) -> None:
    _authenticate_sequence_data(data)
    input_length = 99 if settings.block_size == 100 else settings.block_size
    target_length = 99 if settings.block_size == 100 else 1
    tensor_specs = (
        ("train_inputs", data.train_inputs, input_length),
        ("train_targets", data.train_targets, target_length),
        ("test_inputs", data.test_inputs, input_length),
        ("test_targets", data.test_targets, target_length),
    )
    for name, tensor, sequence_length in tensor_specs:
        if (
            type(tensor) is not torch.Tensor
            or tensor.dtype != torch.float32
            or tensor.device.type != "cpu"
            or tensor.ndim != 3
            or tuple(tensor.shape[1:]) != (sequence_length, settings.input_dim)
            or len(tensor) < 1
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError(f"{name} has noncanonical shape, dtype, device, or values")
    if len(data.train_inputs) != len(data.train_targets) or len(
        data.test_inputs
    ) != len(data.test_targets):
        raise ValueError("K3 input and target counts must match")


def train_k3_updates(
    model: Any,
    data: K3SequenceData,
    *,
    sources: K3Sources,
    settings: K3TrainingSettings,
    source_config_path: Path,
    post_test_callback: Callable[[int, Any], None] | None = None,
) -> K3TrainingResult:
    """Run pinned updates, exposing the exact post-test probe/RNG boundary."""
    authenticated_sources = _authenticate_k3_sources(sources)
    authenticated = _authenticate_training_settings(
        settings,
        source_config_path=source_config_path,
    )
    if post_test_callback is not None and not callable(post_test_callback):
        raise ValueError("post_test_callback must be callable or None")
    _validate_sequence_data(data, authenticated)
    data = _clone_sequence_data(data)
    model_config = getattr(model, "config", None)
    expected_model_config = {
        "block_size": authenticated.block_size,
        "n_layer": authenticated.n_layer,
        "n_head": authenticated.n_head,
        "n_embd": authenticated.n_embd,
        "dropout": authenticated.dropout,
        "bias": authenticated.bias,
        "input_dim": authenticated.input_dim,
        "attention_alpha": authenticated.attention_alpha,
    }
    if model_config is None or any(
        not _strict_value_equal(getattr(model_config, name, None), value)
        for name, value in expected_model_config.items()
    ):
        raise ValueError("model configuration does not match K3 training settings")
    try:
        model_device = next(model.parameters()).device.type
    except (AttributeError, StopIteration) as exc:
        raise ValueError("model must expose parameters") from exc
    if model_device != torch.device(authenticated.device).type:
        raise ValueError("model device does not match K3 training settings")

    initial_model_state = _clone_model_state(model)
    initial_state_sha256 = _hash_state_dict(initial_model_state)
    np.random.seed(authenticated.seed)
    torch.manual_seed(authenticated.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=authenticated.learning_rate,
        betas=authenticated.optimizer_betas,
        eps=authenticated.optimizer_epsilon,
        weight_decay=authenticated.weight_decay,
    )
    train_losses = np.empty(authenticated.n_steps, dtype=np.float64)
    test_losses = np.empty(authenticated.n_steps, dtype=np.float64)
    learning_rates = np.empty(authenticated.n_steps, dtype=np.float64)
    final_train_batch_indices = np.empty(0, dtype=np.int64)
    final_test_batch_indices = np.empty(0, dtype=np.int64)
    model.train()

    for step in range(authenticated.n_steps):
        if step == authenticated.n_steps // 2:
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] *= authenticated.lr_multiplier
        learning_rates[step] = float(optimizer.param_groups[0]["lr"])

        indices = torch.randint(
            0,
            len(data.train_inputs),
            (authenticated.effective_batch_size,),
        )
        final_train_batch_indices = indices.numpy().astype(np.int64, copy=True)
        batch_inputs = data.train_inputs[indices].to(authenticated.device)
        batch_targets = data.train_targets[indices].to(authenticated.device)
        noised_inputs = batch_inputs + (
            torch.randn_like(batch_inputs) * authenticated.noise_scale
        )
        predictions, _ = model.forward(noised_inputs, None)
        train_loss = authenticated_sources.training_module.compute_loss_with_mask(
            predictions,
            batch_targets,
            loss_mask=authenticated.loss_mask,
        )
        train_loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        train_losses[step] = train_loss.item()

        with torch.no_grad():
            indices = torch.randint(
                0,
                len(data.test_inputs),
                (authenticated.effective_batch_size,),
            )
            final_test_batch_indices = indices.numpy().astype(np.int64, copy=True)
            batch_inputs = data.test_inputs[indices].to(authenticated.device)
            batch_targets = data.test_targets[indices].to(authenticated.device)
            predictions, _ = model.forward(batch_inputs, None)
            test_loss = authenticated_sources.training_module.compute_loss_with_mask(
                predictions,
                batch_targets,
                loss_mask=authenticated.loss_mask,
            )
            test_losses[step] = test_loss.item()

        if post_test_callback is not None and (
            step % authenticated.probe_frequency == 0
            or step == authenticated.n_steps - 1
        ):
            post_test_callback(step, model)

    final_model_state = _clone_model_state(model)
    final_state_sha256 = _hash_state_dict(final_model_state)
    return K3TrainingResult(
        train_losses=train_losses,
        test_losses=test_losses,
        learning_rates=learning_rates,
        final_train_batch_indices=final_train_batch_indices,
        final_test_batch_indices=final_test_batch_indices,
        initial_state_sha256=initial_state_sha256,
        final_state_sha256=final_state_sha256,
        initial_model_state=initial_model_state,
        final_model_state=final_model_state,
    )


_K3_CHECKPOINT_KEYS = {
    "schema_version",
    "settings",
    "initial_model",
    "model",
    "initial_state_sha256",
    "final_state_sha256",
    "train_losses",
    "test_losses",
    "learning_rates",
    "final_train_batch_indices",
    "final_test_batch_indices",
}


def _checkpoint_settings(settings: K3TrainingSettings) -> dict[str, object]:
    return {
        "source_config_sha256": settings.source_run.source_config_sha256,
        "run_kind": settings.run_kind,
        "block_size": settings.block_size,
        "device": settings.device,
        "n_layer": settings.n_layer,
        "n_head": settings.n_head,
        "n_embd": settings.n_embd,
        "input_dim": settings.input_dim,
        "attention_alpha": settings.attention_alpha,
        "bias": settings.bias,
        "dropout": settings.dropout,
        "n_steps": settings.n_steps,
        "learning_rate": settings.learning_rate,
        "lr_drop_step": settings.lr_drop_step,
        "lr_multiplier": settings.lr_multiplier,
        "probe_frequency": settings.probe_frequency,
        "loss_mask": settings.loss_mask,
        "effective_batch_size": settings.effective_batch_size,
        "optimizer_betas": settings.optimizer_betas,
        "optimizer_epsilon": settings.optimizer_epsilon,
        "weight_decay": settings.weight_decay,
        "noise_scale": settings.noise_scale,
        "seed": settings.seed,
    }


def _expected_model_state_schema(
    settings: K3TrainingSettings,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    embedding = settings.n_embd
    schema = {
        "transformer.wpe.weight": (
            (settings.block_size, embedding),
            torch.float32,
        ),
        "transformer.ln_f.weight": ((embedding,), torch.float32),
        "transformer.ln_f.bias": ((embedding,), torch.float32),
        "input_embedding.weight": (
            (embedding, settings.input_dim),
            torch.float32,
        ),
        "input_embedding.bias": ((embedding,), torch.float32),
        "output_head.weight": (
            (settings.input_dim, embedding),
            torch.float32,
        ),
        "output_head.bias": ((settings.input_dim,), torch.float32),
    }
    for layer in range(settings.n_layer):
        prefix = f"transformer.h.{layer}"
        schema.update(
            {
                f"{prefix}.ln_1.weight": ((embedding,), torch.float32),
                f"{prefix}.ln_1.bias": ((embedding,), torch.float32),
                f"{prefix}.attn.bias": (
                    (1, 1, settings.block_size, settings.block_size),
                    torch.float32,
                ),
                f"{prefix}.attn.c_attn.weight": (
                    (3 * embedding, embedding),
                    torch.float32,
                ),
                f"{prefix}.attn.c_attn.bias": ((3 * embedding,), torch.float32),
                f"{prefix}.attn.c_proj.weight": (
                    (embedding, embedding),
                    torch.float32,
                ),
                f"{prefix}.attn.c_proj.bias": ((embedding,), torch.float32),
                f"{prefix}.ln_2.weight": ((embedding,), torch.float32),
                f"{prefix}.ln_2.bias": ((embedding,), torch.float32),
                f"{prefix}.mlp.c_fc.weight": (
                    (4 * embedding, embedding),
                    torch.float32,
                ),
                f"{prefix}.mlp.c_fc.bias": ((4 * embedding,), torch.float32),
                f"{prefix}.mlp.c_proj.weight": (
                    (embedding, 4 * embedding),
                    torch.float32,
                ),
                f"{prefix}.mlp.c_proj.bias": ((embedding,), torch.float32),
            }
        )
    return schema


def _validate_checkpoint_state(
    state: Any,
    *,
    label: str,
    settings: K3TrainingSettings,
) -> dict[str, torch.Tensor]:
    if type(state) is not dict:
        raise ValueError(f"checkpoint {label} must be an exact tensor dictionary")
    schema = _expected_model_state_schema(settings)
    if set(state) != set(schema) or any(type(name) is not str for name in state):
        raise ValueError(f"checkpoint {label} keys do not match the pinned model")
    for name, (shape, dtype) in schema.items():
        tensor = state[name]
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tuple(tensor.shape) != shape
            or tensor.dtype != dtype
        ):
            raise ValueError(f"checkpoint {label} tensor schema mismatch for {name}")
    return state


def _expected_learning_rates(settings: K3TrainingSettings) -> np.ndarray:
    rates = np.empty(settings.n_steps, dtype=np.float64)
    learning_rate = settings.learning_rate
    for step in range(settings.n_steps):
        if step == settings.n_steps // 2:
            learning_rate *= settings.lr_multiplier
        rates[step] = learning_rate
    return rates


def _validate_checkpoint_payload(
    payload: Any, *, settings: K3TrainingSettings
) -> dict[str, Any]:
    if (
        type(payload) is not dict
        or set(payload) != _K3_CHECKPOINT_KEYS
        or any(type(key) is not str for key in payload)
    ):
        raise ValueError("K3 checkpoint top-level schema mismatch")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != 1:
        raise ValueError("K3 checkpoint schema_version must be exact integer 1")
    expected_settings = _checkpoint_settings(settings)
    saved_settings = payload["settings"]
    if (
        type(saved_settings) is not dict
        or set(saved_settings) != set(expected_settings)
        or any(
            not _strict_value_equal(saved_settings[name], expected)
            for name, expected in expected_settings.items()
        )
    ):
        raise ValueError("K3 checkpoint settings do not match authenticated settings")
    initial_state = _validate_checkpoint_state(
        payload["initial_model"], label="initial_model", settings=settings
    )
    final_state = _validate_checkpoint_state(
        payload["model"], label="model", settings=settings
    )
    for name in initial_state:
        if (
            initial_state[name].shape != final_state[name].shape
            or initial_state[name].dtype != final_state[name].dtype
        ):
            raise ValueError(f"K3 checkpoint state mismatch for {name}")
    for key, state in (
        ("initial_state_sha256", initial_state),
        ("final_state_sha256", final_state),
    ):
        value = payload[key]
        if (
            type(value) is not str
            or len(value) != 64
            or value != _hash_state_dict(state)
        ):
            raise ValueError(f"K3 checkpoint {key} mismatch")

    tensor_specs = {
        "train_losses": ((settings.n_steps,), torch.float64),
        "test_losses": ((settings.n_steps,), torch.float64),
        "learning_rates": ((settings.n_steps,), torch.float64),
        "final_train_batch_indices": (
            (settings.effective_batch_size,),
            torch.int64,
        ),
        "final_test_batch_indices": (
            (settings.effective_batch_size,),
            torch.int64,
        ),
    }
    for name, (shape, dtype) in tensor_specs.items():
        tensor = payload[name]
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tuple(tensor.shape) != shape
            or tensor.dtype != dtype
        ):
            raise ValueError(f"K3 checkpoint tensor schema mismatch for {name}")
    if not bool(torch.isfinite(payload["train_losses"]).all()) or not bool(
        torch.isfinite(payload["test_losses"]).all()
    ):
        raise ValueError("K3 checkpoint losses must be finite")
    expected_rates = torch.from_numpy(_expected_learning_rates(settings))
    if not torch.equal(payload["learning_rates"], expected_rates):
        raise ValueError("K3 checkpoint learning-rate schedule mismatch")
    return payload


def load_k3_checkpoint(
    path: Path,
    *,
    settings: K3TrainingSettings,
    source_config_path: Path,
) -> dict[str, Any]:
    """Safely reload and validate a tensor-only K3 training checkpoint."""
    authenticated = _authenticate_training_settings(
        settings,
        source_config_path=source_config_path,
    )
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return _validate_checkpoint_payload(payload, settings=authenticated)


def save_k3_checkpoint(
    path: Path,
    *,
    model: Any,
    training: K3TrainingResult,
    settings: K3TrainingSettings,
    source_config_path: Path,
) -> None:
    """Write and immediately weights-only verify the exact K3 checkpoint schema."""
    authenticated = _authenticate_training_settings(
        settings,
        source_config_path=source_config_path,
    )
    if type(training) is not K3TrainingResult:
        raise ValueError("training must be exact K3TrainingResult")
    payload = {
        "schema_version": 1,
        "settings": _checkpoint_settings(authenticated),
        "initial_model": {
            name: tensor.detach().cpu().clone()
            for name, tensor in training.initial_model_state.items()
        },
        "model": {
            name: tensor.detach().cpu().clone()
            for name, tensor in training.final_model_state.items()
        },
        "initial_state_sha256": training.initial_state_sha256,
        "final_state_sha256": training.final_state_sha256,
        "train_losses": torch.from_numpy(training.train_losses.copy()),
        "test_losses": torch.from_numpy(training.test_losses.copy()),
        "learning_rates": torch.from_numpy(training.learning_rates.copy()),
        "final_train_batch_indices": torch.from_numpy(
            training.final_train_batch_indices.copy()
        ),
        "final_test_batch_indices": torch.from_numpy(
            training.final_test_batch_indices.copy()
        ),
    }
    _validate_checkpoint_payload(payload, settings=authenticated)
    if hash_model_state(model) != training.final_state_sha256:
        raise ValueError("live model does not match the final K3 training state")
    torch.save(payload, path)
    load_k3_checkpoint(
        path,
        settings=authenticated,
        source_config_path=source_config_path,
    )


def _authenticate_hook_structure(training_source: bytes) -> tuple[str, ...]:
    required_fragments = (
        b"activation_dict[f'block_{block_idx}_attn_output']",
        b"activation_dict[f'block_{block_idx}_after_attn_merge']",
        b"activation_dict[f'block_{block_idx}_mlp_output']",
        b"activation_dict[f'block_{block_idx}_after_mlp_merge']",
        b"activation_dict[f'block_{block_idx}_mlp_hidden']",
        b"activation_dict['input_embed']",
        b"activation_dict['after_pos_emb']",
        b"activation_dict['after_ln_f']",
    )
    if any(training_source.count(fragment) != 1 for fragment in required_fragments):
        raise RuntimeError("pinned K3 hook source structure is not canonical")
    if (
        training_source.count(b"register_forward_hook(") != 7
        or training_source.count(b"register_forward_pre_hook(") != 1
    ):
        raise RuntimeError("pinned K3 hook registration structure is not canonical")
    return CANONICAL_HOOK_INVENTORY


def load_verified_k3_sources(upstream_root: Path, manifest_path: Path) -> K3Sources:
    """Execute exact authenticated model/training bytes without bytecode caches."""
    upstream_root = Path(os.path.abspath(upstream_root))
    manifest_path = Path(os.path.abspath(manifest_path))
    manifest_bytes = k3_source._read_authenticated_file(
        manifest_path,
        label="canonical upstream manifest",
        expected_sha256=k3_source.CANONICAL_UPSTREAM_MANIFEST_SHA256,
    )
    manifest = upstream.load_manifest_bytes(manifest_bytes, source=str(manifest_path))
    if manifest.commit != k3_source.PINNED_UPSTREAM_COMMIT:
        raise RuntimeError("pinned K3 source commit is not canonical")
    report = upstream.verify_upstream(manifest, upstream_root)
    entries = {entry.path: entry for entry in manifest.files}
    authenticated_sources: dict[str, bytes] = {}
    for filename, expected_sha256 in PINNED_K3_SOURCE_SHA256:
        entry = entries.get(filename)
        if entry is None or entry.sha256 != expected_sha256:
            raise RuntimeError(f"pinned K3 manifest entry mismatch for {filename}")
        authenticated_sources[filename] = k3_source._read_authenticated_file(
            upstream_root / filename,
            label=f"pinned K3 source {filename}",
            expected_sha256=expected_sha256,
            expected_size=entry.size_bytes,
        )
    hook_inventory = _authenticate_hook_structure(
        authenticated_sources["kepler_cv_blocksize.py"]
    )
    upstream.verify_upstream(manifest, upstream_root)

    with _K3_SOURCE_EXECUTION_LOCK:
        numpy_rng_state = np.random.get_state()
        torch_rng_state = torch.random.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        )
        missing = object()
        previous_model_cv = sys.modules.get("model_cv", missing)
        try:
            model_module = k3_source._load_module(
                "_kepler_newton_k3_model_cv",
                upstream_root / "model_cv.py",
                authenticated_sources["model_cv.py"],
            )
            sys.modules["model_cv"] = model_module
            training_module = k3_source._load_module(
                "_kepler_newton_k3_training",
                upstream_root / "kepler_cv_blocksize.py",
                authenticated_sources["kepler_cv_blocksize.py"],
            )
        finally:
            if previous_model_cv is missing:
                sys.modules.pop("model_cv", None)
            else:
                sys.modules["model_cv"] = cast(Any, previous_model_cv)
            np.random.set_state(numpy_rng_state)
            torch.random.set_rng_state(torch_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
    upstream.verify_upstream(manifest, upstream_root)
    sources = K3Sources(
        model_module=model_module,
        training_module=training_module,
        commit=report.commit,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        pinned_source_sha256=PINNED_K3_SOURCE_SHA256,
        hook_inventory=hook_inventory,
        upstream_root=upstream_root,
        manifest_path=manifest_path,
        _capability=b"",
    )
    return replace(sources, _capability=_source_capability(sources))


def effective_batch_size(base_batch_size: int, block_size: int) -> int:
    """Apply the released K3 ``batch_size * 100 // block_size`` scaling."""
    if type(base_batch_size) is not int or base_batch_size < 1:
        raise ValueError("base_batch_size must be a positive exact integer")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive exact integer")
    return base_batch_size * 100 // block_size


def build_k3_training_settings(
    run_config: K3RunConfig,
    *,
    source_config_path: Path,
    device_override: str | None = None,
    n_steps_override: int | None = None,
    effective_batch_size_override: int | None = None,
) -> K3TrainingSettings:
    """Re-authenticate and project a sealed run, marking every override as smoke."""
    run = authenticate_k3_run_config(
        run_config,
        source_config_path=source_config_path,
    )
    if device_override is not None and (
        type(device_override) is not str or device_override != "cpu"
    ):
        raise ValueError("device_override must be exact string 'cpu'")
    if n_steps_override is not None and (
        type(n_steps_override) is not int or n_steps_override < 1
    ):
        raise ValueError("n_steps_override must be a positive exact integer")
    if effective_batch_size_override is not None and (
        type(effective_batch_size_override) is not int
        or effective_batch_size_override < 1
    ):
        raise ValueError(
            "effective_batch_size_override must be a positive exact integer"
        )
    overridden = any(
        value is not None
        for value in (
            device_override,
            n_steps_override,
            effective_batch_size_override,
        )
    )
    device = run.device if device_override is None else device_override
    n_steps = run.n_steps if n_steps_override is None else n_steps_override
    batch_size = (
        run.effective_batch_size
        if effective_batch_size_override is None
        else effective_batch_size_override
    )
    settings = K3TrainingSettings(
        source_run=run,
        run_kind="smoke" if overridden else run.run_kind,
        block_size=run.block_size,
        device=device,
        n_layer=run.n_layer,
        n_head=run.n_head,
        n_embd=run.n_embd,
        input_dim=run.input_dim,
        attention_alpha=run.attention_alpha,
        bias=run.bias,
        dropout=run.dropout,
        n_steps=n_steps,
        learning_rate=run.learning_rate,
        lr_drop_step=n_steps // 2 if n_steps_override is not None else run.lr_drop_step,
        lr_multiplier=run.lr_multiplier,
        probe_frequency=run.probe_frequency,
        loss_mask=run.loss_mask,
        effective_batch_size=batch_size,
        optimizer_betas=run.optimizer_betas,
        optimizer_epsilon=run.optimizer_epsilon,
        weight_decay=run.weight_decay,
        noise_scale=run.noise_scale,
        seed=run.seed,
        _capability=b"",
    )
    return replace(settings, _capability=_settings_capability(settings))


def _chop_split(
    trajectories: np.ndarray,
    *,
    identity_offset: int,
    block_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    num_trajectories, num_points, _ = trajectories.shape
    if block_size >= num_points:
        inputs = trajectories[:, :-1]
        targets = trajectories[:, 1:]
        identities = np.arange(
            identity_offset, identity_offset + num_trajectories, dtype=np.int64
        )
        starts = np.zeros(num_trajectories, dtype=np.int64)
    else:
        np.random.seed(seed)
        sequence_length = block_size + 1
        max_start = num_points - sequence_length + 1
        sequences_per_trajectory = num_points // block_size
        input_sequences: list[np.ndarray] = []
        target_sequences: list[np.ndarray] = []
        sequence_identities: list[int] = []
        start_positions: list[int] = []
        for local_identity, trajectory in enumerate(trajectories):
            if max_start <= sequences_per_trajectory:
                selected_starts = np.arange(max_start)
            else:
                selected_starts = np.random.choice(
                    max_start,
                    size=sequences_per_trajectory,
                    replace=False,
                )
            for start in selected_starts:
                start_index = int(start)
                input_sequences.append(
                    trajectory[start_index : start_index + block_size]
                )
                target_sequences.append(
                    trajectory[start_index + block_size : start_index + block_size + 1]
                )
                sequence_identities.append(identity_offset + local_identity)
                start_positions.append(start_index)
        inputs = np.asarray(input_sequences)
        targets = np.asarray(target_sequences)
        identities = np.asarray(sequence_identities, dtype=np.int64)
        starts = np.asarray(start_positions, dtype=np.int64)
    return (
        torch.from_numpy(inputs).float(),
        torch.from_numpy(targets).float(),
        identities,
        starts,
    )


def prepare_k3_sequence_data(
    trajectories: np.ndarray, *, block_size: int, seed: int
) -> K3SequenceData:
    """Apply the released index split and deterministic train/test chopping."""
    if type(trajectories) is not np.ndarray:
        raise ValueError("trajectories must be an exact numpy.ndarray")
    if (
        trajectories.ndim != 3
        or trajectories.shape[0] < 2
        or trajectories.shape[0] % 2 != 0
        or trajectories.shape[1:] != (100, 2)
        or not np.issubdtype(trajectories.dtype, np.floating)
        or not bool(np.isfinite(trajectories).all())
    ):
        raise ValueError("trajectories must be a finite even (N, 100, 2) float array")
    if type(block_size) is not int or not 1 <= block_size <= 100:
        raise ValueError("block_size must be an exact integer in [1, 100]")
    if type(seed) is not int:
        raise ValueError("seed must be an exact integer")

    midpoint = trajectories.shape[0] // 2
    train = _chop_split(
        trajectories[:midpoint],
        identity_offset=0,
        block_size=block_size,
        seed=seed,
    )
    test = _chop_split(
        trajectories[midpoint:],
        identity_offset=midpoint,
        block_size=block_size,
        seed=seed + 1,
    )
    sequence_data = K3SequenceData(
        train_inputs=train[0],
        train_targets=train[1],
        test_inputs=test[0],
        test_targets=test[1],
        train_orbital_identities=train[2],
        test_orbital_identities=test[2],
        train_start_positions=train[3],
        test_start_positions=test[3],
        _content_sha256="",
        _capability=b"",
    )
    return _issue_sequence_data(sequence_data)


def _read_inode_stable_regular_bytes(path: Path, *, label: str) -> bytes:
    absolute = Path(os.path.abspath(path))
    try:
        path_before = absolute.lstat()
    except OSError as exc:
        raise ValueError(f"cannot inspect {label}: {exc}") from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise ValueError(f"{label} must be a regular non-symlink file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        file_fd = os.open(absolute, flags)
    except OSError as exc:
        raise ValueError(f"cannot open {label}: {exc}") from exc
    try:
        opened = os.fstat(file_fd)
        if (opened.st_dev, opened.st_ino) != (
            path_before.st_dev,
            path_before.st_ino,
        ) or not stat.S_ISREG(opened.st_mode):
            raise ValueError(f"{label} identity changed before reading")
        with os.fdopen(os.dup(file_fd), "rb") as handle:
            content = handle.read()
        after = os.fstat(file_fd)
        path_after = absolute.lstat()

        def identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
            return (
                value.st_dev,
                value.st_ino,
                value.st_mode,
                value.st_size,
                value.st_mtime_ns,
                value.st_ctime_ns,
            )

        if (
            identity(opened) != identity(after)
            or (path_after.st_dev, path_after.st_ino) != (after.st_dev, after.st_ino)
            or len(content) != opened.st_size
        ):
            raise ValueError(f"{label} identity changed while reading")
        return content
    finally:
        os.close(file_fd)


def _read_strict_json_object(path: Path, *, label: str) -> dict[str, object]:
    content = _read_inode_stable_regular_bytes(path, label=label)

    def reject_constant(value: str) -> object:
        raise ValueError(f"{label} contains non-finite constant {value}")

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"{label} contains duplicate key {name!r}")
            result[name] = value
        return result

    try:
        parsed = json.loads(
            content.decode("utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse {label}: {exc}") from exc
    if type(parsed) is not dict:
        raise ValueError(f"{label} must contain an exact JSON object")
    return parsed


def _expected_k3_dataset_trajectory_count(run_config: K3RunConfig) -> int:
    """Resolve the sealed total loaded rows from the per-run trajectory count."""
    if type(run_config) is not K3RunConfig:
        raise ValueError("K3 dataset trajectory authority requires exact run config")
    if run_config.run_kind in ("confirmatory", "sensitivity"):
        return 2 * run_config.num_trajectories
    if run_config.run_kind == "smoke":
        return run_config.num_trajectories
    raise ValueError(f"unsupported K3 run kind: {run_config.run_kind!r}")


def _expected_k3_dataset_seed(run_config: K3RunConfig) -> int:
    """Keep canonical dataset generation independent of the training seed."""
    if type(run_config) is not K3RunConfig:
        raise ValueError("K3 dataset seed authority requires exact run config")
    if run_config.run_kind not in {"smoke", "confirmatory", "sensitivity"}:
        raise ValueError(f"unsupported K3 run kind: {run_config.run_kind!r}")
    return CANONICAL_SEED


def _load_prepared_k3_dataset(
    prepared_dataset_root: Path,
    *,
    run_config: K3RunConfig,
    expected_aggregate_sha256: str,
) -> K3Dataset:
    if (
        type(expected_aggregate_sha256) is not str
        or len(expected_aggregate_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in expected_aggregate_sha256
        )
    ):
        raise ValueError("expected K3 dataset aggregate SHA-256 is malformed")
    root = Path(os.path.abspath(prepared_dataset_root))
    preparation = _read_strict_json_object(
        root / "preparation.json",
        label="K3 preparation receipt",
    )
    if type(preparation) is not dict or set(preparation) != {
        "schema_version",
        "mode",
        "source",
        "generator",
        "dataset",
    }:
        raise ValueError("K3 preparation receipt schema is incomplete or unexpected")
    generator = preparation["generator"]
    dataset_record = preparation["dataset"]
    if type(generator) is not dict or set(generator) != {
        "num_trajectories",
        "chunk_size",
        "num_chunks",
        "num_points_per_trajectory",
        "dt",
        "seed",
    }:
        raise ValueError("K3 preparation generator record is malformed")
    if type(dataset_record) is not dict or set(dataset_record) != {
        "relative_path",
        "aggregate_sha256",
        "file_count",
        "total_size_bytes",
    }:
        raise ValueError("K3 preparation dataset record is malformed")
    chunk_size = generator["chunk_size"]
    expected_num_trajectories = _expected_k3_dataset_trajectory_count(run_config)
    expected_dataset_seed = _expected_k3_dataset_seed(run_config)
    if (
        type(chunk_size) is not int
        or chunk_size < 1
        or type(generator["num_trajectories"]) is not int
        or generator["num_trajectories"] != expected_num_trajectories
        or type(generator["num_points_per_trajectory"]) is not int
        or generator["num_points_per_trajectory"]
        != run_config.num_points_per_trajectory
        or type(generator["dt"]) is not float
        or generator["dt"] != 0.2
        or type(generator["seed"]) is not int
        or generator["seed"] != expected_dataset_seed
        or dataset_record["relative_path"] != "data_cv"
        or dataset_record["aggregate_sha256"] != expected_aggregate_sha256
    ):
        raise ValueError("K3 preparation receipt does not match authenticated run")
    return load_k3_dataset(
        root / "data_cv",
        expectations=K3DatasetExpectations(
            num_trajectories=expected_num_trajectories,
            chunk_size=chunk_size,
            num_points_per_trajectory=run_config.num_points_per_trajectory,
            dt=0.2,
            seed=expected_dataset_seed,
        ),
        expected_aggregate_sha256=expected_aggregate_sha256,
    )


def _plot_k3_diagnostic(
    path: Path,
    *,
    training: K3TrainingResult,
    evaluations: Sequence[K3ProbeCurvePoint],
) -> None:
    steps = np.asarray([point.update_count for point in evaluations], dtype=np.int64)

    def family_curve(names: tuple[str, ...]) -> np.ndarray:
        return np.asarray(
            [
                np.mean(
                    [
                        max(
                            point.paper_style[layer][target]["r2_last"]
                            for layer in point.paper_style
                        )
                        for target in names
                    ]
                )
                for point in evaluations
            ],
            dtype=np.float64,
        )

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    update_axis = np.arange(1, len(training.train_losses) + 1)
    axes[0].plot(update_axis, training.train_losses, label="train MSE")
    axes[0].plot(update_axis, training.test_losses, label="test MSE")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("update count")
    axes[0].set_title("K3 training")
    axes[0].legend()
    axes[1].plot(steps, family_curve(_CLAIM_FAMILIES["newtonian"]), label="Newtonian")
    axes[1].plot(steps, family_curve(_CLAIM_FAMILIES["keplerian"]), label="Keplerian")
    axes[1].set_xlabel("update count")
    axes[1].set_ylabel("paper-style mean best-layer R² last")
    axes[1].set_title("K3 probe curve")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def build_k3_verification_context(
    *,
    run_config: K3RunConfig,
    source_config_path: Path,
    prepared_dataset_root: Path,
    expected_dataset_aggregate_sha256: str,
    project_root: Path,
    upstream_root: Path,
    manifest_path: Path,
    probe_sample_size: int | None = None,
) -> Any:
    """Reconstruct the external authority required by the independent verifier."""
    run = authenticate_k3_run_config(
        run_config,
        source_config_path=source_config_path,
    )
    dataset = _load_prepared_k3_dataset(
        prepared_dataset_root,
        run_config=run,
        expected_aggregate_sha256=expected_dataset_aggregate_sha256,
    )
    sequence_data = prepare_k3_sequence_data(
        dataset.trajectories,
        block_size=run.block_size,
        seed=run.seed,
    )
    effective_probe_sample_size = (
        min(1000, len(sequence_data.train_inputs))
        if probe_sample_size is None
        else probe_sample_size
    )
    from kepler_newton_repro.k3_verify import K3EvidenceVerificationContext

    execution_provenance = _capture_execution_provenance(
        Path(os.path.abspath(project_root))
    )
    execution_provenance.update(
        _source_execution_provenance(
            load_verified_k3_sources(upstream_root, manifest_path)
        )
    )

    return K3EvidenceVerificationContext(
        run_config=run,
        source_config_path=Path(source_config_path),
        probe_sample_size=effective_probe_sample_size,
        dataset=dataset,
        sequence_data=sequence_data,
        project_root=Path(os.path.abspath(project_root)),
        upstream_root=Path(os.path.abspath(upstream_root)),
        manifest_path=Path(os.path.abspath(manifest_path)),
    )


def _git_provenance(project_root: Path) -> dict[str, object]:
    executing_project_root = (
        Path(sys._getframe().f_code.co_filename).resolve().parents[2]
    )
    supplied_project_root = Path(project_root).resolve()
    if supplied_project_root != executing_project_root:
        raise RuntimeError(
            "K3 provenance root is not the executing checkout: "
            f"{supplied_project_root} != {executing_project_root}"
        )
    git_top_level = Path(
        subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=supplied_project_root,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
    ).resolve()
    if git_top_level != executing_project_root:
        raise RuntimeError(
            "Git top-level is not the executing checkout: "
            f"{git_top_level} != {executing_project_root}"
        )
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=supplied_project_root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=supplied_project_root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def _harness_file_hashes(project_root: Path) -> dict[str, str]:
    return {
        relative_path: hashlib.sha256(
            (project_root / relative_path).read_bytes()
        ).hexdigest()
        for relative_path in K3_HARNESS_RELATIVE_PATHS
    }


def _capture_execution_provenance(project_root: Path) -> dict[str, object]:
    return {
        "harness_files_sha256": _harness_file_hashes(project_root),
        "git": _git_provenance(project_root),
    }


def _source_execution_provenance(sources: K3Sources) -> dict[str, object]:
    _authenticate_k3_sources(sources)
    return {
        "source_commit": sources.commit,
        "upstream_manifest_sha256": sources.manifest_sha256,
        "pinned_source_sha256": dict(sources.pinned_source_sha256),
    }


def _assert_execution_inputs_unchanged(
    execution_provenance: Mapping[str, object], *, project_root: Path
) -> None:
    if (
        _harness_file_hashes(project_root)
        != execution_provenance["harness_files_sha256"]
    ):
        raise RuntimeError("K3 harness files changed during execution")
    if _git_provenance(project_root) != execution_provenance["git"]:
        raise RuntimeError("K3 Git state changed during execution")


def _assert_project_module_functions_match_source(
    module: ModuleType,
    *,
    source_name: str,
) -> None:
    package_root = Path(sys._getframe().f_code.co_filename).resolve().parent
    source_path = package_root / source_name
    source_bytes = _read_inode_stable_regular_bytes(
        source_path,
        label=f"K3 project module {source_name}",
    )
    root_code = compile(
        source_bytes,
        str(source_path),
        "exec",
        dont_inherit=True,
        optimize=sys.flags.optimize,
    )
    compiled_codes: dict[str, CodeType] = {}

    def collect(code: CodeType) -> None:
        compiled_codes[code.co_qualname] = code
        for constant in code.co_consts:
            if isinstance(constant, CodeType):
                collect(constant)

    collect(root_code)
    source_tree = ast.parse(source_bytes, filename=str(source_path))
    for node in source_tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        runtime_code = getattr(getattr(module, node.name, None), "__code__", None)
        if runtime_code != compiled_codes.get(node.name):
            raise RuntimeError(
                "executing K3 project module bytecode differs from source for "
                f"{source_name}:{node.name}"
            )


def _assert_runtime_harness_matches_source() -> None:
    """Reject stale or monkeypatched evidence-critical runner bytecode."""
    _assert_k3_external_runtime_authorities()
    for module, source_name in (
        (k3_contract_module, "k3_contract.py"),
        (k3_dataset_module, "k3_dataset.py"),
        (k3_source, "k3_source.py"),
        (upstream, "upstream.py"),
    ):
        _assert_project_module_functions_match_source(
            module,
            source_name=source_name,
        )
    module_path = Path(sys._getframe().f_code.co_filename).resolve()
    source_bytes = _read_inode_stable_regular_bytes(
        module_path,
        label="K3 runner source",
    )
    root_code = compile(
        source_bytes,
        str(module_path),
        "exec",
        dont_inherit=True,
        optimize=sys.flags.optimize,
    )
    compiled_codes: dict[str, CodeType] = {}

    def collect(code: CodeType) -> None:
        compiled_codes[code.co_qualname] = code
        for constant in code.co_consts:
            if isinstance(constant, CodeType):
                collect(constant)

    collect(root_code)
    source_tree = ast.parse(source_bytes, filename=str(module_path))
    source_function_names = tuple(
        node.name
        for node in source_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    live_globals = globals()
    for name in source_function_names:
        callable_object = live_globals.get(name)
        runtime_code = getattr(callable_object, "__code__", None)
        expected_code = compiled_codes.get(name)
        if runtime_code is None or runtime_code != expected_code:
            raise RuntimeError(
                f"executing K3 harness bytecode differs from source for {name}"
            )


def _load_authenticated_k3_verifier(*, expected_sha256: str) -> ModuleType:
    if (
        type(expected_sha256) is not str
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
    ):
        raise RuntimeError("authenticated K3 verifier SHA-256 is malformed")
    source_path = (
        Path(sys._getframe().f_code.co_filename).resolve().with_name("k3_verify.py")
    )
    source_bytes = _read_inode_stable_regular_bytes(
        source_path,
        label="K3 verifier source",
    )
    if not hmac.compare_digest(
        hashlib.sha256(source_bytes).hexdigest(),
        expected_sha256,
    ):
        raise RuntimeError("K3 verifier source differs from captured provenance")
    module_name = (
        f"kepler_newton_repro._k3_verify_authenticated_"
        f"{threading.get_ident()}_{id(source_bytes)}"
    )
    module = ModuleType(module_name)
    module.__file__ = str(source_path)
    module.__package__ = "kepler_newton_repro"
    code = compile(
        source_bytes,
        str(source_path),
        "exec",
        dont_inherit=True,
        optimize=sys.flags.optimize,
    )
    previous = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        exec(code, module.__dict__)
    finally:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
    return module


def _invoke_authenticated_k3_verifier(
    output_dir: Path,
    *,
    context: Any,
    allow_incomplete: bool,
    expected_verifier_sha256: str,
) -> Any:
    if type(allow_incomplete) is not bool:
        raise RuntimeError("isolated K3 verification mode must be exact boolean")
    verifier_module = _load_authenticated_k3_verifier(
        expected_sha256=expected_verifier_sha256,
    )
    context_class = verifier_module.K3EvidenceVerificationContext
    isolated_context = context_class(
        run_config=context.run_config,
        source_config_path=context.source_config_path,
        probe_sample_size=context.probe_sample_size,
        dataset=context.dataset,
        sequence_data=context.sequence_data,
        project_root=context.project_root,
        upstream_root=context.upstream_root,
        manifest_path=context.manifest_path,
    )
    verifier = (
        verifier_module._verify_k3_candidate_bundle
        if allow_incomplete
        else verifier_module.verify_k3_run_bundle
    )
    report = verifier(Path(output_dir), context=isolated_context)
    report_class = verifier_module.K3RunBundleVerificationReport
    if (
        type(report) is not report_class
        or type(report.passed) is not bool
        or type(report.checks_passed) is not int
        or report.checks_passed < 0
        or type(report.checks_failed) is not int
        or report.checks_failed < 0
        or type(report.failures) is not tuple
        or any(type(failure) is not str for failure in report.failures)
        or report.supports_claim_verdict is not False
    ):
        raise RuntimeError("isolated K3 verifier returned a malformed report")
    return report


def verify_k3_run_bundle_guarded(
    output_dir: Path,
    *,
    context: Any,
) -> Any:
    """Verify one persisted bundle through an authenticated isolated verifier."""
    _assert_runtime_harness_matches_source()
    _assert_runtime_k3_verifier_matches_source()
    project_root = Path(sys._getframe().f_code.co_filename).resolve().parents[2]
    provenance = _capture_execution_provenance(project_root)
    harness_hashes = provenance.get("harness_files_sha256")
    if type(harness_hashes) is not dict:
        raise RuntimeError("captured K3 harness provenance is malformed")
    expected_sha256 = harness_hashes.get("src/kepler_newton_repro/k3_verify.py")
    if type(expected_sha256) is not str:
        raise RuntimeError("captured K3 verifier provenance is missing")
    return _invoke_authenticated_k3_verifier(
        output_dir,
        context=context,
        allow_incomplete=False,
        expected_verifier_sha256=expected_sha256,
    )


def _runtime_authority_equal(left: object, right: object) -> bool:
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
        right_tuple = cast(tuple[object, ...], right)
        return len(left) == len(right_tuple) and all(
            _runtime_authority_equal(left_item, right_item)
            for left_item, right_item in zip(left, right_tuple, strict=True)
        )
    if isinstance(left, (set, frozenset)):
        return left == right
    if isinstance(left, Mapping):
        right_mapping = cast(Mapping[object, object], right)
        return list(left) == list(right_mapping) and all(
            _runtime_authority_equal(left[key], right_mapping[key]) for key in left
        )
    return left is right


def _callable_runtime_code(value: object) -> object:
    if isinstance(value, (staticmethod, classmethod)):
        value = value.__func__
    if isinstance(value, property):
        return tuple(
            getattr(accessor, "__code__", None)
            for accessor in (value.fget, value.fset, value.fdel)
        )
    return getattr(value, "__code__", None)


def _assert_k3_external_runtime_authorities() -> None:
    live_globals = globals()
    for label, root, attributes, expected in _K3_EXTERNAL_RUNTIME_AUTHORITIES:
        root_name = label.partition(".")[0]
        current = live_globals.get(root_name)
        if current is not root:
            raise RuntimeError(f"K3 external runtime authority changed for {root_name}")
        try:
            for attribute in attributes:
                current = getattr(current, attribute)
        except AttributeError as exc:
            raise RuntimeError(
                f"K3 external runtime authority changed for {label}"
            ) from exc
        if not _runtime_authority_equal(current, expected):
            raise RuntimeError(f"K3 external runtime authority changed for {label}")


def _assert_runtime_k3_verifier_matches_source() -> None:
    """Reject any live verifier namespace divergence from authenticated source."""
    _assert_k3_external_runtime_authorities()
    from kepler_newton_repro import k3_verify

    source_path = (
        Path(sys._getframe().f_code.co_filename).resolve().with_name("k3_verify.py")
    )
    source_bytes = _read_inode_stable_regular_bytes(
        source_path,
        label="K3 verifier source",
    )
    expected_module = _load_authenticated_k3_verifier(
        expected_sha256=hashlib.sha256(source_bytes).hexdigest(),
    )
    source_tree = ast.parse(source_bytes, filename=str(source_path))

    function_names = tuple(
        node.name
        for node in source_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    for name in function_names:
        live = getattr(k3_verify, name, None)
        expected = getattr(expected_module, name, None)
        if getattr(live, "__code__", None) != getattr(expected, "__code__", None):
            raise RuntimeError(
                f"executing K3 verifier bytecode differs from source for {name}"
            )

    class_names = tuple(
        node.name for node in source_tree.body if isinstance(node, ast.ClassDef)
    )
    for name in class_names:
        live_class = getattr(k3_verify, name, None)
        expected_class = getattr(expected_module, name, None)
        if (
            type(live_class) is not type
            or type(expected_class) is not type
            or live_class.__module__ != k3_verify.__name__
            or live_class.__qualname__ != expected_class.__qualname__
            or live_class.__annotations__ != expected_class.__annotations__
            or getattr(live_class, "__slots__", None)
            != getattr(expected_class, "__slots__", None)
        ):
            raise RuntimeError(
                f"executing K3 verifier class differs from source for {name}"
            )
        for attribute_name, expected_attribute in expected_class.__dict__.items():
            expected_code = _callable_runtime_code(expected_attribute)
            if expected_code is None:
                continue
            live_attribute = live_class.__dict__.get(attribute_name)
            if _callable_runtime_code(live_attribute) != expected_code:
                raise RuntimeError(
                    "executing K3 verifier class method differs from source for "
                    f"{name}.{attribute_name}"
                )
        expected_fields = getattr(expected_class, "__dataclass_fields__", None)
        live_fields = getattr(live_class, "__dataclass_fields__", None)
        if (expected_fields is None) != (live_fields is None):
            raise RuntimeError(
                f"executing K3 verifier dataclass differs from source for {name}"
            )
        if expected_fields is not None and live_fields is not None:
            expected_fields = cast(Mapping[str, Any], expected_fields)
            live_fields = cast(Mapping[str, Any], live_fields)
            if list(live_fields) != list(expected_fields) or any(
                (
                    live_fields[field_name].init,
                    live_fields[field_name].repr,
                    live_fields[field_name].compare,
                    live_fields[field_name].kw_only,
                )
                != (
                    expected_fields[field_name].init,
                    expected_fields[field_name].repr,
                    expected_fields[field_name].compare,
                    expected_fields[field_name].kw_only,
                )
                for field_name in expected_fields
            ):
                raise RuntimeError(
                    f"executing K3 verifier dataclass differs from source for {name}"
                )

    imported_names: set[str] = set()
    for node in source_tree.body:
        if isinstance(node, ast.Import):
            imported_names.update(
                alias.asname or alias.name.split(".")[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module != "__future__":
            imported_names.update(alias.asname or alias.name for alias in node.names)
    for name in imported_names:
        if getattr(k3_verify, name, None) is not getattr(expected_module, name, None):
            raise RuntimeError(
                f"executing K3 verifier import differs from source for {name}"
            )

    authority_names: set[str] = set()
    for node in source_tree.body:
        targets: tuple[ast.expr, ...] = ()
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (
                tuple(node.targets) if isinstance(node, ast.Assign) else (node.target,)
            )
        for target in targets:
            if isinstance(target, ast.Name) and target.id.lstrip("_").isupper():
                authority_names.add(target.id)
    for name in authority_names:
        if not _runtime_authority_equal(
            getattr(k3_verify, name, None),
            getattr(expected_module, name, None),
        ):
            raise RuntimeError(
                f"executing K3 verifier constant differs from source for {name}"
            )


def execute_k3_run(
    *,
    run_config: K3RunConfig,
    source_config_path: Path,
    upstream_root: Path,
    manifest_path: Path,
    prepared_dataset_root: Path,
    expected_dataset_aggregate_sha256: str,
    output_dir: Path,
    project_root: Path,
    enable_trackio: bool,
    probe_sample_size: int | None = None,
) -> K3RunResult:
    """Execute, self-verify, and atomically publish one K3 source run."""
    _assert_runtime_harness_matches_source()
    _assert_runtime_k3_verifier_matches_source()
    if type(enable_trackio) is not bool:
        raise ValueError("enable_trackio must be an exact boolean")
    project_root = Path(os.path.abspath(project_root))
    if not project_root.is_dir():
        raise ValueError("K3 project_root must be an existing directory")
    run = authenticate_k3_run_config(
        run_config,
        source_config_path=source_config_path,
    )
    config_bytes = k3_source._read_authenticated_file(
        Path(source_config_path),
        label="canonical K3 source config",
        expected_sha256=run.source_config_sha256,
    )
    execution_provenance = _capture_execution_provenance(project_root)
    captured_git = execution_provenance["git"]
    if (
        run.run_kind in ("confirmatory", "sensitivity")
        and isinstance(captured_git, dict)
        and captured_git.get("dirty") is not False
    ):
        raise RuntimeError("confirmatory K3 execution requires a clean Git state")
    if enable_trackio:
        assert_k3_trackio_local_only(Path.cwd())

    verification_context: Any | None = None

    def build_candidate(candidate: Path) -> None:
        nonlocal verification_context
        tracker: Any | None = None
        callback: K3ProbeCallback | None = None
        previous_autonote = os.environ.get("TRACKIO_LOGBOOK_AUTONOTE")
        primary_failure: BaseException | None = None
        try:
            sources = load_verified_k3_sources(upstream_root, manifest_path)
            execution_provenance.update(_source_execution_provenance(sources))
            dataset = _load_prepared_k3_dataset(
                prepared_dataset_root,
                run_config=run,
                expected_aggregate_sha256=expected_dataset_aggregate_sha256,
            )
            sequence_data = prepare_k3_sequence_data(
                dataset.trajectories,
                block_size=run.block_size,
                seed=run.seed,
            )
            settings = build_k3_training_settings(
                run,
                source_config_path=source_config_path,
            )
            effective_probe_sample_size = (
                min(1000, len(sequence_data.train_inputs))
                if probe_sample_size is None
                else probe_sample_size
            )
            binding = K3EvidenceRunBinding(
                run_config=run,
                source_config_path=Path(source_config_path),
                probe_sample_size=effective_probe_sample_size,
                dataset=dataset,
                sequence_data=sequence_data,
            )
            from kepler_newton_repro.k3_verify import (
                K3EvidenceVerificationContext,
                _expected_k3_bundle_summary,
                _validate_k3_bundle_checkpoint,
                load_k3_probe_evidence,
            )

            verification_context = K3EvidenceVerificationContext(
                run_config=run,
                source_config_path=Path(source_config_path),
                probe_sample_size=effective_probe_sample_size,
                dataset=dataset,
                sequence_data=sequence_data,
                project_root=Path(os.path.abspath(project_root)),
                upstream_root=Path(os.path.abspath(upstream_root)),
                manifest_path=Path(os.path.abspath(manifest_path)),
            )
            if enable_trackio:
                os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
                import trackio

                tracker = _initialize_k3_trackio(
                    trackio,
                    project="kepler-newton-k3",
                    name=Path(output_dir).name,
                    group=run.run_kind,
                    space_id=None,
                    server_url=None,
                    dataset_id=None,
                    bucket_id=None,
                    private=True,
                    config=json.loads(canonical_k3_run_config_json(run)),
                    resume="never",
                    embed=False,
                    auto_log_gpu=False,
                    auto_log_cpu=False,
                )
            model = create_k3_model(
                sources,
                settings,
                source_config_path=source_config_path,
            )
            callback = build_k3_probe_callback(
                sources=sources,
                settings=settings,
                source_config_path=source_config_path,
                data=sequence_data,
                dataset=dataset,
                sample_size=probe_sample_size,
            )
            training = train_k3_updates(
                model,
                sequence_data,
                sources=sources,
                settings=settings,
                source_config_path=source_config_path,
                post_test_callback=callback,
            )
            if callback.final_evidence is None or not callback.evaluations:
                raise RuntimeError("K3 probe callback did not produce final evidence")
            (candidate / "config.json").write_bytes(config_bytes)
            save_k3_checkpoint(
                candidate / "checkpoint.pt",
                model=model,
                training=training,
                settings=settings,
                source_config_path=source_config_path,
            )
            evidence_bytes = serialize_k3_probe_evidence(
                callback.final_evidence,
                tuple(callback.evaluations),
                binding=binding,
            )
            (candidate / "evidence.npz").write_bytes(evidence_bytes)
            checkpoint = _validate_k3_bundle_checkpoint(
                (candidate / "checkpoint.pt").read_bytes(),
                context=verification_context,
                authenticated_run=run,
            )
            verified_evidence = load_k3_probe_evidence(
                evidence_bytes,
                context=verification_context,
            )
            summary = _expected_k3_bundle_summary(
                run_config=run,
                evidence=verified_evidence,
                checkpoint=checkpoint,
                execution_provenance=execution_provenance,
            )
            (candidate / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            _plot_k3_diagnostic(
                candidate / "diagnostic.png",
                training=training,
                evaluations=tuple(callback.evaluations),
            )
            artifact_paths = [
                candidate / name
                for name in sorted(K3_BUNDLE_FILENAMES - {"artifacts.json"})
            ]
            manifest = {
                "schema_version": 1,
                "files": {
                    path.name: {
                        "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    for path in artifact_paths
                },
            }
            (candidate / "artifacts.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            _assert_runtime_harness_matches_source()
            _assert_runtime_k3_verifier_matches_source()
            load_verified_k3_sources(upstream_root, manifest_path)
            if tracker is not None:
                tracker.log(
                    {
                        "final_train_loss": summary["metrics"]["final_train_loss"],
                        "final_test_loss": summary["metrics"]["final_test_loss"],
                    },
                    step=run.n_steps,
                )
                tracker.log_artifact(candidate / "diagnostic.png")
        except BaseException as exc:
            primary_failure = exc
            raise
        finally:
            if callback is not None:
                callback.close()
            if tracker is not None:
                try:
                    tracker.finish()
                except BaseException:
                    if primary_failure is None:
                        raise
            if previous_autonote is None:
                os.environ.pop("TRACKIO_LOGBOOK_AUTONOTE", None)
            else:
                os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = previous_autonote

        _assert_runtime_harness_matches_source()
        _assert_runtime_k3_verifier_matches_source()
        _assert_execution_inputs_unchanged(
            execution_provenance,
            project_root=project_root,
        )

    def verify_candidate(candidate: Path, allow_incomplete: bool) -> Any:
        if verification_context is None:
            raise RuntimeError("K3 verification context was not constructed")
        _assert_runtime_harness_matches_source()
        _assert_runtime_k3_verifier_matches_source()
        _assert_execution_inputs_unchanged(
            execution_provenance,
            project_root=project_root,
        )
        harness_hashes = execution_provenance.get("harness_files_sha256")
        if type(harness_hashes) is not dict:
            raise RuntimeError("captured K3 harness provenance is malformed")
        expected_verifier_sha256 = harness_hashes.get(
            "src/kepler_newton_repro/k3_verify.py"
        )
        if type(expected_verifier_sha256) is not str:
            raise RuntimeError("captured K3 verifier provenance is missing")
        report = _invoke_authenticated_k3_verifier(
            candidate,
            context=verification_context,
            allow_incomplete=allow_incomplete,
            expected_verifier_sha256=expected_verifier_sha256,
        )
        _assert_runtime_harness_matches_source()
        _assert_runtime_k3_verifier_matches_source()
        _assert_execution_inputs_unchanged(
            execution_provenance,
            project_root=project_root,
        )
        return report

    return _execute_k3_bundle_transaction(
        output_dir=output_dir,
        run_config=run,
        build_candidate=build_candidate,
        verify_bundle=verify_candidate,
    )
