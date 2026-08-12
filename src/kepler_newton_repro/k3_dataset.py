"""Authenticated semantic loading for K3 trajectory datasets."""

from __future__ import annotations

import hashlib
import hmac
import io
import math
import os
import re
import stat
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kepler_newton_repro.k3_data import (
    DatasetFileManifest,
    K3DataError,
    K3DatasetManifest,
    ORBITAL_PARAMETER_KEYS,
    OrbitalParameterTable,
    _fingerprint,
    _inspect_dataset_directory,
    _open_dataset_directory,
    build_dataset_manifest,
    parse_orbital_params_bytes,
)


class K3DatasetError(RuntimeError):
    """Raised when dataset bytes fail K3 identity or semantic validation."""


REQUIRED_NUM_POINTS_PER_TRAJECTORY = 100
_K3_DATASET_CAPABILITY_KEY = os.urandom(32)


@dataclass(frozen=True, slots=True)
class K3DatasetExpectations:
    """Exact generator parameters expected for one K3 dataset snapshot."""

    num_trajectories: int
    chunk_size: int
    num_points_per_trajectory: int
    dt: float
    seed: int

    def __post_init__(self) -> None:
        for name in (
            "num_trajectories",
            "chunk_size",
            "num_points_per_trajectory",
            "seed",
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise K3DatasetError(f"{name} must be an exact integer")
        if self.num_trajectories < 1:
            raise K3DatasetError("num_trajectories must be positive")
        if self.chunk_size < 1:
            raise K3DatasetError("chunk_size must be positive")
        if self.num_points_per_trajectory != REQUIRED_NUM_POINTS_PER_TRAJECTORY:
            raise K3DatasetError(
                "num_points_per_trajectory must be exactly "
                f"{REQUIRED_NUM_POINTS_PER_TRAJECTORY}"
            )
        if type(self.dt) is not float or not math.isfinite(self.dt) or self.dt <= 0:
            raise K3DatasetError("dt must be a positive finite exact float")

    @property
    def chunk_count(self) -> int:
        return (self.num_trajectories + self.chunk_size - 1) // self.chunk_size


@dataclass(frozen=True, slots=True)
class K3DatasetMetadata:
    """Strictly validated metadata emitted by the pinned generator."""

    num_trajectories: int
    num_points_per_trajectory: int
    chunk_size: int
    num_chunks: int
    dt: float
    seed: int
    x_range: tuple[float, float]
    y_range: tuple[float, float]


@dataclass(frozen=True, slots=True)
class K3Dataset:
    """One authenticated immutable in-memory K3 dataset snapshot."""

    manifest: K3DatasetManifest
    metadata: K3DatasetMetadata
    trajectories: np.ndarray
    orbital_parameters: OrbitalParameterTable
    euler_errors: tuple[np.ndarray, ...]
    _capability: bytes = field(repr=False)


def _dataset_capability(dataset: K3Dataset) -> bytes:
    payload = (
        repr(dataset.manifest),
        repr(dataset.metadata),
        id(dataset.trajectories),
        dataset.trajectories.shape,
        dataset.trajectories.dtype.str,
        dataset.orbital_parameters.keys,
        id(dataset.orbital_parameters.values),
        dataset.orbital_parameters.values.shape,
        dataset.orbital_parameters.values.dtype.str,
        tuple(
            (id(value), value.shape, value.dtype.str) for value in dataset.euler_errors
        ),
    )
    return hmac.new(
        _K3_DATASET_CAPABILITY_KEY,
        repr(payload).encode("utf-8"),
        hashlib.sha256,
    ).digest()


def authenticate_k3_dataset(dataset: K3Dataset) -> K3Dataset:
    """Reject dataset objects not issued intact by ``load_k3_dataset``."""
    if (
        type(dataset) is not K3Dataset
        or type(dataset._capability) is not bytes
        or not hmac.compare_digest(dataset._capability, _dataset_capability(dataset))
    ):
        raise K3DatasetError("K3 dataset capability authentication failed")
    return dataset


def _read_authenticated_file(directory_fd: int, entry: DatasetFileManifest) -> bytes:
    try:
        before = os.stat(entry.path, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise K3DatasetError(
            f"cannot inspect dataset file {entry.path}: {exc}"
        ) from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise K3DatasetError(f"dataset file is not regular: {entry.path}")

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        file_fd = os.open(entry.path, flags, dir_fd=directory_fd)
        with os.fdopen(file_fd, "rb") as handle:
            opened_before = os.fstat(handle.fileno())
            if (
                not stat.S_ISREG(opened_before.st_mode)
                or _fingerprint(opened_before) != _fingerprint(before)
                or opened_before.st_size != entry.size_bytes
            ):
                raise K3DatasetError(
                    f"dataset file is not a stable regular file: {entry.path}"
                )
            contents = handle.read(entry.size_bytes + 1)
            opened_after = os.fstat(handle.fileno())
        after = os.stat(entry.path, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise K3DatasetError(
            f"cannot safely read dataset file {entry.path}: {exc}"
        ) from exc

    fingerprints = {
        _fingerprint(item) for item in (before, opened_before, opened_after, after)
    }
    if (
        len(fingerprints) != 1
        or not stat.S_ISREG(opened_before.st_mode)
        or len(contents) != entry.size_bytes
        or hashlib.sha256(contents).hexdigest() != entry.sha256
    ):
        raise K3DatasetError(f"dataset file identity mismatch: {entry.path}")
    return contents


def _read_manifest_snapshot(
    dataset_dir: Path, manifest: K3DatasetManifest
) -> dict[str, bytes]:
    try:
        directory_fd = _open_dataset_directory(dataset_dir)
    except K3DataError as exc:
        raise K3DatasetError(str(exc)) from exc
    try:
        expected_names = tuple(entry.path for entry in manifest.files)
        names_before, directory_before = _inspect_dataset_directory(directory_fd)
        if names_before != expected_names:
            raise K3DatasetError("dataset file set changed before snapshot reading")
        snapshot = {
            entry.path: _read_authenticated_file(directory_fd, entry)
            for entry in manifest.files
        }
        names_after, directory_after = _inspect_dataset_directory(directory_fd)
        if names_after != expected_names or directory_after != directory_before:
            raise K3DatasetError("dataset file set changed during snapshot reading")
        return snapshot
    except K3DataError as exc:
        raise K3DatasetError(str(exc)) from exc
    finally:
        os.close(directory_fd)


def _torch_load_weights_only(contents: bytes, *, label: str) -> Any:
    try:
        return torch.load(
            io.BytesIO(contents),
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise K3DatasetError(f"cannot safely deserialize {label}: {exc}") from exc


def _exact_int(mapping: dict[str, Any], key: str) -> int:
    value = mapping[key]
    if type(value) is not int:
        raise K3DatasetError(f"metadata {key} must be an exact integer")
    return value


def _exact_float(mapping: dict[str, Any], key: str) -> float:
    value = mapping[key]
    if type(value) is not float or not math.isfinite(value):
        raise K3DatasetError(f"metadata {key} must be a finite exact float")
    return value


def _finite_range(mapping: dict[str, Any], key: str) -> tuple[float, float]:
    value = mapping[key]
    if (
        type(value) is not list
        or len(value) != 2
        or any(type(item) is not float or not math.isfinite(item) for item in value)
        or value[0] > value[1]
    ):
        raise K3DatasetError(f"metadata {key} must be an ordered pair of finite floats")
    return value[0], value[1]


def _validate_metadata(
    value: Any, expectations: K3DatasetExpectations
) -> K3DatasetMetadata:
    if type(value) is not dict:
        raise K3DatasetError("metadata.pt must contain an exact dictionary")
    expected_keys = {
        "num_trajectories",
        "num_points_per_trajectory",
        "chunk_size",
        "num_chunks",
        "dt",
        "seed",
        "x_range",
        "y_range",
    }
    if set(value) != expected_keys or any(type(key) is not str for key in value):
        raise K3DatasetError("metadata.pt has a noncanonical key set")

    metadata = K3DatasetMetadata(
        num_trajectories=_exact_int(value, "num_trajectories"),
        num_points_per_trajectory=_exact_int(value, "num_points_per_trajectory"),
        chunk_size=_exact_int(value, "chunk_size"),
        num_chunks=_exact_int(value, "num_chunks"),
        dt=_exact_float(value, "dt"),
        seed=_exact_int(value, "seed"),
        x_range=_finite_range(value, "x_range"),
        y_range=_finite_range(value, "y_range"),
    )
    expected_values = (
        metadata.num_trajectories == expectations.num_trajectories,
        metadata.num_points_per_trajectory == expectations.num_points_per_trajectory,
        metadata.chunk_size == expectations.chunk_size,
        metadata.num_chunks == expectations.chunk_count,
        metadata.dt == expectations.dt,
        metadata.seed == expectations.seed,
    )
    if not all(expected_values):
        raise K3DatasetError(
            "metadata.pt does not match the expected generator settings"
        )
    return metadata


def _freeze_array(value: np.ndarray, *, dtype: np.dtype[Any]) -> np.ndarray:
    contiguous = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=dtype).reshape(
        contiguous.shape
    )


def _validate_tensor(
    value: Any,
    *,
    label: str,
    expected_shape: tuple[int, ...],
    expected_dtype: torch.dtype,
) -> np.ndarray:
    if type(value) is not torch.Tensor:
        raise K3DatasetError(f"{label} must contain an exact torch.Tensor")
    if tuple(value.shape) != expected_shape or value.dtype != expected_dtype:
        raise K3DatasetError(
            f"{label} tensor has shape/dtype {tuple(value.shape)}/{value.dtype}; "
            f"expected {expected_shape}/{expected_dtype}"
        )
    if value.device.type != "cpu" or not bool(torch.isfinite(value).all()):
        raise K3DatasetError(f"{label} tensor must be finite and on CPU")
    return _freeze_array(value.numpy(), dtype=np.dtype(np.float32))


def load_k3_dataset(
    dataset_dir: Path,
    *,
    expectations: K3DatasetExpectations,
    expected_aggregate_sha256: str,
) -> K3Dataset:
    """Authenticate and semantically validate one complete K3 dataset snapshot."""
    if type(expectations) is not K3DatasetExpectations:
        raise K3DatasetError("expectations must be an exact K3DatasetExpectations")
    expectations = K3DatasetExpectations(
        num_trajectories=expectations.num_trajectories,
        chunk_size=expectations.chunk_size,
        num_points_per_trajectory=expectations.num_points_per_trajectory,
        dt=expectations.dt,
        seed=expectations.seed,
    )
    if (
        type(expected_aggregate_sha256) is not str
        or re.fullmatch(r"[0-9a-f]{64}", expected_aggregate_sha256) is None
    ):
        raise K3DatasetError("expected aggregate SHA-256 must be lowercase hexadecimal")
    try:
        manifest = build_dataset_manifest(
            Path(dataset_dir), chunk_count=expectations.chunk_count
        )
    except K3DataError as exc:
        raise K3DatasetError(f"cannot authenticate dataset manifest: {exc}") from exc
    if manifest.aggregate_sha256 != expected_aggregate_sha256:
        raise K3DatasetError(
            "dataset aggregate SHA-256 mismatch: "
            f"expected {expected_aggregate_sha256}, got {manifest.aggregate_sha256}"
        )

    snapshot = _read_manifest_snapshot(Path(dataset_dir), manifest)
    metadata = _validate_metadata(
        _torch_load_weights_only(snapshot["metadata.pt"], label="metadata.pt"),
        expectations,
    )

    trajectory_chunks: list[np.ndarray] = []
    euler_errors: list[np.ndarray] = []
    orbital_chunks: list[np.ndarray] = []
    for chunk_index in range(expectations.chunk_count):
        start = chunk_index * expectations.chunk_size
        stop = min(start + expectations.chunk_size, expectations.num_trajectories)
        chunk_rows = stop - start
        trajectory_name = f"trajectories_chunk_{chunk_index:06d}.pt"
        trajectory_chunks.append(
            _validate_tensor(
                _torch_load_weights_only(
                    snapshot[trajectory_name], label=trajectory_name
                ),
                label=trajectory_name,
                expected_shape=(
                    chunk_rows,
                    expectations.num_points_per_trajectory,
                    2,
                ),
                expected_dtype=torch.float32,
            )
        )
        euler_name = f"euler_error_chunk_{chunk_index:06d}.pt"
        euler_errors.append(
            _validate_tensor(
                _torch_load_weights_only(snapshot[euler_name], label=euler_name),
                label=euler_name,
                expected_shape=(expectations.num_points_per_trajectory,),
                expected_dtype=torch.float32,
            )
        )
        orbital_name = f"orbital_params_chunk_{chunk_index:06d}.py"
        try:
            orbital_table = parse_orbital_params_bytes(snapshot[orbital_name])
        except K3DataError as exc:
            raise K3DatasetError(f"invalid {orbital_name}: {exc}") from exc
        if orbital_table.values.shape != (chunk_rows, len(ORBITAL_PARAMETER_KEYS)):
            raise K3DatasetError(f"{orbital_name} row count does not match its chunk")
        orbital_chunks.append(orbital_table.values)

    trajectories = _freeze_array(
        np.concatenate(trajectory_chunks, axis=0), dtype=np.dtype(np.float32)
    )
    orbital_values = _freeze_array(
        np.concatenate(orbital_chunks, axis=0), dtype=np.dtype(np.float64)
    )
    observed_x = (
        float(trajectories[:, :, 0].min()),
        float(trajectories[:, :, 0].max()),
    )
    observed_y = (
        float(trajectories[:, :, 1].min()),
        float(trajectories[:, :, 1].max()),
    )
    if not np.allclose(observed_x, metadata.x_range, rtol=1e-6, atol=1e-6):
        raise K3DatasetError("metadata x_range does not match trajectory bytes")
    if not np.allclose(observed_y, metadata.y_range, rtol=1e-6, atol=1e-6):
        raise K3DatasetError("metadata y_range does not match trajectory bytes")

    dataset = K3Dataset(
        manifest=manifest,
        metadata=metadata,
        trajectories=trajectories,
        orbital_parameters=OrbitalParameterTable(
            keys=ORBITAL_PARAMETER_KEYS,
            values=orbital_values,
        ),
        euler_errors=tuple(euler_errors),
        _capability=b"",
    )
    return replace(dataset, _capability=_dataset_capability(dataset))
