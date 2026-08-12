from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import os
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import kepler_newton_repro.k3_dataset as k3_dataset_module
from kepler_newton_repro.k3_data import DatasetFileManifest, build_dataset_manifest
from kepler_newton_repro.k3_dataset import (
    K3DatasetError,
    K3DatasetExpectations,
    authenticate_k3_dataset,
    load_k3_dataset,
)
from kepler_newton_repro.k3_source import load_verified_k3_generator

PROJECT_ROOT = Path(__file__).parents[1]
MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"


@pytest.fixture(scope="module")
def generated_tiny_dataset(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, str]:
    root = tmp_path_factory.mktemp("k3-tiny-generated") / "data_cv"
    source = load_verified_k3_generator(UPSTREAM, MANIFEST)
    source.module.generate_and_save_dataset(
        num_trajectories=2,
        output_dir=str(root),
        chunk_size=1,
    )
    manifest = build_dataset_manifest(root, chunk_count=2)
    return root, manifest.aggregate_sha256


def _copy_dataset(source: Path, destination: Path) -> Path:
    shutil.copytree(source, destination)
    return destination


def _tiny_expectations() -> K3DatasetExpectations:
    return K3DatasetExpectations(
        num_trajectories=2,
        chunk_size=1,
        num_points_per_trajectory=100,
        dt=0.2,
        seed=1,
    )


class _ProbeHandle:
    def __init__(self, contents: bytes) -> None:
        self.contents = contents
        self.read_arguments: tuple[int, ...] | None = None

    def __enter__(self) -> _ProbeHandle:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def fileno(self) -> int:
        return 123

    def read(self, *args: int) -> bytes:
        self.read_arguments = args
        return self.contents


def test_authenticated_file_rejects_fifo_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = b"authenticated"
    file_path = tmp_path / "metadata.pt"
    file_path.write_bytes(contents)
    before = file_path.stat()
    entry = DatasetFileManifest(
        path=file_path.name,
        size_bytes=len(contents),
        sha256=hashlib.sha256(contents).hexdigest(),
    )
    fifo_stat = SimpleNamespace(
        st_dev=before.st_dev,
        st_ino=before.st_ino,
        st_mode=stat.S_IFIFO | 0o600,
        st_size=before.st_size,
        st_mtime_ns=before.st_mtime_ns,
        st_ctime_ns=before.st_ctime_ns,
    )
    handle = _ProbeHandle(contents)
    opened_flags: list[int] = []
    directory_fd = os.open(tmp_path, os.O_RDONLY)

    def fake_open(path: str, flags: int, *, dir_fd: int) -> int:
        assert path == entry.path
        opened_flags.append(flags)
        return 123

    monkeypatch.setattr(k3_dataset_module.os, "open", fake_open)
    monkeypatch.setattr(k3_dataset_module.os, "fdopen", lambda *args: handle)
    monkeypatch.setattr(k3_dataset_module.os, "fstat", lambda fd: fifo_stat)
    try:
        with pytest.raises(K3DatasetError):
            k3_dataset_module._read_authenticated_file(directory_fd, entry)
    finally:
        os.close(directory_fd)

    assert handle.read_arguments is None
    assert opened_flags[0] & os.O_NONBLOCK


def test_authenticated_file_read_is_bounded_by_manifest_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = b"authenticated"
    file_path = tmp_path / "metadata.pt"
    file_path.write_bytes(contents)
    file_stat = file_path.stat()
    entry = DatasetFileManifest(
        path=file_path.name,
        size_bytes=len(contents),
        sha256=hashlib.sha256(contents).hexdigest(),
    )
    handle = _ProbeHandle(contents)
    opened_flags: list[int] = []
    directory_fd = os.open(tmp_path, os.O_RDONLY)

    def fake_open(path: str, flags: int, *, dir_fd: int) -> int:
        assert path == entry.path
        opened_flags.append(flags)
        return 123

    monkeypatch.setattr(k3_dataset_module.os, "open", fake_open)
    monkeypatch.setattr(k3_dataset_module.os, "fdopen", lambda *args: handle)
    monkeypatch.setattr(k3_dataset_module.os, "fstat", lambda fd: file_stat)
    try:
        assert (
            k3_dataset_module._read_authenticated_file(directory_fd, entry) == contents
        )
    finally:
        os.close(directory_fd)

    assert handle.read_arguments == (entry.size_bytes + 1,)
    assert opened_flags[0] & os.O_NONBLOCK


def test_loads_real_generated_snapshot_with_safe_immutable_semantics(
    generated_tiny_dataset: tuple[Path, str],
) -> None:
    dataset_dir, aggregate_sha256 = generated_tiny_dataset

    dataset = load_k3_dataset(
        dataset_dir,
        expectations=_tiny_expectations(),
        expected_aggregate_sha256=aggregate_sha256,
    )

    assert dataset.manifest.aggregate_sha256 == aggregate_sha256
    assert dataset.metadata.num_trajectories == 2
    assert dataset.metadata.chunk_size == 1
    assert dataset.metadata.num_chunks == 2
    assert dataset.metadata.num_points_per_trajectory == 100
    assert dataset.metadata.dt == 0.2
    assert dataset.metadata.seed == 1
    assert dataset.trajectories.shape == (2, 100, 2)
    assert dataset.trajectories.dtype == np.dtype(np.float32)
    assert np.isfinite(dataset.trajectories).all()
    assert dataset.orbital_parameters.values.shape == (2, 11)
    assert dataset.orbital_parameters.values.dtype == np.dtype(np.float64)
    assert len(dataset.euler_errors) == 2
    assert all(error.shape == (100,) for error in dataset.euler_errors)
    assert all(error.dtype == np.dtype(np.float32) for error in dataset.euler_errors)
    assert dataset.trajectories.flags.writeable is False
    assert dataset.orbital_parameters.values.flags.writeable is False
    assert all(error.flags.writeable is False for error in dataset.euler_errors)
    with pytest.raises(ValueError):
        dataset.trajectories.flags.writeable = True

    forged_manifest = deepcopy(dataset.manifest)
    object.__setattr__(forged_manifest, "aggregate_sha256", "0" * 64)
    forgeries = (
        replace(dataset, manifest=forged_manifest),
        replace(dataset, metadata=replace(dataset.metadata, dt=0.3)),
        replace(dataset, trajectories=dataset.trajectories.copy()),
        replace(
            dataset,
            orbital_parameters=replace(
                dataset.orbital_parameters,
                values=dataset.orbital_parameters.values.copy(),
            ),
        ),
        replace(
            dataset, euler_errors=tuple(value.copy() for value in dataset.euler_errors)
        ),
    )
    for forged in forgeries:
        with pytest.raises(K3DatasetError, match="capability"):
            authenticate_k3_dataset(forged)


@pytest.mark.parametrize(
    "mutation",
    ("trajectory-shape", "euler-dtype", "metadata-bool", "orbital-row-count"),
)
def test_semantic_loader_rejects_well_hashed_but_invalid_dataset(
    tmp_path: Path,
    generated_tiny_dataset: tuple[Path, str],
    mutation: str,
) -> None:
    source, _ = generated_tiny_dataset
    dataset_dir = _copy_dataset(source, tmp_path / mutation)

    if mutation == "trajectory-shape":
        torch.save(
            torch.zeros((1, 99, 2), dtype=torch.float32),
            dataset_dir / "trajectories_chunk_000000.pt",
        )
    elif mutation == "euler-dtype":
        torch.save(
            torch.zeros((100,), dtype=torch.float64),
            dataset_dir / "euler_error_chunk_000000.pt",
        )
    elif mutation == "metadata-bool":
        metadata_path = dataset_dir / "metadata.pt"
        metadata = torch.load(metadata_path, map_location="cpu", weights_only=True)
        metadata["seed"] = True
        torch.save(metadata, metadata_path)
    else:
        (dataset_dir / "orbital_params_chunk_000000.py").write_text(
            "orbital_params = []\n",
            encoding="utf-8",
        )

    manifest = build_dataset_manifest(dataset_dir, chunk_count=2)
    with pytest.raises(K3DatasetError):
        load_k3_dataset(
            dataset_dir,
            expectations=_tiny_expectations(),
            expected_aggregate_sha256=manifest.aggregate_sha256,
        )


def test_expected_aggregate_rejects_mutation_before_deserialization(
    tmp_path: Path,
    generated_tiny_dataset: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, original_aggregate = generated_tiny_dataset
    dataset_dir = _copy_dataset(source, tmp_path / "mutated")
    trajectory_path = dataset_dir / "trajectories_chunk_000000.pt"
    trajectory_path.write_bytes(trajectory_path.read_bytes() + b"mutation")
    deserialized = False

    def forbidden_load(*args: object, **kwargs: object) -> object:
        nonlocal deserialized
        deserialized = True
        raise AssertionError("mutated dataset reached torch.load")

    monkeypatch.setattr(k3_dataset_module.torch, "load", forbidden_load)
    with pytest.raises(K3DatasetError, match="aggregate SHA-256"):
        load_k3_dataset(
            dataset_dir,
            expectations=_tiny_expectations(),
            expected_aggregate_sha256=original_aggregate,
        )
    assert deserialized is False


def test_snapshot_rejects_file_set_change_after_manifest_build(
    tmp_path: Path,
    generated_tiny_dataset: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, original_aggregate = generated_tiny_dataset
    dataset_dir = _copy_dataset(source, tmp_path / "late-extra")
    original_build = k3_dataset_module.build_dataset_manifest

    def build_then_add(dataset_dir_arg: Path, *, chunk_count: int):
        manifest = original_build(dataset_dir_arg, chunk_count=chunk_count)
        (dataset_dir / "late-extra.pt").write_bytes(b"late")
        return manifest

    monkeypatch.setattr(
        k3_dataset_module,
        "build_dataset_manifest",
        build_then_add,
    )
    with pytest.raises(K3DatasetError, match="file set changed"):
        load_k3_dataset(
            dataset_dir,
            expectations=_tiny_expectations(),
            expected_aggregate_sha256=original_aggregate,
        )


def test_all_torch_deserialization_is_weights_only(
    generated_tiny_dataset: tuple[Path, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_dir, aggregate_sha256 = generated_tiny_dataset
    original_load = torch.load
    calls: list[dict[str, object]] = []

    def recording_load(*args: object, **kwargs: object) -> object:
        calls.append(dict(kwargs))
        return original_load(*args, **kwargs)

    monkeypatch.setattr(k3_dataset_module.torch, "load", recording_load)
    load_k3_dataset(
        dataset_dir,
        expectations=_tiny_expectations(),
        expected_aggregate_sha256=aggregate_sha256,
    )

    assert len(calls) == 5
    assert all(call.get("weights_only") is True for call in calls)
    assert all(call.get("map_location") == "cpu" for call in calls)


@pytest.mark.parametrize(
    ("field", "forged_value"),
    (
        ("num_trajectories", True),
        ("seed", True),
        ("dt", 1),
        ("num_points_per_trajectory", 99),
    ),
)
def test_loader_revalidates_post_construction_expectation_forgery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    forged_value: object,
) -> None:
    expectations = _tiny_expectations()
    object.__setattr__(expectations, field, forged_value)
    manifest_attempted = False

    def forbidden_manifest(*args: object, **kwargs: object) -> object:
        nonlocal manifest_attempted
        manifest_attempted = True
        raise AssertionError("forged expectations reached manifest authentication")

    monkeypatch.setattr(
        k3_dataset_module,
        "build_dataset_manifest",
        forbidden_manifest,
    )
    with pytest.raises(K3DatasetError):
        load_k3_dataset(
            tmp_path,
            expectations=expectations,
            expected_aggregate_sha256="0" * 64,
        )
    assert manifest_attempted is False


def test_expectations_reject_bool_and_noncanonical_types() -> None:
    with pytest.raises(K3DatasetError):
        K3DatasetExpectations(
            num_trajectories=True,
            chunk_size=1,
            num_points_per_trajectory=100,
            dt=0.2,
            seed=1,
        )
    with pytest.raises(K3DatasetError):
        K3DatasetExpectations(
            num_trajectories=2,
            chunk_size=1,
            num_points_per_trajectory=99,
            dt=0.2,
            seed=1,
        )
    with pytest.raises(K3DatasetError):
        K3DatasetExpectations(
            num_trajectories=2,
            chunk_size=1,
            num_points_per_trajectory=100,
            dt=1,
            seed=1,
        )
