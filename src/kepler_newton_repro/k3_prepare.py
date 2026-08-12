"""Transactional preparation of one authenticated shared K3 dataset."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import stat
import sys
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kepler_newton_repro.k3_contract import CANONICAL_CONFIG_SHA256
from kepler_newton_repro.k3_data import K3DatasetManifest, build_dataset_manifest
from kepler_newton_repro.k3_dataset import (
    K3DatasetExpectations,
    load_k3_dataset,
)
from kepler_newton_repro.k3_source import (
    PINNED_GENERATOR_FILENAME,
    load_verified_k3_generator,
)

CANONICAL_NUM_TRAJECTORIES = 20_000
CANONICAL_CHUNK_SIZE = 10_000
CANONICAL_NUM_POINTS = 100
CANONICAL_DT = 0.2
CANONICAL_SEED = 1

_CWD_LOCK = threading.RLock()


class K3PreparationError(RuntimeError):
    """Raised when a K3 dataset cannot be prepared and published safely."""


@dataclass(frozen=True, slots=True)
class K3PreparationResult:
    """Paths and identity of one successfully published K3 dataset."""

    output_root: Path
    dataset_dir: Path
    manifest_path: Path
    preparation_path: Path
    dataset_aggregate_sha256: str
    total_size_bytes: int


def _canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _write_new_json(path: Path, value: Any) -> None:
    try:
        with path.open("xb") as handle:
            handle.write(_canonical_json_bytes(value))
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        raise K3PreparationError(f"cannot persist {path}: {exc}") from exc


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        directory_fd = os.open(path, flags)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError as exc:
        raise K3PreparationError(f"cannot fsync directory {path}: {exc}") from exc


def _fsync_generated_files(dataset_dir: Path, manifest: K3DatasetManifest) -> None:
    try:
        for entry in manifest.files:
            file_fd = os.open(
                dataset_dir / entry.path,
                os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            try:
                os.fsync(file_fd)
            finally:
                os.close(file_fd)
    except OSError as exc:
        raise K3PreparationError(f"cannot fsync generated dataset: {exc}") from exc
    _fsync_directory(dataset_dir)


def _atomic_rename_primitive() -> tuple[Any, int]:
    if sys.platform == "darwin":
        symbol = "renameatx_np"
        exclusive_flag = 0x00000004  # RENAME_EXCL
    elif sys.platform.startswith("linux"):
        symbol = "renameat2"
        exclusive_flag = 0x00000001  # RENAME_NOREPLACE
    else:
        raise K3PreparationError(
            f"atomic no-replace publication is unsupported on {sys.platform}"
        )
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, symbol)
    except (AttributeError, OSError) as exc:
        raise K3PreparationError(
            f"{symbol} atomic rename capability is unavailable on {sys.platform}"
        ) from exc
    rename.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    rename.restype = ctypes.c_int
    return rename, exclusive_flag


def _rename_exclusive(parent_fd: int, source_name: str, destination_name: str) -> None:
    """Atomically rename within one pinned parent without replacing a destination."""
    rename, exclusive_flag = _atomic_rename_primitive()
    result = rename(
        parent_fd,
        os.fsencode(source_name),
        parent_fd,
        os.fsencode(destination_name),
        exclusive_flag,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in (errno.EEXIST, errno.ENOTEMPTY):
        raise FileExistsError(
            error_number,
            os.strerror(error_number),
            destination_name,
        )
    raise OSError(error_number, os.strerror(error_number), destination_name)


def _entry_exists(parent_fd: int, name: str) -> bool:
    try:
        os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise K3PreparationError(f"cannot inspect output entry {name}: {exc}") from exc
    return True


def _assert_parent_path_identity(parent_fd: int, parent_path: Path) -> None:
    try:
        opened = os.fstat(parent_fd)
        current = os.stat(parent_path, follow_symlinks=False)
    except OSError as exc:
        raise K3PreparationError(
            f"output parent identity changed at {parent_path}: {exc}"
        ) from exc
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(current.st_mode)
        or not os.path.samestat(opened, current)
    ):
        raise K3PreparationError(f"output parent identity changed at {parent_path}")


def _assert_partial_identity(parent_fd: int, name: str, partial_fd: int) -> None:
    try:
        opened = os.fstat(partial_fd)
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise K3PreparationError(
            f"partial output identity changed for {name}: {exc}"
        ) from exc
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(current.st_mode)
        or not os.path.samestat(opened, current)
    ):
        raise K3PreparationError(f"partial output identity changed for {name}")


@contextmanager
def _working_directory(directory_fd: int) -> Any:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    with _CWD_LOCK:
        original_fd: int | None = None
        try:
            original_fd = os.open(".", flags)
            os.fchdir(directory_fd)
        except OSError as exc:
            if original_fd is not None:
                os.close(original_fd)
            raise K3PreparationError(
                f"cannot anchor work to pinned partial directory: {exc}"
            ) from exc
        assert original_fd is not None
        try:
            yield
        finally:
            try:
                os.fchdir(original_fd)
            except OSError as exc:
                raise K3PreparationError(
                    f"cannot restore working directory after K3 preparation: {exc}"
                ) from exc
            finally:
                os.close(original_fd)


def _open_output_parent(output_root: Path) -> tuple[int, Path]:
    if output_root.name in ("", ".", ".."):
        raise K3PreparationError(f"invalid output root: {output_root}")
    try:
        parent_path = output_root.parent.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise K3PreparationError(
            f"output parent must already exist: {output_root.parent}"
        ) from exc
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    parent_fd: int | None = None
    try:
        parent_fd = os.open(parent_path, flags)
        _assert_parent_path_identity(parent_fd, parent_path)
    except Exception as exc:
        if parent_fd is not None:
            os.close(parent_fd)
        if isinstance(exc, K3PreparationError):
            raise
        raise K3PreparationError(
            f"cannot pin output parent {parent_path}: {exc}"
        ) from exc
    assert parent_fd is not None
    return parent_fd, parent_path / output_root.name


def _fsync_output_parent(parent_fd: int) -> None:
    try:
        os.fsync(parent_fd)
    except OSError as exc:
        raise K3PreparationError(f"cannot fsync pinned output parent: {exc}") from exc


def _new_partial_root(
    parent_fd: int, parent_path: Path, output_name: str
) -> tuple[str, Path, int]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    for _ in range(16):
        name = f".{output_name}.partial-{uuid.uuid4().hex}"
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent_fd)
        except FileExistsError:
            continue
        except OSError as exc:
            raise K3PreparationError(
                f"cannot create partial output {parent_path / name}: {exc}"
            ) from exc
        partial_fd: int | None = None
        try:
            partial_fd = os.open(name, flags, dir_fd=parent_fd)
            _assert_partial_identity(parent_fd, name, partial_fd)
        except Exception:
            if partial_fd is not None:
                os.close(partial_fd)
            raise
        return name, parent_path / name, partial_fd
    raise K3PreparationError("cannot allocate a unique partial output directory")


def _preparation_record(
    *,
    source: Any,
    manifest: K3DatasetManifest,
    num_trajectories: int,
    chunk_size: int,
) -> dict[str, Any]:
    num_chunks = (num_trajectories + chunk_size - 1) // chunk_size
    mode = (
        "canonical"
        if num_trajectories == CANONICAL_NUM_TRAJECTORIES
        and chunk_size == CANONICAL_CHUNK_SIZE
        else "smoke"
    )
    return {
        "schema_version": 1,
        "mode": mode,
        "source": {
            "entrypoint": PINNED_GENERATOR_FILENAME,
            "upstream_commit": source.commit,
            "manifest_sha256": source.manifest_sha256,
            "generator_sha256": source.generator_sha256,
            "k3_config_sha256": CANONICAL_CONFIG_SHA256,
        },
        "generator": {
            "num_trajectories": num_trajectories,
            "chunk_size": chunk_size,
            "num_chunks": num_chunks,
            "num_points_per_trajectory": CANONICAL_NUM_POINTS,
            "dt": CANONICAL_DT,
            "seed": CANONICAL_SEED,
        },
        "dataset": {
            "relative_path": "data_cv",
            "aggregate_sha256": manifest.aggregate_sha256,
            "file_count": manifest.file_count,
            "total_size_bytes": manifest.total_size_bytes,
        },
    }


def _prepare_in_pinned_parent(
    *,
    parent_fd: int,
    output_root: Path,
    upstream_root: Path,
    manifest_path: Path,
    num_trajectories: int,
    chunk_size: int,
) -> K3PreparationResult:
    output_name = output_root.name
    if _entry_exists(parent_fd, output_name):
        raise K3PreparationError(f"output root already exists: {output_root}")

    # Fail before source authentication or generation if this host cannot provide
    # atomic no-replace publication.
    _atomic_rename_primitive()
    try:
        source = load_verified_k3_generator(Path(upstream_root), Path(manifest_path))
    except Exception as exc:
        raise K3PreparationError(
            f"generator source authentication failed: {exc}"
        ) from exc

    partial_name, partial_root, partial_fd = _new_partial_root(
        parent_fd, output_root.parent, output_name
    )
    try:
        try:
            with _working_directory(partial_fd):
                dataset_dir = Path("data_cv")
                source.module.generate_and_save_dataset(
                    num_trajectories=num_trajectories,
                    output_dir=str(dataset_dir),
                    chunk_size=chunk_size,
                )
                chunk_count = (num_trajectories + chunk_size - 1) // chunk_size
                manifest = build_dataset_manifest(dataset_dir, chunk_count=chunk_count)
                expectations = K3DatasetExpectations(
                    num_trajectories=num_trajectories,
                    chunk_size=chunk_size,
                    num_points_per_trajectory=CANONICAL_NUM_POINTS,
                    dt=CANONICAL_DT,
                    seed=CANONICAL_SEED,
                )
                load_k3_dataset(
                    dataset_dir,
                    expectations=expectations,
                    expected_aggregate_sha256=manifest.aggregate_sha256,
                )
                _write_new_json(Path("dataset_manifest.json"), manifest.to_dict())
                _write_new_json(
                    Path("preparation.json"),
                    _preparation_record(
                        source=source,
                        manifest=manifest,
                        num_trajectories=num_trajectories,
                        chunk_size=chunk_size,
                    ),
                )
                _fsync_generated_files(dataset_dir, manifest)
                _fsync_directory(Path("."))
        except Exception as exc:
            raise K3PreparationError(
                f"K3 dataset preparation failed; partial preserved at "
                f"{partial_root}: {exc}"
            ) from exc

        _assert_partial_identity(parent_fd, partial_name, partial_fd)
        _assert_parent_path_identity(parent_fd, output_root.parent)
        if _entry_exists(parent_fd, output_name):
            raise K3PreparationError(
                f"output root appeared before publication; "
                f"partial preserved at {partial_root}"
            )
        try:
            _fsync_output_parent(parent_fd)
        except Exception as exc:
            raise K3PreparationError(
                f"cannot fsync output parent before publication; "
                f"partial preserved at {partial_root}: {exc}"
            ) from exc
        try:
            _rename_exclusive(parent_fd, partial_name, output_name)
        except (OSError, K3PreparationError) as exc:
            raise K3PreparationError(
                f"cannot publish K3 dataset; partial preserved at {partial_root}: {exc}"
            ) from exc
        try:
            _assert_partial_identity(parent_fd, output_name, partial_fd)
            _fsync_output_parent(parent_fd)
            _assert_parent_path_identity(parent_fd, output_root.parent)
        except Exception as exc:
            try:
                _rename_exclusive(parent_fd, output_name, partial_name)
            except (OSError, K3PreparationError) as rollback_exc:
                raise K3PreparationError(
                    "post-publish parent validation failed and rollback failed; "
                    f"published output may remain in the pinned parent as "
                    f"{output_name}: {rollback_exc}"
                ) from exc
            try:
                _fsync_output_parent(parent_fd)
            except Exception as rollback_fsync_exc:
                raise K3PreparationError(
                    "post-publish parent validation failed; publication rolled "
                    "back, but rollback fsync also failed; partial exists with "
                    f"crash durability uncertain as {partial_name} in the pinned "
                    f"parent: {rollback_fsync_exc}"
                ) from exc
            raise K3PreparationError(
                "post-publish parent validation failed; publication rolled back "
                f"and partial preserved as {partial_name} in the pinned parent: {exc}"
            ) from exc

        return K3PreparationResult(
            output_root=output_root,
            dataset_dir=output_root / "data_cv",
            manifest_path=output_root / "dataset_manifest.json",
            preparation_path=output_root / "preparation.json",
            dataset_aggregate_sha256=manifest.aggregate_sha256,
            total_size_bytes=manifest.total_size_bytes,
        )
    finally:
        os.close(partial_fd)


def prepare_k3_dataset(
    *,
    upstream_root: Path,
    manifest_path: Path,
    output_root: Path,
    num_trajectories: int = CANONICAL_NUM_TRAJECTORIES,
    chunk_size: int = CANONICAL_CHUNK_SIZE,
) -> K3PreparationResult:
    """Generate, authenticate, verify, and atomically publish one K3 dataset."""
    if type(num_trajectories) is not int or num_trajectories < 1:
        raise K3PreparationError("num_trajectories must be a positive exact integer")
    if type(chunk_size) is not int or chunk_size < 1:
        raise K3PreparationError("chunk_size must be a positive exact integer")

    parent_fd, canonical_output_root = _open_output_parent(Path(output_root))
    try:
        return _prepare_in_pinned_parent(
            parent_fd=parent_fd,
            output_root=canonical_output_root,
            upstream_root=Path(upstream_root),
            manifest_path=Path(manifest_path),
            num_trajectories=num_trajectories,
            chunk_size=chunk_size,
        )
    finally:
        os.close(parent_fd)
