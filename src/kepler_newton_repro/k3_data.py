"""Safe parsing and deterministic manifests for the shared K3 dataset."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import math
import os
import re
import stat
import tokenize
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np


ORBITAL_PARAMETER_KEYS = (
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
)
MAX_ORBITAL_SOURCE_BYTES = 8 * 1024 * 1024
MAX_ORBITAL_SOURCE_TOKENS = 1_000_000
MAX_ORBITAL_BRACKET_DEPTH = 8
MAX_CONSECUTIVE_UNARY_OPERATORS = 8


class K3DataError(ValueError):
    """Raised when K3 dataset bytes or filesystem state are unsafe."""


def expected_dataset_filenames(chunk_count: int) -> tuple[str, ...]:
    """Return the exact sorted file set emitted for *chunk_count* chunks."""
    if type(chunk_count) is not int or chunk_count < 1:
        raise K3DataError("chunk_count must be a positive exact integer")
    names = {"metadata.pt"}
    for chunk_index in range(chunk_count):
        names.update(
            {
                f"trajectories_chunk_{chunk_index:06d}.pt",
                f"euler_error_chunk_{chunk_index:06d}.pt",
                f"orbital_params_chunk_{chunk_index:06d}.py",
            }
        )
    return tuple(sorted(names))


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class OrbitalParameterTable:
    """One immutable table of orbital parameters in pinned generator order."""

    keys: tuple[str, ...]
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class DatasetFileManifest:
    """Authenticated metadata for one regular dataset file."""

    path: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if type(self.path) is not str or not _is_safe_relative_posix_path(self.path):
            raise K3DataError("manifest file path must be a safe relative POSIX path")
        if type(self.size_bytes) is not int or self.size_bytes < 0:
            raise K3DataError("manifest file size must be a non-negative exact integer")
        if (
            type(self.sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", self.sha256) is None
        ):
            raise K3DataError("manifest file SHA-256 must be lowercase hexadecimal")

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True, slots=True)
class K3DatasetManifest:
    """Deterministic identity for one exact K3 dataset directory."""

    schema_version: int
    chunk_count: int
    file_count: int
    total_size_bytes: int
    files: tuple[DatasetFileManifest, ...]
    aggregate_sha256: str

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise K3DataError("dataset manifest schema_version must be exact integer 1")
        if type(self.chunk_count) is not int or self.chunk_count < 1:
            raise K3DataError("dataset manifest chunk_count must be a positive integer")
        if type(self.files) is not tuple or any(
            type(entry) is not DatasetFileManifest for entry in self.files
        ):
            raise K3DataError(
                "dataset manifest files must be exact file-manifest tuple"
            )
        expected_paths = expected_dataset_filenames(self.chunk_count)
        actual_paths = tuple(entry.path for entry in self.files)
        if actual_paths != expected_paths:
            raise K3DataError(
                "dataset manifest files do not match the canonical file set"
            )
        if type(self.file_count) is not int or self.file_count != len(self.files):
            raise K3DataError("dataset manifest file_count is inconsistent")
        expected_size = sum(entry.size_bytes for entry in self.files)
        if (
            type(self.total_size_bytes) is not int
            or self.total_size_bytes != expected_size
        ):
            raise K3DataError("dataset manifest total_size_bytes is inconsistent")
        if (
            type(self.aggregate_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", self.aggregate_sha256) is None
        ):
            raise K3DataError("dataset aggregate SHA-256 must be lowercase hexadecimal")
        expected_digest = hashlib.sha256(self.canonical_metadata_bytes()).hexdigest()
        if self.aggregate_sha256 != expected_digest:
            raise K3DataError(
                "dataset aggregate SHA-256 does not match manifest metadata"
            )

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "chunk_count": self.chunk_count,
            "file_count": self.file_count,
            "total_size_bytes": self.total_size_bytes,
            "files": [entry.to_dict() for entry in self.files],
        }

    def canonical_metadata_bytes(self) -> bytes:
        return _canonical_json_bytes(self.metadata_dict())

    def to_dict(self) -> dict[str, Any]:
        return {**self.metadata_dict(), "aggregate_sha256": self.aggregate_sha256}


@dataclass(frozen=True, slots=True)
class _FileFingerprint:
    device: int
    inode: int
    mode: int
    size: int
    modified_ns: int
    changed_ns: int


def _fingerprint(file_stat: os.stat_result) -> _FileFingerprint:
    return _FileFingerprint(
        device=file_stat.st_dev,
        inode=file_stat.st_ino,
        mode=file_stat.st_mode,
        size=file_stat.st_size,
        modified_ns=file_stat.st_mtime_ns,
        changed_ns=file_stat.st_ctime_ns,
    )


def _is_safe_relative_posix_path(raw_path: str) -> bool:
    if not raw_path or "\\" in raw_path or "\x00" in raw_path:
        return False
    try:
        raw_path.encode("utf-8")
    except UnicodeEncodeError:
        return False
    path = PurePosixPath(raw_path)
    return (
        not path.is_absolute()
        and str(path) == raw_path
        and raw_path != "."
        and ".." not in path.parts
    )


def _open_dataset_directory(dataset_dir: Path) -> int:
    try:
        before = dataset_dir.lstat()
    except OSError as exc:
        raise K3DataError(
            f"cannot inspect dataset directory {dataset_dir}: {exc}"
        ) from exc
    if stat.S_ISLNK(before.st_mode):
        raise K3DataError(f"dataset directory cannot be a symlink: {dataset_dir}")
    if not stat.S_ISDIR(before.st_mode):
        raise K3DataError(f"dataset path is not a directory: {dataset_dir}")

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        directory_fd = os.open(dataset_dir, flags)
        opened = os.fstat(directory_fd)
    except OSError as exc:
        raise K3DataError(
            f"cannot safely open dataset directory {dataset_dir}: {exc}"
        ) from exc
    if not stat.S_ISDIR(opened.st_mode):
        os.close(directory_fd)
        raise K3DataError(f"dataset path is not a directory: {dataset_dir}")
    return directory_fd


def _inspect_dataset_directory(
    directory_fd: int,
) -> tuple[tuple[str, ...], _FileFingerprint]:
    try:
        before = os.fstat(directory_fd)
        names = tuple(sorted(os.listdir(directory_fd)))
        after = os.fstat(directory_fd)
    except OSError as exc:
        raise K3DataError(f"cannot inspect pinned dataset directory: {exc}") from exc
    if _fingerprint(before) != _fingerprint(after):
        raise K3DataError("dataset directory changed while inspecting")
    for name in names:
        if type(name) is not str or not _is_safe_relative_posix_path(name):
            raise K3DataError(f"unsafe dataset entry name: {name!r}")
    return names, _fingerprint(after)


def _hash_regular_file(
    directory_fd: int, relative_path: str
) -> tuple[int, str, _FileFingerprint]:
    try:
        before = os.stat(relative_path, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise K3DataError(
            f"cannot inspect dataset file {relative_path}: {exc}"
        ) from exc
    if stat.S_ISLNK(before.st_mode):
        raise K3DataError(f"dataset symlink is not allowed: {relative_path}")
    if not stat.S_ISREG(before.st_mode):
        raise K3DataError(f"dataset entry is not a regular file: {relative_path}")

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        file_fd = os.open(relative_path, flags, dir_fd=directory_fd)
        with os.fdopen(file_fd, "rb") as handle:
            opened_before = os.fstat(handle.fileno())
            digest = hashlib.sha256()
            bytes_hashed = 0
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                bytes_hashed += len(chunk)
                digest.update(chunk)
            opened_after = os.fstat(handle.fileno())
        after = os.stat(relative_path, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as exc:
        raise K3DataError(
            f"cannot safely hash dataset file {relative_path}: {exc}"
        ) from exc

    fingerprints = tuple(
        _fingerprint(item) for item in (before, opened_before, opened_after, after)
    )
    if (
        any(
            not stat.S_ISREG(item.st_mode)
            for item in (opened_before, opened_after, after)
        )
        or len(set(fingerprints)) != 1
        or bytes_hashed != opened_after.st_size
    ):
        raise K3DataError(f"dataset file changed while hashing: {relative_path}")
    return opened_after.st_size, digest.hexdigest(), fingerprints[-1]


def build_dataset_manifest(dataset_dir: Path, *, chunk_count: int) -> K3DatasetManifest:
    """Hash an exact K3 dataset file set, rejecting unsafe filesystem state."""
    dataset_dir = Path(dataset_dir)
    expected = expected_dataset_filenames(chunk_count)
    directory_fd = _open_dataset_directory(dataset_dir)
    try:
        actual, directory_fingerprint = _inspect_dataset_directory(directory_fd)
        if set(actual) != set(expected):
            missing = sorted(set(expected) - set(actual))
            extra = sorted(set(actual) - set(expected))
            raise K3DataError(
                f"dataset file set mismatch: missing={missing!r}, extra={extra!r}"
            )

        files: list[DatasetFileManifest] = []
        stable_files: dict[str, _FileFingerprint] = {}
        for relative_path in expected:
            size_bytes, sha256, fingerprint = _hash_regular_file(
                directory_fd, relative_path
            )
            files.append(
                DatasetFileManifest(
                    path=relative_path,
                    size_bytes=size_bytes,
                    sha256=sha256,
                )
            )
            stable_files[relative_path] = fingerprint

        final_names, final_directory_fingerprint = _inspect_dataset_directory(
            directory_fd
        )
        if (
            final_names != expected
            or final_directory_fingerprint != directory_fingerprint
        ):
            raise K3DataError("dataset directory changed while building manifest")
        try:
            for relative_path, fingerprint in stable_files.items():
                final_stat = os.stat(
                    relative_path,
                    dir_fd=directory_fd,
                    follow_symlinks=False,
                )
                if _fingerprint(final_stat) != fingerprint:
                    raise K3DataError(
                        f"dataset file changed after hashing: {relative_path}"
                    )
        except OSError as exc:
            raise K3DataError(f"dataset file changed after hashing: {exc}") from exc
    finally:
        os.close(directory_fd)

    file_tuple = tuple(files)
    total_size_bytes = sum(entry.size_bytes for entry in file_tuple)
    metadata = {
        "schema_version": 1,
        "chunk_count": chunk_count,
        "file_count": len(file_tuple),
        "total_size_bytes": total_size_bytes,
        "files": [entry.to_dict() for entry in file_tuple],
    }
    aggregate_sha256 = hashlib.sha256(_canonical_json_bytes(metadata)).hexdigest()
    return K3DatasetManifest(
        schema_version=1,
        chunk_count=chunk_count,
        file_count=len(file_tuple),
        total_size_bytes=total_size_bytes,
        files=file_tuple,
        aggregate_sha256=aggregate_sha256,
    )


def _validate_orbital_source_complexity(source_bytes: bytes) -> None:
    if len(source_bytes) > MAX_ORBITAL_SOURCE_BYTES:
        raise K3DataError("orbital parameter source exceeds the byte limit")
    token_count = 0
    bracket_depth = 0
    unary_run = 0
    try:
        tokens = tokenize.tokenize(io.BytesIO(source_bytes).readline)
        for token in tokens:
            token_count += 1
            if token_count > MAX_ORBITAL_SOURCE_TOKENS:
                raise K3DataError("orbital parameter source exceeds the token limit")
            if token.type == tokenize.OP and token.string in "([{":
                bracket_depth += 1
                if bracket_depth > MAX_ORBITAL_BRACKET_DEPTH:
                    raise K3DataError("orbital parameter source is nested too deeply")
            elif token.type == tokenize.OP and token.string in ")]}":
                bracket_depth -= 1
                if bracket_depth < 0:
                    raise K3DataError(
                        "orbital parameter source has unbalanced brackets"
                    )
            if token.type == tokenize.OP and token.string in {"+", "-", "~"}:
                unary_run += 1
                if unary_run > MAX_CONSECUTIVE_UNARY_OPERATORS:
                    raise K3DataError("orbital parameter expression is too complex")
            elif token.type not in {
                tokenize.ENCODING,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.COMMENT,
            }:
                unary_run = 0
    except K3DataError:
        raise
    except (
        tokenize.TokenError,
        IndentationError,
        SyntaxError,
        MemoryError,
        RecursionError,
    ) as exc:
        raise K3DataError(f"cannot tokenize orbital parameter bytes: {exc}") from exc


def parse_orbital_params_bytes(source_bytes: bytes) -> OrbitalParameterTable:
    """Parse generated orbital parameters without importing or executing Python."""
    if type(source_bytes) is not bytes:
        raise K3DataError("orbital parameter source must be exact bytes")
    _validate_orbital_source_complexity(source_bytes)
    try:
        source = source_bytes.decode("utf-8")
        module = ast.parse(source, mode="exec")
    except (
        UnicodeDecodeError,
        SyntaxError,
        MemoryError,
        RecursionError,
        SystemError,
    ) as exc:
        raise K3DataError(f"cannot parse orbital parameter bytes: {exc}") from exc
    if len(module.body) != 1:
        raise K3DataError("orbital parameter source must contain exactly one statement")
    statement = module.body[0]
    if (
        not isinstance(statement, ast.Assign)
        or len(statement.targets) != 1
        or not isinstance(statement.targets[0], ast.Name)
        or statement.targets[0].id != "orbital_params"
    ):
        raise K3DataError("only one assignment to orbital_params is allowed")
    try:
        raw_rows = ast.literal_eval(statement.value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as exc:
        raise K3DataError("orbital_params must be a literal value") from exc
    if not isinstance(raw_rows, list):
        raise K3DataError("orbital_params must be a list")
    if not isinstance(statement.value, ast.List):
        raise K3DataError("orbital_params must be a literal list")

    rows: list[list[float]] = []
    for row_index, (row_node, row) in enumerate(
        zip(statement.value.elts, raw_rows, strict=True)
    ):
        if not isinstance(row_node, ast.Dict) or not isinstance(row, dict):
            raise K3DataError(f"orbital_params[{row_index}] must be a literal dict")
        key_nodes = row_node.keys
        if any(key_node is None for key_node in key_nodes):
            raise K3DataError(
                f"orbital_params[{row_index}] cannot contain dict unpacking"
            )
        try:
            source_keys = tuple(
                ast.literal_eval(key_node)
                for key_node in key_nodes
                if key_node is not None
            )
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as exc:
            raise K3DataError(
                f"orbital_params[{row_index}] keys must be string literals"
            ) from exc
        if (
            source_keys != ORBITAL_PARAMETER_KEYS
            or tuple(row) != ORBITAL_PARAMETER_KEYS
        ):
            raise K3DataError(
                f"orbital_params[{row_index}] must have the exact pinned key order"
            )
        parsed_row: list[float] = []
        for key in ORBITAL_PARAMETER_KEYS:
            value = row[key]
            if type(value) not in {int, float}:
                raise K3DataError(
                    f"orbital_params[{row_index}][{key!r}] must be int or float"
                )
            try:
                converted = float(value)
            except OverflowError as exc:
                raise K3DataError(
                    f"orbital_params[{row_index}][{key!r}] must be finite"
                ) from exc
            if not math.isfinite(converted):
                raise K3DataError(
                    f"orbital_params[{row_index}][{key!r}] must be finite"
                )
            parsed_row.append(converted)
        rows.append(parsed_row)

    mutable = np.asarray(rows, dtype=np.float64).reshape(
        (-1, len(ORBITAL_PARAMETER_KEYS))
    )
    values = np.frombuffer(mutable.tobytes(order="C"), dtype=np.float64).reshape(
        mutable.shape
    )
    return OrbitalParameterTable(keys=ORBITAL_PARAMETER_KEYS, values=values)
