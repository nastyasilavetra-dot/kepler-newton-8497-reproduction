"""Authenticated loading of the pinned K3 trajectory generator."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import stat
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from types import CodeType, ModuleType
from typing import Any, cast

import kepler_newton_repro.upstream as upstream

CANONICAL_UPSTREAM_MANIFEST_SHA256 = (
    "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788"
)
PINNED_GENERATOR_FILENAME = "generate_kepler_cv.py"
PINNED_GENERATOR_SHA256 = (
    "c89a64a8fccb99a740ec1318290d822431ee917dd4409c99191bf9806e1734eb"
)
PINNED_UPSTREAM_COMMIT = "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
_GENERATOR_MODULE_NAME = "_kepler_newton_k3_generator"
_MODULE_EXECUTION_LOCK = threading.RLock()


@dataclass(frozen=True, slots=True)
class K3GeneratorSource:
    """Authenticated generator module and the provenance of its exact source bytes."""

    module: ModuleType
    commit: str
    manifest_sha256: str
    generator_sha256: str


class _AuthenticatedSourceLoader(importlib.machinery.SourceFileLoader):
    """Compile supplied authenticated bytes without consulting source or bytecode."""

    def __init__(self, module_name: str, path: Path, source_bytes: bytes) -> None:
        super().__init__(module_name, str(path))
        self._source_bytes = source_bytes

    def get_code(self, fullname: str) -> CodeType:
        if fullname != self.name:
            raise ImportError(f"loader for {self.name!r} cannot load {fullname!r}")
        return self.source_to_code(self._source_bytes, self.path)


def _load_module(module_name: str, path: Path, source_bytes: bytes) -> ModuleType:
    loader = _AuthenticatedSourceLoader(module_name, path, source_bytes)
    spec = importlib.util.spec_from_loader(module_name, loader, origin=str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create authenticated import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    missing = object()
    with _MODULE_EXECUTION_LOCK:
        previous = sys.modules.get(module_name, missing)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            if previous is missing:
                sys.modules.pop(module_name, None)
            else:
                sys.modules[module_name] = cast(Any, previous)
    return module


def _read_authenticated_file(
    path: Path,
    *,
    label: str,
    expected_sha256: str,
    expected_size: int | None = None,
) -> bytes:
    try:
        before = path.lstat()
    except OSError as exc:
        raise RuntimeError(f"cannot inspect {label} {path}: {exc}") from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise RuntimeError(f"{label} is not a regular file: {path}")

    no_follow = getattr(os, "O_NOFOLLOW", 0)

    def opener(raw_path: str, flags: int) -> int:
        return os.open(raw_path, flags | no_follow)

    try:
        with open(path, "rb", opener=opener) as handle:
            opened = os.fstat(handle.fileno())
            contents = handle.read()
            after = path.lstat()
    except OSError as exc:
        raise RuntimeError(f"cannot safely read {label} {path}: {exc}") from exc

    identities = {
        (before.st_dev, before.st_ino),
        (opened.st_dev, opened.st_ino),
        (after.st_dev, after.st_ino),
    }
    sizes = {before.st_size, opened.st_size, after.st_size, len(contents)}
    if (
        len(identities) != 1
        or len(sizes) != 1
        or not stat.S_ISREG(opened.st_mode)
        or not stat.S_ISREG(after.st_mode)
    ):
        raise RuntimeError(f"{label} changed while reading: {path}")
    if expected_size is not None and opened.st_size != expected_size:
        raise RuntimeError(
            f"{label} size mismatch: expected {expected_size}, got {opened.st_size}"
        )
    actual_sha256 = hashlib.sha256(contents).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"{label} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    return contents


def load_verified_k3_generator(
    upstream_root: Path, manifest_path: Path
) -> K3GeneratorSource:
    """Load the pinned generator from exact bytes authenticated before execution."""
    upstream_root = Path(os.path.abspath(upstream_root))
    manifest_path = Path(os.path.abspath(manifest_path))
    try:
        manifest_bytes = _read_authenticated_file(
            manifest_path,
            label="canonical upstream manifest",
            expected_sha256=CANONICAL_UPSTREAM_MANIFEST_SHA256,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"upstream manifest SHA-256 authentication failed: {exc}"
        ) from exc

    manifest = upstream.load_manifest_bytes(manifest_bytes, source=str(manifest_path))
    if manifest.commit != PINNED_UPSTREAM_COMMIT:
        raise RuntimeError(
            f"pinned upstream commit mismatch: expected {PINNED_UPSTREAM_COMMIT}, "
            f"got {manifest.commit}"
        )
    generator_entries = tuple(
        entry for entry in manifest.files if entry.path == PINNED_GENERATOR_FILENAME
    )
    if len(generator_entries) != 1:
        raise RuntimeError(
            f"manifest must contain exactly one {PINNED_GENERATOR_FILENAME!r} entry"
        )
    generator_entry = generator_entries[0]
    if generator_entry.sha256 != PINNED_GENERATOR_SHA256:
        raise RuntimeError(
            f"pinned generator manifest hash mismatch: expected {PINNED_GENERATOR_SHA256}, "
            f"got {generator_entry.sha256}"
        )

    report = upstream.verify_upstream(manifest, upstream_root)
    if report.commit != PINNED_UPSTREAM_COMMIT:
        raise RuntimeError(
            f"verified upstream commit mismatch: expected {PINNED_UPSTREAM_COMMIT}, "
            f"got {report.commit}"
        )
    generator_path = upstream_root / PINNED_GENERATOR_FILENAME
    generator_bytes = _read_authenticated_file(
        generator_path,
        label="pinned K3 generator",
        expected_sha256=PINNED_GENERATOR_SHA256,
        expected_size=generator_entry.size_bytes,
    )
    upstream.verify_upstream(manifest, upstream_root)
    module = _load_module(_GENERATOR_MODULE_NAME, generator_path, generator_bytes)
    upstream.verify_upstream(manifest, upstream_root)
    return K3GeneratorSource(
        module=module,
        commit=report.commit,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        generator_sha256=hashlib.sha256(generator_bytes).hexdigest(),
    )
