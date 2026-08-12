from __future__ import annotations

import hashlib
import json
import py_compile
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import kepler_newton_repro.k3_source as k3_source_module
from kepler_newton_repro.k3_source import (
    CANONICAL_UPSTREAM_MANIFEST_SHA256,
    K3GeneratorSource,
    PINNED_GENERATOR_FILENAME,
    PINNED_GENERATOR_SHA256,
    PINNED_UPSTREAM_COMMIT,
    load_verified_k3_generator,
)


PROJECT_ROOT = Path(__file__).parents[1]
MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"


def _upstream_status() -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all", "-z"],
        cwd=UPSTREAM,
        check=True,
        capture_output=True,
    ).stdout


def test_pinned_constants_match_canonical_manifest_and_generator_bytes() -> None:
    manifest_bytes = MANIFEST.read_bytes()
    manifest_data = json.loads(manifest_bytes)
    generator_entries = [
        entry
        for entry in manifest_data["repository"]["files"]
        if entry["path"] == PINNED_GENERATOR_FILENAME
    ]

    assert hashlib.sha256(manifest_bytes).hexdigest() == (
        CANONICAL_UPSTREAM_MANIFEST_SHA256
    )
    assert manifest_data["repository"]["commit"] == PINNED_UPSTREAM_COMMIT
    assert generator_entries == [
        {
            "path": "generate_kepler_cv.py",
            "size_bytes": 12571,
            "sha256": PINNED_GENERATOR_SHA256,
        }
    ]
    assert (
        hashlib.sha256((UPSTREAM / PINNED_GENERATOR_FILENAME).read_bytes()).hexdigest()
        == PINNED_GENERATOR_SHA256
    )


def test_authenticated_loader_executes_supplied_bytes_not_path_or_pycache(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "candidate.py"
    source_path.write_text("VALUE = 'cached-untrusted'\n", encoding="utf-8")
    py_compile.compile(str(source_path), doraise=True)
    source_path.write_text("VALUE = 'path-untrusted!!'\n", encoding="utf-8")

    module = k3_source_module._load_module(
        "_kepler_newton_k3_authenticated_test",
        source_path,
        b"VALUE = 'authenticated-bytes'\n",
    )

    assert module.VALUE == "authenticated-bytes"
    assert "_kepler_newton_k3_authenticated_test" not in sys.modules


@pytest.mark.parametrize("previous", [ModuleType("existing"), None])
def test_authenticated_loader_restores_prior_module_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    previous: ModuleType | None,
) -> None:
    module_name = "_kepler_newton_k3_module_restore_test"
    monkeypatch.setitem(sys.modules, module_name, previous)

    k3_source_module._load_module(module_name, tmp_path / "missing.py", b"VALUE = 1\n")

    assert module_name in sys.modules
    assert sys.modules[module_name] is previous


def test_authenticated_loader_serializes_shared_sys_modules_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name = "_kepler_newton_k3_concurrent_restore_test"
    control_name = "_kepler_newton_k3_concurrency_control"
    worker_count = 8
    barrier = threading.Barrier(worker_count)
    state_lock = threading.Lock()
    active = 0
    max_active = 0
    control = ModuleType(control_name)

    def enter() -> None:
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.02)

    def exit_execution() -> None:
        nonlocal active
        with state_lock:
            active -= 1

    control.enter = enter  # type: ignore[attr-defined]
    control.exit_execution = exit_execution  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, control_name, control)
    monkeypatch.delitem(sys.modules, module_name, raising=False)

    def load(index: int) -> int:
        barrier.wait(timeout=5)
        module = k3_source_module._load_module(
            module_name,
            tmp_path / f"candidate-{index}.py",
            (
                f"import {control_name} as control\n"
                "control.enter()\n"
                f"VALUE = {index}\n"
                "control.exit_execution()\n"
            ).encode(),
        )
        return module.VALUE

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        values = set(executor.map(load, range(worker_count)))

    assert values == set(range(worker_count))
    assert max_active == 1
    assert active == 0
    assert module_name not in sys.modules


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_real_pinned_generator_load_returns_immutable_provenance_and_stays_clean() -> (
    None
):
    assert _upstream_status() == b""

    source = load_verified_k3_generator(UPSTREAM, MANIFEST)

    assert isinstance(source, K3GeneratorSource)
    assert source.commit == PINNED_UPSTREAM_COMMIT
    assert source.manifest_sha256 == CANONICAL_UPSTREAM_MANIFEST_SHA256
    assert source.generator_sha256 == PINNED_GENERATOR_SHA256
    assert (
        Path(source.module.__file__).resolve()
        == (UPSTREAM / PINNED_GENERATOR_FILENAME).resolve()
    )
    assert callable(source.module.generate_kepler_trajectory)
    with pytest.raises(FrozenInstanceError):
        source.commit = "0" * 40  # type: ignore[misc]
    assert _upstream_status() == b""


@pytest.mark.parametrize("kind", ["altered", "symlink"])
def test_untrusted_manifest_is_rejected_before_generator_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    candidate = tmp_path / "upstream.json"
    if kind == "altered":
        candidate.write_bytes(MANIFEST.read_bytes() + b"\n")
    else:
        candidate.symlink_to(MANIFEST)
    imported = False

    def forbidden_import(*args: object) -> ModuleType:
        nonlocal imported
        imported = True
        raise AssertionError("untrusted manifest reached import")

    monkeypatch.setattr(k3_source_module, "_load_module", forbidden_import)

    with pytest.raises(RuntimeError, match="manifest SHA-256 authentication"):
        load_verified_k3_generator(UPSTREAM, candidate)
    assert not imported


@pytest.mark.parametrize("kind", ["altered", "symlink"])
def test_untrusted_generator_is_rejected_before_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    generator_path = tmp_path / PINNED_GENERATOR_FILENAME
    if kind == "altered":
        generator_path.write_bytes(b"VALUE = 'untrusted'\n")
    else:
        generator_path.symlink_to(UPSTREAM / PINNED_GENERATOR_FILENAME)
    monkeypatch.setattr(
        k3_source_module.upstream,
        "verify_upstream",
        lambda *args: SimpleNamespace(commit=PINNED_UPSTREAM_COMMIT),
    )
    imported = False

    def forbidden_import(*args: object) -> ModuleType:
        nonlocal imported
        imported = True
        raise AssertionError("untrusted generator reached import")

    monkeypatch.setattr(k3_source_module, "_load_module", forbidden_import)

    with pytest.raises(RuntimeError, match="pinned K3 generator"):
        load_verified_k3_generator(tmp_path, MANIFEST)
    assert not imported
