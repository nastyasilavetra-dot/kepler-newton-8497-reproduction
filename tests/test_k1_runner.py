from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch
import trackio

import kepler_newton_repro.k1_runner as k1_runner_module
from kepler_newton_repro.k1 import load_k1_experiment_config
from kepler_newton_repro.k1_runner import (
    K1RunError,
    _load_verified_sine,
    execute_k1_run,
)
from kepler_newton_repro.upstream import load_manifest, verify_upstream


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


def test_importing_verified_sine_does_not_dirty_upstream_checkout() -> None:
    assert _upstream_status() == b""
    previous_bytecode_setting = sys.dont_write_bytecode
    previous_model_module = sys.modules.get("model")

    module, commit = _load_verified_sine(UPSTREAM, MANIFEST)

    assert module.__file__ is not None
    assert Path(module.__file__).resolve() == (UPSTREAM / "sine.py").resolve()
    assert commit == "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
    assert sys.dont_write_bytecode is previous_bytecode_setting
    assert sys.modules.get("model") is previous_model_module
    assert "_kepler_newton_pinned_sine" not in sys.modules
    assert _upstream_status() == b""
    report = verify_upstream(load_manifest(MANIFEST), UPSTREAM)
    assert report.commit == commit


def test_failed_sine_import_restores_interpreter_and_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous_path = list(sys.path)
    previous_bytecode_setting = sys.dont_write_bytecode
    previous_model_module = sys.modules.get("model")

    class FailingLoader(importlib.abc.Loader):
        def create_module(self, spec: object) -> None:
            return None

        def exec_module(self, module: ModuleType) -> None:
            injected = ModuleType("model")
            injected.__file__ = str(UPSTREAM / "model.py")
            sys.modules["model"] = injected
            raise RuntimeError("synthetic import failure")

    spec = importlib.machinery.ModuleSpec(
        "_kepler_newton_pinned_sine", FailingLoader()
    )
    monkeypatch.setattr(
        k1_runner_module.importlib.util,
        "spec_from_file_location",
        lambda *args, **kwargs: spec,
    )

    with pytest.raises(RuntimeError, match="synthetic import failure"):
        _load_verified_sine(UPSTREAM, MANIFEST)

    assert sys.path == previous_path
    assert sys.dont_write_bytecode is previous_bytecode_setting
    assert sys.modules.get("model") is previous_model_module
    assert "_kepler_newton_pinned_sine" not in sys.modules
    assert _upstream_status() == b""


def test_two_step_run_writes_reloadable_verified_artifacts(tmp_path: Path) -> None:
    smoke = load_k1_experiment_config(
        PROJECT_ROOT / "configs" / "k1_spatial_map.json"
    ).smoke_run()
    micro = replace(
        smoke,
        n_layer=1,
        n_embd=4,
        num_points_per_trajectory=8,
        vocab_size=8,
        num_trajectories=4,
        n_steps=2,
        batch_size=2,
        lr_drop_step=1,
        probe_folds=2,
    )

    result = execute_k1_run(
        micro,
        project_root=PROJECT_ROOT,
        config_path=PROJECT_ROOT / "configs" / "k1_spatial_map.json",
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
        output_root=tmp_path,
        process_argv=("python", "scripts/run_k1.py", "--mode", "smoke"),
        enable_trackio=False,
    )

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    artifact_manifest = json.loads(result.artifacts_path.read_text(encoding="utf-8"))
    assert summary["supports_claim_verdict"] is False
    assert summary["eligible_for_confirmatory_aggregate"] is False
    assert summary["upstream"]["verified_before_import"] is True
    assert summary["effective_config"]["n_steps"] == 2
    provenance = summary["provenance"]
    assert provenance["process_argv"] == [
        "python",
        "scripts/run_k1.py",
        "--mode",
        "smoke",
    ]
    assert provenance["git"]["commit"] == subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert isinstance(provenance["git"]["dirty"], bool)
    assert set(provenance["files_sha256"]) == {
        "src/kepler_newton_repro/k1.py",
        "src/kepler_newton_repro/k1_runner.py",
        "scripts/run_k1.py",
        "config",
        "upstream_manifest",
        "pyproject.toml",
        "uv.lock",
    }
    assert (
        provenance["files_sha256"]["config"]
        == micro.source_config_sha256
    )
    assert len(artifact_manifest["files"]) == 4
    for entry in artifact_manifest["files"]:
        path = result.output_dir / entry["path"]
        assert path.stat().st_size == entry["size_bytes"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]

    metrics = np.load(result.output_dir / "metrics.npz", allow_pickle=False)
    assert np.array_equal(metrics["step"], np.array([0, 1]))
    assert np.allclose(metrics["learning_rate"], [1e-3, 1e-4], rtol=0, atol=1e-15)
    assert all(np.isfinite(metrics[name]).all() for name in metrics.files)
    embedding = np.load(result.output_dir / "token_embedding.npy", allow_pickle=False)
    assert embedding.shape == (8, 4)
    checkpoint = torch.load(
        result.output_dir / "checkpoint.pt", map_location="cpu", weights_only=True
    )
    assert checkpoint["upstream_commit"] == "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
    assert checkpoint["provenance"] == provenance
    assert "transformer.wte.weight" in checkpoint["model_state_dict"]
    assert _upstream_status() == b""
    verify_upstream(load_manifest(MANIFEST), UPSTREAM)


def test_dirty_confirmatory_run_is_refused_before_import_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = load_k1_experiment_config(
        PROJECT_ROOT / "configs" / "k1_spatial_map.json"
    ).confirmatory_run(vocab_size=64, num_trajectories=64, device="cpu")
    provenance = {
        "git": {"commit": "0" * 40, "dirty": True, "status": ["?? changed"]},
        "process_argv": ["python", "scripts/run_k1.py"],
        "files_sha256": {
            "config": run.source_config_sha256,
            "upstream_manifest": k1_runner_module.CANONICAL_UPSTREAM_MANIFEST_SHA256,
        },
    }
    monkeypatch.setattr(  # type: ignore[attr-defined]
        k1_runner_module,
        "_collect_run_provenance",
        lambda **_: provenance,
    )

    def forbidden_import(*args: object, **kwargs: object) -> object:
        raise AssertionError("upstream import must not occur for dirty confirmatory runs")

    monkeypatch.setattr(  # type: ignore[attr-defined]
        k1_runner_module, "_load_verified_sine", forbidden_import
    )

    with pytest.raises(K1RunError, match="clean Git worktree"):
        execute_k1_run(
            run,
            project_root=PROJECT_ROOT,
            config_path=PROJECT_ROOT / "configs" / "k1_spatial_map.json",
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=tmp_path / "outputs",
            process_argv=("python", "scripts/run_k1.py"),
            enable_trackio=False,
        )
    assert not (tmp_path / "outputs").exists()


def test_mutated_confirmatory_run_is_refused_before_import_or_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    smoke = load_k1_experiment_config(
        PROJECT_ROOT / "configs" / "k1_spatial_map.json"
    ).smoke_run()
    mutated = replace(
        smoke,
        run_kind="confirmatory",
        eligible_for_confirmatory_aggregate=True,
        n_steps=1,
        lr_drop_step=0,
    )
    provenance = {
        "git": {"commit": "0" * 40, "dirty": False, "status": []},
        "process_argv": ["python", "scripts/run_k1.py"],
        "files_sha256": {
            "config": smoke.source_config_sha256,
            "upstream_manifest": k1_runner_module.CANONICAL_UPSTREAM_MANIFEST_SHA256,
        },
    }
    monkeypatch.setattr(
        k1_runner_module,
        "_collect_run_provenance",
        lambda **_: provenance,
    )

    def forbidden_import(*args: object, **kwargs: object) -> object:
        raise AssertionError("mutated confirmatory run reached upstream import")

    monkeypatch.setattr(k1_runner_module, "_load_verified_sine", forbidden_import)
    output_root = tmp_path / "outputs"
    with pytest.raises(K1RunError, match="exact canonical confirmatory run"):
        execute_k1_run(
            mutated,
            project_root=PROJECT_ROOT,
            config_path=PROJECT_ROOT / "configs" / "k1_spatial_map.json",
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            process_argv=("python", "scripts/run_k1.py"),
            enable_trackio=False,
        )
    assert not output_root.exists()


def test_trackio_init_failure_does_not_create_retry_blocking_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = load_k1_experiment_config(
        PROJECT_ROOT / "configs" / "k1_spatial_map.json"
    ).smoke_run()

    def fail_init(**kwargs: object) -> None:
        raise RuntimeError("synthetic Trackio init failure")

    monkeypatch.setattr(trackio, "init", fail_init)
    output_root = tmp_path / "outputs"
    with pytest.raises(RuntimeError, match="synthetic Trackio init failure"):
        execute_k1_run(
            run,
            project_root=PROJECT_ROOT,
            config_path=PROJECT_ROOT / "configs" / "k1_spatial_map.json",
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            process_argv=("python", "scripts/run_k1.py"),
            enable_trackio=True,
        )
    assert not output_root.exists()


def test_noncanonical_upstream_manifest_cannot_enter_confirmatory_aggregate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = load_k1_experiment_config(
        PROJECT_ROOT / "configs" / "k1_spatial_map.json"
    ).confirmatory_run(vocab_size=64, num_trajectories=64, device="cpu")
    provenance = {
        "git": {"commit": "0" * 40, "dirty": False, "status": []},
        "process_argv": ["python", "scripts/run_k1.py"],
        "files_sha256": {
            "config": run.source_config_sha256,
            "upstream_manifest": "f" * 64,
        },
    }
    monkeypatch.setattr(
        k1_runner_module,
        "_collect_run_provenance",
        lambda **_: provenance,
    )

    def forbidden_import(*args: object, **kwargs: object) -> object:
        raise AssertionError("noncanonical manifest must be refused before import")

    monkeypatch.setattr(k1_runner_module, "_load_verified_sine", forbidden_import)
    with pytest.raises(K1RunError, match="canonical upstream manifest"):
        execute_k1_run(
            run,
            project_root=PROJECT_ROOT,
            config_path=PROJECT_ROOT / "configs" / "k1_spatial_map.json",
            upstream_root=UPSTREAM,
            manifest_path=tmp_path / "different-upstream.json",
            output_root=tmp_path / "outputs",
            process_argv=("python", "scripts/run_k1.py"),
            enable_trackio=False,
        )
    assert not (tmp_path / "outputs").exists()
