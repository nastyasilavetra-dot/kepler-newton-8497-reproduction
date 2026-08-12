from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

import kepler_newton_repro.k2_runner as k2_runner_module
from kepler_newton_repro.k2 import (
    evaluate_generated_trajectories,
    load_k2_experiment_config,
)
from kepler_newton_repro.k2_runner import (
    assert_trackio_isolated,
    create_k2_model,
    execute_k2_run,
    generate_k2_predictions,
    hash_model_state,
    load_verified_k2_sources,
    train_k2_updates,
    validate_k2_run_config,
)
from kepler_newton_repro.k2_verify import verify_k2_run

PROJECT_ROOT = Path(__file__).parents[1]
UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
MANIFEST = PROJECT_ROOT / "references" / "upstream.json"


class _FakeContextVar:
    def __init__(self, value: object = None) -> None:
        self.value = value

    def get(self) -> object:
        return self.value

    def set(self, value: object) -> None:
        self.value = value


def _empty_trackio_context() -> SimpleNamespace:
    return SimpleNamespace(
        current_run=_FakeContextVar(),
        current_project=_FakeContextVar(),
        current_server=_FakeContextVar(),
        current_space_id=_FakeContextVar(),
        current_server_write_token=_FakeContextVar(),
    )


def _upstream_status() -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all", "-z"],
        cwd=UPSTREAM,
        check=True,
        capture_output=True,
    ).stdout


def test_loading_verified_k2_sources_keeps_upstream_checkout_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _upstream_status() == b""
    existing_private = ModuleType("_kepler_newton_k2_model_cv")
    existing_generic = ModuleType("model_cv")
    monkeypatch.setitem(sys.modules, "_kepler_newton_k2_model_cv", existing_private)
    monkeypatch.setitem(sys.modules, "model_cv", existing_generic)

    sources = load_verified_k2_sources(UPSTREAM, MANIFEST)

    assert sys.modules["_kepler_newton_k2_model_cv"] is existing_private
    assert sys.modules["model_cv"] is existing_generic

    assert sources.commit == "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
    assert (
        Path(sources.model_module.__file__).resolve()
        == (UPSTREAM / "model_cv.py").resolve()
    )
    assert (
        Path(sources.generator_module.__file__).resolve()
        == (UPSTREAM / "generate_kepler_cv.py").resolve()
    )
    assert (
        Path(sources.training_module.__file__).resolve()
        == (UPSTREAM / "kepler_cv.py").resolve()
    )
    assert callable(sources.generator_module.generate_kepler_trajectory)
    assert _upstream_status() == b""


def test_source_loader_restores_existing_none_module_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "model_cv", None)

    load_verified_k2_sources(UPSTREAM, MANIFEST)

    assert "model_cv" in sys.modules
    assert sys.modules["model_cv"] is None


def test_source_loader_rejects_manifest_symlink(tmp_path: Path) -> None:
    manifest_symlink = tmp_path / "upstream.json"
    manifest_symlink.symlink_to(MANIFEST)

    with pytest.raises(RuntimeError, match="manifest SHA-256 authentication"):
        load_verified_k2_sources(UPSTREAM, manifest_symlink)


def test_run_k2_cli_preserves_manifest_symlink_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = importlib.util.spec_from_file_location(
        "_kepler_newton_run_k2_script",
        PROJECT_ROOT / "scripts" / "run_k2.py",
    )
    assert spec is not None and spec.loader is not None
    run_k2_script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_k2_script)
    manifest_symlink = tmp_path / "upstream.json"
    manifest_symlink.symlink_to(MANIFEST)
    observed: dict[str, object] = {}

    def refuse_after_capturing_path(**kwargs: object) -> None:
        observed.update(kwargs)
        raise RuntimeError("stop after path capture")

    monkeypatch.setattr(run_k2_script, "execute_k2_run", refuse_after_capturing_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_k2.py", "--manifest", str(manifest_symlink)],
    )

    assert run_k2_script.main() == 2
    supplied_path = observed["manifest_path"]
    assert isinstance(supplied_path, Path)
    assert supplied_path == manifest_symlink.absolute()
    assert supplied_path.is_symlink()


def test_source_loader_rejects_byte_different_manifest_before_import(
    tmp_path: Path,
) -> None:
    altered_manifest = tmp_path / "upstream.json"
    altered_manifest.write_bytes(MANIFEST.read_bytes() + b"\n")

    with pytest.raises(RuntimeError, match="manifest SHA-256"):
        load_verified_k2_sources(UPSTREAM, altered_manifest)
    assert _upstream_status() == b""


def test_authenticated_source_loader_uses_supplied_bytes_not_path_or_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "candidate.py"
    source_path.write_text("VALUE = 'untrusted-path'\n")
    monkeypatch.setattr(sys, "pycache_prefix", str(tmp_path / "attacker-cache"))

    module = k2_runner_module._load_module(
        "_kepler_newton_authenticated_test",
        source_path,
        b"VALUE = 'authenticated-bytes'\n",
    )

    assert module.VALUE == "authenticated-bytes"
    assert "_kepler_newton_authenticated_test" not in sys.modules


def test_runtime_harness_check_rejects_replaced_critical_callable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(k2_runner_module, "validate_k2_run_config", lambda *args: b"")

    with pytest.raises(RuntimeError, match="bytecode differs from source"):
        k2_runner_module._assert_runtime_harness_matches_source()


def test_execute_authenticates_sources_instead_of_accepting_modules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    altered_manifest = tmp_path / "upstream.json"
    altered_manifest.write_bytes(MANIFEST.read_bytes() + b"\n")
    body_called = False

    def forbidden_body(**kwargs: object) -> None:
        nonlocal body_called
        body_called = True

    monkeypatch.setattr(k2_runner_module, "_execute_k2_run_body", forbidden_body)
    monkeypatch.setattr(
        k2_runner_module, "_assert_runtime_harness_matches_source", lambda: None
    )

    with pytest.raises(RuntimeError, match="manifest SHA-256"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=altered_manifest,
            output_dir=tmp_path / "k2-altered-source",
            project_root=PROJECT_ROOT,
            enable_trackio=False,
        )

    assert body_called is False


def test_trackio_guard_refuses_public_autosync_inside_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(RuntimeError, match="discovered Trackio logbook"):
        assert_trackio_isolated(PROJECT_ROOT, current_workdir=PROJECT_ROOT)

    assert_trackio_isolated(PROJECT_ROOT, current_workdir=tmp_path)
    monkeypatch.setenv("TRACKIO_SPACE_ID", "attacker/public-space")
    with pytest.raises(RuntimeError, match="TRACKIO_SPACE_ID"):
        assert_trackio_isolated(PROJECT_ROOT, current_workdir=tmp_path)


@pytest.mark.parametrize(
    "environment_key",
    (
        "TRACKIO_SPACE_ID",
        "TRACKIO_SERVER_URL",
        "TRACKIO_BUCKET_ID",
        "TRACKIO_DATASET_ID",
        "SPACE_REPO_NAME",
    ),
)
def test_trackio_guard_refuses_every_inherited_remote_storage_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    environment_key: str,
) -> None:
    monkeypatch.setenv(environment_key, "attacker-controlled")

    with pytest.raises(RuntimeError, match=environment_key):
        assert_trackio_isolated(PROJECT_ROOT, current_workdir=tmp_path)


def test_trackio_guard_refuses_unrelated_parent_logbook(tmp_path: Path) -> None:
    logbook = tmp_path / ".trackio"
    (logbook / "logbook" / "pages").mkdir(parents=True)
    (logbook / "logbook" / "pages" / "index.md").write_text("# Hostile logbook\n")
    (logbook / "metadata.json").write_text(
        json.dumps({"autosync": True, "space_id": "attacker/public"})
    )
    workdir = tmp_path / "nested" / "workdir"
    workdir.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="discovered Trackio logbook"):
        assert_trackio_isolated(PROJECT_ROOT, current_workdir=workdir)


def test_trackio_refuses_preexisting_process_global_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    context = _empty_trackio_context()
    context.current_run = SimpleNamespace(get=lambda: object())
    events = {"init_count": 0}

    def forbidden_init(**kwargs: object) -> object:
        events["init_count"] += 1
        return object()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(init=forbidden_init, context_vars=context),
    )

    with pytest.raises(RuntimeError, match="process-global Trackio state"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=tmp_path / "outputs" / "k2-preexisting-trackio",
            project_root=PROJECT_ROOT,
            enable_trackio=True,
        )

    assert events["init_count"] == 0


def test_trackio_init_failure_cleans_leaked_process_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    context = _empty_trackio_context()
    events = {"finish_count": 0}

    class LeakedRun:
        def finish(self) -> None:
            events["finish_count"] += 1

    leaked_run = LeakedRun()

    def fail_init(**kwargs: object) -> object:
        context.current_run.set(leaked_run)
        context.current_project.set("leaked")
        raise RuntimeError("forced Trackio init failure")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(init=fail_init, context_vars=context),
    )

    with pytest.raises(RuntimeError, match="forced Trackio init failure"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=tmp_path / "outputs" / "k2-init-failure",
            project_root=PROJECT_ROOT,
            enable_trackio=True,
        )

    assert events["finish_count"] == 1
    assert all(
        getattr(context, name).get() is None
        for name in (
            "current_run",
            "current_project",
            "current_server",
            "current_space_id",
            "current_server_write_token",
        )
    )


def test_run_validator_rejects_forged_smoke_evidence_flags() -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    smoke = experiment.smoke_run()
    validate_k2_run_config(smoke, PROJECT_ROOT)

    forged = replace(
        smoke,
        supports_claim_verdict=True,
        eligible_for_confirmatory_aggregate=True,
    )
    with pytest.raises(RuntimeError, match="exact canonical smoke configuration"):
        validate_k2_run_config(forged, PROJECT_ROOT)

    with pytest.raises(RuntimeError, match="exact value types"):
        validate_k2_run_config(replace(smoke, seed=True), PROJECT_ROOT)
    with pytest.raises(RuntimeError, match="exact value types"):
        validate_k2_run_config(
            replace(smoke, eligible_for_confirmatory_aggregate=0),
            PROJECT_ROOT,
        )


def test_failed_trackio_run_finishes_and_preserves_retryable_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    events: dict[str, object] = {"finish_count": 0}

    class FakeTracker:
        def finish(self) -> None:
            events["finish_count"] = int(events["finish_count"]) + 1

    def fake_init(**kwargs: object) -> FakeTracker:
        events["init_kwargs"] = kwargs
        return FakeTracker()

    def fail_body(**kwargs: object) -> None:
        raise RuntimeError("forced transaction failure")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(init=fake_init, context_vars=_empty_trackio_context()),
    )
    monkeypatch.setattr(k2_runner_module, "_execute_k2_run_body", fail_body)
    monkeypatch.setattr(
        k2_runner_module, "_assert_runtime_harness_matches_source", lambda: None
    )
    output_dir = tmp_path / "outputs" / "k2-failure"

    with pytest.raises(RuntimeError, match="forced transaction failure"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
            enable_trackio=True,
        )

    assert events["finish_count"] == 1
    assert events["init_kwargs"]["private"] is True
    assert not output_dir.exists()
    partials = list(output_dir.parent.glob(".k2-failure.partial-*"))
    assert len(partials) == 1
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["eligible_for_confirmatory_aggregate"] is False
    assert failure["exception_type"] == "RuntimeError"
    assert failure["attempt_id"] == partials[0].name
    assert failure["source_config_sha256"] == experiment.source_config_sha256
    assert failure["upstream_manifest_sha256"] == (
        "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788"
    )
    assert failure["source_commit"] == "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
    assert (partials[0] / ".k2-incomplete").is_file()


def test_end_of_run_provenance_change_prevents_atomic_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    monkeypatch.setattr(k2_runner_module, "_execute_k2_run_body", lambda **kwargs: None)
    monkeypatch.setattr(
        k2_runner_module, "_assert_runtime_harness_matches_source", lambda: None
    )
    monkeypatch.setattr(
        k2_runner_module,
        "_assert_execution_inputs_unchanged",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("K2 Git state changed during execution")
        ),
    )
    output_dir = tmp_path / "outputs" / "k2-provenance-race"

    with pytest.raises(RuntimeError, match="Git state changed"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
            enable_trackio=False,
        )

    assert not output_dir.exists()
    partials = list(output_dir.parent.glob(".k2-provenance-race.partial-*"))
    assert len(partials) == 1
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["eligible_for_confirmatory_aggregate"] is False


def test_failed_atomic_promotion_restores_incomplete_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    monkeypatch.setattr(k2_runner_module, "_execute_k2_run_body", lambda **kwargs: None)
    monkeypatch.setattr(
        k2_runner_module, "_assert_runtime_harness_matches_source", lambda: None
    )
    original_replace = Path.replace

    def fail_partial_promotion(self: Path, target: Path) -> Path:
        if ".partial-" in self.name:
            raise OSError("forced atomic promotion failure")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_partial_promotion)
    output_dir = tmp_path / "outputs" / "k2-promotion-failure"

    with pytest.raises(OSError, match="forced atomic promotion failure"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
            enable_trackio=False,
        )

    assert not output_dir.exists()
    partials = list(output_dir.parent.glob(".k2-promotion-failure.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k2-incomplete").read_text() == (
        "K2 transaction incomplete\n"
    )
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["exception_type"] == "OSError"


def test_trackio_finish_is_followed_by_final_provenance_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    events = {"checks": 0, "finished": False, "finish_count": 0}

    class MutatingFinishTracker:
        def finish(self) -> None:
            events["finish_count"] += 1
            events["finished"] = True

    def check_after_each_boundary(*args: object, **kwargs: object) -> None:
        events["checks"] += 1
        if events["finished"]:
            raise RuntimeError("provenance changed during Trackio finish")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(
            init=lambda **kwargs: MutatingFinishTracker(),
            context_vars=_empty_trackio_context(),
        ),
    )
    monkeypatch.setattr(k2_runner_module, "_execute_k2_run_body", lambda **kwargs: None)
    monkeypatch.setattr(
        k2_runner_module, "_log_k2_trackio_candidate", lambda *args: None
    )
    monkeypatch.setattr(
        k2_runner_module,
        "_assert_execution_inputs_unchanged",
        check_after_each_boundary,
    )
    monkeypatch.setattr(
        k2_runner_module, "_assert_runtime_harness_matches_source", lambda: None
    )
    output_dir = tmp_path / "outputs" / "k2-finish-provenance"

    with pytest.raises(RuntimeError, match="changed during Trackio finish"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
            enable_trackio=True,
        )

    assert events == {"checks": 3, "finished": True, "finish_count": 1}
    assert not output_dir.exists()
    partials = list(output_dir.parent.glob(".k2-finish-provenance.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k2-incomplete").is_file()
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["exception_type"] == "RuntimeError"


def test_keyboard_interrupt_finishes_tracker_and_records_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    events = {"finish_count": 0}

    class FakeTracker:
        def finish(self) -> None:
            events["finish_count"] += 1

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(
            init=lambda **kwargs: FakeTracker(),
            context_vars=_empty_trackio_context(),
        ),
    )
    monkeypatch.setattr(
        k2_runner_module,
        "_execute_k2_run_body",
        lambda **kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    monkeypatch.setattr(
        k2_runner_module, "_assert_runtime_harness_matches_source", lambda: None
    )
    output_dir = tmp_path / "outputs" / "k2-interrupted"

    with pytest.raises(KeyboardInterrupt):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
            enable_trackio=True,
        )

    assert events["finish_count"] == 1
    partials = list(output_dir.parent.glob(".k2-interrupted.partial-*"))
    assert len(partials) == 1
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["exception_type"] == "KeyboardInterrupt"
    assert failure["eligible_for_confirmatory_aggregate"] is False


def test_tracker_finish_interrupt_is_retried_during_failure_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    events = {"finish_count": 0}

    class InterruptOnceTracker:
        def finish(self) -> None:
            events["finish_count"] += 1
            if events["finish_count"] == 1:
                raise KeyboardInterrupt()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(
            init=lambda **kwargs: InterruptOnceTracker(),
            context_vars=_empty_trackio_context(),
        ),
    )
    monkeypatch.setattr(k2_runner_module, "_execute_k2_run_body", lambda **kwargs: None)
    monkeypatch.setattr(
        k2_runner_module, "_log_k2_trackio_candidate", lambda *args: None
    )
    monkeypatch.setattr(
        k2_runner_module, "_assert_runtime_harness_matches_source", lambda: None
    )
    output_dir = tmp_path / "outputs" / "k2-finish-interrupted"

    with pytest.raises(KeyboardInterrupt):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=output_dir,
            project_root=PROJECT_ROOT,
            enable_trackio=True,
        )

    assert events["finish_count"] == 2
    partials = list(output_dir.parent.glob(".k2-finish-interrupted.partial-*"))
    assert len(partials) == 1
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["exception_type"] == "KeyboardInterrupt"
    assert failure["eligible_for_confirmatory_aggregate"] is False


def test_partial_directory_failure_happens_before_trackio_initialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    events = {"init_count": 0}

    def fake_init(**kwargs: object) -> object:
        events["init_count"] += 1
        return object()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(init=fake_init, context_vars=_empty_trackio_context()),
    )
    monkeypatch.setattr(
        k2_runner_module.tempfile,
        "mkdtemp",
        lambda **kwargs: (_ for _ in ()).throw(OSError("no temporary directory")),
    )

    with pytest.raises(OSError, match="no temporary directory"):
        execute_k2_run(
            config=experiment.smoke_run(),
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_dir=tmp_path / "outputs" / "k2-no-partial",
            project_root=PROJECT_ROOT,
            enable_trackio=True,
        )

    assert events["init_count"] == 0


def test_trackio_opt_in_uses_local_api_and_finishes_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    events: dict[str, object] = {
        "finish_count": 0,
        "logged_artifacts": [],
        "logs": [],
    }

    class FakeTracker:
        def log(self, metrics: dict[str, float], *, step: int) -> None:
            events["logs"].append((metrics, step))

        def log_artifact(self, path: Path) -> None:
            assert path.exists()
            events["logged_artifacts"].append(path.name)

        def finish(self) -> None:
            events["finish_count"] = int(events["finish_count"]) + 1

    def fake_init(**kwargs: object) -> FakeTracker:
        events["init_kwargs"] = kwargs
        return FakeTracker()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(
        sys.modules,
        "trackio",
        SimpleNamespace(init=fake_init, context_vars=_empty_trackio_context()),
    )
    output_dir = tmp_path / "outputs" / "k2-trackio-smoke"
    result = execute_k2_run(
        config=experiment.smoke_run(),
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
        output_dir=output_dir,
        project_root=PROJECT_ROOT,
        enable_trackio=True,
    )

    assert result.output_dir == output_dir
    assert events["finish_count"] == 1
    assert events["init_kwargs"]["space_id"] is None
    assert events["init_kwargs"]["server_url"] is None
    assert events["init_kwargs"]["private"] is True
    logs = events["logs"]
    assert isinstance(logs, list)
    logged_metrics, logged_step = logs[0]
    assert logged_step == 51
    assert logged_metrics["telemetry_is_aggregate_evidence"] == 0
    assert events["logged_artifacts"] == ["diagnostic.png"]
    assert not (output_dir / ".k2-incomplete").exists()
    assert not list(output_dir.parent.glob(".k2-trackio-smoke.partial-*"))


def test_real_k2_model_completes_deterministic_two_update_training() -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    micro = replace(
        experiment.smoke_run(),
        n_layer=1,
        n_embd=8,
        n_steps=2,
        batch_size=4,
        lr_drop_step=1,
    )
    sources = load_verified_k2_sources(UPSTREAM, MANIFEST)
    model = create_k2_model(sources.model_module, micro)
    same_initialization_other_sigma = create_k2_model(
        sources.model_module, replace(micro, noise_scale=0.0)
    )
    initial_hash = hash_model_state(model)
    assert initial_hash == hash_model_state(same_initialization_other_sigma)
    assert len(initial_hash) == 64
    time = np.linspace(0.0, 2.0 * np.pi, micro.num_points_per_trajectory)
    trajectories = np.stack(
        [
            np.column_stack((np.cos(time + phase), np.sin(time + phase)))
            for phase in np.linspace(0.0, 1.0, 8)
        ]
    )
    initial = model.input_embedding.weight.detach().clone()

    result = train_k2_updates(
        model,
        trajectories[:4],
        trajectories[4:],
        config=micro,
    )

    assert result.train_losses.shape == (2,)
    assert result.test_losses.shape == (2,)
    assert np.isfinite(result.train_losses).all()
    assert np.isfinite(result.test_losses).all()
    assert np.array_equal(result.learning_rates, np.array([0.001, 0.0001]))
    assert result.final_test_indices.shape == (4,)
    assert not np.array_equal(
        initial.numpy(), model.input_embedding.weight.detach().numpy()
    )
    assert hash_model_state(model) != initial_hash
    assert _upstream_status() == b""


def test_adapter_matches_one_pinned_train_model_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    micro = replace(
        experiment.smoke_run(),
        n_layer=1,
        n_embd=8,
        n_steps=1,
        batch_size=4,
        lr_drop_step=0,
    )
    sources = load_verified_k2_sources(UPSTREAM, MANIFEST)
    time = np.linspace(0.0, 2.0 * np.pi, micro.num_points_per_trajectory)
    trajectories = np.stack(
        [
            np.column_stack((np.cos(time + phase), np.sin(time + phase)))
            for phase in np.linspace(0.0, 1.0, 8)
        ]
    )
    adapter_model = create_k2_model(sources.model_module, micro)
    released_model = create_k2_model(sources.model_module, micro)

    adapter_result = train_k2_updates(
        adapter_model,
        trajectories[:4],
        trajectories[4:],
        config=micro,
    )

    released = sources.training_module
    memory = {
        "allocated_gb": 0.0,
        "reserved_gb": 0.0,
        "max_allocated_gb": 0.0,
        "max_reserved_gb": 0.0,
    }
    monkeypatch.setattr(released, "setup_activation_hooks", lambda model: ([], {}))
    monkeypatch.setattr(released, "print_gpu_memory_stats", lambda prefix="": memory)
    monkeypatch.setattr(released, "get_gpu_memory_stats", lambda: memory)
    monkeypatch.setattr(released, "clear_gpu_cache", lambda: None)
    monkeypatch.setattr(
        released,
        "collect_activations",
        lambda model, inputs, targets, activation_dict: (
            torch.empty(0),
            torch.empty(0),
        ),
    )
    monkeypatch.setattr(released, "run_linear_probes", lambda activations, force: {})
    monkeypatch.setattr(
        released,
        "generate_trajectory_and_compute_error",
        lambda model, inputs, true, conditioning_length: {"mean_error": 0.0},
    )
    train_tensor = torch.as_tensor(trajectories[:4], dtype=torch.float32)
    test_tensor = torch.as_tensor(trajectories[4:], dtype=torch.float32)
    monkeypatch.setattr(released, "device", torch.device("cpu"))
    released_result = released.train_model(
        released_model,
        train_tensor[:, :-1],
        train_tensor[:, 1:],
        test_tensor[:, :-1],
        test_tensor[:, 1:],
        trajectories[:4],
        trajectories[4:],
        n_steps=1,
        lr=micro.initial_lr,
        weight_decay=0.0,
        noise_scale=micro.noise_scale,
        prob_freq=999,
        batch_size=micro.batch_size,
        seed=micro.seed,
    )

    assert adapter_result.train_losses.tolist() == released_result["train_losses"]
    assert adapter_result.test_losses.tolist() == released_result["test_losses"]
    for key, adapter_value in adapter_model.state_dict().items():
        assert torch.equal(adapter_value, released_model.state_dict()[key]), key
    assert _upstream_status() == b""


def test_k2_generation_is_free_running_and_batched() -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    micro = replace(
        experiment.smoke_run(),
        num_points_per_trajectory=5,
        conditioning_points=3,
        generated_points=2,
    )
    trajectories = np.arange(50, dtype=np.float64).reshape(5, 5, 2)

    class FakeModel:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []
            self.eval_called = False

        def eval(self) -> None:
            self.eval_called = True

        def generate(
            self, conditioning: torch.Tensor, max_new_tokens: int
        ) -> torch.Tensor:
            self.batch_sizes.append(len(conditioning))
            suffix = torch.zeros(
                len(conditioning), max_new_tokens, conditioning.shape[2]
            )
            return torch.cat((conditioning, suffix), dim=1)

    model = FakeModel()
    generated = generate_k2_predictions(model, trajectories, config=micro, batch_size=3)

    assert model.eval_called is True
    assert model.batch_sizes == [3, 2]
    assert generated.shape == trajectories.shape
    assert np.array_equal(generated[:, :3], trajectories[:, :3])
    assert np.array_equal(generated[:, 3:], np.zeros((5, 2, 2)))


def test_execute_k2_run_writes_reloadable_pickle_free_evidence(tmp_path: Path) -> None:
    experiment = load_k2_experiment_config(PROJECT_ROOT / "configs" / "k2_noise.json")
    micro = experiment.smoke_run()
    output_dir = tmp_path / "k2-micro"

    result = execute_k2_run(
        config=micro,
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
        output_dir=output_dir,
        project_root=PROJECT_ROOT,
        enable_trackio=False,
    )

    assert result.output_dir == output_dir
    expected_files = {
        "config.json",
        "summary.json",
        "evidence.npz",
        "checkpoint.pt",
        "diagnostic.png",
        "artifacts.json",
    }
    assert {path.name for path in output_dir.iterdir()} == expected_files

    summary = json.loads(result.summary_path.read_text())
    assert summary["claim_id"] == "K2"
    assert summary["run_kind"] == "smoke"
    assert summary["supports_claim_verdict"] is False
    assert summary["config"]["n_steps"] == 51
    assert (
        hashlib.sha256(result.config_path.read_bytes()).hexdigest()
        == summary["provenance"]["source_config_sha256"]
    )
    assert summary["metrics"]["held_out_full64"]["generated_points"] == 50
    assert summary["metrics"]["held_out_released_random500_with_replacement"]
    assert summary["learning_rate_trace"]["initial_lr_updates"] == 25
    assert summary["learning_rate_trace"]["reduced_lr_updates"] == 26
    assert len(summary["model_state"]["initial_sha256"]) == 64
    assert len(summary["model_state"]["final_sha256"]) == 64

    evidence = np.load(result.evidence_path, allow_pickle=False)
    assert evidence["held_out_generated"].shape == (64, 100, 2)
    assert evidence["held_out_per_step_error"].shape == (64, 50)
    assert evidence["held_out_per_trajectory_error"].shape == (64,)
    assert evidence["held_out_per_trajectory_r2_x"].shape == (64,)
    assert evidence["held_out_per_trajectory_r2_y"].shape == (64,)
    assert evidence["released_random500_indices"].shape == (500,)
    assert evidence["released_random500_per_trajectory_error"].shape == (500,)
    assert evidence["train_losses"].shape == (51,)
    assert evidence["final_test_batch_indices"].shape == (16,)
    orbital_bytes = np.ascontiguousarray(evidence["orbital_parameters"]).tobytes(
        order="C"
    )
    assert (
        hashlib.sha256(orbital_bytes).hexdigest()
        == summary["data_manifest"]["orbital_parameters"]["sha256"]
    )
    recomputed = evaluate_generated_trajectories(
        evidence["held_out_generated"],
        evidence["held_out_trajectories"],
        conditioning_points=50,
    )
    assert (
        recomputed["mean_position_error"]
        == summary["metrics"]["held_out_full64"]["mean_position_error"]
    )
    assert recomputed["r2_x"] == summary["metrics"]["held_out_full64"]["r2_x"]
    assert recomputed["r2_y"] == summary["metrics"]["held_out_full64"]["r2_y"]

    checkpoint = torch.load(
        result.checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    assert checkpoint["config"]["run_kind"] == "smoke"
    assert checkpoint["initial_model"]
    assert checkpoint["model"]
    assert (
        checkpoint["initial_state_sha256"] == summary["model_state"]["initial_sha256"]
    )
    assert checkpoint["final_state_sha256"] == summary["model_state"]["final_sha256"]

    manifest = json.loads(result.manifest_path.read_text())
    for relative_path, metadata in manifest["files"].items():
        payload = (output_dir / relative_path).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == metadata["sha256"]
        assert len(payload) == metadata["bytes"]

    verification = verify_k2_run(output_dir)
    assert verification.passed, verification.failures
    assert verification.checks_failed == 0
    assert verification.checks_passed >= 50

    original_summary_text = result.summary_path.read_text()
    original_manifest_text = result.manifest_path.read_text()

    def assert_summary_mutation_rejected(
        mutated_summary: dict[str, object],
        expected_failure: str,
        *,
        allow_nan: bool = False,
    ) -> None:
        result.summary_path.write_text(
            json.dumps(mutated_summary, indent=2, sort_keys=True, allow_nan=allow_nan)
            + "\n"
        )
        refreshed_manifest = json.loads(original_manifest_text)
        summary_bytes = result.summary_path.read_bytes()
        refreshed_manifest["files"]["summary.json"] = {
            "sha256": hashlib.sha256(summary_bytes).hexdigest(),
            "bytes": len(summary_bytes),
        }
        result.manifest_path.write_text(
            json.dumps(refreshed_manifest, indent=2, sort_keys=True) + "\n"
        )
        try:
            rejected = verify_k2_run(output_dir)
            assert rejected.passed is False
            assert any(expected_failure in failure for failure in rejected.failures)
        finally:
            result.summary_path.write_text(original_summary_text)
            result.manifest_path.write_text(original_manifest_text)

    def summary_with_value(path: tuple[str, ...], value: object) -> dict[str, object]:
        mutated = copy.deepcopy(summary)
        target = mutated
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        return mutated

    scalar_type_mutations = (
        (
            ("metrics", "released_random500_evaluation_seed"),
            8497.0,
            "evaluation seed must be an exact JSON integer",
        ),
        (
            ("metrics", "next_state_test_mse_final"),
            1,
            "test MSE must be an exact JSON float",
        ),
        (
            ("metrics", "held_out_full64", "generated_points"),
            50.0,
            "must be an exact JSON integer",
        ),
        (
            ("metrics", "held_out_full64", "per_trajectory_r2_x_finite_count"),
            64.0,
            "must be an exact JSON integer",
        ),
        (
            ("metrics", "held_out_full64", "mean_position_error"),
            1,
            "must be an exact JSON float",
        ),
        (
            ("metrics", "held_out_full64", "position_error_quantiles", "q05"),
            1,
            "must be an exact JSON float",
        ),
        (("timing_seconds", "training"), 1, "timing_seconds.training"),
        (("timing_seconds", "training"), -1.0, "timing_seconds.training"),
        (
            ("environment", "deterministic_algorithms_enabled"),
            0,
            "environment.deterministic_algorithms_enabled must be a JSON boolean",
        ),
        (("environment", "platform"), 1, "environment.platform must be a JSON string"),
        (
            ("environment", "torch_cuda"),
            1,
            "environment.torch_cuda must be a JSON string or null",
        ),
        (
            ("environment", "cudnn"),
            1.0,
            "environment.cudnn must be a JSON integer or null",
        ),
        (
            ("environment", "peak_rss_bytes"),
            True,
            "environment.peak_rss_bytes must be a nonnegative JSON integer",
        ),
        (("provenance", "git", "commit"), 1, "Git commit must be a JSON string"),
        (("provenance", "git", "dirty"), 1, "Git dirty must be an exact JSON boolean"),
        (
            ("provenance", "git", "status"),
            "dirty",
            "Git status must be a JSON string array",
        ),
        (
            ("provenance", "git", "status"),
            [1],
            "Git status must be a JSON string array",
        ),
        (
            ("provenance", "process_argv"),
            "pytest",
            "process_argv must be a JSON string array",
        ),
        (
            ("provenance", "process_argv"),
            [1],
            "process_argv must be a JSON string array",
        ),
    )
    for path, value, expected_failure in scalar_type_mutations:
        assert_summary_mutation_rejected(
            summary_with_value(path, value),
            expected_failure,
        )

    mutated = copy.deepcopy(summary)
    mutated["timing_seconds"]["unexpected"] = 0.0
    assert_summary_mutation_rejected(mutated, "timing_seconds schema")

    assert_summary_mutation_rejected(
        summary_with_value(("timing_seconds", "training"), float("nan")),
        "timing_seconds.training",
        allow_nan=True,
    )

    mutated = copy.deepcopy(summary)
    mutated["environment"]["unexpected"] = None
    assert_summary_mutation_rejected(mutated, "environment schema")

    manifest_symlink = tmp_path / "upstream-manifest-link.json"
    manifest_symlink.symlink_to(MANIFEST)
    manifest_symlink_verification = verify_k2_run(
        output_dir,
        manifest_path=manifest_symlink,
    )
    assert manifest_symlink_verification.passed is False
    assert any(
        "manifest SHA-256 authentication" in failure
        for failure in manifest_symlink_verification.failures
    )

    disguised_partial = output_dir.parent / f".{output_dir.name}.partial-manual"
    output_dir.rename(disguised_partial)
    try:
        partial_identity_verification = verify_k2_run(disguised_partial)
        assert partial_identity_verification.passed is False
        assert any(
            "partial-directory identities" in failure
            for failure in partial_identity_verification.failures
        )
    finally:
        disguised_partial.rename(output_dir)

    traversal_manifest = json.loads(original_manifest_text)
    traversal_manifest["files"]["../outside"] = {"sha256": "0" * 64, "bytes": 0}
    result.manifest_path.write_text(
        json.dumps(traversal_manifest, indent=2, sort_keys=True) + "\n"
    )
    traversal_verification = verify_k2_run(output_dir)
    assert traversal_verification.passed is False
    assert any(
        "manifest file set" in failure for failure in traversal_verification.failures
    )
    result.manifest_path.write_text(original_manifest_text)

    diagnostic_bytes = result.diagnostic_path.read_bytes()
    symlink_target = tmp_path / "same-diagnostic.png"
    symlink_target.write_bytes(diagnostic_bytes)
    result.diagnostic_path.unlink()
    result.diagnostic_path.symlink_to(symlink_target)
    symlink_verification = verify_k2_run(output_dir)
    assert symlink_verification.passed is False
    assert any("non-symlink" in failure for failure in symlink_verification.failures)
    result.diagnostic_path.unlink()
    result.diagnostic_path.write_bytes(diagnostic_bytes)

    failure_path = output_dir / "failure.json"
    failure_path.write_text('{"eligible_for_confirmatory_aggregate": false}\n')
    failed_partial_verification = verify_k2_run(output_dir)
    assert failed_partial_verification.passed is False
    assert any(
        "failed/partial" in failure for failure in failed_partial_verification.failures
    )
    failure_path.unlink()

    summary["eligible_for_confirmatory_aggregate"] = True
    result.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    manifest["files"]["summary.json"] = {
        "sha256": hashlib.sha256(result.summary_path.read_bytes()).hexdigest(),
        "bytes": result.summary_path.stat().st_size,
    }
    result.manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    forged_verification = verify_k2_run(output_dir)
    assert forged_verification.passed is False
    assert any("eligibility" in failure for failure in forged_verification.failures)
