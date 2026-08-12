from __future__ import annotations

import ast
from dataclasses import replace
import hashlib
import inspect
import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import subprocess
import sys
import textwrap
from typing import Any, cast

import numpy as np
import pytest
import torch

import kepler_newton_repro.k3_runner as k3_runner_module
from kepler_newton_repro.k3_contract import (
    load_k3_contract,
    load_k3_sensitivity_contract,
)
from kepler_newton_repro.k3_prepare import prepare_k3_dataset
from kepler_newton_repro.k3_runner import (
    PINNED_K3_SOURCE_SHA256,
    build_k3_training_settings,
    create_k3_model,
    effective_batch_size,
    hash_model_state,
    load_k3_checkpoint,
    load_verified_k3_sources,
    prepare_k3_sequence_data,
    save_k3_checkpoint,
    train_k3_updates,
)


PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
SENSITIVITY_CONFIG = PROJECT_ROOT / "configs" / "k3_seed_sensitivity.json"
MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
K3_BUNDLE_FILES = {
    "artifacts.json",
    "checkpoint.pt",
    "config.json",
    "diagnostic.png",
    "evidence.npz",
    "summary.json",
}


def _write_fake_k3_bundle(candidate: Path) -> None:
    for name in sorted(K3_BUNDLE_FILES):
        (candidate / name).write_bytes(f"{name}\n".encode())


def test_k3_transaction_verifies_marked_candidate_then_persisted_bundle(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "k3-smoke"
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")
    observed: list[tuple[Path, set[str]]] = []

    def verify_bundle(candidate: Path, allow_incomplete: bool) -> SimpleNamespace:
        entries = {path.name for path in candidate.iterdir()}
        observed.append((candidate, entries))
        return SimpleNamespace(passed=True, failures=())

    result = k3_runner_module._execute_k3_bundle_transaction(
        output_dir=output_dir,
        run_config=run,
        build_candidate=_write_fake_k3_bundle,
        verify_bundle=verify_bundle,
    )

    assert result.output_dir == output_dir
    assert observed[0][0].name.startswith(".k3-smoke.partial-")
    assert observed[0][1] == K3_BUNDLE_FILES | {".k3-incomplete"}
    assert observed[1] == (output_dir, K3_BUNDLE_FILES)
    assert {path.name for path in output_dir.iterdir()} == K3_BUNDLE_FILES
    assert list(tmp_path.glob(".k3-smoke.partial-*")) == []


def test_k3_transaction_selects_verification_mode_by_stage(tmp_path: Path) -> None:
    output_dir = tmp_path / "k3-stage-authority"
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")
    observed: list[tuple[Path, bool]] = []

    def verify_bundle(candidate: Path, allow_incomplete: bool) -> SimpleNamespace:
        observed.append((candidate, allow_incomplete))
        return SimpleNamespace(passed=True, failures=())

    k3_runner_module._execute_k3_bundle_transaction(
        output_dir=output_dir,
        run_config=run,
        build_candidate=_write_fake_k3_bundle,
        verify_bundle=verify_bundle,
    )

    assert observed[0][0].name.startswith(".k3-stage-authority.partial-")
    assert observed[0][1] is True
    assert observed[1] == (output_dir, False)


def test_prepared_dataset_receipt_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    root = tmp_path / "prepared-k3"
    root.mkdir()
    (root / "preparation.json").write_text('{"schema_version":1,"schema_version":1}')
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")

    with pytest.raises(ValueError, match="duplicate key"):
        k3_runner_module._load_prepared_k3_dataset(
            root,
            run_config=run,
            expected_aggregate_sha256="a" * 64,
        )


def test_confirmatory_prepared_dataset_receipt_authenticates_both_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "prepared-k3"
    root.mkdir()
    expected_sha256 = "a" * 64
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=100, device="cuda")
    total_trajectories = 2 * run.num_trajectories
    preparation = {
        "schema_version": 1,
        "mode": "canonical",
        "source": {},
        "generator": {
            "num_trajectories": total_trajectories,
            "chunk_size": 10_000,
            "num_chunks": 2,
            "num_points_per_trajectory": run.num_points_per_trajectory,
            "dt": 0.2,
            "seed": run.seed,
        },
        "dataset": {
            "relative_path": "data_cv",
            "aggregate_sha256": expected_sha256,
            "file_count": 7,
            "total_size_bytes": 1,
        },
    }
    (root / "preparation.json").write_text(json.dumps(preparation))
    sentinel = object()
    observed: dict[str, object] = {}

    def fake_load_k3_dataset(
        path: Path, *, expectations: object, expected_aggregate_sha256: str
    ) -> object:
        observed.update(
            path=path,
            expectations=expectations,
            expected_aggregate_sha256=expected_aggregate_sha256,
        )
        return sentinel

    monkeypatch.setattr(k3_runner_module, "load_k3_dataset", fake_load_k3_dataset)

    result = k3_runner_module._load_prepared_k3_dataset(
        root,
        run_config=run,
        expected_aggregate_sha256=expected_sha256,
    )

    assert result is sentinel
    assert observed["path"] == root / "data_cv"
    assert observed["expected_aggregate_sha256"] == expected_sha256
    expectations = observed["expectations"]
    assert isinstance(expectations, k3_runner_module.K3DatasetExpectations)
    assert expectations.num_trajectories == total_trajectories


def test_dataset_trajectory_count_authority_is_shared_across_k3_boundaries() -> None:
    confirmatory = load_k3_contract(CONFIG).confirmatory_run(
        block_size=100, device="cuda"
    )
    smoke = load_k3_contract(CONFIG).smoke_run(device="cpu")

    assert (
        k3_runner_module._expected_k3_dataset_trajectory_count(confirmatory)
        == 20_000
    )
    assert k3_runner_module._expected_k3_dataset_trajectory_count(smoke) == 64

    runner_source = (PROJECT_ROOT / "src/kepler_newton_repro/k3_runner.py").read_text()
    verifier_source = (PROJECT_ROOT / "src/kepler_newton_repro/k3_verify.py").read_text()
    assert runner_source.count("_expected_k3_dataset_trajectory_count(") == 4
    assert "_expected_k3_dataset_trajectory_count(run_config)" in verifier_source


def test_sensitivity_settings_keep_full_scale_dataset_and_probe_guards() -> None:
    run = load_k3_sensitivity_contract(SENSITIVITY_CONFIG).sensitivity_run(
        block_size=2, seed=4, device="cuda"
    )
    settings = build_k3_training_settings(
        run, source_config_path=SENSITIVITY_CONFIG
    )

    assert settings.run_kind == "sensitivity"
    assert settings.seed == 4
    assert settings.confirmatory_eligible is True
    assert k3_runner_module._expected_k3_dataset_trajectory_count(run) == 20_000
    assert k3_runner_module._authenticate_training_settings(
        settings, source_config_path=SENSITIVITY_CONFIG
    ) == settings


def test_sensitivity_evidence_binding_rejects_noncanonical_probe_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = SimpleNamespace(
        run_kind="sensitivity",
        block_size=2,
        num_points_per_trajectory=100,
        input_dim=2,
    )
    dataset = SimpleNamespace(
        metadata=SimpleNamespace(num_trajectories=20_000, num_points_per_trajectory=100)
    )
    data = SimpleNamespace(
        train_inputs=np.zeros((1000, 2, 2)),
        test_inputs=np.zeros((1000, 2, 2)),
        train_targets=np.zeros((1000, 1, 2)),
        test_targets=np.zeros((1000, 1, 2)),
    )
    monkeypatch.setattr(
        k3_runner_module, "authenticate_k3_run_config", lambda *args, **kwargs: run
    )
    monkeypatch.setattr(
        k3_runner_module, "authenticate_k3_dataset", lambda value: value
    )
    monkeypatch.setattr(
        k3_runner_module, "authenticate_k3_sequence_data", lambda value: value
    )
    monkeypatch.setattr(
        k3_runner_module,
        "_expected_k3_dataset_trajectory_count",
        lambda _: 20_000,
    )
    binding = k3_runner_module.K3EvidenceRunBinding(
        run_config=cast(Any, run),
        source_config_path=SENSITIVITY_CONFIG,
        probe_sample_size=999,
        dataset=cast(Any, dataset),
        sequence_data=cast(Any, data),
    )

    with pytest.raises(ValueError, match="canonical train-row sample"):
        k3_runner_module._authenticate_k3_evidence_binding(binding)


@pytest.mark.skipif(
    not (PROJECT_ROOT / "outputs/k3-dataset").is_dir(),
    reason="gitignored canonical K3 dataset is absent",
)
def test_confirmatory_evidence_binding_authenticates_both_dataset_splits() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=100, device="cuda")
    dataset = k3_runner_module._load_prepared_k3_dataset(
        PROJECT_ROOT / "outputs/k3-dataset",
        run_config=run,
        expected_aggregate_sha256=(
            "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144"
        ),
    )
    data = prepare_k3_sequence_data(
        dataset.trajectories,
        block_size=run.block_size,
        seed=run.seed,
    )
    binding = k3_runner_module.K3EvidenceRunBinding(
        run_config=run,
        source_config_path=CONFIG,
        probe_sample_size=1000,
        dataset=dataset,
        sequence_data=data,
    )

    authenticated_run, authenticated_dataset, authenticated_data = (
        k3_runner_module._authenticate_k3_evidence_binding(binding)
    )

    assert authenticated_run == run
    assert authenticated_dataset.metadata.num_trajectories == 20_000
    assert len(authenticated_data.train_inputs) == 10_000
    assert len(authenticated_data.test_inputs) == 10_000


@pytest.mark.skipif(
    not (PROJECT_ROOT / "outputs/k3-dataset").is_dir(),
    reason="gitignored canonical K3 dataset is absent",
)
def test_sensitivity_training_seed_reuses_canonical_seed_one_dataset() -> None:
    run = load_k3_sensitivity_contract(SENSITIVITY_CONFIG).sensitivity_run(
        block_size=2, seed=2, device="cuda"
    )

    dataset = k3_runner_module._load_prepared_k3_dataset(
        PROJECT_ROOT / "outputs/k3-dataset",
        run_config=run,
        expected_aggregate_sha256=(
            "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144"
        ),
    )

    assert dataset.metadata.seed == 1


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_execute_k3_smoke_run_promotes_exact_verified_bundle(tmp_path: Path) -> None:
    prepared = prepare_k3_dataset(
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
        output_root=tmp_path / "prepared-k3",
        num_trajectories=64,
        chunk_size=32,
    )
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")
    output_dir = tmp_path / "k3-smoke"

    result = k3_runner_module.execute_k3_run(
        run_config=run,
        source_config_path=CONFIG,
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
        prepared_dataset_root=prepared.output_root,
        expected_dataset_aggregate_sha256=prepared.dataset_aggregate_sha256,
        output_dir=output_dir,
        project_root=PROJECT_ROOT,
        enable_trackio=False,
        probe_sample_size=6,
    )

    assert result.output_dir == output_dir
    assert {path.name for path in output_dir.iterdir()} == K3_BUNDLE_FILES
    summary = json.loads(result.summary_path.read_text())
    assert summary["run_kind"] == "smoke"
    assert summary["supports_claim_verdict"] is False
    assert summary["eligible_for_confirmatory_aggregate"] is False
    assert not list(tmp_path.glob(".k3-smoke.partial-*"))


def test_k3_transaction_marks_owned_public_bundle_when_rollback_path_is_occupied(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "k3-rollback-race"
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")
    partial_dir: Path | None = None

    def verify_bundle(candidate: Path, allow_incomplete: bool) -> SimpleNamespace:
        nonlocal partial_dir
        if allow_incomplete:
            partial_dir = candidate
            return SimpleNamespace(passed=True, failures=())
        assert partial_dir is not None
        partial_dir.mkdir()
        (partial_dir / "occupant.txt").write_text("must survive untouched\n")
        return SimpleNamespace(passed=False, failures=("forced persisted failure",))

    with pytest.raises(BaseExceptionGroup, match="verification and rollback"):
        k3_runner_module._execute_k3_bundle_transaction(
            output_dir=output_dir,
            run_config=run,
            build_candidate=_write_fake_k3_bundle,
            verify_bundle=verify_bundle,
        )

    assert partial_dir is not None
    assert {path.name for path in partial_dir.iterdir()} == {"occupant.txt"}
    assert (partial_dir / "occupant.txt").read_text() == "must survive untouched\n"
    assert {path.name for path in output_dir.iterdir()} == K3_BUNDLE_FILES | {
        ".k3-incomplete",
        "failure.json",
    }
    failure = json.loads((output_dir / "failure.json").read_text())
    assert failure["supports_claim_verdict"] is False
    assert failure["exception_type"] == "ExceptionGroup"


def test_k3_transaction_records_failure_and_preserves_incomplete_partial(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "k3-failure"
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")

    def fail_build(candidate: Path) -> None:
        (candidate / "intermediate.txt").write_text("preserve me\n")
        raise RuntimeError("forced K3 failure")

    with pytest.raises(RuntimeError, match="forced K3 failure"):
        k3_runner_module._execute_k3_bundle_transaction(
            output_dir=output_dir,
            run_config=run,
            build_candidate=fail_build,
            verify_bundle=lambda candidate, allow_incomplete: pytest.fail(
                "verification must not run"
            ),
        )

    assert not output_dir.exists()
    partials = list(tmp_path.glob(".k3-failure.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k3-incomplete").is_file()
    assert (partials[0] / "intermediate.txt").read_text() == "preserve me\n"
    failure = json.loads((partials[0] / "failure.json").read_text())
    assert failure["supports_claim_verdict"] is False
    assert failure["exception_type"] == "RuntimeError"
    assert failure["exception_message"] == "forced K3 failure"
    assert failure["source_config_sha256"] == run.source_config_sha256


def test_k3_transaction_reports_failure_record_write_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output_dir = tmp_path / "k3-failure-record"
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")
    original_write_transaction_text = k3_runner_module._write_k3_transaction_text_at

    def fail_failure_record(directory_fd: int, name: str, content: str) -> None:
        if name == "failure.json":
            raise OSError("failure record unavailable")
        original_write_transaction_text(directory_fd, name, content)

    monkeypatch.setattr(
        k3_runner_module,
        "_write_k3_transaction_text_at",
        fail_failure_record,
    )

    with pytest.raises(BaseExceptionGroup) as caught:
        k3_runner_module._execute_k3_bundle_transaction(
            output_dir=output_dir,
            run_config=run,
            build_candidate=lambda candidate: (_ for _ in ()).throw(
                RuntimeError("primary K3 failure")
            ),
            verify_bundle=lambda candidate, allow_incomplete: SimpleNamespace(
                passed=True,
                failures=(),
            ),
        )

    assert [type(exc) for exc in caught.value.exceptions] == [RuntimeError, OSError]
    assert "failure record" in str(caught.value.exceptions[1])


def test_k3_transaction_rolls_back_when_persisted_verification_fails(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "k3-persisted-failure"
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")
    verification_count = 0

    def verify_bundle(candidate: Path, allow_incomplete: bool) -> SimpleNamespace:
        nonlocal verification_count
        verification_count += 1
        if verification_count == 1:
            return SimpleNamespace(passed=True, failures=())
        return SimpleNamespace(passed=False, failures=("forced persisted rejection",))

    with pytest.raises(RuntimeError, match="persisted-bundle verification failed"):
        k3_runner_module._execute_k3_bundle_transaction(
            output_dir=output_dir,
            run_config=run,
            build_candidate=_write_fake_k3_bundle,
            verify_bundle=verify_bundle,
        )

    assert not output_dir.exists()
    partials = list(tmp_path.glob(".k3-persisted-failure.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k3-incomplete").is_file()
    assert (partials[0] / "failure.json").is_file()
    assert K3_BUNDLE_FILES <= {path.name for path in partials[0].iterdir()}


def test_k3_execution_provenance_rejects_changed_harness_hashes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_root = tmp_path / "project"
    project_root.mkdir()
    provenance = {
        "harness_files_sha256": {"runner.py": "a" * 64},
        "git": {"commit": "b" * 40, "dirty": False, "status": []},
    }
    monkeypatch.setattr(
        k3_runner_module,
        "_harness_file_hashes",
        lambda root: {"runner.py": "c" * 64},
    )
    monkeypatch.setattr(
        k3_runner_module,
        "_git_provenance",
        lambda root: provenance["git"],
    )

    with pytest.raises(RuntimeError, match="harness files changed"):
        k3_runner_module._assert_execution_inputs_unchanged(
            provenance,
            project_root=project_root,
        )


def test_k3_runtime_harness_check_rejects_replaced_critical_callable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(k3_runner_module, "execute_k3_run", lambda **kwargs: None)

    with pytest.raises(RuntimeError, match="bytecode differs from source"):
        k3_runner_module._assert_runtime_harness_matches_source()


def test_git_provenance_rejects_unrelated_caller_selected_repository(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=K3 Test",
            "-c",
            "user.email=k3@example.invalid",
            "commit",
            "--allow-empty",
            "-qm",
            "initial",
        ],
        cwd=tmp_path,
        check=True,
    )

    with pytest.raises(RuntimeError, match="executing checkout"):
        k3_runner_module._git_provenance(tmp_path)


def test_git_provenance_ignores_mutated_module_file_global(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(k3_runner_module, "__file__", "/tmp/forged/k3_runner.py")

    provenance = k3_runner_module._git_provenance(PROJECT_ROOT)

    assert (
        provenance["commit"]
        == subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            capture_output=True,
            check=True,
        ).stdout.strip()
    )


def test_k3_runtime_verifier_check_rejects_replaced_public_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kepler_newton_repro.k3_verify as k3_verify_module

    monkeypatch.setattr(
        k3_verify_module, "verify_k3_run_bundle", lambda *args, **kwargs: None
    )

    with pytest.raises(RuntimeError, match="verifier bytecode differs from source"):
        k3_runner_module._assert_runtime_k3_verifier_matches_source()


def test_authenticated_verifier_loader_ignores_replaced_live_report_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kepler_newton_repro.k3_verify as k3_verify_module

    monkeypatch.setattr(
        k3_verify_module,
        "K3RunBundleVerificationReport",
        lambda **kwargs: SimpleNamespace(
            passed=True,
            checks_passed=999,
            checks_failed=0,
            failures=(),
            supports_claim_verdict=False,
        ),
    )
    source = PROJECT_ROOT / "src" / "kepler_newton_repro" / "k3_verify.py"
    expected_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()

    isolated = k3_runner_module._load_authenticated_k3_verifier(
        expected_sha256=expected_sha256,
    )

    report = isolated.K3RunBundleVerificationReport(
        passed=False,
        checks_passed=0,
        checks_failed=1,
        failures=("expected",),
    )
    assert type(report) is isolated.K3RunBundleVerificationReport
    assert report.passed is False

    with pytest.raises(RuntimeError, match="verifier class differs from source"):
        k3_runner_module._assert_runtime_k3_verifier_matches_source()


def test_runtime_verifier_check_rejects_replaced_imported_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kepler_newton_repro.k3_verify as k3_verify_module

    monkeypatch.setattr(
        k3_verify_module,
        "_capture_execution_provenance",
        lambda root: {"forged": True},
    )

    with pytest.raises(RuntimeError, match="verifier import differs from source"):
        k3_runner_module._assert_runtime_k3_verifier_matches_source()


def test_runtime_verifier_check_rejects_replaced_external_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})

    with pytest.raises(RuntimeError, match="external runtime authority changed"):
        k3_runner_module._assert_runtime_k3_verifier_matches_source()


def test_runtime_harness_check_rejects_replaced_external_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: None)

    with pytest.raises(RuntimeError, match="external runtime authority changed"):
        k3_runner_module._assert_runtime_harness_matches_source()


def test_runtime_harness_check_rejects_replaced_probe_score_authority(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(k3_runner_module, "r2_score", lambda *args, **kwargs: 0.0)

    with pytest.raises(RuntimeError, match="external runtime authority changed"):
        k3_runner_module._assert_runtime_harness_matches_source()


def test_guarded_verifier_rejects_self_restoring_authority_before_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original_run = subprocess.run
    invoked = False

    def self_restoring_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal invoked
        invoked = True
        monkeypatch.setattr(subprocess, "run", original_run)
        return original_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", self_restoring_run)

    with pytest.raises(RuntimeError, match="external runtime authority changed"):
        k3_runner_module.verify_k3_run_bundle_guarded(
            tmp_path / "must-not-be-read",
            context=SimpleNamespace(),
        )

    assert invoked is False


def test_execute_rejects_self_restoring_authority_before_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    original_run = subprocess.run
    invoked = False

    def self_restoring_run(*args: Any, **kwargs: Any) -> Any:
        nonlocal invoked
        invoked = True
        monkeypatch.setattr(subprocess, "run", original_run)
        return original_run(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", self_restoring_run)
    invalid_run: Any = object()

    with pytest.raises(RuntimeError, match="external runtime authority changed"):
        k3_runner_module.execute_k3_run(
            run_config=invalid_run,
            source_config_path=tmp_path / "must-not-be-read.json",
            upstream_root=tmp_path / "upstream",
            manifest_path=tmp_path / "manifest.json",
            prepared_dataset_root=tmp_path / "prepared",
            expected_dataset_aggregate_sha256="0" * 64,
            output_dir=tmp_path / "output",
            project_root=tmp_path,
            enable_trackio=False,
        )

    assert invoked is False


def test_build_candidate_guards_late_git_source_recheck() -> None:
    source = textwrap.dedent(inspect.getsource(k3_runner_module.execute_k3_run))
    function = ast.parse(source).body[0]
    assert isinstance(function, ast.FunctionDef)
    build_candidate = next(
        node
        for node in function.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_candidate"
    )
    build_try = next(node for node in build_candidate.body if isinstance(node, ast.Try))
    late_recheck_index = next(
        index
        for index, statement in enumerate(build_try.body)
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
        and statement.value.func.id == "load_verified_k3_sources"
    )
    preceding_calls = build_try.body[late_recheck_index - 2 : late_recheck_index]
    assert [
        statement.value.func.id
        for statement in preceding_calls
        if isinstance(statement, ast.Expr)
        and isinstance(statement.value, ast.Call)
        and isinstance(statement.value.func, ast.Name)
    ] == [
        "_assert_runtime_harness_matches_source",
        "_assert_runtime_k3_verifier_matches_source",
    ]


def test_runtime_harness_check_rejects_replaced_external_root_binding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        k3_runner_module,
        "subprocess",
        SimpleNamespace(run=subprocess.run),
    )

    with pytest.raises(RuntimeError, match="external runtime authority changed"):
        k3_runner_module._assert_runtime_harness_matches_source()


def test_runtime_harness_check_rejects_replaced_direct_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(k3_runner_module, "LinearRegression", lambda **kwargs: object())

    with pytest.raises(RuntimeError, match="external runtime authority changed"):
        k3_runner_module._assert_runtime_harness_matches_source()


def test_runtime_harness_check_rejects_preimport_project_helper_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kepler_newton_repro.k3_contract as k3_contract_module

    monkeypatch.setattr(
        k3_contract_module,
        "authenticate_k3_run_config",
        lambda *args, **kwargs: args[0],
    )

    with pytest.raises(RuntimeError, match="project module bytecode differs"):
        k3_runner_module._assert_runtime_harness_matches_source()


def test_runtime_verifier_check_rejects_replaced_project_module_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kepler_newton_repro.k3_contract as k3_contract_module
    import kepler_newton_repro.k3_verify  # noqa: F401

    monkeypatch.setattr(
        k3_contract_module,
        "authenticate_k3_run_config",
        lambda *args, **kwargs: args[0],
    )

    with pytest.raises(RuntimeError, match="verifier import differs from source"):
        k3_runner_module._assert_runtime_k3_verifier_matches_source()


def test_k3_trackio_failed_init_cleanup_finishes_leaked_run() -> None:
    class ContextValue:
        def __init__(self, value: object) -> None:
            self.value = value

        def get(self) -> object:
            return self.value

        def set(self, value: object) -> None:
            self.value = value

    class LeakedRun:
        def __init__(self) -> None:
            self.finished = 0

        def finish(self) -> None:
            self.finished += 1

    leaked = LeakedRun()
    variables = {
        name: ContextValue(leaked if name == "current_run" else object())
        for name in (
            "current_run",
            "current_project",
            "current_server",
            "current_space_id",
            "current_server_write_token",
        )
    }
    module = SimpleNamespace(context_vars=SimpleNamespace(**variables))

    k3_runner_module._cleanup_failed_k3_trackio_init(module)

    assert leaked.finished == 1
    assert all(variable.get() is None for variable in variables.values())


def test_k3_trackio_process_guard_rejects_active_global_run() -> None:
    class ContextValue:
        def __init__(self, value: object) -> None:
            self.value = value

        def get(self) -> object:
            return self.value

    context = SimpleNamespace(
        current_run=ContextValue(object()),
        current_server=ContextValue(None),
        current_space_id=ContextValue(None),
        current_server_write_token=ContextValue(None),
    )

    with pytest.raises(RuntimeError, match="process-global Trackio state"):
        k3_runner_module.assert_k3_trackio_process_isolated(
            SimpleNamespace(context_vars=context)
        )


@pytest.mark.parametrize(
    "name",
    (
        "TRACKIO_SPACE_ID",
        "TRACKIO_SERVER_URL",
        "TRACKIO_BUCKET_ID",
        "TRACKIO_DATASET_ID",
        "SPACE_REPO_NAME",
    ),
)
def test_k3_trackio_local_only_guard_rejects_remote_destination_environment(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(name, "forbidden")

    with pytest.raises(RuntimeError, match=name):
        k3_runner_module.assert_k3_trackio_local_only(tmp_path)


def test_k3_trackio_local_only_guard_rejects_parent_logbook(
    tmp_path: Path,
) -> None:
    cwd = tmp_path / "nested" / "run"
    cwd.mkdir(parents=True)
    page = tmp_path / ".trackio" / "logbook" / "pages" / "index.md"
    page.parent.mkdir(parents=True)
    page.write_text("# unrelated logbook\n")

    with pytest.raises(RuntimeError, match="logbook"):
        k3_runner_module.assert_k3_trackio_local_only(cwd)


def test_k3_transaction_preserves_late_destination_and_candidate(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "k3-late-destination"
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")
    occupant_inode: int | None = None

    def build_with_late_destination(candidate: Path) -> None:
        nonlocal occupant_inode
        _write_fake_k3_bundle(candidate)
        output_dir.mkdir()
        occupant = output_dir / "occupant.txt"
        occupant.write_text("must survive\n")
        occupant_inode = occupant.stat().st_ino

    with pytest.raises(FileExistsError, match="refusing to overwrite K3 output"):
        k3_runner_module._execute_k3_bundle_transaction(
            output_dir=output_dir,
            run_config=run,
            build_candidate=build_with_late_destination,
            verify_bundle=lambda candidate, allow_incomplete: SimpleNamespace(
                passed=True, failures=()
            ),
        )

    occupant = output_dir / "occupant.txt"
    assert occupant_inode is not None
    assert occupant.stat().st_ino == occupant_inode
    assert occupant.read_text() == "must survive\n"
    partials = list(tmp_path.glob(".k3-late-destination.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / ".k3-incomplete").is_file()
    assert (partials[0] / "failure.json").is_file()


def test_atomic_directory_promotion_moves_source_when_destination_is_absent(
    tmp_path: Path,
) -> None:
    source = tmp_path / "partial"
    destination = tmp_path / "final"
    source.mkdir()
    (source / "candidate.txt").write_text("candidate\n")

    k3_runner_module._atomic_promote_directory_no_replace(source, destination)

    assert not source.exists()
    assert (destination / "candidate.txt").read_text() == "candidate\n"


def test_atomic_directory_promotion_never_replaces_existing_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "partial"
    destination = tmp_path / "final"
    source.mkdir()
    (source / "candidate.txt").write_text("candidate\n")
    destination.mkdir()
    occupant = destination / "occupant.txt"
    occupant.write_text("must survive\n")
    destination_inode = destination.stat().st_ino
    occupant_inode = occupant.stat().st_ino

    with pytest.raises(FileExistsError, match="refusing to overwrite K3 output"):
        k3_runner_module._atomic_promote_directory_no_replace(source, destination)

    assert destination.stat().st_ino == destination_inode
    assert occupant.stat().st_ino == occupant_inode
    assert occupant.read_text() == "must survive\n"
    assert (source / "candidate.txt").read_text() == "candidate\n"


def test_linux_atomic_directory_promotion_uses_renameat2_noreplace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "partial"
    destination = tmp_path / "final"

    class FakeRenameAt2:
        def __init__(self) -> None:
            self.calls: list[tuple[object, ...]] = []
            self.argtypes: list[object] = []
            self.restype: object | None = None

        def __call__(self, *args: object) -> int:
            self.calls.append(args)
            return 0

    renameat2 = FakeRenameAt2()
    monkeypatch.setattr(k3_runner_module.sys, "platform", "linux")
    monkeypatch.setattr(
        k3_runner_module.ctypes,
        "CDLL",
        lambda *args, **kwargs: SimpleNamespace(renameat2=renameat2),
    )

    k3_runner_module._atomic_promote_directory_no_replace(source, destination)

    assert renameat2.calls == [
        (-100, os.fsencode(source), -100, os.fsencode(destination), 1)
    ]


@pytest.mark.parametrize("script", ("run_k3.py", "verify_k3_run.py"))
def test_k3_cli_help_exposes_prepared_dataset_authority(script: str) -> None:
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "scripts" / script), "--help"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "--prepared-dataset-root" in completed.stdout
    assert "--dataset-sha256" in completed.stdout
    assert "--config" in completed.stdout
    assert "--seed" in completed.stdout
    assert "sensitivity" in completed.stdout


@pytest.mark.parametrize(
    ("block_size", "expected"),
    ((1, 12800), (2, 6400), (5, 2560), (10, 1280), (20, 640), (50, 256), (100, 128)),
)
def test_effective_batch_matches_released_integer_scaling(
    block_size: int, expected: int
) -> None:
    assert effective_batch_size(128, block_size) == expected


@pytest.mark.parametrize("value", (True, 1.0, 0, -1))
def test_effective_batch_rejects_noncanonical_block_size(value: object) -> None:
    with pytest.raises(ValueError, match="block_size"):
        effective_batch_size(128, value)  # type: ignore[arg-type]


def _identity_trajectories(count: int) -> np.ndarray:
    trajectories = np.empty((count, 100, 2), dtype=np.float32)
    for identity in range(count):
        trajectories[identity, :, 0] = identity
        trajectories[identity, :, 1] = np.arange(100)
    return trajectories


def test_index_split_and_chop_record_exact_orbital_identity_and_start_mapping() -> None:
    prepared = prepare_k3_sequence_data(
        _identity_trajectories(4), block_size=20, seed=1
    )
    train_rng = np.random.RandomState(1)
    test_rng = np.random.RandomState(2)
    expected_train_starts = np.concatenate(
        [train_rng.choice(80, size=5, replace=False) for _ in range(2)]
    )
    expected_test_starts = np.concatenate(
        [test_rng.choice(80, size=5, replace=False) for _ in range(2)]
    )

    assert prepared.train_orbital_identities.tolist() == [0] * 5 + [1] * 5
    assert prepared.test_orbital_identities.tolist() == [2] * 5 + [3] * 5
    np.testing.assert_array_equal(prepared.train_start_positions, expected_train_starts)
    np.testing.assert_array_equal(prepared.test_start_positions, expected_test_starts)
    torch.testing.assert_close(
        prepared.train_inputs[:, 0, 1],
        torch.from_numpy(expected_train_starts).float(),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        prepared.test_targets[:, 0, 1],
        torch.from_numpy(expected_test_starts + 20).float(),
        rtol=0,
        atol=0,
    )


def test_confirmatory_training_settings_are_reconstructed_from_sealed_run() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")

    settings = build_k3_training_settings(run, source_config_path=CONFIG)

    assert settings.run_kind == "confirmatory"
    assert settings.device == "cuda"
    assert settings.block_size == 20
    assert settings.n_steps == 20001
    assert settings.lr_drop_step == 10000
    assert settings.effective_batch_size == 640
    assert settings.optimizer_betas == (0.9, 0.999)
    assert settings.optimizer_epsilon == 1e-8
    assert settings.weight_decay == 0.0
    assert settings.confirmatory_eligible is True


def test_smoke_training_settings_are_reconstructed_without_overrides() -> None:
    run = load_k3_contract(CONFIG).smoke_run(device="cpu")

    settings = build_k3_training_settings(run, source_config_path=CONFIG)

    assert settings.source_run == run
    assert settings.run_kind == "smoke"
    assert settings.device == "cpu"
    assert settings.block_size == 20
    assert settings.n_steps == 51
    assert settings.lr_drop_step == 25
    assert settings.probe_frequency == 50
    assert settings.effective_batch_size == 80
    assert settings.confirmatory_eligible is False


def test_cpu_smoke_override_is_never_confirmatory_eligible() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")

    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=4,
    )

    assert settings.run_kind == "smoke"
    assert settings.device == "cpu"
    assert settings.n_steps == 1
    assert settings.lr_drop_step == 0
    assert settings.effective_batch_size == 4
    assert settings.confirmatory_eligible is False


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_model_setup_uses_exact_sealed_config_and_has_reproducible_initial_hash() -> (
    None
):
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)

    first = create_k3_model(sources, settings, source_config_path=CONFIG)
    second = create_k3_model(sources, settings, source_config_path=CONFIG)

    model_sources = first._k3_authenticated_sources
    assert first.config is model_sources.model_module.GPTConfigCV
    assert first.config.block_size == 20
    assert first.config.n_layer == 2
    assert first.config.n_head == 1
    assert first.config.n_embd == 32
    assert first.config.input_dim == 2
    assert first.config.attention_alpha == 0.0
    assert first.config.bias is True
    assert first.config.dropout == 0.0
    assert len(hash_model_state(first)) == 64
    assert hash_model_state(first) == hash_model_state(second)
    hooks, _ = model_sources.training_module.setup_activation_hooks(first)
    try:
        assert len(hooks) == 13
    finally:
        for hook in hooks:
            hook.remove()


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_model_setup_rejects_post_construction_settings_forgery() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    data = prepare_k3_sequence_data(
        _identity_trajectories(4), block_size=20, seed=settings.seed
    )
    object.__setattr__(settings, "n_embd", 16)

    with pytest.raises(ValueError, match="settings authentication"):
        create_k3_model(sources, settings, source_config_path=CONFIG)
    with pytest.raises(ValueError, match="settings authentication"):
        train_k3_updates(
            model,
            data,
            sources=sources,
            settings=settings,
            source_config_path=CONFIG,
        )


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_model_setup_rejects_mutated_smoke_override_capability() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    object.__setattr__(settings, "effective_batch_size", 5)

    with pytest.raises(ValueError, match="settings capability"):
        create_k3_model(sources, settings, source_config_path=CONFIG)


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_execution_rejects_forged_source_container_and_reloads_mutated_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    fake_training = ModuleType("forged_k3_training")
    fake_training.setup_model = lambda **kwargs: object()  # type: ignore[attr-defined]
    forged = replace(sources, training_module=fake_training)

    with pytest.raises(ValueError, match="source capability"):
        create_k3_model(forged, settings, source_config_path=CONFIG)

    called = False

    def forged_setup_model(**kwargs: object) -> object:
        nonlocal called
        called = True
        return object()

    monkeypatch.setattr(sources.training_module, "setup_model", forged_setup_model)
    model = create_k3_model(sources, settings, source_config_path=CONFIG)

    assert called is False
    assert model.config is not None


def test_model_state_hash_orders_names_and_commits_dtype_and_shape() -> None:
    class BufferModel(torch.nn.Module):
        def __init__(self, order: tuple[str, ...], *, altered: bool = False) -> None:
            super().__init__()
            tensors = {
                "a": torch.tensor(
                    [1.0, 2.0], dtype=torch.float64 if altered else torch.float32
                ),
                "z": torch.tensor([[3.0, 4.0]], dtype=torch.float32),
            }
            for name in order:
                self.register_buffer(name, tensors[name])

    forward = BufferModel(("a", "z"))
    reverse = BufferModel(("z", "a"))
    altered = BufferModel(("a", "z"), altered=True)

    assert hash_model_state(forward) == hash_model_state(reverse)
    assert hash_model_state(forward) != hash_model_state(altered)


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_training_uses_exact_midpoint_schedule_and_torch_rng_order() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=2,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    data = prepare_k3_sequence_data(
        _identity_trajectories(4), block_size=20, seed=settings.seed
    )
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    initial_hash = hash_model_state(model)

    torch.manual_seed(settings.seed)
    expected_train_indices = []
    expected_test_indices = []
    for _ in range(settings.n_steps):
        expected_train_indices.append(
            torch.randint(
                0,
                len(data.train_inputs),
                (settings.effective_batch_size,),
            ).numpy()
        )
        torch.randn(
            settings.effective_batch_size,
            settings.block_size,
            settings.input_dim,
        )
        expected_test_indices.append(
            torch.randint(
                0,
                len(data.test_inputs),
                (settings.effective_batch_size,),
            ).numpy()
        )

    result = train_k3_updates(
        model,
        data,
        sources=sources,
        settings=settings,
        source_config_path=CONFIG,
    )

    np.testing.assert_array_equal(
        result.final_train_batch_indices, expected_train_indices[-1]
    )
    np.testing.assert_array_equal(
        result.final_test_batch_indices, expected_test_indices[-1]
    )
    np.testing.assert_array_equal(result.learning_rates, np.array([1e-3, 1e-4]))
    assert result.train_losses.shape == (2,)
    assert result.train_losses.dtype == np.float64
    assert result.test_losses.shape == (2,)
    assert np.isfinite(result.train_losses).all()
    assert np.isfinite(result.test_losses).all()
    assert result.initial_state_sha256 == initial_hash
    assert result.final_state_sha256 == hash_model_state(model)
    assert result.final_state_sha256 != initial_hash


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_training_rejects_sequence_bytes_mutated_after_preparation() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=2,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    data = prepare_k3_sequence_data(
        _identity_trajectories(4), block_size=20, seed=settings.seed
    )
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    data.train_inputs.add_(1.0)

    with pytest.raises(ValueError, match="sequence data authentication"):
        train_k3_updates(
            model,
            data,
            sources=sources,
            settings=settings,
            source_config_path=CONFIG,
        )


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_post_test_callback_consumes_rng_before_the_next_update() -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=2,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    data = prepare_k3_sequence_data(
        _identity_trajectories(4), block_size=20, seed=settings.seed
    )
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    callback_steps: list[int] = []

    def callback(step: int, model: object) -> None:
        callback_steps.append(step)
        torch.randint(0, len(data.train_inputs), (3,))

    torch.manual_seed(settings.seed)
    expected_final_train = None
    expected_final_test = None
    for step in range(settings.n_steps):
        expected_final_train = torch.randint(
            0,
            len(data.train_inputs),
            (settings.effective_batch_size,),
        ).numpy()
        torch.randn(
            settings.effective_batch_size,
            settings.block_size,
            settings.input_dim,
        )
        expected_final_test = torch.randint(
            0,
            len(data.test_inputs),
            (settings.effective_batch_size,),
        ).numpy()
        if step % settings.probe_frequency == 0 or step == settings.n_steps - 1:
            torch.randint(0, len(data.train_inputs), (3,))

    result = train_k3_updates(
        model,
        data,
        sources=sources,
        settings=settings,
        source_config_path=CONFIG,
        post_test_callback=callback,
    )

    assert callback_steps == [0, 1]
    np.testing.assert_array_equal(
        result.final_train_batch_indices, expected_final_train
    )
    np.testing.assert_array_equal(result.final_test_batch_indices, expected_final_test)


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_one_cpu_update_matches_authenticated_pinned_training_behavior(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    trajectories = _identity_trajectories(4)
    data = prepare_k3_sequence_data(
        trajectories, block_size=settings.block_size, seed=settings.seed
    )
    adapter_model = create_k3_model(sources, settings, source_config_path=CONFIG)
    torch.manual_seed(settings.seed)
    released_model = sources.training_module.setup_model(
        block_size=settings.block_size,
        n_layer=settings.n_layer,
        n_embd=settings.n_embd,
        device=torch.device("cpu"),
    )
    for name, tensor in adapter_model.state_dict().items():
        assert torch.equal(tensor, released_model.state_dict()[name]), name

    adapter_result = train_k3_updates(
        adapter_model,
        data,
        sources=sources,
        settings=settings,
        source_config_path=CONFIG,
    )

    released = sources.training_module
    memory = {
        "allocated_gb": 0.0,
        "reserved_gb": 0.0,
        "max_allocated_gb": 0.0,
    }
    monkeypatch.setattr(released, "device", torch.device("cpu"))
    monkeypatch.setattr(released, "setup_activation_hooks", lambda model: ([], {}))
    monkeypatch.setattr(released, "print_gpu_memory_stats", lambda label="": memory)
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
        lambda *args, **kwargs: {"mean_error": 0.0},
    )
    released_result = released.train_model(
        released_model,
        data.train_inputs,
        data.train_targets,
        data.test_inputs,
        data.test_targets,
        trajectories[:2],
        trajectories[2:],
        n_steps=settings.n_steps,
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        noise_scale=settings.noise_scale,
        prob_freq=999,
        batch_size=settings.effective_batch_size,
        loss_mask=settings.loss_mask,
        seed=settings.seed,
    )

    assert adapter_result.train_losses.tolist() == released_result["train_losses"]
    assert adapter_result.test_losses.tolist() == released_result["test_losses"]
    assert adapter_result.learning_rates.tolist() == [
        settings.learning_rate * settings.lr_multiplier
    ]
    checkpoint_path = tmp_path / "parity-checkpoint.pt"
    save_k3_checkpoint(
        checkpoint_path,
        model=adapter_model,
        training=adapter_result,
        settings=settings,
        source_config_path=CONFIG,
    )
    checkpoint = load_k3_checkpoint(
        checkpoint_path,
        settings=settings,
        source_config_path=CONFIG,
    )
    for name, tensor in checkpoint["model"].items():
        assert torch.equal(tensor, released_model.state_dict()[name]), name
    assert _upstream_status() == b""


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_checkpoint_round_trip_is_weights_only_with_exact_tensor_schema(
    tmp_path: Path,
) -> None:
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=4,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    data = prepare_k3_sequence_data(
        _identity_trajectories(4), block_size=20, seed=settings.seed
    )
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    training = train_k3_updates(
        model,
        data,
        sources=sources,
        settings=settings,
        source_config_path=CONFIG,
    )
    checkpoint_path = tmp_path / "checkpoint.pt"

    save_k3_checkpoint(
        checkpoint_path,
        model=model,
        training=training,
        settings=settings,
        source_config_path=CONFIG,
    )
    checkpoint = load_k3_checkpoint(
        checkpoint_path,
        settings=settings,
        source_config_path=CONFIG,
    )

    assert type(checkpoint) is dict
    assert set(checkpoint) == {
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
    assert type(checkpoint["schema_version"]) is int
    assert checkpoint["schema_version"] == 1
    assert type(checkpoint["settings"]) is dict
    assert type(checkpoint["initial_model"]) is dict
    assert type(checkpoint["model"]) is dict
    assert checkpoint["initial_state_sha256"] == training.initial_state_sha256
    assert checkpoint["final_state_sha256"] == training.final_state_sha256
    assert checkpoint["train_losses"].shape == (1,)
    assert checkpoint["train_losses"].dtype == torch.float64
    assert checkpoint["test_losses"].shape == (1,)
    assert checkpoint["test_losses"].dtype == torch.float64
    assert checkpoint["learning_rates"].shape == (1,)
    assert checkpoint["learning_rates"].dtype == torch.float64
    assert checkpoint["final_train_batch_indices"].shape == (4,)
    assert checkpoint["final_train_batch_indices"].dtype == torch.int64
    assert checkpoint["final_test_batch_indices"].shape == (4,)
    assert checkpoint["final_test_batch_indices"].dtype == torch.int64
    for name, final_tensor in checkpoint["model"].items():
        initial_tensor = checkpoint["initial_model"][name]
        assert final_tensor.device.type == "cpu"
        assert initial_tensor.shape == final_tensor.shape
        assert initial_tensor.dtype == final_tensor.dtype == torch.float32
        assert torch.equal(final_tensor, training.final_model_state[name])

    checkpoint["unexpected"] = torch.zeros(1)
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="top-level schema"):
        load_k3_checkpoint(
            checkpoint_path,
            settings=settings,
            source_config_path=CONFIG,
        )
    del checkpoint["unexpected"]
    checkpoint["train_losses"] = checkpoint["train_losses"].float()
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="tensor schema mismatch for train_losses"):
        load_k3_checkpoint(
            checkpoint_path,
            settings=settings,
            source_config_path=CONFIG,
        )


def _upstream_status() -> bytes:
    return subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all", "-z"],
        cwd=UPSTREAM,
        check=True,
        capture_output=True,
    ).stdout


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_authenticated_training_source_adapter_restores_modules_and_stays_clean(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = ModuleType("existing_model_cv")
    monkeypatch.setitem(sys.modules, "model_cv", sentinel)
    assert _upstream_status() == b""

    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)

    assert sources.commit == "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
    assert sources.pinned_source_sha256 == PINNED_K3_SOURCE_SHA256
    assert sources.hook_inventory == (
        "block_0_attn_output",
        "block_0_after_attn_merge",
        "block_0_mlp_output",
        "block_0_after_mlp_merge",
        "block_0_mlp_hidden",
        "block_1_attn_output",
        "block_1_after_attn_merge",
        "block_1_mlp_output",
        "block_1_after_mlp_merge",
        "block_1_mlp_hidden",
        "input_embed",
        "after_pos_emb",
        "after_ln_f",
    )
    assert callable(sources.model_module.GPTCV)
    assert callable(sources.training_module.compute_loss_with_mask)
    assert sys.modules["model_cv"] is sentinel
    assert _upstream_status() == b""
