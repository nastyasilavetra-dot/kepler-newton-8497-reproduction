from __future__ import annotations

import ast
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

PROJECT_ROOT = Path(__file__).parents[1]
LAUNCHER = PROJECT_ROOT / "scripts" / "modal_k3.py"
EXPECTED_BLOCKS = (1, 2, 5, 10, 20, 50, 100)
EXPECTED_DATASET_SHA256 = (
    "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144"
)
EXPECTED_BUNDLE_FILES = {
    "artifacts.json",
    "checkpoint.pt",
    "config.json",
    "diagnostic.png",
    "evidence.npz",
    "summary.json",
}
EXPECTED_AGGREGATE_FILES = {"artifacts.json", "config.json", "summary.json"}


def _source() -> str:
    return LAUNCHER.read_text(encoding="utf-8")


def _tree() -> ast.Module:
    return ast.parse(_source(), filename=str(LAUNCHER))


def _literal_assignment(name: str):
    for node in _tree().body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"missing literal assignment: {name}")


def _function(name: str) -> ast.FunctionDef:
    for node in _tree().body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"missing function: {name}")


def _decorator_keywords(name: str) -> dict[str | None, ast.expr]:
    function = _function(name)
    decorator = next(
        decorator
        for decorator in function.decorator_list
        if isinstance(decorator, ast.Call)
        and isinstance(decorator.func, ast.Attribute)
        and decorator.func.attr == "function"
    )
    return {keyword.arg: keyword.value for keyword in decorator.keywords}


class _FakeResultsVolume:
    def __init__(self, *, fail_commit: int | None = None) -> None:
        self.commit_count = 0
        self.fail_commit = fail_commit
        self.reload_count = 0

    def reload(self) -> None:
        self.reload_count += 1

    def commit(self) -> None:
        self.commit_count += 1
        if self.commit_count == self.fail_commit:
            raise OSError(f"injected commit failure {self.commit_count}")


def _profile_runtime_harness(
    tmp_path: Path,
    *,
    fail_success_write: bool = False,
    fail_commit: int | None = None,
    probe_exception: BaseException | None = None,
) -> tuple[
    Callable[[str], dict[str, object]],
    _FakeResultsVolume,
    list[Path],
    list[str],
    Path,
    Path,
]:
    function = _function("profile_runtime")
    function.decorator_list = []
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)

    receipt_root = tmp_path / "receipts"
    reservation_root = tmp_path / "reservations"
    writes: list[Path] = []
    probe_calls: list[str] = []
    volume = _FakeResultsVolume(fail_commit=fail_commit)

    def write_json_no_replace(path: Path, payload: dict[str, object]) -> None:
        writes.append(path)
        if fail_success_write and path.name == "profile-b100.json":
            raise OSError("injected success receipt write failure")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle)

    def run_probe(mode: str, **_: object) -> dict[str, object]:
        probe_calls.append(mode)
        if probe_exception is not None:
            raise probe_exception
        return {
            "cuda_device": "Tesla T4",
            "effective_batch_size": 128,
            "mode": "profile",
            "supports_claim_verdict": False,
        }

    class FakeModal:
        @staticmethod
        def current_function_call_id() -> str:
            return "fc-test"

        @staticmethod
        def current_input_id() -> str:
            return "in-test"

    namespace: dict[str, object] = {
        "DATASET_SHA256": EXPECTED_DATASET_SHA256,
        "_bind_remote_identity": lambda report, **_: report,
        "_receipt_paths": lambda _: (tmp_path, receipt_root, reservation_root),
        "_run_probe": run_probe,
        "_validate_run_id": lambda _: None,
        "_verify_remote_project": lambda: ("commit-test", "bundle-test"),
        "_write_json_no_replace": write_json_no_replace,
        "modal": FakeModal,
        "os": os,
        "results_volume": volume,
    }
    exec(compile(module, str(LAUNCHER), "exec"), namespace)
    return (
        cast(Callable[[str], dict[str, object]], namespace["profile_runtime"]),
        volume,
        writes,
        probe_calls,
        receipt_root,
        reservation_root,
    )


def test_modal_launcher_pins_grid_dataset_and_bundle_contract() -> None:
    assert _literal_assignment("BLOCK_SIZES") == EXPECTED_BLOCKS
    assert _literal_assignment("DATASET_SHA256") == EXPECTED_DATASET_SHA256
    assert set(_literal_assignment("BUNDLE_FILES")) == EXPECTED_BUNDLE_FILES
    assert _literal_assignment("VOLUME_NAME") == "kepler-newton-k3-confirmatory"
    assert _literal_assignment("GPU_TYPE") == "T4"


def test_context_preflight_is_cpu_only_single_use_and_persisted() -> None:
    keywords = _decorator_keywords("context_preflight")

    assert "gpu" not in keywords
    assert ast.literal_eval(keywords["cpu"]) == 1.0
    assert ast.literal_eval(keywords["memory"]) == 4096
    assert ast.literal_eval(keywords["timeout"]) == 600
    assert ast.literal_eval(keywords["retries"]) == 0
    assert ast.literal_eval(keywords["max_containers"]) == 1
    assert ast.literal_eval(keywords["single_use_containers"]) is True
    assert "volumes" in keywords


def test_cuda_preflight_is_sealed_t4_gate() -> None:
    keywords = _decorator_keywords("cuda_preflight")

    assert ast.literal_eval(keywords["gpu"]) == "T4"
    assert ast.literal_eval(keywords["timeout"]) == 600
    assert ast.literal_eval(keywords["retries"]) == 0
    assert ast.literal_eval(keywords["max_containers"]) == 1
    assert ast.literal_eval(keywords["single_use_containers"]) is True
    source = _source()
    assert '_run_probe("cuda"' in source
    assert '"effective_batch_size"] != 12800' in source
    assert '"T4" not in report["cuda_device"]' in source


def test_runtime_profile_is_bounded_reserved_t4_and_persisted() -> None:
    keywords = _decorator_keywords("profile_runtime")
    source = _source()
    profile_source = ast.get_source_segment(source, _function("profile_runtime"))
    assert profile_source is not None

    assert ast.literal_eval(keywords["gpu"]) == "T4"
    assert ast.literal_eval(keywords["timeout"]) == 900
    assert ast.literal_eval(keywords["retries"]) == 0
    assert ast.literal_eval(keywords["max_containers"]) == 1
    assert ast.literal_eval(keywords["single_use_containers"]) is True
    assert "volumes" in keywords
    profile_path = 'receipt_root / "profile-b100.json"'
    reservation = 'reservation_root / "profile-b100"'
    probe = '_run_probe("profile", block_size=100, timeout_seconds=600)'
    assert profile_path in profile_source
    assert 'receipt_root / "profile-failure-b100.json"' in profile_source
    assert reservation in profile_source
    assert "reservation_dir.mkdir(exist_ok=False)" in profile_source
    assert probe in profile_source
    assert 'report["effective_batch_size"] != 128' in profile_source
    assert '"T4" not in cuda_device' in profile_source
    assert profile_source.index(profile_path) < profile_source.index(reservation)
    assert profile_source.index(reservation) < profile_source.index(probe)


def test_profile_success_persistence_is_outside_execution_failure_handler() -> None:
    function = _function("profile_runtime")
    try_node = next(node for node in function.body if isinstance(node, ast.Try))
    success_write = next(
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_write_json_no_replace"
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "receipt_path"
    )
    failure_write = next(
        node
        for node in ast.walk(try_node.handlers[0])
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_write_json_no_replace"
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "failure_path"
    )

    assert try_node.end_lineno is not None
    try_end_lineno = try_node.end_lineno
    assert success_write.lineno > try_end_lineno
    assert try_node.handlers[0].lineno <= failure_write.lineno <= try_end_lineno


def test_profile_success_write_failure_leaves_reservation_without_failure_receipt(
    tmp_path: Path,
) -> None:
    runtime, volume, writes, probe_calls, receipt_root, reservation_root = (
        _profile_runtime_harness(tmp_path, fail_success_write=True)
    )

    with pytest.raises(OSError, match="success receipt write"):
        runtime("profile-write-failure")

    assert volume.commit_count == 1
    assert probe_calls == ["profile"]
    assert (reservation_root / "profile-b100").is_dir()
    reservation = json.loads(
        (reservation_root / "profile-b100" / "started.json").read_text()
    )
    assert reservation["dataset_aggregate_sha256"] == EXPECTED_DATASET_SHA256
    assert not (receipt_root / "profile-b100.json").exists()
    assert not (receipt_root / "profile-failure-b100.json").exists()
    assert [path.name for path in writes] == ["started.json", "profile-b100.json"]

    with pytest.raises(FileExistsError, match="profile-b100"):
        runtime("profile-write-failure")
    assert probe_calls == ["profile"]


def test_profile_success_commit_failure_never_writes_failure_receipt(
    tmp_path: Path,
) -> None:
    runtime, volume, writes, probe_calls, receipt_root, _ = _profile_runtime_harness(
        tmp_path, fail_commit=2
    )

    with pytest.raises(OSError, match="commit failure 2"):
        runtime("profile-commit-failure")

    assert volume.commit_count == 2
    assert probe_calls == ["profile"]
    assert (receipt_root / "profile-b100.json").exists()
    assert not (receipt_root / "profile-failure-b100.json").exists()
    assert [path.name for path in writes] == ["started.json", "profile-b100.json"]

    with pytest.raises(FileExistsError, match="profile-b100.json"):
        runtime("profile-commit-failure")
    assert probe_calls == ["profile"]


def test_profile_inner_timeout_writes_failure_and_refuses_duplicate_probe(
    tmp_path: Path,
) -> None:
    runtime, volume, writes, probe_calls, receipt_root, _ = _profile_runtime_harness(
        tmp_path, probe_exception=TimeoutError("injected inner timeout")
    )

    with pytest.raises(TimeoutError, match="inner timeout"):
        runtime("profile-inner-timeout")

    assert volume.commit_count == 2
    assert probe_calls == ["profile"]
    assert not (receipt_root / "profile-b100.json").exists()
    assert (receipt_root / "profile-failure-b100.json").exists()
    assert [path.name for path in writes] == [
        "started.json",
        "profile-failure-b100.json",
    ]

    with pytest.raises(FileExistsError, match="recorded failure"):
        runtime("profile-inner-timeout")
    assert probe_calls == ["profile"]


def test_profile_outer_termination_leaves_reservation_and_refuses_duplicate_probe(
    tmp_path: Path,
) -> None:
    runtime, volume, writes, probe_calls, receipt_root, reservation_root = (
        _profile_runtime_harness(
            tmp_path, probe_exception=KeyboardInterrupt("injected outer termination")
        )
    )

    with pytest.raises(KeyboardInterrupt, match="outer termination"):
        runtime("profile-outer-termination")

    assert volume.commit_count == 1
    assert probe_calls == ["profile"]
    assert (reservation_root / "profile-b100").is_dir()
    assert not (receipt_root / "profile-b100.json").exists()
    assert not (receipt_root / "profile-failure-b100.json").exists()
    assert [path.name for path in writes] == ["started.json"]

    with pytest.raises(FileExistsError, match="profile-b100"):
        runtime("profile-outer-termination")
    assert probe_calls == ["profile"]


def test_profile_rejects_contradictory_terminal_receipts_as_corruption(
    tmp_path: Path,
) -> None:
    runtime, volume, _, probe_calls, receipt_root, _ = _profile_runtime_harness(
        tmp_path
    )
    receipt_root.mkdir(parents=True)
    (receipt_root / "profile-b100.json").write_text("{}", encoding="utf-8")
    (receipt_root / "profile-failure-b100.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RuntimeError, match="contradictory K3 runtime profile receipts"):
        runtime("profile-corrupt-terminal-state")

    assert volume.commit_count == 0
    assert probe_calls == []


def test_confirmatory_and_fresh_verifier_use_separate_t4_containers() -> None:
    for name in ("run_confirmatory", "verify_persisted"):
        keywords = _decorator_keywords(name)
        assert ast.literal_eval(keywords["gpu"]) == "T4"
        assert ast.literal_eval(keywords["retries"]) == 0
        assert ast.literal_eval(keywords["max_containers"]) == 1
        assert ast.literal_eval(keywords["single_use_containers"]) is True
        assert "volumes" in keywords

    assert ast.literal_eval(_decorator_keywords("run_confirmatory")["timeout"]) == 1800
    assert ast.literal_eval(_decorator_keywords("verify_persisted")["timeout"]) == 600


def test_source_functions_route_sealed_sensitivity_runs_without_colliding() -> None:
    source = _source()

    assert "SENSITIVITY_BLOCK_SIZES = (2, 100)" in source
    assert "SENSITIVITY_SEEDS = (1, 2, 3, 4, 5)" in source
    assert "def run_confirmatory(" in source and "seed: int | None = None" in source
    assert "def verify_persisted(" in source and "seed: int | None = None" in source
    assert 'f"producer-s{seed}-b{block_size}.json"' in source
    assert 'f"verifier-s{seed}-b{block_size}.json"' in source
    assert 'f"k3-s{seed}-b{block_size}"' in source
    assert '"/repo/configs/k3_seed_sensitivity.json"' in source
    assert '"--mode",\n        run_kind' in source
    assert '"--seed"' in source


def test_parent_sensitivity_diagnostics_run_cpu_only_in_the_pinned_image() -> None:
    source = _source()
    keywords = _decorator_keywords("run_sensitivity_diagnostics")

    assert "gpu" not in keywords
    assert ast.literal_eval(keywords["cpu"]) == 4.0
    assert ast.literal_eval(keywords["memory"]) == 16384
    assert 'PARENT_RUN_ID = "k3-confirmatory-20260811t105710z-65ed122"' in source
    assert '"scripts/analyze_k3_seed_sensitivity.py"' in source
    assert 'receipt_root / "sensitivity-diagnostics.json"' in source
    function_source = ast.get_source_segment(
        source, _function("run_sensitivity_diagnostics")
    )
    assert function_source is not None
    assert "parent_artifact_sha256" in function_source
    assert "load_k3_sensitivity_contract" in function_source
    assert "contract.parent_project_commit" in function_source
    assert "contract.parent_project_bundle_sha256" in function_source
    assert 'analysis["endpoints"][str(block_size)]["artifact_sha256"]' in function_source
    assert "diagnostic parent artifact hashes differ from fresh-verifier receipt" in function_source
    diagnostic_source = (
        PROJECT_ROOT / "scripts" / "analyze_k3_seed_sensitivity.py"
    ).read_text(encoding="utf-8")
    assert "_read_k3_bundle_files(bundle)" in diagnostic_source
    assert 'io.BytesIO(files["evidence.npz"])' in diagnostic_source
    assert "hashes != expected_artifact_sha256" in diagnostic_source
    assert "contract.parent_endpoint_artifact_sha256" in diagnostic_source


def test_sensitivity_stage1_is_immutable_t4_gate_for_later_seeds() -> None:
    source = _source()
    keywords = _decorator_keywords("run_sensitivity_stage1")
    assert ast.literal_eval(keywords["gpu"]) == "T4"
    assert ast.literal_eval(keywords["retries"]) == 0
    assert ast.literal_eval(keywords["max_containers"]) == 1
    stage1_source = ast.get_source_segment(source, _function("run_sensitivity_stage1"))
    assert stage1_source is not None
    assert "execute_k3_sensitivity_report" in stage1_source
    assert 'receipt_root / "sensitivity-stage1-pass.json"' in stage1_source
    assert 'receipt_root / "sensitivity-stage1-stop.json"' in stage1_source
    assert "_require_verified_sensitivity_receipts" in stage1_source
    assert "_materialize_parent_worktree" in stage1_source

    producer_source = ast.get_source_segment(source, _function("run_confirmatory"))
    assert producer_source is not None
    assert "seed > 1" in producer_source
    assert "_require_sensitivity_stage1_pass" in producer_source

    gate_source = ast.get_source_segment(
        source, _function("_require_sensitivity_stage1_pass")
    )
    assert gate_source is not None
    assert "sensitivity-stage1-pass.json" in gate_source
    assert "sensitivity-stage1-stop.json" in gate_source
    assert "stage1_report_sha256" in gate_source
    assert "_sha256(report_path)" in gate_source


def test_sensitivity_parent_preflight_authenticates_cross_checkout_sources() -> None:
    source = _source()
    keywords = _decorator_keywords("sensitivity_parent_preflight")
    function_source = ast.get_source_segment(
        source, _function("sensitivity_parent_preflight")
    )
    producer_source = ast.get_source_segment(source, _function("run_confirmatory"))

    assert ast.literal_eval(keywords["gpu"]) == "T4"
    assert ast.literal_eval(keywords["retries"]) == 0
    assert function_source is not None and producer_source is not None
    assert "_load_parent_snapshot_subprocess" in function_source
    assert "for block_size in SENSITIVITY_BLOCK_SIZES" in function_source
    assert 'receipt_root / "preflight-sensitivity-parent.json"' in function_source
    assert 'receipt_root / "preflight-sensitivity-parent.json"' in producer_source


def test_sensitivity_aggregates_activate_repo_venv_before_project_imports() -> None:
    for function_name in (
        "run_sensitivity_stage1",
        "run_sensitivity_final",
        "verify_sensitivity_final",
    ):
        function = _function(function_name)
        first_statement = function.body[0]
        assert isinstance(first_statement, ast.Expr)
        assert isinstance(first_statement.value, ast.Call)
        assert isinstance(first_statement.value.func, ast.Name)
        assert first_statement.value.func.id == "_activate_repo_venv"


def test_sensitivity_final_has_fresh_producer_and_verifier() -> None:
    source = _source()
    producer_keywords = _decorator_keywords("run_sensitivity_final")
    verifier_keywords = _decorator_keywords("verify_sensitivity_final")
    assert ast.literal_eval(producer_keywords["gpu"]) == "T4"
    assert ast.literal_eval(verifier_keywords["gpu"]) == "T4"
    producer = ast.get_source_segment(source, _function("run_sensitivity_final"))
    verifier = ast.get_source_segment(source, _function("verify_sensitivity_final"))
    assert producer is not None and verifier is not None
    assert 'mode="final"' in producer
    assert "_require_sensitivity_stage1_pass" in producer
    assert "seeds=SENSITIVITY_SEEDS" in producer
    assert "sensitivity-final-producer.json" in producer
    assert 'mode="final"' in verifier
    assert "sensitivity-final-verifier.json" in verifier
    assert "producer_modal_task_id" in verifier


def test_aggregate_producer_is_fresh_t4_native_then_persisted_replay() -> None:
    keywords = _decorator_keywords("run_aggregate")
    source = _source()
    function_source = ast.get_source_segment(source, _function("run_aggregate"))
    assert function_source is not None

    assert ast.literal_eval(keywords["gpu"]) == "T4"
    assert ast.literal_eval(keywords["timeout"]) == 1200
    assert ast.literal_eval(keywords["retries"]) == 0
    assert ast.literal_eval(keywords["max_containers"]) == 1
    assert ast.literal_eval(keywords["single_use_containers"]) is True
    assert set(_literal_assignment("AGGREGATE_FILES")) == EXPECTED_AGGREGATE_FILES
    assert "_require_verified_source_receipts" in function_source
    assert '"scripts/aggregate_k3.py"' in function_source
    assert '"scripts/verify_k3_aggregate.py"' in function_source
    assert 'Path("/tmp/k3-native") / run_id / "k3-aggregate"' in function_source
    assert 'Path("/results") / run_id / "k3-aggregate"' in function_source
    assert "shutil.copytree(native_output_dir, persisted_output_dir)" in function_source
    assert 'receipt_root / "aggregate-producer.json"' in function_source


def test_fresh_aggregate_replay_checks_hashes_and_container_separation() -> None:
    keywords = _decorator_keywords("verify_aggregate")
    source = _source()
    function_source = ast.get_source_segment(source, _function("verify_aggregate"))
    assert function_source is not None

    assert ast.literal_eval(keywords["gpu"]) == "T4"
    assert ast.literal_eval(keywords["timeout"]) == 600
    assert ast.literal_eval(keywords["retries"]) == 0
    assert ast.literal_eval(keywords["max_containers"]) == 1
    assert ast.literal_eval(keywords["single_use_containers"]) is True
    assert "_require_verified_source_receipts" in function_source
    assert 'receipt_root / "aggregate-verifier.json"' in function_source
    assert 'receipt_root / "aggregate-producer.json"' in function_source
    assert '"scripts/verify_k3_aggregate.py"' in function_source
    assert 'aggregate_sha256 != producer_receipt["artifact_sha256"]' in function_source
    assert (
        'report["modal_task_id"] == producer_receipt["modal_task_id"]'
        in function_source
    )


def test_wrapper_never_imports_project_or_torch_in_modal_interpreter() -> None:
    source = _source()

    assert "import torch" not in source
    top_level_project_imports = [
        node
        for node in _tree().body
        if isinstance(node, ast.ImportFrom)
        and node.module is not None
        and node.module.startswith("kepler_newton_repro")
    ]
    assert top_level_project_imports == []
    assert 'VENV_PYTHON = "/repo/.venv/bin/python"' in source
    assert '"scripts/modal_k3_probe.py"' in source
    assert '"context"' in source
    assert '"cuda"' in source
    assert '"profile"' in source
    assert '"verify"' in source


def test_confirmatory_requires_persisted_context_and_cuda_preflights() -> None:
    source = _source()

    context = 'receipt_root / "preflight-context.json"'
    cuda = 'receipt_root / "preflight-cuda.json"'
    reservation = 'reservation_root / f"b{block_size}"'
    producer = '"scripts/run_k3.py"'
    assert context in source
    assert cuda in source
    assert "_require_preflight_receipt" in source
    assert reservation in source
    assert "reservation_dir.mkdir(exist_ok=False)" in source
    assert source.index(context) < source.index(reservation)
    assert source.index(cuda) < source.index(reservation)
    assert source.index(reservation) < source.index(producer)


def test_launcher_promotes_natively_then_verifies_volume_copy() -> None:
    source = _source()

    native = 'Path("/tmp/k3-native") / run_id / f"k3-b{block_size}"'
    persisted = 'Path("/results") / run_id / f"k3-b{block_size}"'
    copy = "shutil.copytree(native_output_dir, persisted_output_dir)"
    same_container_verify = '_run_probe("verify", block_size=block_size'
    assert native in source
    assert persisted in source
    assert copy in source
    assert same_container_verify in source
    assert source.index(native) < source.index(copy)
    assert source.index(copy) < source.index(same_container_verify)


def test_fresh_verifier_checks_producer_hashes_counts_and_container_separation() -> (
    None
):
    source = _source()

    assert "verify_persisted" in source
    assert 'report["checks_failed"] != 0' in source
    assert 'report["checks_passed"] < 1' in source
    assert 'artifact_sha256 != producer_receipt["artifact_sha256"]' in source
    assert 'report["modal_task_id"] == producer_receipt["modal_task_id"]' in source
    assert '"supports_claim_verdict": False' in source
    assert "summary_verdict" not in source


def test_receipts_are_no_replace_and_failures_cover_producer_subprocess() -> None:
    source = _source()

    assert "os.O_WRONLY | os.O_CREAT | os.O_EXCL" in source
    assert "scientific_bundle_completed_natively = False" in source
    assert (
        '"scientific_bundle_completed_natively": scientific_bundle_completed_natively'
        in source
    )
    assert 'f"producer-failure-b{block_size}.json"' in source
    assert 'f"producer-b{block_size}.json"' in source
    assert 'f"verifier-b{block_size}.json"' in source


def test_serialized_functions_reject_duplicate_success_before_expensive_probe() -> None:
    source = _source()

    context_path = 'receipt_root / "preflight-context.json"'
    cuda_path = 'receipt_root / "preflight-cuda.json"'
    producer_path = 'receipt_root / f"producer-b{block_size}.json"'
    verifier_path = 'receipt_root / f"verifier-b{block_size}.json"'
    profile_path = 'receipt_root / "profile-b100.json"'
    parent_path = 'receipt_root / "preflight-sensitivity-parent.json"'
    diagnostics_path = 'receipt_root / "sensitivity-diagnostics.json"'
    assert source.count("max_containers=1") == 12
    for path in (
        context_path,
        cuda_path,
        profile_path,
        parent_path,
        producer_path,
        verifier_path,
        diagnostics_path,
    ):
        assert path in source
    diagnostic_source = ast.get_source_segment(
        source, _function("run_sensitivity_diagnostics")
    )
    assert diagnostic_source is not None
    assert diagnostic_source.index("if receipt_path.exists()") < diagnostic_source.index(
        "subprocess.run("
    )
    assert source.count("if receipt_path.exists():") == 6
    assert "if producer_path.exists():" in source
    assert source.count("refusing duplicate K3 operation") == 7


def test_modal_launcher_binds_clean_branch_bundle_before_local_hydration() -> None:
    source = _source()

    assert "if modal.is_local():" in source
    assert '"git", "status", "--porcelain=v1", "--untracked-files=all"' in source
    assert '"git", "bundle", "list-heads", str(PROJECT_BUNDLE)' in source
    assert "refs/heads/main" in source
    assert '"git clone --branch main /payload/project.bundle /repo"' in source
    assert (
        '"cd /repo && git checkout --detach $(cat /payload/project_commit.txt)"'
        in source
    )
    assert "bundle_sha256 != expected_bundle_sha256" in source
    assert '"cd /payload && sha256sum -c project_bundle.sha256"' in source


def test_image_uses_locked_dependencies_without_installing_project() -> None:
    source = _source()

    assert '"cd /repo && uv sync --frozen --no-dev --no-install-project"' in source
    assert '"PYTHONPATH": "/repo/src"' in source
    assert '"PYTHONDONTWRITEBYTECODE": "1"' in source
    assert '"/repo/outputs/k3-dataset"' in source
    assert '"/repo/.cache/upstream/newton-kepler"' in source
