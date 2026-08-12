from __future__ import annotations

import ast
from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]
CLIENT = PROJECT_ROOT / "scripts" / "modal_k3_client.py"
LAUNCHER = PROJECT_ROOT / "scripts" / "modal_k3.py"


def _client_source() -> str:
    return CLIENT.read_text(encoding="utf-8")


def test_launcher_exposes_no_ephemeral_local_entrypoint() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")

    assert "@app.local_entrypoint" not in source
    assert ".remote(" not in source


def test_client_resolves_only_the_authoritative_named_deployment() -> None:
    source = _client_source()

    assert 'APP_NAME = "kepler-newton-k3-confirmatory"' in source
    assert "modal.Function.from_name(APP_NAME, function_name)" in source
    assert "modal.App(" not in source
    assert "@app.function" not in source
    assert "scripts/modal_k3.py" not in source


def test_client_actions_map_to_exact_remote_functions() -> None:
    tree = ast.parse(_client_source(), filename=str(CLIENT))
    mapping = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "ACTION_FUNCTIONS"
            for target in node.targets
        )
    )
    assert mapping == {
        "aggregate": "run_aggregate",
        "aggregate-verify": "verify_aggregate",
        "context": "context_preflight",
        "cuda": "cuda_preflight",
        "profile": "profile_runtime",
        "run": "run_confirmatory",
        "sensitivity-run": "run_confirmatory",
        "sensitivity-final": "run_sensitivity_final",
        "sensitivity-final-verify": "verify_sensitivity_final",
        "sensitivity-parent": "sensitivity_parent_preflight",
        "sensitivity-stage1": "run_sensitivity_stage1",
        "sensitivity-verify": "verify_persisted",
        "diagnostics": "run_sensitivity_diagnostics",
        "verify": "verify_persisted",
    }


def test_client_validates_scope_before_remote_invocation() -> None:
    source = _client_source()

    assert "if action not in ACTION_FUNCTIONS:" in source
    assert "if block_size not in BLOCK_SIZES:" in source
    assert "RUN_ID_PATTERN.fullmatch(run_id)" in source
    assert "function.remote(run_id)" in source
    assert "function.remote(block_size, run_id)" in source
    assert "function.remote(block_size, run_id, seed)" in source


def test_client_sensitivity_actions_require_endpoint_and_sealed_seed() -> None:
    source = _client_source()

    assert "SENSITIVITY_BLOCK_SIZES = (2, 100)" in source
    assert "SENSITIVITY_SEEDS = (1, 2, 3, 4, 5)" in source
    assert 'parser.add_argument("--seed", type=int)' in source
    assert 'if action in {"sensitivity-run", "sensitivity-verify"}:' in source


def test_client_profile_and_stage1_are_run_id_only() -> None:
    source = _client_source()

    assert 'if action == "profile" and block_size != 100:' in source
    assert (
        '"sensitivity-stage1",' in source
    )
