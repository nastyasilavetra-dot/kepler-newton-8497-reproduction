from __future__ import annotations

import ast
import inspect
import json
import runpy
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parents[1]
PROBE = PROJECT_ROOT / "scripts" / "modal_k3_probe.py"


def _source() -> str:
    return PROBE.read_text(encoding="utf-8")


def test_modal_probe_emits_one_line_schema_marked_json() -> None:
    namespace = runpy.run_path(str(PROBE))
    marker = namespace["RESULT_MARKER"]
    rendered = namespace["_render_report"]({"z": 1, "a": True})

    assert rendered.endswith("\n")
    assert rendered.count("\n") == 1
    assert rendered.startswith(marker)
    assert json.loads(rendered.removeprefix(marker)) == {"a": True, "z": 1}


def test_modal_probe_modes_are_exact() -> None:
    tree = ast.parse(_source())
    modes = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "MODES"
            for target in node.targets
        )
    )
    assert modes == ("context", "cuda", "profile", "verify")


def test_scheduled_probe_steps_deduplicate_periodic_final_boundary() -> None:
    namespace = runpy.run_path(str(PROBE))
    scheduled_probe_steps = namespace["_scheduled_probe_steps"]

    periodic_final = scheduled_probe_steps(20_001, 100)
    nonperiodic_final = scheduled_probe_steps(20_002, 100)

    assert periodic_final[0] == 0
    assert periodic_final[-1] == 20_000
    assert len(periodic_final) == 201
    assert periodic_final.count(20_000) == 1
    assert nonperiodic_final[-2:] == (20_000, 20_001)
    assert len(nonperiodic_final) == 202


def test_runtime_projection_counts_fixed_work_once() -> None:
    namespace = runpy.run_path(str(PROBE))
    project_runtime = namespace["_project_runtime"]
    assert "final_probe_seconds" in inspect.signature(project_runtime).parameters

    projection = project_runtime(
        fixed_setup_seconds=5.0,
        first_update_seconds=2.0,
        fixed_postamble_seconds=1.0,
        hooked_update_seconds=20.0,
        hooked_update_count=10,
        first_probe_seconds=3.0,
        final_probe_seconds=4.0,
        recurring_probe_seconds=(1.0, 1.0),
        confirmatory_steps=21,
        confirmatory_probe_evaluations=5,
    )

    assert projection == {
        "hooked_update_seconds_per_step": 2.0,
        "projected_confirmatory_seconds": 58.0,
        "projected_probe_seconds": 10.0,
        "projected_training_seconds": 48.0,
        "recurring_probe_seconds": 1.0,
    }


def test_runtime_projection_rejects_nonfinite_or_boolean_durations() -> None:
    namespace = runpy.run_path(str(PROBE))
    project_runtime = namespace["_project_runtime"]
    base = {
        "fixed_setup_seconds": 1.0,
        "first_update_seconds": 1.0,
        "fixed_postamble_seconds": 1.0,
        "hooked_update_seconds": 1.0,
        "hooked_update_count": 1,
        "first_probe_seconds": 1.0,
        "final_probe_seconds": 1.0,
        "recurring_probe_seconds": (1.0,),
        "confirmatory_steps": 2,
        "confirmatory_probe_evaluations": 2,
    }

    for field in ("fixed_setup_seconds", "final_probe_seconds"):
        for invalid in (float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="durations"):
                project_runtime(**{**base, field: invalid})


def test_runtime_profile_is_bounded_real_block_100_work_and_non_verdict_bearing() -> (
    None
):
    source = _source()

    assert "PROFILE_STEPS = 201" in source
    assert 'confirmatory_run(block_size=100, device="cuda")' in source
    assert "n_steps_override=PROFILE_STEPS" in source
    assert "profile_settings.confirmatory_eligible" in source
    assert "train_k3_updates(" in source
    assert "post_test_callback=timed_probe_callback" in source
    assert "torch.cuda.synchronize()\n    profile_started" in source
    assert "probe_callback(final_probe_step, model)" in source
    assert '"profile_steps": PROFILE_STEPS' in source
    assert '"fixed_setup_seconds": fixed_setup_seconds' in source
    assert '"first_update_seconds": first_update_seconds' in source
    assert '"fixed_postamble_seconds": fixed_postamble_seconds' in source
    assert '"update_segment_seconds": update_segment_seconds' in source
    assert '"training_with_probes_seconds": training_with_probes_seconds' in source
    assert '"probe_seconds_samples": probe_seconds_samples' in source
    assert '"final_probe_seconds": final_probe_seconds' in source
    assert "final_probe_seconds=final_probe_seconds" in source
    assert "recurring_probe_seconds=tuple(probe_seconds_samples[1:])" in source
    assert '"projected_confirmatory_seconds": projected_confirmatory_seconds' in source
    assert '"supports_claim_verdict": False' in source


def test_cuda_probe_uses_real_authenticated_block_one_training_step() -> None:
    source = _source()

    assert "build_k3_verification_context" in source
    assert 'confirmatory_run(block_size=1, device="cuda")' in source
    assert "n_steps_override=1" in source
    assert "settings.effective_batch_size != 12800" in source
    assert "create_k3_model" in source
    assert "train_k3_updates" in source
    assert "torch.matmul" in source
    assert "torch.cuda.synchronize()" in source
    assert "torch.cuda.max_memory_allocated()" in source


def test_cuda_probe_executes_authenticated_probe_callback_and_final_evidence() -> None:
    source = _source()

    assert "K3ProbeCallback" in source
    assert "K3EvidenceRunBinding" in source
    assert "_authenticate_k3_evidence_binding(binding)" in source
    assert "probe_callback = K3ProbeCallback(" in source
    assert "settings=confirmatory_settings" in source
    assert "probe_step = confirmatory_settings.n_steps - 1" in source
    assert "probe_callback(probe_step, model)" in source
    assert "probe_callback.final_evidence is None" in source
    assert "len(probe_callback.evaluations) != 1" in source
    assert '"probe_evaluations": len(probe_callback.evaluations)' in source
    assert '"probe_seconds": probe_seconds' in source


def test_verifier_probe_remains_non_verdict_bearing_and_reports_counts() -> None:
    source = _source()

    assert "verify_k3_run_bundle_guarded" in source
    assert "report.supports_claim_verdict is not False" in source
    assert '"checks_passed": report.checks_passed' in source
    assert '"checks_failed": report.checks_failed' in source
    assert '"passed": report.passed' in source
    assert '"supports_claim_verdict": False' in source


def test_modal_probe_exposes_sensitivity_seed_authority() -> None:
    source = PROBE.read_text(encoding="utf-8")

    assert "load_k3_sensitivity_contract" in source
    assert 'parser.add_argument("--seed", type=int)' in source
    assert "sensitivity_run(" in source


def test_probe_receipts_include_modal_container_identity() -> None:
    source = _source()

    for name in (
        "MODAL_TASK_ID",
        "MODAL_IMAGE_ID",
        "MODAL_REGION",
        "MODAL_CLOUD_PROVIDER",
        "MODAL_ENVIRONMENT",
    ):
        assert name in source
