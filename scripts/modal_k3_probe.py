from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch

from kepler_newton_repro.k3_contract import (
    load_k3_contract,
    load_k3_sensitivity_contract,
)
from kepler_newton_repro.k3_runner import (
    K3EvidenceRunBinding,
    K3ProbeCallback,
    _authenticate_k3_evidence_binding,
    build_k3_training_settings,
    build_k3_verification_context,
    create_k3_model,
    load_verified_k3_sources,
    train_k3_updates,
    verify_k3_run_bundle_guarded,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
DEFAULT_DATASET = PROJECT_ROOT / "outputs" / "k3-dataset"
DEFAULT_UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
DATASET_SHA256 = "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144"
RESULT_MARKER = "K3_MODAL_RESULT="
MODES = ("context", "cuda", "profile", "verify")
PROFILE_STEPS = 201


def _render_report(report: dict[str, object]) -> str:
    return (
        RESULT_MARKER + json.dumps(report, sort_keys=True, separators=(",", ":")) + "\n"
    )


def _container_identity() -> dict[str, str | None]:
    names = (
        "MODAL_TASK_ID",
        "MODAL_IMAGE_ID",
        "MODAL_REGION",
        "MODAL_CLOUD_PROVIDER",
        "MODAL_ENVIRONMENT",
    )
    return {name.lower(): os.environ.get(name) for name in names}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run one authenticated K3 Modal context/CUDA/verifier probe."
    )
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--block-size", type=int, default=100)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--prepared-dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--dataset-sha256", default=DATASET_SHA256)
    parser.add_argument("--upstream-root", type=Path, default=DEFAULT_UPSTREAM)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser


def _context(args: argparse.Namespace, *, block_size: int, device: str) -> Any:
    if args.seed is None:
        run_config = load_k3_contract(args.config).confirmatory_run(
            block_size=block_size, device=device
        )
    else:
        run_config = load_k3_sensitivity_contract(args.config).sensitivity_run(
            block_size=block_size,
            seed=args.seed,
            device=device,
        )
    return build_k3_verification_context(
        run_config=run_config,
        source_config_path=args.config,
        prepared_dataset_root=args.prepared_dataset_root,
        expected_dataset_aggregate_sha256=args.dataset_sha256,
        project_root=args.project_root,
        upstream_root=args.upstream_root,
        manifest_path=args.manifest,
    )


def _context_report(args: argparse.Namespace) -> dict[str, object]:
    context = _context(args, block_size=100, device="cuda")
    return {
        **_container_identity(),
        "block_size": context.run_config.block_size,
        "checks_failed": 0,
        "checks_passed": 1,
        "dataset_aggregate_sha256": args.dataset_sha256,
        "mode": "context",
        "passed": True,
        "supports_claim_verdict": False,
        "torch_cuda_build": torch.version.cuda,
        "torch_version": torch.__version__,
    }


def _cuda_report(args: argparse.Namespace) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("sealed T4 preflight has no available CUDA device")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("sealed T4 preflight requires exactly one CUDA device")

    torch.manual_seed(1)
    left = torch.randn((1024, 1024), device="cuda")
    right = torch.randn((1024, 1024), device="cuda")
    matmul_started = time.perf_counter()
    product = torch.matmul(left, right)
    torch.cuda.synchronize()
    matmul_seconds = time.perf_counter() - matmul_started
    if not bool(torch.isfinite(product).all()):
        raise RuntimeError("sealed T4 preflight matmul produced non-finite values")
    matmul_checksum = float(product.double().sum().item())
    del left, right, product

    contract = load_k3_contract(args.config)
    run_config = contract.confirmatory_run(block_size=1, device="cuda")
    context = build_k3_verification_context(
        run_config=run_config,
        source_config_path=args.config,
        prepared_dataset_root=args.prepared_dataset_root,
        expected_dataset_aggregate_sha256=args.dataset_sha256,
        project_root=args.project_root,
        upstream_root=args.upstream_root,
        manifest_path=args.manifest,
    )
    settings = build_k3_training_settings(
        run_config,
        source_config_path=args.config,
        n_steps_override=1,
    )
    confirmatory_settings = build_k3_training_settings(
        run_config,
        source_config_path=args.config,
    )
    if settings.effective_batch_size != 12800:
        raise RuntimeError("sealed block-size-1 preflight batch is not 12800")
    if settings.confirmatory_eligible:
        raise RuntimeError("one-step CUDA preflight must not be confirmatory eligible")
    sources = load_verified_k3_sources(args.upstream_root, args.manifest)
    model = create_k3_model(sources, settings, source_config_path=args.config)

    torch.cuda.reset_peak_memory_stats()
    training_started = time.perf_counter()
    training = train_k3_updates(
        model,
        context.sequence_data,
        sources=sources,
        settings=settings,
        source_config_path=args.config,
    )
    torch.cuda.synchronize()
    training_seconds = time.perf_counter() - training_started

    probe_callback = K3ProbeCallback(
        sources=sources,
        settings=confirmatory_settings,
        source_config_path=args.config,
        data=context.sequence_data,
        dataset=context.dataset,
        trajectories=None,
        orbital_params=None,
        sample_size=None,
    )
    binding = K3EvidenceRunBinding(
        run_config=run_config,
        source_config_path=args.config,
        probe_sample_size=1000,
        dataset=context.dataset,
        sequence_data=context.sequence_data,
    )
    _authenticate_k3_evidence_binding(binding)
    probe_step = confirmatory_settings.n_steps - 1
    probe_started = time.perf_counter()
    try:
        probe_callback(probe_step, model)
        torch.cuda.synchronize()
    finally:
        probe_callback.close()
    probe_seconds = time.perf_counter() - probe_started
    if probe_callback.final_evidence is None:
        raise RuntimeError("sealed T4 preflight did not produce final probe evidence")
    if len(probe_callback.evaluations) != 1:
        raise RuntimeError("sealed T4 preflight probe evaluation count is not one")

    return {
        **_container_identity(),
        "block_size": 1,
        "checks_failed": 0,
        "checks_passed": 4,
        "cuda_available": True,
        "cuda_capability": list(torch.cuda.get_device_capability(0)),
        "cuda_device": torch.cuda.get_device_name(0),
        "cuda_device_count": torch.cuda.device_count(),
        "dataset_aggregate_sha256": args.dataset_sha256,
        "effective_batch_size": settings.effective_batch_size,
        "final_state_sha256": training.final_state_sha256,
        "initial_state_sha256": training.initial_state_sha256,
        "matmul_checksum": matmul_checksum,
        "matmul_seconds": matmul_seconds,
        "max_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "mode": "cuda",
        "n_steps": settings.n_steps,
        "passed": True,
        "probe_evaluations": len(probe_callback.evaluations),
        "probe_seconds": probe_seconds,
        "supports_claim_verdict": False,
        "test_loss": float(training.test_losses[-1]),
        "torch_cuda_build": torch.version.cuda,
        "torch_version": torch.__version__,
        "train_loss": float(training.train_losses[-1]),
        "training_seconds": training_seconds,
    }


def _scheduled_probe_steps(n_steps: int, probe_frequency: int) -> tuple[int, ...]:
    if type(n_steps) is not int or n_steps < 1:
        raise ValueError("n_steps must be a positive exact integer")
    if type(probe_frequency) is not int or probe_frequency < 1:
        raise ValueError("probe_frequency must be a positive exact integer")
    steps = set(range(0, n_steps, probe_frequency))
    steps.add(n_steps - 1)
    return tuple(sorted(steps))


def _project_runtime(
    *,
    fixed_setup_seconds: float,
    first_update_seconds: float,
    fixed_postamble_seconds: float,
    hooked_update_seconds: float,
    hooked_update_count: int,
    first_probe_seconds: float,
    final_probe_seconds: float,
    recurring_probe_seconds: tuple[float, ...],
    confirmatory_steps: int,
    confirmatory_probe_evaluations: int,
) -> dict[str, float]:
    durations = (
        fixed_setup_seconds,
        first_update_seconds,
        fixed_postamble_seconds,
        hooked_update_seconds,
        first_probe_seconds,
        final_probe_seconds,
        *recurring_probe_seconds,
    )
    if any(
        type(value) not in {int, float} or not math.isfinite(float(value)) or value < 0
        for value in durations
    ):
        raise ValueError("runtime profile durations must be non-negative numbers")
    if hooked_update_count < 1 or confirmatory_steps < 2:
        raise ValueError("runtime projection requires recurring hooked updates")
    if not recurring_probe_seconds or confirmatory_probe_evaluations < 2:
        raise ValueError("runtime projection requires recurring probe samples")

    hooked_update_seconds_per_step = hooked_update_seconds / hooked_update_count
    recurring_probe_seconds_mean = sum(recurring_probe_seconds) / len(
        recurring_probe_seconds
    )
    projected_training_seconds = (
        fixed_setup_seconds
        + first_update_seconds
        + hooked_update_seconds_per_step * (confirmatory_steps - 1)
        + fixed_postamble_seconds
    )
    projected_probe_seconds = (
        first_probe_seconds
        + recurring_probe_seconds_mean * (confirmatory_probe_evaluations - 2)
        + final_probe_seconds
    )
    return {
        "hooked_update_seconds_per_step": hooked_update_seconds_per_step,
        "projected_confirmatory_seconds": (
            projected_training_seconds + projected_probe_seconds
        ),
        "projected_probe_seconds": projected_probe_seconds,
        "projected_training_seconds": projected_training_seconds,
        "recurring_probe_seconds": recurring_probe_seconds_mean,
    }


def _profile_report(args: argparse.Namespace) -> dict[str, object]:
    if not torch.cuda.is_available():
        raise RuntimeError("K3 runtime profile has no available CUDA device")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("K3 runtime profile requires exactly one CUDA device")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    setup_started = time.perf_counter()
    contract = load_k3_contract(args.config)
    run_config = contract.confirmatory_run(block_size=100, device="cuda")
    context = _context(args, block_size=100, device="cuda")
    profile_settings = build_k3_training_settings(
        run_config,
        source_config_path=args.config,
        n_steps_override=PROFILE_STEPS,
    )
    confirmatory_settings = build_k3_training_settings(
        run_config,
        source_config_path=args.config,
    )
    if profile_settings.confirmatory_eligible:
        raise RuntimeError(
            "bounded K3 runtime profile must not be confirmatory eligible"
        )
    sources = load_verified_k3_sources(args.upstream_root, args.manifest)
    model = create_k3_model(
        sources,
        profile_settings,
        source_config_path=args.config,
    )
    probe_callback = K3ProbeCallback(
        sources=sources,
        settings=confirmatory_settings,
        source_config_path=args.config,
        data=context.sequence_data,
        dataset=context.dataset,
        trajectories=None,
        orbital_params=None,
        sample_size=None,
    )
    binding = K3EvidenceRunBinding(
        run_config=run_config,
        source_config_path=args.config,
        probe_sample_size=1000,
        dataset=context.dataset,
        sequence_data=context.sequence_data,
    )
    _authenticate_k3_evidence_binding(binding)
    torch.cuda.synchronize()
    fixed_setup_seconds = time.perf_counter() - setup_started

    probe_seconds_samples: list[float] = []
    update_segment_seconds: list[float] = []
    last_probe_finished_at: float | None = None

    def timed_probe_callback(step: int, callback_model: Any) -> None:
        nonlocal last_probe_finished_at
        torch.cuda.synchronize()
        probe_started = time.perf_counter()
        if last_probe_finished_at is None:
            raise RuntimeError("K3 runtime profile update boundary is uninitialized")
        update_segment_seconds.append(probe_started - last_probe_finished_at)
        probe_callback(step, callback_model)
        torch.cuda.synchronize()
        probe_finished = time.perf_counter()
        probe_seconds_samples.append(probe_finished - probe_started)
        last_probe_finished_at = probe_finished

    torch.cuda.synchronize()
    profile_started = time.perf_counter()
    last_probe_finished_at = profile_started
    try:
        training = train_k3_updates(
            model,
            context.sequence_data,
            sources=sources,
            settings=profile_settings,
            source_config_path=args.config,
            post_test_callback=timed_probe_callback,
        )
        torch.cuda.synchronize()
        profile_finished = time.perf_counter()
        training_with_probes_seconds = profile_finished - profile_started
        if last_probe_finished_at is None:
            raise RuntimeError("K3 runtime profile lost its final update boundary")
        fixed_postamble_seconds = profile_finished - last_probe_finished_at

        profile_probe_steps = _scheduled_probe_steps(
            PROFILE_STEPS, profile_settings.probe_frequency
        )
        if len(update_segment_seconds) != len(profile_probe_steps):
            raise RuntimeError("K3 runtime profile update segment count is wrong")
        if len(probe_seconds_samples) != len(profile_probe_steps):
            raise RuntimeError("K3 runtime profile periodic probe count is wrong")

        final_probe_step = confirmatory_settings.n_steps - 1
        torch.cuda.synchronize()
        final_probe_started = time.perf_counter()
        probe_callback(final_probe_step, model)
        torch.cuda.synchronize()
        final_probe_seconds = time.perf_counter() - final_probe_started
    finally:
        probe_callback.close()

    if probe_callback.final_evidence is None:
        raise RuntimeError("K3 runtime profile did not produce final probe evidence")
    if len(probe_callback.evaluations) != len(profile_probe_steps) + 1:
        raise RuntimeError("K3 runtime profile probe evaluation count is wrong")

    confirmatory_probe_steps = _scheduled_probe_steps(
        confirmatory_settings.n_steps, confirmatory_settings.probe_frequency
    )
    first_update_seconds = update_segment_seconds[0]
    hooked_update_seconds = sum(update_segment_seconds[1:])
    projection = _project_runtime(
        fixed_setup_seconds=fixed_setup_seconds,
        first_update_seconds=first_update_seconds,
        fixed_postamble_seconds=fixed_postamble_seconds,
        hooked_update_seconds=hooked_update_seconds,
        hooked_update_count=PROFILE_STEPS - 1,
        first_probe_seconds=probe_seconds_samples[0],
        final_probe_seconds=final_probe_seconds,
        recurring_probe_seconds=tuple(probe_seconds_samples[1:]),
        confirmatory_steps=confirmatory_settings.n_steps,
        confirmatory_probe_evaluations=len(confirmatory_probe_steps),
    )
    projected_confirmatory_seconds = projection["projected_confirmatory_seconds"]
    return {
        **_container_identity(),
        "block_size": 100,
        "checks_failed": 0,
        "checks_passed": 5,
        "confirmatory_probe_evaluations": len(confirmatory_probe_steps),
        "confirmatory_steps": confirmatory_settings.n_steps,
        "cuda_available": True,
        "cuda_device": torch.cuda.get_device_name(0),
        "dataset_aggregate_sha256": args.dataset_sha256,
        "effective_batch_size": profile_settings.effective_batch_size,
        "final_probe_seconds": final_probe_seconds,
        "first_update_seconds": first_update_seconds,
        "fixed_postamble_seconds": fixed_postamble_seconds,
        "fixed_setup_seconds": fixed_setup_seconds,
        "hooked_update_seconds": hooked_update_seconds,
        "hooked_update_seconds_per_step": projection["hooked_update_seconds_per_step"],
        "max_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
        "mode": "profile",
        "passed": True,
        "probe_evaluations": len(probe_callback.evaluations),
        "probe_seconds_samples": probe_seconds_samples,
        "profile_probe_evaluations": len(profile_probe_steps),
        "profile_steps": PROFILE_STEPS,
        "projected_confirmatory_seconds": projected_confirmatory_seconds,
        "projected_probe_seconds": projection["projected_probe_seconds"],
        "projected_training_seconds": projection["projected_training_seconds"],
        "recurring_probe_seconds": projection["recurring_probe_seconds"],
        "supports_claim_verdict": False,
        "test_loss": float(training.test_losses[-1]),
        "torch_cuda_build": torch.version.cuda,
        "torch_version": torch.__version__,
        "train_loss": float(training.train_losses[-1]),
        "training_with_probes_seconds": training_with_probes_seconds,
        "update_segment_seconds": update_segment_seconds,
    }


def _verify_report(args: argparse.Namespace) -> dict[str, object]:
    if args.output_dir is None:
        raise ValueError("verify mode requires --output-dir")
    context = _context(args, block_size=args.block_size, device="cuda")
    report = verify_k3_run_bundle_guarded(args.output_dir, context=context)
    if report.supports_claim_verdict is not False:
        raise RuntimeError("individual K3 verification attempted to issue a verdict")
    return {
        **_container_identity(),
        "block_size": args.block_size,
        "checks_failed": report.checks_failed,
        "checks_passed": report.checks_passed,
        "failures": list(report.failures),
        "mode": "verify",
        "passed": report.passed,
        "supports_claim_verdict": False,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.mode == "context":
        report = _context_report(args)
    elif args.mode == "cuda":
        report = _cuda_report(args)
    elif args.mode == "profile":
        report = _profile_report(args)
    else:
        report = _verify_report(args)
    print(_render_report(report), end="")
    return 0 if bool(report["passed"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
