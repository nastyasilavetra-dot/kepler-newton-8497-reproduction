from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import torch

from kepler_newton_repro.k1 import (
    EmbeddingProbeResult,
    K1ConfigError,
    K1RunConfig,
    evaluate_embedding_probes,
    load_k1_experiment_config,
)
from kepler_newton_repro.upstream import load_manifest, verify_upstream


CANONICAL_UPSTREAM_MANIFEST_SHA256 = (
    "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788"
)
CANONICAL_UPSTREAM_COMMIT = "d1e37bd3597ae507b1726e10d9b40ff942606ab3"


class K1RunError(RuntimeError):
    """Raised when a K1 run cannot be executed without violating its contract."""


@dataclass(frozen=True)
class K1RunResult:
    run_id: str
    output_dir: Path
    summary_path: Path
    artifacts_path: Path
    final_train_loss: float
    final_test_loss: float
    probe: EmbeddingProbeResult
    duration_seconds: float


def run_id_for(config: K1RunConfig, *, harness_commit: str | None = None) -> str:
    base = (
        f"k1-{config.run_kind}-v{config.vocab_size}"
        f"-d{config.num_trajectories}-s{config.seed}"
    )
    if harness_commit is None:
        return base
    if len(harness_commit) != 40 or any(
        character not in "0123456789abcdef" for character in harness_commit
    ):
        raise ValueError("harness_commit must be a 40-character lowercase Git SHA")
    return f"{base}-g{harness_commit[:8]}"


def learning_rate_for_step(config: K1RunConfig, step: int) -> float:
    if step < 0 or step >= config.n_steps:
        raise ValueError(f"step must be in [0, {config.n_steps})")
    if step < config.lr_drop_step:
        return config.initial_lr
    return config.initial_lr * config.lr_multiplier


def _load_verified_sine(upstream_root: Path, manifest_path: Path) -> tuple[ModuleType, str]:
    manifest = load_manifest(manifest_path)
    verify_upstream(manifest, upstream_root)

    sine_path = upstream_root / "sine.py"
    model_path = upstream_root / "model.py"
    if not sine_path.is_file() or not model_path.is_file():
        raise K1RunError("verified upstream checkout lacks sine.py or model.py")

    existing_model = sys.modules.get("model")
    if existing_model is not None:
        existing_path = getattr(existing_model, "__file__", None)
        if existing_path is None or Path(existing_path).resolve() != model_path.resolve():
            raise K1RunError(
                "refusing to import pinned sine.py while an unrelated 'model' module is loaded"
            )

    module_name = "_kepler_newton_pinned_sine"
    spec = importlib.util.spec_from_file_location(module_name, sine_path)
    if spec is None or spec.loader is None:
        raise K1RunError(f"cannot create import spec for {sine_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.path.insert(0, os.fspath(upstream_root))
    previous_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        sys.dont_write_bytecode = previous_dont_write_bytecode
        if existing_model is None:
            sys.modules.pop("model", None)
        sys.modules.pop(module_name, None)
        try:
            sys.path.remove(os.fspath(upstream_root))
        except ValueError:
            pass
    return module, manifest.commit


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return value / (1024**2)
    return value / 1024.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_run_provenance(
    *,
    project_root: Path,
    config_path: Path,
    manifest_path: Path,
    process_argv: tuple[str, ...],
) -> dict[str, Any]:
    resolved_root = project_root.resolve(strict=True)
    try:
        top_level = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=resolved_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=resolved_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status_raw = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all", "-z"],
            cwd=resolved_root,
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise K1RunError(f"cannot inspect harness Git provenance: {exc}") from exc
    try:
        actual_root = Path(top_level).resolve(strict=True)
    except OSError as exc:
        raise K1RunError(f"cannot resolve harness Git root {top_level!r}: {exc}") from exc
    if actual_root != resolved_root:
        raise K1RunError(
            f"project_root is not the Git worktree root: {resolved_root} != {actual_root}"
        )
    try:
        status = [entry for entry in status_raw.decode("utf-8").split("\0") if entry]
    except UnicodeDecodeError as exc:
        raise K1RunError("harness Git status paths must be valid UTF-8") from exc

    provenance_paths = {
        "src/kepler_newton_repro/k1.py": resolved_root
        / "src"
        / "kepler_newton_repro"
        / "k1.py",
        "src/kepler_newton_repro/k1_runner.py": resolved_root
        / "src"
        / "kepler_newton_repro"
        / "k1_runner.py",
        "scripts/run_k1.py": resolved_root / "scripts" / "run_k1.py",
        "config": config_path,
        "upstream_manifest": manifest_path,
        "pyproject.toml": resolved_root / "pyproject.toml",
        "uv.lock": resolved_root / "uv.lock",
    }
    file_hashes: dict[str, str] = {}
    for label, path in provenance_paths.items():
        try:
            resolved_path = path.resolve(strict=True)
            if not resolved_path.is_file():
                raise K1RunError(f"provenance input is not a regular file: {path}")
            file_hashes[label] = _sha256(resolved_path)
        except OSError as exc:
            raise K1RunError(f"cannot hash provenance input {path}: {exc}") from exc

    if not process_argv or any(not isinstance(item, str) for item in process_argv):
        raise K1RunError("process_argv must be a non-empty tuple of strings")
    return {
        "git": {
            "commit": commit,
            "dirty": bool(status),
            "status": status,
        },
        "process_argv": list(process_argv),
        "files_sha256": file_hashes,
    }


def _artifact_entry(path: Path, output_dir: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _dependency_versions() -> dict[str, str]:
    import matplotlib
    import sklearn
    import trackio

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "trackio": trackio.__version__,
    }


def _validate_tokens(inputs: torch.Tensor, vocab_size: int) -> None:
    if inputs.ndim != 2:
        raise K1RunError(f"expected a 2D token tensor, found shape={tuple(inputs.shape)}")
    token_min = int(inputs.min().item())
    token_max = int(inputs.max().item())
    if token_min < 0 or token_max >= vocab_size:
        raise K1RunError(
            f"upstream binning produced token range [{token_min}, {token_max}] "
            f"outside [0, {vocab_size})"
        )


def execute_k1_run(
    config: K1RunConfig,
    *,
    project_root: Path,
    config_path: Path,
    upstream_root: Path,
    manifest_path: Path,
    output_root: Path,
    process_argv: tuple[str, ...],
    enable_trackio: bool = True,
    overwrite: bool = False,
) -> K1RunResult:
    if config.supports_claim_verdict:
        raise K1RunError("an individual K1 run cannot support a claim verdict")
    if config.eligible_for_confirmatory_aggregate:
        try:
            expected_confirmatory = load_k1_experiment_config(
                config_path
            ).confirmatory_run(
                vocab_size=config.vocab_size,
                num_trajectories=config.num_trajectories,
                device=config.device,
            )
        except K1ConfigError as exc:
            raise K1RunError(
                "confirmatory aggregate eligibility requires an exact canonical "
                "confirmatory run"
            ) from exc
        if config != expected_confirmatory:
            raise K1RunError(
                "confirmatory aggregate eligibility requires an exact canonical "
                "confirmatory run reconstructed from config_path"
            )
    if config.eligible_for_confirmatory_aggregate and not config.is_canonical_protocol:
        raise K1RunError("confirmatory aggregate eligibility requires canonical protocol")
    provenance = _collect_run_provenance(
        project_root=project_root,
        config_path=config_path,
        manifest_path=manifest_path,
        process_argv=process_argv,
    )
    if provenance["files_sha256"]["config"] != config.source_config_sha256:
        raise K1RunError("K1 config bytes changed after they were loaded")
    if (
        config.eligible_for_confirmatory_aggregate
        and provenance["files_sha256"]["upstream_manifest"]
        != CANONICAL_UPSTREAM_MANIFEST_SHA256
    ):
        raise K1RunError("confirmatory runs require the canonical upstream manifest")
    if config.eligible_for_confirmatory_aggregate and provenance["git"]["dirty"]:
        raise K1RunError("confirmatory runs require a clean Git worktree")
    if config.device == "cuda" and not torch.cuda.is_available():
        raise K1RunError("configuration requires CUDA, but torch.cuda.is_available() is false")
    if config.device not in {"cpu", "cuda"}:
        raise K1RunError(f"unsupported device: {config.device}")

    sine, upstream_commit = _load_verified_sine(upstream_root, manifest_path)
    if (
        config.eligible_for_confirmatory_aggregate
        and upstream_commit != CANONICAL_UPSTREAM_COMMIT
    ):
        raise K1RunError(
            f"confirmatory upstream commit must be {CANONICAL_UPSTREAM_COMMIT}"
        )
    run_id = run_id_for(config, harness_commit=provenance["git"]["commit"])
    output_dir = output_root / run_id
    if output_dir.exists() and not overwrite:
        raise K1RunError(
            f"output directory already exists: {output_dir}; pass overwrite=True explicitly"
        )

    tracker: Any = None
    try:
        if enable_trackio:
            import trackio

            trackio.init(
                project="kepler-newton-k1",
                name=run_id,
                group=config.run_kind,
                config={
                    **config.to_dict(),
                    "upstream_commit": upstream_commit,
                    "harness_git_commit": provenance["git"]["commit"],
                    "harness_git_dirty": provenance["git"]["dirty"],
                },
                resume="never",
                auto_log_gpu=config.device == "cuda",
                auto_log_cpu=False,
            )
            tracker = trackio
        output_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)
        inputs = sine.generate_data_inline(
            config.num_trajectories,
            config.num_points_per_trajectory,
            config.vocab_size,
            0.5,
            2.0,
            0.5,
            1.0,
            0.0,
            2 * np.pi,
            config.seed,
        )
        _validate_tokens(inputs, config.vocab_size)
        training_inputs = inputs[: config.num_trajectories]
        testing_inputs = inputs[config.num_trajectories :]
        if len(testing_inputs) != config.num_trajectories:
            raise K1RunError("upstream generator did not return an equal held-out trajectory set")

        device = torch.device(config.device)
        training_inputs = training_inputs.to(device)
        testing_inputs = testing_inputs.to(device)
        model = sine.create_model(
            block_size=config.num_points_per_trajectory,
            vocab_size=config.vocab_size,
            n_layer=config.n_layer,
            n_head=config.n_head,
            n_embd=config.n_embd,
            seed=config.seed,
        ).to(device)
        model.train()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.initial_lr, weight_decay=0.0
        )

        train_losses: list[float] = []
        test_losses: list[float] = []
        in_sample_r2: list[float] = []
        learning_rates: list[float] = []

        for step in range(config.n_steps):
            expected_lr = learning_rate_for_step(config, step)
            if step == config.lr_drop_step:
                for parameter_group in optimizer.param_groups:
                    parameter_group["lr"] *= config.lr_multiplier
            actual_lr = float(optimizer.param_groups[0]["lr"])
            if not np.isclose(actual_lr, expected_lr, rtol=0.0, atol=1e-15):
                raise K1RunError(
                    f"optimizer LR mismatch at step {step}: {actual_lr} != {expected_lr}"
                )

            indices = np.random.choice(
                training_inputs.shape[0], config.batch_size, replace=True
            )
            batch = training_inputs[indices]
            logits, loss = model.forward(batch[:, :-1], batch[:, 1:])
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            train_loss = float(loss.item())
            del logits, loss, batch

            with torch.no_grad():
                test_batch_size = min(config.batch_size, testing_inputs.shape[0])
                test_indices = np.random.choice(
                    testing_inputs.shape[0], test_batch_size, replace=True
                )
                test_batch = testing_inputs[test_indices]
                test_logits, test_loss_tensor = model.forward(
                    test_batch[:, :-1], test_batch[:, 1:]
                )
                test_loss = float(test_loss_tensor.item())
                del test_logits, test_loss_tensor, test_batch

            upstream_r2 = float(sine.evaluate_embedding_R2(model))
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            in_sample_r2.append(upstream_r2)
            learning_rates.append(actual_lr)
            if tracker is not None:
                tracker.log(
                    {
                        "loss/train": train_loss,
                        "loss/test_random_batch": test_loss,
                        "embedding_coordinate_r2/upstream_in_sample": upstream_r2,
                        "optimizer/lr": actual_lr,
                    },
                    step=step,
                )

        embedding = model.transformer.wte.weight.detach().cpu().numpy().copy()
        probe = evaluate_embedding_probes(embedding, folds=config.probe_folds)
        duration = time.perf_counter() - started
        updates_per_second = config.n_steps / duration

        metrics_path = output_dir / "metrics.npz"
        embedding_path = output_dir / "token_embedding.npy"
        checkpoint_path = output_dir / "checkpoint.pt"
        summary_path = output_dir / "summary.json"
        artifacts_path = output_dir / "artifacts.json"

        np.savez_compressed(
            metrics_path,
            step=np.arange(config.n_steps, dtype=np.int64),
            train_loss=np.asarray(train_losses, dtype=np.float64),
            test_loss_random_batch=np.asarray(test_losses, dtype=np.float64),
            embedding_coordinate_r2_upstream_in_sample=np.asarray(
                in_sample_r2, dtype=np.float64
            ),
            learning_rate=np.asarray(learning_rates, dtype=np.float64),
        )
        np.save(embedding_path, embedding, allow_pickle=False)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "effective_config": config.to_dict(),
                "upstream_commit": upstream_commit,
                "provenance": provenance,
            },
            checkpoint_path,
        )

        summary = {
            "schema_version": 2,
            "run_id": run_id,
            "claim_id": config.claim_id,
            "run_kind": config.run_kind,
            "supports_claim_verdict": config.supports_claim_verdict,
            "eligible_for_confirmatory_aggregate": (
                config.eligible_for_confirmatory_aggregate
            ),
            "warning": (
                "Smoke/canary evidence only; this run cannot verify or falsify K1."
                if config.run_kind == "smoke"
                else (
                    "Individual confirmatory grid point only; a K1 verdict requires the "
                    "complete preregistered grid, controls, aggregate fit, and uncertainty."
                )
            ),
            "upstream": {
                "commit": upstream_commit,
                "source_entrypoint": config.source_entrypoint,
                "verified_before_import": True,
            },
            "provenance": provenance,
            "effective_config": config.to_dict(),
            "probe": {
                **probe.to_dict(),
                "primary_metric": "embedding_coordinate_r2_heldout_interleaved_5fold",
                "fold_assignment": "token_id_mod_folds",
                "target_coordinates": "linspace_-1_to_1_matching_upstream",
                "comparator_metric": "embedding_coordinate_r2_upstream_in_sample",
            },
            "metrics": {
                "initial_train_loss": train_losses[0],
                "final_train_loss": train_losses[-1],
                "initial_test_loss_random_batch": test_losses[0],
                "final_test_loss_random_batch": test_losses[-1],
                "final_upstream_in_sample_r2": in_sample_r2[-1],
                "final_heldout_interleaved_5fold_r2": probe.heldout_r2,
                "duration_seconds": duration,
                "updates_per_second": updates_per_second,
                "peak_process_rss_mb": _peak_rss_mb(),
            },
            "environment": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "device": config.device,
                "dependencies": _dependency_versions(),
            },
            "artifacts": {
                "metrics": metrics_path.name,
                "embedding": embedding_path.name,
                "checkpoint": checkpoint_path.name,
                "manifest": artifacts_path.name,
            },
        }
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        artifact_manifest = {
            "schema_version": 2,
            "run_id": run_id,
            "provenance": provenance,
            "files": [
                _artifact_entry(path, output_dir)
                for path in (metrics_path, embedding_path, checkpoint_path, summary_path)
            ],
        }
        artifacts_path.write_text(
            json.dumps(artifact_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if tracker is not None:
            tracker.log(
                {
                    "embedding_coordinate_r2/heldout_interleaved_5fold": probe.heldout_r2,
                    "system/duration_seconds": duration,
                    "system/updates_per_second": updates_per_second,
                    "system/peak_process_rss_mb": _peak_rss_mb(),
                },
                step=config.n_steps,
            )
            for path in (
                metrics_path,
                embedding_path,
                checkpoint_path,
                summary_path,
                artifacts_path,
            ):
                tracker.log_artifact(path, type="k1-run-artifact")

        return K1RunResult(
            run_id=run_id,
            output_dir=output_dir,
            summary_path=summary_path,
            artifacts_path=artifacts_path,
            final_train_loss=train_losses[-1],
            final_test_loss=test_losses[-1],
            probe=probe,
            duration_seconds=duration,
        )
    finally:
        if tracker is not None:
            tracker.finish()
