from __future__ import annotations

import hashlib
import json
import platform
import resource
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from kepler_newton_repro.k4 import (
    coordinate_labels,
    extract_coordinate_embeddings,
    fit_coordinate_probe,
    heldout_indices,
    load_checkpoint_safely,
)


class K4RunError(RuntimeError):
    """Raised when a K4 run cannot satisfy its declared protocol."""


@dataclass(frozen=True)
class K4RunResult:
    run_id: str
    output_dir: Path
    summary_path: Path
    predictions_path: Path
    figure_path: Path
    artifacts_path: Path
    duration_seconds: float


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return value / (1024**2)
    return value / 1024.0


def _load_config(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise K4RunError(f"cannot read K4 config {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise K4RunError("K4 config root must be an object")
    return value


def _expected_digest(config: Mapping[str, Any], key: str) -> str:
    source = config.get("checkpoint_source")
    if not isinstance(source, Mapping):
        raise K4RunError("K4 config lacks checkpoint_source")
    value = source.get(key)
    if not isinstance(value, str) or len(value) != 64:
        raise K4RunError(f"checkpoint_source.{key} must be a SHA-256 digest")
    return value


def _git_provenance(project_root: Path) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status_raw = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all", "-z"],
            cwd=project_root,
            check=True,
            capture_output=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise K4RunError(f"cannot inspect harness Git provenance: {exc}") from exc
    try:
        status = [item for item in status_raw.decode("utf-8").split("\0") if item]
    except UnicodeDecodeError as exc:
        raise K4RunError("harness Git status paths must be UTF-8") from exc
    return {"commit": commit, "dirty": bool(status), "status": status}


def _dependency_versions() -> dict[str, str]:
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


def _artifact_entry(path: Path, output_dir: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(output_dir).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _scalar_probe_result(result: Mapping[str, object]) -> dict[str, float]:
    return {
        "paper_style_in_sample_r2": float(result["paper_style_in_sample_r2"]),
        "heldout_token_index_generalization_r2": float(
            result["heldout_token_index_generalization_r2"]
        ),
    }


def _assert_repeated_probe_exact(
    reference: Mapping[str, object], candidate: Mapping[str, object]
) -> None:
    for metric in (
        "paper_style_in_sample_r2",
        "heldout_token_index_generalization_r2",
    ):
        if float(reference[metric]) != float(candidate[metric]):
            raise K4RunError(f"nondeterministic K4 metric: {metric}")
    for predictions in ("paper_predictions", "heldout_predictions"):
        if not np.array_equal(reference[predictions], candidate[predictions]):
            raise K4RunError(f"nondeterministic K4 predictions: {predictions}")


def _plot_probe(
    *,
    labels: np.ndarray,
    heldout: np.ndarray,
    x_result: Mapping[str, object],
    y_result: Mapping[str, object],
    path: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11, 9), constrained_layout=True)
    panels = (
        (
            axes[0, 0],
            labels,
            np.asarray(x_result["paper_predictions"]),
            "x embedding · paper-style in-sample",
        ),
        (
            axes[0, 1],
            labels,
            np.asarray(y_result["paper_predictions"]),
            "y embedding · paper-style in-sample",
        ),
        (
            axes[1, 0],
            labels[heldout],
            np.asarray(x_result["heldout_predictions"]),
            "x embedding · held-out token indices",
        ),
        (
            axes[1, 1],
            labels[heldout],
            np.asarray(y_result["heldout_predictions"]),
            "y embedding · held-out token indices",
        ),
    )
    for axis, truth, prediction, title in panels:
        axis.scatter(truth, prediction, s=5, alpha=0.35, linewidths=0)
        low = float(min(truth.min(), prediction.min()))
        high = float(max(truth.max(), prediction.max()))
        axis.plot([low, high], [low, high], color="black", linewidth=1, alpha=0.7)
        axis.set_title(title)
        axis.set_xlabel("true normalized coordinate")
        axis.set_ylabel("linear-probe prediction")
        axis.grid(alpha=0.15)
    figure.suptitle("K4: spatial coordinate recoverability from released embeddings")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def execute_k4_run(
    *,
    project_root: Path,
    config_path: Path,
    archive_path: Path,
    checkpoint_path: Path,
    output_root: Path,
    process_argv: tuple[str, ...],
    enable_trackio: bool = True,
    determinism_repeats: int = 2,
) -> K4RunResult:
    if determinism_repeats < 2:
        raise K4RunError("K4 requires at least two exact determinism repeats")
    config = _load_config(config_path)
    if config.get("claim_id") != "K4":
        raise K4RunError("K4 config claim_id must be K4")

    archive_sha256 = _sha256(archive_path)
    checkpoint_sha256 = _sha256(checkpoint_path)
    if archive_sha256 != _expected_digest(config, "archive_sha256"):
        raise K4RunError("checkpoint archive SHA-256 does not match K4 config")
    if checkpoint_sha256 != _expected_digest(config, "checkpoint_sha256"):
        raise K4RunError("extracted checkpoint SHA-256 does not match K4 config")

    run_id = f"k4-vafa-{checkpoint_sha256[:12]}"
    output_dir = output_root / run_id
    if output_dir.exists():
        raise K4RunError(f"output directory already exists: {output_dir}")

    git = _git_provenance(project_root)
    source_files = {
        "config": config_path,
        "src/kepler_newton_repro/k4.py": project_root
        / "src"
        / "kepler_newton_repro"
        / "k4.py",
        "src/kepler_newton_repro/k4_runner.py": project_root
        / "src"
        / "kepler_newton_repro"
        / "k4_runner.py",
        "scripts/run_k4.py": project_root / "scripts" / "run_k4.py",
        "pyproject.toml": project_root / "pyproject.toml",
        "uv.lock": project_root / "uv.lock",
    }
    file_hashes = {label: _sha256(path) for label, path in source_files.items()}
    provenance = {
        "git": git,
        "process_argv": list(process_argv),
        "files_sha256": file_hashes,
    }

    tracker: Any = None
    started = time.perf_counter()
    try:
        if enable_trackio:
            import trackio

            trackio.init(
                project="kepler-newton-k4",
                name=run_id,
                group="released-checkpoint-probe",
                config={
                    "claim_id": "K4",
                    "checkpoint_sha256": checkpoint_sha256,
                    "archive_sha256": archive_sha256,
                    "determinism_repeats": determinism_repeats,
                    "harness_git_commit": git["commit"],
                    "harness_git_dirty": git["dirty"],
                },
                resume="never",
                auto_log_gpu=False,
                auto_log_cpu=False,
            )
            tracker = trackio

        checkpoint = load_checkpoint_safely(checkpoint_path)
        state = checkpoint.get("model")
        if not isinstance(state, Mapping):
            raise K4RunError("checkpoint model state must be a mapping")
        x_embedding, y_embedding, embedding_keys = extract_coordinate_embeddings(state)
        if not np.isfinite(x_embedding).all() or not np.isfinite(y_embedding).all():
            raise K4RunError("checkpoint embeddings contain non-finite values")

        first_x = fit_coordinate_probe(x_embedding)
        first_y = fit_coordinate_probe(y_embedding)
        for _ in range(1, determinism_repeats):
            repeated_x = fit_coordinate_probe(x_embedding)
            repeated_y = fit_coordinate_probe(y_embedding)
            _assert_repeated_probe_exact(first_x, repeated_x)
            _assert_repeated_probe_exact(first_y, repeated_y)

        output_dir.mkdir(parents=True)
        summary_path = output_dir / "summary.json"
        predictions_path = output_dir / "probe_predictions.npz"
        figure_path = output_dir / "spatial_probe.png"
        artifacts_path = output_dir / "artifacts.json"
        labels = coordinate_labels(7000)
        _, heldout = heldout_indices(7000)
        np.savez_compressed(
            predictions_path,
            labels=labels,
            heldout_indices=heldout,
            x_paper_predictions=np.asarray(first_x["paper_predictions"]),
            x_heldout_predictions=np.asarray(first_x["heldout_predictions"]),
            y_paper_predictions=np.asarray(first_y["paper_predictions"]),
            y_heldout_predictions=np.asarray(first_y["heldout_predictions"]),
        )
        _plot_probe(
            labels=labels,
            heldout=heldout,
            x_result=first_x,
            y_result=first_y,
            path=figure_path,
        )

        duration = time.perf_counter() - started
        target = config.get("target")
        if not isinstance(target, Mapping):
            raise K4RunError("K4 config target must be an object")
        x_target = float(target["x_probe_r2"])
        y_target = float(target["y_probe_r2"])
        x_probe = _scalar_probe_result(first_x)
        y_probe = _scalar_probe_result(first_y)
        best_val_loss = checkpoint.get("best_val_loss")
        if isinstance(best_val_loss, np.generic):
            best_val_loss = best_val_loss.item()
        summary = {
            "schema_version": 1,
            "claim_id": "K4",
            "run_id": run_id,
            "checkpoint": {
                "archive_path": str(archive_path.resolve()),
                "archive_sha256": archive_sha256,
                "checkpoint_path": str(checkpoint_path.resolve()),
                "checkpoint_sha256": checkpoint_sha256,
                "safe_weights_only_load": True,
                "embedding_keys": list(embedding_keys),
                "embedding_shapes": {
                    "x": list(x_embedding.shape),
                    "y": list(y_embedding.shape),
                },
                "iter_num": checkpoint.get("iter_num"),
                "epoch": checkpoint.get("epoch"),
                "best_val_loss": best_val_loss,
            },
            "protocol": {
                "coordinate_label": "(index - 3500) / 3500",
                "paper_fit_rows": "all 7000 token indices",
                "paper_score_rows": "all 7000 token indices",
                "heldout_train_rule": "token_index % 5 != 0",
                "heldout_test_rule": "token_index % 5 == 0",
                "heldout_train_rows": 5600,
                "heldout_test_rows": 1400,
                "estimator": "sklearn.linear_model.LinearRegression",
            },
            "probe": {
                "x": x_probe,
                "y": y_probe,
                "paper_targets": {"x": x_target, "y": y_target},
                "paper_target_absolute_differences": {
                    "x": abs(x_probe["paper_style_in_sample_r2"] - x_target),
                    "y": abs(y_probe["paper_style_in_sample_r2"] - y_target),
                },
                "target_tolerance_is_descriptive_not_pass_fail": bool(
                    target.get("metric_tolerance_is_descriptive_not_pass_fail")
                ),
            },
            "determinism": {
                "repeats": determinism_repeats,
                "exact_match": True,
            },
            "provenance": provenance,
            "environment": {
                "platform": platform.platform(),
                "machine": platform.machine(),
                "dependencies": _dependency_versions(),
                "peak_process_rss_mb": _peak_rss_mb(),
                "duration_seconds": duration,
            },
            "artifacts": {
                "predictions": predictions_path.name,
                "figure": figure_path.name,
                "manifest": artifacts_path.name,
            },
        }
        summary_path.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "files": [
                _artifact_entry(path, output_dir)
                for path in (predictions_path, figure_path, summary_path)
            ],
        }
        artifacts_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        if tracker is not None:
            tracker.log(
                {
                    "probe/x_paper_style_in_sample_r2": x_probe[
                        "paper_style_in_sample_r2"
                    ],
                    "probe/y_paper_style_in_sample_r2": y_probe[
                        "paper_style_in_sample_r2"
                    ],
                    "probe/x_heldout_token_index_r2": x_probe[
                        "heldout_token_index_generalization_r2"
                    ],
                    "probe/y_heldout_token_index_r2": y_probe[
                        "heldout_token_index_generalization_r2"
                    ],
                    "system/duration_seconds": duration,
                    "system/peak_process_rss_mb": _peak_rss_mb(),
                },
                step=0,
            )
            for path in (predictions_path, figure_path, summary_path, artifacts_path):
                tracker.log_artifact(path, type="k4-run-artifact")

        return K4RunResult(
            run_id=run_id,
            output_dir=output_dir,
            summary_path=summary_path,
            predictions_path=predictions_path,
            figure_path=figure_path,
            artifacts_path=artifacts_path,
            duration_seconds=duration,
        )
    finally:
        if tracker is not None:
            tracker.finish()
