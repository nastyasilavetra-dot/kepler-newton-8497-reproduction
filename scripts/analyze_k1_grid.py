from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
import torch
from scipy.optimize import curve_fit

from kepler_newton_repro.k1 import (
    evaluate_embedding_probes,
    load_k1_experiment_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
GRID_VALUES = (64, 128, 256, 512, 1024)
CAMPAIGN_ID = "k1-grid24-20260718T125311Z"
HARNESS_COMMIT = "4181099b482a77a3eb632c724da277f9f0bf389b"
HARNESS_BUNDLE_SHA256 = (
    "fdcdb399c0f4d72c0f6d5286ae76be564fbb412891ed3480ed3357516e264392"
)
CONFIG_SHA256 = "677ffdcb9c0b3ea72031bff556af6a01f2f934be65bcbe415efdc93b6b859de0"
UPSTREAM_COMMIT = "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
UPSTREAM_MANIFEST_SHA256 = (
    "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788"
)
EXPECTED_PROVENANCE_HASHES = {
    "config": CONFIG_SHA256,
    "pyproject.toml": "49a2c852d9da0e015c10edae8c65ce96ae346df79431aa63548a2cb6eb5c5d74",
    "scripts/run_k1.py": "0d07b22e87d3e9831c3d871a118b48947a784ee9c5d4d6016534adbcd9311d1d",
    "src/kepler_newton_repro/k1.py": "de526948def45eff3f4f34f89eafaed39720cfe45c2b113c65d356cef368e942",
    "src/kepler_newton_repro/k1_runner.py": (
        "c9bbcec5a30853961ab7d1c212951c14f1834d4dc08f8140d07b8f79d86a618d"
    ),
    "upstream_manifest": UPSTREAM_MANIFEST_SHA256,
    "uv.lock": "323506748ad91759adc45b26b2e38c1494b27befc50ce2e163e2b1510eb3bbaa",
}
PAPER_LAW = {
    "A_training_tokens": 0.52,
    "alpha_D": 1.15,
    "alpha_V": 1.33,
    "reported_fit_r2": 0.995,
}
NOTEBOOK_LAW = {
    "A_trajectory": 0.002571496,
    "A_training_tokens": 0.5181337153875043,
    "alpha_D": 1.152128,
    "alpha_V": 1.328039,
    "reported_fit_r2": 0.995420,
}
CANARY_JOB = {
    "job_id": "6a5b6bfcbee6ee1cf4ecf462",
    "job_url": "https://huggingface.co/jobs/chupilka/6a5b6bfcbee6ee1cf4ecf462",
    "point": {"vocab_size": 64, "num_trajectories": 64},
}


class GridVerificationError(RuntimeError):
    """Raised when a result cannot enter the K1 aggregate."""


@dataclass
class CheckCounter:
    passed: int = 0

    def require(self, condition: bool, message: str) -> None:
        if not condition:
            raise GridVerificationError(message)
        self.passed += 1


@dataclass(frozen=True)
class PointSource:
    vocab_size: int
    num_trajectories: int
    job_id: str
    job_url: str
    status_path: Path
    run_dir: Path


@dataclass(frozen=True)
class VerifiedPoint:
    row: dict[str, Any]
    receipt: dict[str, Any]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Verify and analyse the sealed 25-point K1 Figure 3 grid."
    )
    result.add_argument(
        "--campaign-manifest",
        type=Path,
        default=PROJECT_ROOT
        / ".cache/jobs/k1-grid24-20260718T125311Z/campaign_manifest.json",
    )
    result.add_argument(
        "--grid-readback",
        type=Path,
        default=PROJECT_ROOT
        / ".cache/jobs/k1-grid24-20260718T125311Z/readback",
    )
    result.add_argument(
        "--canary-readback",
        type=Path,
        default=PROJECT_ROOT
        / ".cache/jobs/k1-l4-v64-d64-20260718T115253Z/readback",
    )
    result.add_argument(
        "--canary-receipt",
        type=Path,
        default=PROJECT_ROOT / "references/runs/k1_l4_v64_d64_20260718.json",
    )
    result.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/k1_spatial_map.json",
    )
    result.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/k1/k1-grid25-20260718",
    )
    result.add_argument(
        "--reference-report",
        type=Path,
        default=PROJECT_ROOT / "references/runs/k1_grid25_20260718.json",
    )
    return result


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise GridVerificationError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(left: float, right: float, *, atol: float = 1e-10) -> bool:
    return bool(np.isclose(left, right, rtol=1e-10, atol=atol))


def paper_prediction(vocab_size: int, num_trajectories: int) -> float:
    training_tokens = 100 * num_trajectories
    one_minus_r2 = (
        PAPER_LAW["A_training_tokens"]
        * training_tokens ** (-PAPER_LAW["alpha_D"])
        * vocab_size ** PAPER_LAW["alpha_V"]
    )
    return 1.0 - one_minus_r2


def notebook_prediction(vocab_size: int, num_trajectories: int) -> float:
    training_tokens = 100 * num_trajectories
    one_minus_r2 = (
        NOTEBOOK_LAW["A_training_tokens"]
        * training_tokens ** (-NOTEBOOK_LAW["alpha_D"])
        * vocab_size ** NOTEBOOK_LAW["alpha_V"]
    )
    return 1.0 - one_minus_r2


def build_sources(
    manifest: dict[str, Any], grid_readback: Path, canary_readback: Path
) -> list[PointSource]:
    sources = [
        PointSource(
            vocab_size=64,
            num_trajectories=64,
            job_id=CANARY_JOB["job_id"],
            job_url=CANARY_JOB["job_url"],
            status_path=canary_readback / "remote_status.json",
            run_dir=canary_readback / "k1-confirmatory-v64-d64-s1-g4181099b",
        )
    ]
    for job in manifest["jobs"]:
        point = job["point"]
        vocab_size = int(point["vocab_size"])
        num_trajectories = int(point["num_trajectories"])
        launch = f"{CAMPAIGN_ID}-v{vocab_size}-d{num_trajectories}"
        run_id = (
            f"k1-confirmatory-v{vocab_size}-d{num_trajectories}-s1-g4181099b"
        )
        sources.append(
            PointSource(
                vocab_size=vocab_size,
                num_trajectories=num_trajectories,
                job_id=job["job_id"],
                job_url=job["job_url"],
                status_path=grid_readback / launch / "remote_status.json",
                run_dir=grid_readback / launch / run_id,
            )
        )
    return sources


def verify_point(
    source: PointSource,
    *,
    expected_config: dict[str, Any],
    counter: CheckCounter,
) -> VerifiedPoint:
    label = f"V={source.vocab_size},D={source.num_trajectories}"
    counter.require(source.status_path.is_file(), f"{label}: remote status missing")
    counter.require(source.run_dir.is_dir(), f"{label}: run directory missing")
    status = load_json(source.status_path)
    summary_path = source.run_dir / "summary.json"
    artifacts_path = source.run_dir / "artifacts.json"
    metrics_path = source.run_dir / "metrics.npz"
    embedding_path = source.run_dir / "token_embedding.npy"
    checkpoint_path = source.run_dir / "checkpoint.pt"
    expected_paths = {
        artifacts_path,
        checkpoint_path,
        metrics_path,
        summary_path,
        embedding_path,
        source.status_path,
    }
    actual_paths = {path for path in source.status_path.parent.rglob("*") if path.is_file()}
    counter.require(
        actual_paths == expected_paths,
        f"{label}: unexpected or missing files in downloaded result tree",
    )

    counter.require(status.get("status") == "completed", f"{label}: wrapper not completed")
    counter.require(status.get("automatic_retry") is False, f"{label}: retry flag changed")
    counter.require(status.get("device") == "cuda", f"{label}: device is not CUDA")
    counter.require(status.get("hardware") == "l4x1", f"{label}: hardware mismatch")
    counter.require(
        status.get("harness_commit") == HARNESS_COMMIT,
        f"{label}: harness commit mismatch",
    )
    counter.require(
        status.get("harness_bundle_sha256") == HARNESS_BUNDLE_SHA256,
        f"{label}: harness bundle mismatch",
    )
    counter.require(
        status.get("config_sha256") == CONFIG_SHA256,
        f"{label}: config digest mismatch",
    )
    counter.require(
        status.get("upstream_commit") == UPSTREAM_COMMIT,
        f"{label}: upstream commit mismatch",
    )
    counter.require(
        status.get("upstream_manifest_sha256") == UPSTREAM_MANIFEST_SHA256,
        f"{label}: upstream manifest mismatch",
    )
    counter.require(
        status.get("point")
        == {
            "vocab_size": source.vocab_size,
            "num_trajectories": source.num_trajectories,
            "seed": 1,
        },
        f"{label}: wrapper point mismatch",
    )

    status_entries = {entry["path"]: entry for entry in status.get("files", [])}
    expected_status_names = {
        f"{source.run_dir.name}/{name}"
        for name in (
            "artifacts.json",
            "checkpoint.pt",
            "metrics.npz",
            "summary.json",
            "token_embedding.npy",
        )
    }
    counter.require(
        set(status_entries) == expected_status_names,
        f"{label}: wrapper file manifest mismatch",
    )
    for relative_name, entry in status_entries.items():
        path = source.status_path.parent / relative_name
        counter.require(path.stat().st_size == entry["size_bytes"], f"{label}: size mismatch {path.name}")
        counter.require(sha256(path) == entry["sha256"], f"{label}: hash mismatch {path.name}")

    artifacts = load_json(artifacts_path)
    artifact_entries = {entry["path"]: entry for entry in artifacts.get("files", [])}
    counter.require(
        set(artifact_entries)
        == {"metrics.npz", "token_embedding.npy", "checkpoint.pt", "summary.json"},
        f"{label}: inner artifact manifest mismatch",
    )
    for name, entry in artifact_entries.items():
        path = source.run_dir / name
        counter.require(path.stat().st_size == entry["size_bytes"], f"{label}: inner size mismatch {name}")
        counter.require(sha256(path) == entry["sha256"], f"{label}: inner hash mismatch {name}")
        wrapper_entry = status_entries[f"{source.run_dir.name}/{name}"]
        counter.require(entry == {"path": name, "sha256": wrapper_entry["sha256"], "size_bytes": wrapper_entry["size_bytes"]}, f"{label}: manifests disagree for {name}")

    summary = load_json(summary_path)
    counter.require(summary.get("schema_version") == 2, f"{label}: summary schema mismatch")
    counter.require(summary.get("claim_id") == "K1", f"{label}: claim mismatch")
    counter.require(summary.get("run_kind") == "confirmatory", f"{label}: run kind mismatch")
    counter.require(summary.get("supports_claim_verdict") is False, f"{label}: point claims verdict support")
    counter.require(summary.get("eligible_for_confirmatory_aggregate") is True, f"{label}: point is aggregate-ineligible")
    counter.require(summary.get("effective_config") == expected_config, f"{label}: effective config mismatch")
    counter.require(summary.get("upstream") == {"commit": UPSTREAM_COMMIT, "source_entrypoint": "sine.py:train_one_model", "verified_before_import": True}, f"{label}: upstream summary mismatch")
    provenance = summary.get("provenance")
    if not isinstance(provenance, dict):
        raise GridVerificationError(f"{label}: provenance missing")
    counter.passed += 1
    counter.require(provenance.get("git") == {"commit": HARNESS_COMMIT, "dirty": False, "status": []}, f"{label}: Git provenance mismatch")
    counter.require(provenance.get("files_sha256") == EXPECTED_PROVENANCE_HASHES, f"{label}: provenance hashes mismatch")
    argv = provenance.get("process_argv") or []
    counter.require("--vocab-size" in argv and argv[argv.index("--vocab-size") + 1] == str(source.vocab_size), f"{label}: argv vocabulary mismatch")
    counter.require("--num-trajectories" in argv and argv[argv.index("--num-trajectories") + 1] == str(source.num_trajectories), f"{label}: argv trajectory mismatch")

    with np.load(metrics_path, allow_pickle=False) as archive:
        counter.require(
            set(archive.files)
            == {
                "step",
                "train_loss",
                "test_loss_random_batch",
                "embedding_coordinate_r2_upstream_in_sample",
                "learning_rate",
            },
            f"{label}: metric keys mismatch",
        )
        metrics = {name: np.asarray(archive[name]) for name in archive.files}
    for name, values in metrics.items():
        counter.require(values.shape == (20001,), f"{label}: metric shape mismatch {name}")
        counter.require(bool(np.isfinite(values).all()), f"{label}: non-finite metric {name}")
    counter.require(np.array_equal(metrics["step"], np.arange(20001, dtype=np.int64)), f"{label}: step sequence mismatch")
    expected_lr = np.concatenate(
        [
            np.full(10000, 1e-3, dtype=np.float64),
            np.full(10001, 1e-4, dtype=np.float64),
        ]
    )
    counter.require(np.array_equal(metrics["learning_rate"], expected_lr), f"{label}: LR schedule mismatch")

    embedding = np.load(embedding_path, allow_pickle=False)
    counter.require(embedding.shape == (source.vocab_size, 32), f"{label}: embedding shape mismatch")
    counter.require(bool(np.isfinite(embedding).all()), f"{label}: embedding is non-finite")
    probe = evaluate_embedding_probes(embedding, folds=5)
    summary_probe = summary["probe"]
    counter.require(close(probe.heldout_r2, summary_probe["heldout_r2"]), f"{label}: held-out R2 recompute mismatch")
    counter.require(close(probe.independent_float64_in_sample_r2, summary_probe["independent_float64_in_sample_r2"]), f"{label}: independent in-sample R2 mismatch")
    counter.require(np.allclose(np.asarray(probe.fold_r2), np.asarray(summary_probe["fold_r2"]), rtol=1e-10, atol=1e-10), f"{label}: fold R2 mismatch")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    counter.require(set(checkpoint) == {"model_state_dict", "effective_config", "upstream_commit", "provenance"}, f"{label}: checkpoint keys mismatch")
    state = checkpoint["model_state_dict"]
    counter.require(len(state) == 29, f"{label}: checkpoint tensor count mismatch")
    counter.require(all(isinstance(value, torch.Tensor) for value in state.values()), f"{label}: checkpoint contains non-tensor state")
    counter.require(checkpoint["effective_config"] == expected_config, f"{label}: checkpoint config mismatch")
    counter.require(checkpoint["upstream_commit"] == UPSTREAM_COMMIT, f"{label}: checkpoint upstream mismatch")
    counter.require(checkpoint["provenance"] == provenance == artifacts["provenance"], f"{label}: provenance copies disagree")
    checkpoint_embedding = state["transformer.wte.weight"].detach().cpu().numpy()
    counter.require(np.array_equal(checkpoint_embedding, embedding), f"{label}: checkpoint embedding mismatch")

    summary_metrics = summary["metrics"]
    counter.require(close(float(metrics["train_loss"][0]), summary_metrics["initial_train_loss"]), f"{label}: initial train summary mismatch")
    counter.require(close(float(metrics["train_loss"][-1]), summary_metrics["final_train_loss"]), f"{label}: final train summary mismatch")
    counter.require(close(float(metrics["test_loss_random_batch"][0]), summary_metrics["initial_test_loss_random_batch"]), f"{label}: initial test summary mismatch")
    counter.require(close(float(metrics["test_loss_random_batch"][-1]), summary_metrics["final_test_loss_random_batch"]), f"{label}: final test summary mismatch")
    counter.require(close(float(metrics["embedding_coordinate_r2_upstream_in_sample"][-1]), summary_metrics["final_upstream_in_sample_r2"]), f"{label}: final upstream R2 summary mismatch")
    counter.require(close(probe.heldout_r2, summary_metrics["final_heldout_interleaved_5fold_r2"]), f"{label}: final held-out summary mismatch")

    upstream_r2 = metrics["embedding_coordinate_r2_upstream_in_sample"]
    test_loss = metrics["test_loss_random_batch"]
    peak_step = int(np.argmax(upstream_r2))
    peak_r2 = float(upstream_r2[peak_step])
    minimum_test_step = int(np.argmin(test_loss))
    paper_predicted_r2 = paper_prediction(
        source.vocab_size, source.num_trajectories
    )
    notebook_predicted_r2 = notebook_prediction(
        source.vocab_size, source.num_trajectories
    )
    wrapper_seconds = float(status["elapsed_seconds"])
    row = {
        "vocab_size": source.vocab_size,
        "num_trajectories": source.num_trajectories,
        "training_tokens": 100 * source.num_trajectories,
        "seed": 1,
        "job_id": source.job_id,
        "job_url": source.job_url,
        "wrapper_elapsed_seconds": wrapper_seconds,
        "training_and_final_probe_seconds": float(summary_metrics["duration_seconds"]),
        "estimated_cost_usd_at_0_80_per_hour": wrapper_seconds * 0.8 / 3600.0,
        "peak_upstream_in_sample_r2": peak_r2,
        "peak_step": peak_step,
        "one_minus_peak_r2": 1.0 - peak_r2,
        "paper_reported_law_predicted_r2": paper_predicted_r2,
        "observed_minus_paper_predicted_r2": peak_r2 - paper_predicted_r2,
        "notebook_exact_law_predicted_r2": notebook_predicted_r2,
        "observed_minus_notebook_predicted_r2": peak_r2 - notebook_predicted_r2,
        "final_upstream_in_sample_r2": float(upstream_r2[-1]),
        "final_heldout_interleaved_5fold_r2": float(probe.heldout_r2),
        "initial_train_loss": float(metrics["train_loss"][0]),
        "final_train_loss": float(metrics["train_loss"][-1]),
        "initial_test_loss_random_batch": float(test_loss[0]),
        "minimum_test_loss_random_batch": float(test_loss[minimum_test_step]),
        "minimum_test_loss_step": minimum_test_step,
        "final_test_loss_random_batch": float(test_loss[-1]),
    }
    receipt = {
        "vocab_size": source.vocab_size,
        "num_trajectories": source.num_trajectories,
        "job_id": source.job_id,
        "job_url": source.job_url,
        "remote_status_sha256": sha256(source.status_path),
        "run_id": source.run_dir.name,
        "files": status["files"],
    }
    return VerifiedPoint(row=row, receipt=receipt)


def nonlinear_fit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    vocab = np.asarray([row["vocab_size"] for row in rows], dtype=np.float64)
    trajectories = np.asarray(
        [row["num_trajectories"] for row in rows], dtype=np.float64
    )
    observed = np.asarray([row["one_minus_peak_r2"] for row in rows], dtype=np.float64)

    def model(
        data: tuple[np.ndarray, np.ndarray],
        amplitude: float,
        alpha_v: float,
        alpha_d: float,
    ) -> np.ndarray:
        v_values, d_values = data
        return amplitude * v_values**alpha_v * d_values ** (-alpha_d)

    parameters, covariance = curve_fit(
        model,
        (vocab, trajectories),
        observed,
        p0=(1.0, 1.0, 1.0),
        maxfev=10000,
    )
    predicted = model((vocab, trajectories), *parameters)
    residuals = observed - predicted
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((observed - np.mean(observed)) ** 2))
    fit_r2 = 1.0 - ss_res / ss_tot
    standard_errors = np.sqrt(np.diag(covariance))
    amplitude_trajectories, alpha_v, alpha_d = [float(x) for x in parameters]
    amplitude_tokens = amplitude_trajectories * 100.0**alpha_d
    gradient = np.asarray(
        [
            100.0**alpha_d,
            0.0,
            amplitude_tokens * math.log(100.0),
        ],
        dtype=np.float64,
    )
    amplitude_tokens_variance = float(gradient @ covariance @ gradient)
    amplitude_tokens_se = math.sqrt(max(amplitude_tokens_variance, 0.0))

    paper_predicted = np.asarray(
        [1.0 - row["paper_reported_law_predicted_r2"] for row in rows],
        dtype=np.float64,
    )
    paper_residuals = observed - paper_predicted
    paper_ss_res = float(np.sum(paper_residuals**2))
    paper_fit_r2_on_reproduction = 1.0 - paper_ss_res / ss_tot

    notebook_predicted = np.asarray(
        [1.0 - row["notebook_exact_law_predicted_r2"] for row in rows],
        dtype=np.float64,
    )
    notebook_residuals = observed - notebook_predicted
    notebook_fit_r2_on_reproduction = 1.0 - float(
        np.sum(notebook_residuals**2)
    ) / ss_tot
    training_tokens = 100.0 * trajectories
    exact_exponent_basis = (
        vocab ** NOTEBOOK_LAW["alpha_V"]
        * training_tokens ** (-NOTEBOOK_LAW["alpha_D"])
    )
    fixed_exponent_amplitude = float(
        np.dot(exact_exponent_basis, observed)
        / np.dot(exact_exponent_basis, exact_exponent_basis)
    )
    fixed_exponent_predicted = fixed_exponent_amplitude * exact_exponent_basis
    fixed_exponent_fit_r2 = 1.0 - float(
        np.sum((observed - fixed_exponent_predicted) ** 2)
    ) / ss_tot
    center_vocab = 256.0
    center_training_tokens = 25_600.0
    center_reproduction = (
        amplitude_tokens
        * center_vocab**alpha_v
        * center_training_tokens ** (-alpha_d)
    )
    center_notebook = (
        NOTEBOOK_LAW["A_training_tokens"]
        * center_vocab ** NOTEBOOK_LAW["alpha_V"]
        * center_training_tokens ** (-NOTEBOOK_LAW["alpha_D"])
    )

    return {
        "form_trajectory_units": "1-R2 = A_trajectory * V^alpha_V * D_trajectories^(-alpha_D)",
        "form_token_units": "1-R2 = A_tokens * V^alpha_V * D_tokens^(-alpha_D)",
        "A_trajectory": amplitude_trajectories,
        "A_trajectory_standard_error": float(standard_errors[0]),
        "A_trajectory_95pct_wald_interval": [
            amplitude_trajectories - 1.96 * float(standard_errors[0]),
            amplitude_trajectories + 1.96 * float(standard_errors[0]),
        ],
        "A_training_tokens": amplitude_tokens,
        "A_training_tokens_standard_error_delta_method": amplitude_tokens_se,
        "A_training_tokens_95pct_wald_interval_delta_method": [
            amplitude_tokens - 1.96 * amplitude_tokens_se,
            amplitude_tokens + 1.96 * amplitude_tokens_se,
        ],
        "alpha_V": alpha_v,
        "alpha_V_standard_error": float(standard_errors[1]),
        "alpha_V_95pct_wald_interval": [
            alpha_v - 1.96 * float(standard_errors[1]),
            alpha_v + 1.96 * float(standard_errors[1]),
        ],
        "alpha_D": alpha_d,
        "alpha_D_standard_error": float(standard_errors[2]),
        "alpha_D_95pct_wald_interval": [
            alpha_d - 1.96 * float(standard_errors[2]),
            alpha_d + 1.96 * float(standard_errors[2]),
        ],
        "covariance": covariance.tolist(),
        "fit_r2_original_1_minus_r2_space": fit_r2,
        "rmse_original_1_minus_r2_space": float(np.sqrt(np.mean(residuals**2))),
        "maximum_absolute_residual_original_1_minus_r2_space": float(
            np.max(np.abs(residuals))
        ),
        "paper_reported_fixed_law_fit_r2_on_reproduction_grid": paper_fit_r2_on_reproduction,
        "paper_reported_fixed_law_rmse_on_reproduction_grid": float(
            np.sqrt(np.mean(paper_residuals**2))
        ),
        "paper_reported_rounded": PAPER_LAW,
        "notebook_exact": NOTEBOOK_LAW,
        "notebook_exact_fixed_law_fit_r2_on_reproduction_grid": (
            notebook_fit_r2_on_reproduction
        ),
        "notebook_exact_fixed_law_rmse_on_reproduction_grid": float(
            np.sqrt(np.mean(notebook_residuals**2))
        ),
        "notebook_exact_exponents_refit_on_reproduction": {
            "A_training_tokens": fixed_exponent_amplitude,
            "fit_r2_original_1_minus_r2_space": fixed_exponent_fit_r2,
        },
        "centered_normalization_comparison": {
            "vocab_size": int(center_vocab),
            "training_tokens": int(center_training_tokens),
            "reproduction_free_fit_1_minus_r2": center_reproduction,
            "notebook_exact_fit_1_minus_r2": center_notebook,
            "reproduction_relative_to_notebook": (
                center_reproduction / center_notebook - 1.0
            ),
        },
        "coefficient_relative_difference_from_rounded_paper": {
            "A_training_tokens": amplitude_tokens / PAPER_LAW["A_training_tokens"] - 1.0,
            "alpha_D": alpha_d / PAPER_LAW["alpha_D"] - 1.0,
            "alpha_V": alpha_v / PAPER_LAW["alpha_V"] - 1.0,
        },
        "coefficient_relative_difference_from_exact_notebook": {
            "A_training_tokens": (
                amplitude_tokens / NOTEBOOK_LAW["A_training_tokens"] - 1.0
            ),
            "alpha_D": alpha_d / NOTEBOOK_LAW["alpha_D"] - 1.0,
            "alpha_V": alpha_v / NOTEBOOK_LAW["alpha_V"] - 1.0,
        },
        "uncertainty_limitation": (
            "Covariance/Wald intervals are fit-local diagnostics that assume "
            "independent, homoscedastic residuals under the nonlinear model. All "
            "25 points share one seed and have no training replicates, so these "
            "intervals do not estimate run-to-run or seed-to-seed uncertainty."
        ),
    }


def monotonicity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    peak_by_point = {
        (row["vocab_size"], row["num_trajectories"]): row[
            "peak_upstream_in_sample_r2"
        ]
        for row in rows
    }
    heldout_by_point = {
        (row["vocab_size"], row["num_trajectories"]): row[
            "final_heldout_interleaved_5fold_r2"
        ]
        for row in rows
    }
    peak_more_data: list[bool] = []
    peak_smaller_vocab: list[bool] = []
    heldout_more_data: list[bool] = []
    heldout_smaller_vocab: list[bool] = []
    for vocab_size in GRID_VALUES:
        for left, right in zip(GRID_VALUES[:-1], GRID_VALUES[1:]):
            peak_more_data.append(
                peak_by_point[(vocab_size, right)]
                >= peak_by_point[(vocab_size, left)]
            )
            heldout_more_data.append(
                heldout_by_point[(vocab_size, right)]
                >= heldout_by_point[(vocab_size, left)]
            )
    for trajectories in GRID_VALUES:
        for left, right in zip(GRID_VALUES[:-1], GRID_VALUES[1:]):
            peak_smaller_vocab.append(
                peak_by_point[(right, trajectories)]
                <= peak_by_point[(left, trajectories)]
            )
            heldout_smaller_vocab.append(
                heldout_by_point[(right, trajectories)]
                <= heldout_by_point[(left, trajectories)]
            )
    return {
        "paper_endpoint": {
            "greater_data_adjacent_pairs_in_expected_direction": int(
                sum(peak_more_data)
            ),
            "greater_data_adjacent_pairs_total": len(peak_more_data),
            "greater_data_fraction": float(np.mean(peak_more_data)),
            "larger_vocabulary_adjacent_pairs_in_expected_worse_direction": int(
                sum(peak_smaller_vocab)
            ),
            "larger_vocabulary_adjacent_pairs_total": len(peak_smaller_vocab),
            "larger_vocabulary_expected_direction_fraction": float(
                np.mean(peak_smaller_vocab)
            ),
        },
        "final_heldout_diagnostic": {
            "greater_data_adjacent_pairs_in_expected_direction": int(
                sum(heldout_more_data)
            ),
            "greater_data_adjacent_pairs_total": len(heldout_more_data),
            "greater_data_fraction": float(np.mean(heldout_more_data)),
            "larger_vocabulary_adjacent_pairs_in_expected_worse_direction": int(
                sum(heldout_smaller_vocab)
            ),
            "larger_vocabulary_adjacent_pairs_total": len(heldout_smaller_vocab),
            "larger_vocabulary_expected_direction_fraction": float(
                np.mean(heldout_smaller_vocab)
            ),
        },
    }


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_scaling_plot(
    path: Path, rows: list[dict[str, Any]], fit: dict[str, Any]
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(GRID_VALUES)))
    amplitude = fit["A_training_tokens"]
    alpha_v = fit["alpha_V"]
    alpha_d = fit["alpha_D"]
    token_grid = np.logspace(math.log10(6400), math.log10(102400), 200)
    for color, vocab_size in zip(colors, GRID_VALUES):
        subset = sorted(
            [row for row in rows if row["vocab_size"] == vocab_size],
            key=lambda row: row["training_tokens"],
        )
        tokens = np.asarray([row["training_tokens"] for row in subset])
        observed = np.asarray([row["one_minus_peak_r2"] for row in subset])
        axes[0].scatter(tokens, observed, color=color, s=44, label=f"V={vocab_size}")
        axes[0].plot(
            token_grid,
            amplitude * vocab_size**alpha_v * token_grid ** (-alpha_d),
            color=color,
            linewidth=1.5,
        )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Training size D (tokens)")
    axes[0].set_ylabel("1 − peak in-sample R²")
    axes[0].set_title("Reproduced 5×5 grid and nonlinear refit")
    axes[0].grid(alpha=0.2)
    axes[0].legend(fontsize=8)

    observed = np.asarray([row["one_minus_peak_r2"] for row in rows])
    notebook_predicted = np.asarray(
        [1.0 - row["notebook_exact_law_predicted_r2"] for row in rows]
    )
    axes[1].scatter(
        notebook_predicted,
        observed,
        c=[row["vocab_size"] for row in rows],
        cmap="viridis",
        s=48,
    )
    lower = float(min(observed.min(), notebook_predicted.min()))
    upper = float(max(observed.max(), notebook_predicted.max()))
    axes[1].plot(
        [lower, upper],
        [lower, upper],
        color="black",
        linestyle="--",
        linewidth=1,
    )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Notebook exact law: predicted 1 − R²")
    axes[1].set_ylabel("Observed 1 − R²")
    axes[1].set_title("Direct comparison with released notebook fit")
    axes[1].grid(alpha=0.2)

    fig.suptitle(
        "K1 Figure 3b reproduction · endpoint = max stepwise in-sample R²",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_heatmap_plot(path: Path, rows: list[dict[str, Any]]) -> None:
    metrics = [
        ("peak_upstream_in_sample_r2", "Peak paper-style in-sample R²"),
        ("final_upstream_in_sample_r2", "Final in-sample R²"),
        ("final_heldout_interleaved_5fold_r2", "Final held-out-bin R²"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)
    for axis, (key, title) in zip(axes, metrics):
        matrix = np.asarray(
            [
                [
                    next(
                        row[key]
                        for row in rows
                        if row["vocab_size"] == vocab_size
                        and row["num_trajectories"] == trajectories
                    )
                    for trajectories in GRID_VALUES
                ]
                for vocab_size in GRID_VALUES
            ]
        )
        image = axis.imshow(matrix, origin="lower", aspect="auto", vmin=0.0, vmax=1.0, cmap="magma")
        axis.set_xticks(range(len(GRID_VALUES)), GRID_VALUES)
        axis.set_yticks(range(len(GRID_VALUES)), GRID_VALUES)
        axis.set_xlabel("Trajectories")
        axis.set_ylabel("Vocabulary size")
        axis.set_title(title)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix[i, j]
                axis.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7, color="white" if value < 0.78 else "black")
        fig.colorbar(image, ax=axis, fraction=0.047, pad=0.03)
    fig.suptitle("Peak-vs-final diagnostics (same 25 sealed runs)", fontsize=13)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_report(report: dict[str, Any]) -> str:
    fit = report["paper_style_scaling_fit"]
    mono = report["monotonicity"]
    paper_mono = mono["paper_endpoint"]
    heldout_mono = mono["final_heldout_diagnostic"]
    center = fit["centered_normalization_comparison"]
    costs = report["compute"]
    return f"""# K1 Figure 3b — verified 25-point aggregate

## Scope and result

All 25 preregistered `V,D ∈ {{64,128,256,512,1024}}` points completed on NVIDIA L4 GPUs with the same sealed seed-1 harness. The downloaded evidence passed **{report['verification']['checks_passed']}** programmatic integrity, provenance, schema, checkpoint, metric-array, and probe-recomputation checks with zero failures.

The paper-style endpoint is exactly the authors' released Figure 3b endpoint: the maximum stepwise embedding-coordinate **in-sample** R² during each 20,001-update run. Re-fitting the authors' nonlinear law gives

`1 − R² = {fit['A_training_tokens']:.6g} · D_tokens^(-{fit['alpha_D']:.4f}) · V^({fit['alpha_V']:.4f})`

with fit R² `{fit['fit_r2_original_1_minus_r2_space']:.6f}`. The released notebook's exact fit is `0.518134 · D_tokens^(-1.152128) · V^(1.328039)` with R² `0.995420`; that exact law scores R² `{fit['notebook_exact_fixed_law_fit_r2_on_reproduction_grid']:.6f}` on our independently rerun grid. The paper's rounded display formula (`0.52`, `1.15`, `1.33`) scores `{fit['paper_reported_fixed_law_fit_r2_on_reproduction_grid']:.6f}`.

The free-fit amplitude `A_tokens={fit['A_training_tokens']:.4f}` is the extrapolated intercept at `V=D_tokens=1`, far outside the measured grid, and is correlated with both exponents. At the grid centre (`V={center['vocab_size']}`, `D_tokens={center['training_tokens']}`), the reproduced and notebook laws predict `1−R²={center['reproduction_free_fit_1_minus_r2']:.6f}` and `{center['notebook_exact_fit_1_minus_r2']:.6f}` respectively: a `{abs(100*center['reproduction_relative_to_notebook']):.1f}%` difference. Holding the notebook's exact exponents fixed and refitting only the amplitude gives `A_tokens={fit['notebook_exact_exponents_refit_on_reproduction']['A_training_tokens']:.4f}` with R² `{fit['notebook_exact_exponents_refit_on_reproduction']['fit_r2_original_1_minus_r2_space']:.6f}`.

The qualitative directions are explicit rather than eyeballed: increasing data improves peak R² in **{paper_mono['greater_data_adjacent_pairs_in_expected_direction']}/{paper_mono['greater_data_adjacent_pairs_total']}** adjacent comparisons; increasing vocabulary worsens peak R² in **{paper_mono['larger_vocabulary_adjacent_pairs_in_expected_worse_direction']}/{paper_mono['larger_vocabulary_adjacent_pairs_total']}**.

## Uncertainty and limits

Approximate 95% model-based Wald intervals are: `A_tokens` {fit['A_training_tokens_95pct_wald_interval_delta_method'][0]:.6g}–{fit['A_training_tokens_95pct_wald_interval_delta_method'][1]:.6g}, `α_D` {fit['alpha_D_95pct_wald_interval'][0]:.4f}–{fit['alpha_D_95pct_wald_interval'][1]:.4f}, and `α_V` {fit['alpha_V_95pct_wald_interval'][0]:.4f}–{fit['alpha_V_95pct_wald_interval'][1]:.4f}. These are fit-local diagnostics assuming independent, homoscedastic residuals. Because all points share one seed and have no training replicates, they do not measure run-to-run or seed-to-seed uncertainty.

This grid reproduces the paper's Figure 3 scaling experiment. It does **not** adjudicate our broader preregistered K1 claim: the continuous-coordinate control was not run, and the final held-out diagnostic has the expected data trend in **{heldout_mono['greater_data_adjacent_pairs_in_expected_direction']}/{heldout_mono['greater_data_adjacent_pairs_total']}** comparisons but the expected vocabulary trend in only **{heldout_mono['larger_vocabulary_adjacent_pairs_in_expected_worse_direction']}/{heldout_mono['larger_vocabulary_adjacent_pairs_total']}**. The held-out probe is also measured at the final checkpoint, while the paper endpoint selects the best in-sample score over training; that checkpoint mismatch is an interpretation limitation, not an originally preregistered requirement.

## Compute

The 25 wrappers used an estimated **${costs['estimated_total_cost_usd_at_0_80_per_hour']:.4f}** at the listed `$0.80/hour` rate, based on **{costs['total_wrapper_elapsed_seconds']:.2f} seconds** of aggregate wrapper time. This estimate is not a billing statement. No automatic retry was used.

## Public bundle contents

- `k1_grid25.csv` — one row per point, including Job URL and all aggregate diagnostics;
- `k1_grid25_report.json` — machine-readable verification and fit report;
- `k1_jobs.json` — immutable Job IDs and URLs;
- `k1_source_artifacts.json` — source file hashes from all 25 wrappers;
- `k1_scaling_law.png` — reproduced scaling curves and fixed-law comparison;
- `k1_peak_final_heatmaps.png` — peak, final in-sample, and final held-out diagnostics;
- `analyze_k1_grid.py` — the complete verifier and nonlinear-fit source used to generate the bundle;
- `pyproject.toml` and `uv.lock` — the exact declared and locked analysis environment.
"""


def public_file_entry(path: Path) -> dict[str, Any]:
    return {
        "path": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def main() -> int:
    args = parser().parse_args()
    manifest = load_json(args.campaign_manifest)
    counter = CheckCounter()
    counter.require(manifest.get("campaign_id") == CAMPAIGN_ID, "campaign ID mismatch")
    counter.require(manifest.get("point_count") == 24, "campaign point count mismatch")
    counter.require(len(manifest.get("jobs", [])) == 24, "campaign job count mismatch")
    counter.require(manifest.get("submission_errors") == [], "campaign has submission errors")
    counter.require(manifest.get("status") == "jobs_completed", "campaign is not terminal")
    counter.require(set(manifest.get("terminal_stages", {})) == {job["job_id"] for job in manifest["jobs"]}, "terminal job IDs disagree")
    counter.require(all(value.get("stage") == "COMPLETED" for value in manifest["terminal_stages"].values()), "not all manifest jobs completed")
    counter.require(manifest.get("provenance") == {"config_sha256": CONFIG_SHA256, "harness_bundle_sha256": HARNESS_BUNDLE_SHA256, "harness_commit": HARNESS_COMMIT, "local_preflight": "passed_at_v1024_d1024", "remote_script_sha256": "466d8bbb36cbed0a7e65aa5c7f562ff872d33b104a3094ec835a6712e4224043", "upstream_commit": UPSTREAM_COMMIT, "upstream_manifest_sha256": UPSTREAM_MANIFEST_SHA256}, "campaign provenance mismatch")

    manifest_points = {
        (point["vocab_size"], point["num_trajectories"])
        for point in manifest["points"]
    }
    full_grid = {(vocab, trajectories) for vocab in GRID_VALUES for trajectories in GRID_VALUES}
    counter.require(manifest_points == full_grid - {(64, 64)}, "campaign points do not exactly fill the non-canary grid")
    counter.require(len({job["job_id"] for job in manifest["jobs"]}) == 24, "duplicate Job ID")
    counter.require(len({job["job_url"] for job in manifest["jobs"]}) == 24, "duplicate Job URL")

    canary_receipt = load_json(args.canary_receipt)
    counter.require(canary_receipt.get("job", {}).get("id") == CANARY_JOB["job_id"], "canary receipt Job ID mismatch")
    counter.require(canary_receipt.get("eligible_for_paper_style_aggregate") is True, "canary receipt excludes paper aggregate")
    counter.require(sha256(args.canary_readback / "remote_status.json") == canary_receipt["artifacts"]["sha256"]["remote_status.json"], "canary status digest mismatch")

    experiment = load_k1_experiment_config(args.config)
    sources = build_sources(manifest, args.grid_readback, args.canary_readback)
    counter.require(len(sources) == 25, "source count is not 25")
    counter.require(
        {(source.vocab_size, source.num_trajectories) for source in sources}
        == full_grid,
        "sources do not exactly cover the 5x5 grid",
    )
    counter.require(len({source.job_id for source in sources}) == 25, "source Job IDs are not unique")

    verified: list[VerifiedPoint] = []
    for source in sorted(sources, key=lambda item: (item.vocab_size, item.num_trajectories)):
        expected_config = experiment.confirmatory_run(
            vocab_size=source.vocab_size,
            num_trajectories=source.num_trajectories,
            device="cuda",
        ).to_dict()
        verified.append(
            verify_point(
                source,
                expected_config=expected_config,
                counter=counter,
            )
        )

    rows = [item.row for item in verified]
    receipts = [item.receipt for item in verified]
    fit = nonlinear_fit(rows)
    trends = monotonicity(rows)
    total_wrapper_seconds = float(sum(row["wrapper_elapsed_seconds"] for row in rows))
    total_training_seconds = float(
        sum(row["training_and_final_probe_seconds"] for row in rows)
    )
    total_estimated_cost = float(
        sum(row["estimated_cost_usd_at_0_80_per_hour"] for row in rows)
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "k1_grid25.csv"
    report_path = output_dir / "k1_grid25_report.json"
    markdown_path = output_dir / "k1_grid25_report.md"
    jobs_path = output_dir / "k1_jobs.json"
    source_artifacts_path = output_dir / "k1_source_artifacts.json"
    scaling_plot_path = output_dir / "k1_scaling_law.png"
    heatmap_plot_path = output_dir / "k1_peak_final_heatmaps.png"
    bundle_path = output_dir / "k1_grid25_public_bundle.zip"
    manifest_path = output_dir / "artifacts.json"

    jobs_payload = {
        "schema_version": 1,
        "paper_openreview_id": "ij3UfXzgYp",
        "claim_id": "K1",
        "hardware": "NVIDIA L4 (l4x1)",
        "automatic_retry": False,
        "jobs": [
            {
                "vocab_size": row["vocab_size"],
                "num_trajectories": row["num_trajectories"],
                "job_id": row["job_id"],
                "job_url": row["job_url"],
            }
            for row in rows
        ],
    }
    source_artifacts_payload = {
        "schema_version": 1,
        "harness_commit": HARNESS_COMMIT,
        "config_sha256": CONFIG_SHA256,
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_manifest_sha256": UPSTREAM_MANIFEST_SHA256,
        "points": receipts,
    }
    report = {
        "schema_version": 1,
        "generated_at": manifest["terminal_observed_at"],
        "paper": {
            "title": "From Kepler to Newton: Inductive Biases Guide Learned World Models in Transformers",
            "openreview_id": "ij3UfXzgYp",
            "arxiv_id": "2602.06923v1",
            "claim_id": "K1",
            "figure": "Figure 3b left",
        },
        "scope": {
            "grid_points": 25,
            "grid_values": list(GRID_VALUES),
            "seed": 1,
            "paper_style_endpoint": "max stepwise embedding-coordinate in-sample R2",
            "paper_style_figure3_scaling_reproduction_complete": True,
            "broader_preregistered_k1_verdict_satisfied": False,
            "broader_verdict_missing_or_unsatisfied": [
                "continuous-coordinate control was not run",
                "final held-out vocabulary trend is expected in only 13/20 adjacent comparisons",
            ],
            "checkpoint_alignment_note": (
                "The final held-out probe is checkpoint-misaligned with the paper's "
                "best-over-training in-sample endpoint. This is an interpretation "
                "limitation, not an originally preregistered requirement."
            ),
        },
        "verification": {
            "checks_passed": counter.passed,
            "checks_failed": 0,
            "all_25_jobs_unique": True,
            "all_25_wrappers_completed": True,
            "all_downloaded_artifact_hashes_match": True,
            "all_effective_configs_exactly_canonical": True,
            "all_metric_arrays_finite_length_20001": True,
            "all_learning_rate_transitions_exact": True,
            "all_checkpoints_load_weights_only": True,
            "all_checkpoint_embeddings_match_standalone_arrays": True,
            "all_final_heldout_probes_recomputed": True,
        },
        "provenance": {
            "harness_commit": HARNESS_COMMIT,
            "harness_bundle_sha256": HARNESS_BUNDLE_SHA256,
            "config_sha256": CONFIG_SHA256,
            "upstream_commit": UPSTREAM_COMMIT,
            "upstream_manifest_sha256": UPSTREAM_MANIFEST_SHA256,
            "paper_pdf_sha256": sha256(
                PROJECT_ROOT / ".cache/papers/2602.06923v1.pdf"
            ),
            "released_notebook_sha256": sha256(
                PROJECT_ROOT
                / ".cache/upstream/newton-kepler/fig3b_1d_sine_wave_scaling_law.ipynb"
            ),
            "analysis_script_sha256": sha256(Path(__file__)),
            "analysis_pyproject_sha256": sha256(PROJECT_ROOT / "pyproject.toml"),
            "analysis_uv_lock_sha256": sha256(PROJECT_ROOT / "uv.lock"),
            "analysis_environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "matplotlib": matplotlib.__version__,
                "scikit_learn": sklearn.__version__,
                "torch": torch.__version__,
            },
        },
        "compute": {
            "hardware": "NVIDIA L4 (l4x1)",
            "price_usd_per_hour_used_for_estimate": 0.8,
            "total_wrapper_elapsed_seconds": total_wrapper_seconds,
            "total_training_and_final_probe_seconds": total_training_seconds,
            "estimated_total_cost_usd_at_0_80_per_hour": total_estimated_cost,
            "estimate_is_billing_statement": False,
            "automatic_retry": False,
        },
        "paper_style_scaling_fit": fit,
        "monotonicity": trends,
        "final_diagnostic_summary": {
            "peak_r2_range": [
                min(row["peak_upstream_in_sample_r2"] for row in rows),
                max(row["peak_upstream_in_sample_r2"] for row in rows),
            ],
            "final_upstream_in_sample_r2_range": [
                min(row["final_upstream_in_sample_r2"] for row in rows),
                max(row["final_upstream_in_sample_r2"] for row in rows),
            ],
            "final_heldout_interleaved_5fold_r2_range": [
                min(row["final_heldout_interleaved_5fold_r2"] for row in rows),
                max(row["final_heldout_interleaved_5fold_r2"] for row in rows),
            ],
            "points_final_heldout_below_peak_paper_metric": sum(
                row["final_heldout_interleaved_5fold_r2"]
                < row["peak_upstream_in_sample_r2"]
                for row in rows
            ),
        },
        "interpretation_boundary": (
            "The sealed grid directly reproduces Figure 3b's peak in-sample scaling "
            "endpoint. The broader preregistered K1 claim remains inconclusive: the "
            "continuous-coordinate control was not run, and the final held-out probe "
            "shows the expected vocabulary direction in only 13/20 comparisons. Its "
            "final-checkpoint timing is also not aligned with the paper's best-over-"
            "training endpoint, which limits comparison but was not an originally "
            "preregistered requirement."
        ),
    }

    save_csv(csv_path, rows)
    write_json(jobs_path, jobs_payload)
    write_json(source_artifacts_path, source_artifacts_payload)
    write_json(report_path, report)
    markdown_path.write_text(markdown_report(report), encoding="utf-8")
    make_scaling_plot(scaling_plot_path, rows, fit)
    make_heatmap_plot(heatmap_plot_path, rows)

    analysis_support_files = {
        Path(__file__),
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "uv.lock",
    }
    bundle_members = [
        csv_path,
        report_path,
        markdown_path,
        jobs_path,
        source_artifacts_path,
        scaling_plot_path,
        heatmap_plot_path,
        *sorted(analysis_support_files, key=lambda path: path.name),
    ]
    zip_timestamp = (2026, 7, 18, 13, 2, 38)
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in bundle_members:
            info = zipfile.ZipInfo(path.name, date_time=zip_timestamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())

    public_artifacts = [
        path for path in bundle_members if path not in analysis_support_files
    ] + [bundle_path]
    artifact_manifest = {
        "schema_version": 1,
        "description": "Public K1 Figure 3b 25-point aggregate bundle",
        "files": [public_file_entry(path) for path in public_artifacts],
        "source_point_count": 25,
        "verification_checks_passed": counter.passed,
        "verification_checks_failed": 0,
    }
    write_json(manifest_path, artifact_manifest)

    args.reference_report.parent.mkdir(parents=True, exist_ok=True)
    args.reference_report.write_bytes(report_path.read_bytes())

    print(
        json.dumps(
            {
                "status": "verified",
                "points": len(rows),
                "checks_passed": counter.passed,
                "fit": {
                    "A_training_tokens": fit["A_training_tokens"],
                    "alpha_D": fit["alpha_D"],
                    "alpha_V": fit["alpha_V"],
                    "r2": fit["fit_r2_original_1_minus_r2_space"],
                    "paper_fixed_law_r2": fit[
                        "paper_reported_fixed_law_fit_r2_on_reproduction_grid"
                    ],
                },
                "monotonicity": trends,
                "estimated_cost_usd": total_estimated_cost,
                "output_dir": str(output_dir.relative_to(PROJECT_ROOT)),
                "report": str(args.reference_report.relative_to(PROJECT_ROOT)),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
