from __future__ import annotations

import hashlib
import io
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from kepler_newton_repro.k2 import (
    CANONICAL_K2_CONFIG_SHA256,
    CANONICAL_UPSTREAM_MANIFEST_SHA256,
    generate_position_trajectories,
    load_k2_experiment_config,
    sample_orbital_parameters,
)
from kepler_newton_repro.k2_runner import (
    CANONICAL_PROJECT_ROOT,
    _git_provenance,
    create_k2_model,
    generate_k2_predictions,
    load_verified_k2_sources,
)

EXPECTED_EVIDENCE_MEMBERS = {
    "orbital_parameters",
    "trajectory_ids",
    "train_ids",
    "held_out_ids",
    "released_random500_indices",
    "train_trajectories",
    "held_out_trajectories",
    "train_generated",
    "held_out_generated",
    "train_per_step_error",
    "held_out_per_step_error",
    "train_per_trajectory_error",
    "held_out_per_trajectory_error",
    "released_random500_per_trajectory_error",
    "train_per_trajectory_r2_x",
    "train_per_trajectory_r2_y",
    "held_out_per_trajectory_r2_x",
    "held_out_per_trajectory_r2_y",
    "train_losses",
    "test_losses",
    "learning_rates",
    "final_test_batch_indices",
}
EXPECTED_OUTPUT_ENTRIES = {
    "artifacts.json",
    "checkpoint.pt",
    "config.json",
    "diagnostic.png",
    "evidence.npz",
    "summary.json",
}
EXPECTED_HARNESS_FILES = {
    "configs/k2_noise.json",
    "references/upstream.json",
    "scripts/run_k2.py",
    "scripts/verify_k2_run.py",
    "src/kepler_newton_repro/k2.py",
    "src/kepler_newton_repro/k2_runner.py",
    "src/kepler_newton_repro/k2_verify.py",
    "src/kepler_newton_repro/upstream.py",
}


@dataclass(frozen=True)
class K2VerificationReport:
    passed: bool
    checks_passed: int
    checks_failed: int
    failures: tuple[str, ...]


class _Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def require(self, condition: bool, message: str) -> None:
        if condition:
            self.passed += 1
        else:
            self.failures.append(message)


def _read_regular_bytes(path: Path, label: str) -> bytes:
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} is not a regular non-symlink file")
    no_follow = getattr(os, "O_NOFOLLOW", 0)

    def opener(raw_path: str, flags: int) -> int:
        return os.open(raw_path, flags | no_follow)

    with open(path, "rb", opener=opener) as handle:
        opened = os.fstat(handle.fileno())
        content = handle.read()
    after = path.lstat()
    identities = {
        (before.st_dev, before.st_ino),
        (opened.st_dev, opened.st_ino),
        (after.st_dev, after.st_ino),
    }
    if len(identities) != 1 or not stat.S_ISREG(opened.st_mode):
        raise ValueError(f"{label} changed while it was being read")
    return content


def _sha256(path: Path) -> str:
    return hashlib.sha256(_read_regular_bytes(path, str(path))).hexdigest()


def _array_hash(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes(order="C")).hexdigest()


def _state_hash(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _independent_metrics(
    generated: np.ndarray,
    truth: np.ndarray,
    *,
    conditioning_points: int,
) -> dict[str, object]:
    generated_suffix = np.asarray(generated, dtype=np.float64)[:, conditioning_points:]
    truth_suffix = np.asarray(truth, dtype=np.float64)[:, conditioning_points:]
    per_step = np.linalg.norm(generated_suffix - truth_suffix, axis=2)
    per_trajectory = per_step.mean(axis=1)

    def per_trajectory_r2(coordinate: int) -> np.ndarray:
        true_values = truth_suffix[:, :, coordinate]
        predicted_values = generated_suffix[:, :, coordinate]
        centered = true_values - true_values.mean(axis=1, keepdims=True)
        denominator = np.square(centered).sum(axis=1)
        residual = np.square(true_values - predicted_values).sum(axis=1)
        return 1.0 - residual / denominator

    per_r2_x = per_trajectory_r2(0)
    per_r2_y = per_trajectory_r2(1)
    flattened_truth = truth_suffix.reshape(-1, 2)
    flattened_generated = generated_suffix.reshape(-1, 2)

    def global_r2(coordinate: int) -> float:
        true_values = flattened_truth[:, coordinate]
        predicted_values = flattened_generated[:, coordinate]
        denominator = np.square(true_values - true_values.mean()).sum()
        residual = np.square(true_values - predicted_values).sum()
        return float(1.0 - residual / denominator)

    quantiles = np.quantile(per_trajectory, [0.05, 0.25, 0.75, 0.95])
    return {
        "per_step_position_error": per_step,
        "per_trajectory_mean_position_error": per_trajectory,
        "per_trajectory_r2_x": per_r2_x,
        "per_trajectory_r2_y": per_r2_y,
        "per_trajectory_r2_x_finite_count": int(np.isfinite(per_r2_x).sum()),
        "per_trajectory_r2_y_finite_count": int(np.isfinite(per_r2_y).sum()),
        "per_trajectory_r2_x_nan_count": int(np.isnan(per_r2_x).sum()),
        "per_trajectory_r2_y_nan_count": int(np.isnan(per_r2_y).sum()),
        "mean_per_trajectory_r2_x_finite": float(per_r2_x.mean()),
        "mean_per_trajectory_r2_y_finite": float(per_r2_y.mean()),
        "mean_position_error": float(per_trajectory.mean()),
        "median_position_error": float(np.median(per_trajectory)),
        "position_error_quantiles": {
            "q05": float(quantiles[0]),
            "q25": float(quantiles[1]),
            "q75": float(quantiles[2]),
            "q95": float(quantiles[3]),
        },
        "r2_x": global_r2(0),
        "r2_y": global_r2(1),
        "generated_points": int(per_step.shape[1]),
    }


def _as_float(value: object, label: str) -> float:
    if type(value) is not float:
        raise TypeError(f"{label} must be an exact JSON float")
    return value


def _check_metric_endpoint(
    checks: _Checks,
    *,
    label: str,
    endpoint: dict[str, object],
    recomputed: dict[str, object],
) -> None:
    exact_keys = (
        "per_trajectory_r2_x_finite_count",
        "per_trajectory_r2_y_finite_count",
        "per_trajectory_r2_x_nan_count",
        "per_trajectory_r2_y_nan_count",
        "generated_points",
    )
    float_keys = (
        "mean_per_trajectory_r2_x_finite",
        "mean_per_trajectory_r2_y_finite",
        "mean_position_error",
        "median_position_error",
        "r2_x",
        "r2_y",
    )
    for key in exact_keys:
        if type(endpoint[key]) is not int:
            raise TypeError(f"{label} {key} must be an exact JSON integer")
        checks.require(endpoint[key] == recomputed[key], f"{label} {key} mismatch")
    for key in float_keys:
        checks.require(
            bool(
                np.isclose(
                    _as_float(endpoint[key], f"{label} {key}"),
                    _as_float(recomputed[key], f"recomputed {label} {key}"),
                    rtol=1e-12,
                    atol=1e-12,
                )
            ),
            f"{label} {key} mismatch",
        )
    endpoint_quantiles = endpoint["position_error_quantiles"]
    recomputed_quantiles = recomputed["position_error_quantiles"]
    if not isinstance(endpoint_quantiles, dict) or not isinstance(
        recomputed_quantiles, dict
    ):
        raise TypeError(f"{label} quantile metadata is malformed")
    for key in ("q05", "q25", "q75", "q95"):
        checks.require(
            bool(
                np.isclose(
                    _as_float(endpoint_quantiles[key], f"{label} {key}"),
                    _as_float(recomputed_quantiles[key], f"recomputed {label} {key}"),
                    rtol=1e-12,
                    atol=1e-12,
                )
            ),
            f"{label} position-error {key} mismatch",
        )


def verify_k2_run(
    output_dir: Path,
    *,
    project_root: Path = CANONICAL_PROJECT_ROOT,
    upstream_root: Path | None = None,
    manifest_path: Path | None = None,
) -> K2VerificationReport:
    """Independently verify one completed K2 artifact directory."""
    supplied_output_dir = output_dir
    output_dir = Path(os.path.abspath(output_dir))
    project_root = project_root.resolve()
    upstream_root = (
        upstream_root or project_root / ".cache" / "upstream" / "newton-kepler"
    ).resolve()
    manifest_path = Path(
        os.path.abspath(manifest_path or project_root / "references" / "upstream.json")
    )
    checks = _Checks()
    try:
        if (
            ".partial-" in supplied_output_dir.name
            or supplied_output_dir.name.startswith(".")
        ):
            raise ValueError("runner partial-directory identities are not verifiable")
        directory_stat = output_dir.lstat()
        if stat.S_ISLNK(directory_stat.st_mode) or not stat.S_ISDIR(
            directory_stat.st_mode
        ):
            raise ValueError("K2 output must be a regular non-symlink directory")
        actual_entries = {path.name for path in output_dir.iterdir()}
        if "failure.json" in actual_entries or ".k2-incomplete" in actual_entries:
            raise ValueError(
                "failed/partial K2 artifact directory is not verifiable as success"
            )
        if actual_entries != EXPECTED_OUTPUT_ENTRIES:
            raise ValueError("output directory entries are incomplete or unexpected")
        summary_bytes = _read_regular_bytes(output_dir / "summary.json", "summary.json")
        manifest_bytes = _read_regular_bytes(
            output_dir / "artifacts.json", "artifacts.json"
        )
        summary = json.loads(summary_bytes.decode("utf-8"))
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        config_bytes = _read_regular_bytes(output_dir / "config.json", "config.json")

        expected_summary_keys = {
            "schema_version",
            "claim_id",
            "run_kind",
            "supports_claim_verdict",
            "eligible_for_confirmatory_aggregate",
            "created_at_utc",
            "config",
            "metrics",
            "data_manifest",
            "model_state",
            "learning_rate_trace",
            "timing_seconds",
            "environment",
            "provenance",
            "artifacts",
            "trackio_enabled",
        }
        if set(summary) != expected_summary_keys:
            raise ValueError("summary schema keys are incomplete or unexpected")
        if type(summary["schema_version"]) is not int or summary["schema_version"] != 1:
            raise ValueError("summary schema_version is not exact integer 1")
        if set(manifest) != {"schema_version", "files"}:
            raise ValueError(
                "artifact manifest schema keys are incomplete or unexpected"
            )
        if (
            type(manifest["schema_version"]) is not int
            or manifest["schema_version"] != 1
        ):
            raise ValueError("artifact manifest schema_version is not exact integer 1")
        expected_summary_artifacts = {
            "config": "config.json",
            "checkpoint": "checkpoint.pt",
            "evidence": "evidence.npz",
            "diagnostic": "diagnostic.png",
        }
        if summary["artifacts"] != expected_summary_artifacts:
            raise ValueError("summary artifact paths are not the exact fixed map")
        if type(summary["created_at_utc"]) is not str or not summary["created_at_utc"]:
            raise ValueError("summary created_at_utc must be a non-empty JSON string")
        if type(summary["trackio_enabled"]) is not bool:
            raise ValueError("summary trackio_enabled must be an exact JSON boolean")

        timing = summary["timing_seconds"]
        expected_timing_keys = {"data_generation", "training", "evaluation", "total"}
        if type(timing) is not dict or set(timing) != expected_timing_keys:
            raise ValueError(
                "summary timing_seconds schema is incomplete or unexpected"
            )
        for name, value in timing.items():
            if type(value) is not float or not np.isfinite(value) or value < 0.0:
                raise ValueError(
                    f"summary timing_seconds.{name} must be a finite nonnegative JSON float"
                )

        environment = summary["environment"]
        expected_environment_keys = {
            "platform",
            "python",
            "torch",
            "numpy",
            "scipy",
            "matplotlib",
            "scikit_learn",
            "trackio",
            "device",
            "device_name",
            "torch_cuda",
            "cudnn",
            "deterministic_algorithms_enabled",
            "cudnn_deterministic",
            "cudnn_benchmark",
            "peak_rss_bytes",
        }
        if (
            type(environment) is not dict
            or set(environment) != expected_environment_keys
        ):
            raise ValueError("summary environment schema is incomplete or unexpected")
        for name in (
            "platform",
            "python",
            "torch",
            "numpy",
            "scipy",
            "matplotlib",
            "device",
            "device_name",
        ):
            if type(environment[name]) is not str:
                raise ValueError(f"summary environment.{name} must be a JSON string")
        for name in ("scikit_learn", "trackio", "torch_cuda"):
            if environment[name] is not None and type(environment[name]) is not str:
                raise ValueError(
                    f"summary environment.{name} must be a JSON string or null"
                )
        if environment["cudnn"] is not None and type(environment["cudnn"]) is not int:
            raise ValueError("summary environment.cudnn must be a JSON integer or null")
        for name in (
            "deterministic_algorithms_enabled",
            "cudnn_deterministic",
            "cudnn_benchmark",
        ):
            if type(environment[name]) is not bool:
                raise ValueError(f"summary environment.{name} must be a JSON boolean")
        if (
            type(environment["peak_rss_bytes"]) is not int
            or environment["peak_rss_bytes"] < 0
        ):
            raise ValueError(
                "summary environment.peak_rss_bytes must be a nonnegative JSON integer"
            )

        checks.require(summary.get("claim_id") == "K2", "summary claim_id is not K2")
        checks.require(
            summary.get("supports_claim_verdict") is False,
            "individual run claims verdict support",
        )
        config_hash = hashlib.sha256(config_bytes).hexdigest()
        checks.require(
            config_hash == CANONICAL_K2_CONFIG_SHA256,
            "config artifact is not the sealed canonical K2 config",
        )
        checks.require(
            config_hash == summary["provenance"]["source_config_sha256"],
            "config artifact hash differs from summary provenance",
        )
        experiment = load_k2_experiment_config(
            project_root / "configs" / "k2_noise.json"
        )
        run_kind = summary.get("run_kind")
        if run_kind == "smoke":
            expected_config = experiment.smoke_run()
        elif run_kind == "confirmatory":
            expected_config = experiment.confirmatory_run(
                noise_scale=summary["config"]["noise_scale"],
                device="cuda",
            )
        else:
            raise ValueError(f"unknown K2 run_kind {run_kind!r}")
        expected_config_dict = expected_config.to_dict()
        actual_config_serialized = json.dumps(
            summary.get("config"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        expected_config_serialized = json.dumps(
            expected_config_dict,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        checks.require(
            actual_config_serialized == expected_config_serialized,
            "summary config is not the exact sealed run configuration",
        )
        checks.require(
            environment["device"] == expected_config.device,
            "summary environment device differs from the sealed run configuration",
        )
        checks.require(
            summary.get("eligible_for_confirmatory_aggregate")
            is expected_config.eligible_for_confirmatory_aggregate,
            "summary confirmatory eligibility does not match the sealed run kind",
        )
        if expected_config.eligible_for_confirmatory_aggregate:
            checks.require(
                expected_config.device == "cuda",
                "aggregate-eligible run did not use CUDA",
            )
            checks.require(
                summary["provenance"]["git"]["dirty"] is False,
                "aggregate-eligible run reports a dirty harness",
            )

        raw_config = json.loads(config_bytes.decode("utf-8"))
        source_provenance = raw_config["source_provenance"]
        summary_provenance = summary["provenance"]
        expected_provenance_keys = {
            "source_commit",
            "source_config_sha256",
            "upstream_manifest_sha256",
            "harness_files_sha256",
            "pinned_source_sha256",
            "process_argv",
            "git",
        }
        if set(summary_provenance) != expected_provenance_keys:
            raise ValueError("summary provenance keys are incomplete or unexpected")
        if set(summary_provenance["git"]) != {"commit", "dirty", "status"}:
            raise ValueError("summary Git provenance keys are incomplete or unexpected")
        summary_git = summary_provenance["git"]
        if type(summary_git["commit"]) is not str:
            raise ValueError("summary Git commit must be a JSON string")
        if type(summary_git["dirty"]) is not bool:
            raise ValueError("summary Git dirty must be an exact JSON boolean")
        if type(summary_git["status"]) is not list or not all(
            type(entry) is str for entry in summary_git["status"]
        ):
            raise ValueError("summary Git status must be a JSON string array")
        if type(summary_provenance["process_argv"]) is not list or not all(
            type(argument) is str for argument in summary_provenance["process_argv"]
        ):
            raise ValueError("summary process_argv must be a JSON string array")
        current_git = _git_provenance(project_root)
        checks.require(
            current_git == summary_provenance["git"],
            "current Git commit/status differs from the producing harness",
        )
        if expected_config.eligible_for_confirmatory_aggregate:
            checks.require(
                current_git["dirty"] is False,
                "current aggregate-verification harness is dirty",
            )
        checks.require(
            summary_provenance["source_commit"] == source_provenance["upstream_commit"],
            "upstream commit differs from the sealed config",
        )
        checks.require(
            summary_provenance["upstream_manifest_sha256"]
            == CANONICAL_UPSTREAM_MANIFEST_SHA256,
            "upstream manifest digest differs from the sealed config",
        )
        expected_source_hashes = {
            name: source_provenance["files_sha256"][name]
            for name in ("model_cv.py", "generate_kepler_cv.py", "kepler_cv.py")
        }
        checks.require(
            summary_provenance["pinned_source_sha256"] == expected_source_hashes,
            "pinned source digests differ from the sealed config",
        )
        harness_hashes = summary_provenance["harness_files_sha256"]
        if set(harness_hashes) != EXPECTED_HARNESS_FILES:
            raise ValueError("harness provenance file set is incomplete or unexpected")
        checks.require(
            project_root == CANONICAL_PROJECT_ROOT,
            "verification project root is not the executing canonical harness",
        )
        for relative_path in sorted(EXPECTED_HARNESS_FILES):
            expected_hash = harness_hashes[relative_path]
            if type(expected_hash) is not str or len(expected_hash) != 64:
                raise ValueError(f"invalid harness digest for {relative_path}")
            current_path = project_root / relative_path
            checks.require(
                _sha256(current_path) == expected_hash,
                f"current harness bytes differ for {relative_path}",
            )

        declared_files: dict[str, dict[str, Any]] = manifest["files"]
        required = {
            "summary.json",
            "evidence.npz",
            "checkpoint.pt",
            "diagnostic.png",
            "config.json",
        }
        if set(declared_files) != required:
            raise ValueError("artifact manifest file set is incomplete or unexpected")
        artifact_bytes: dict[str, bytes] = {}
        for name in sorted(required):
            metadata = declared_files[name]
            if set(metadata) != {"sha256", "bytes"}:
                raise ValueError(f"artifact metadata schema mismatch for {name}")
            if type(metadata["bytes"]) is not int or metadata["bytes"] < 0:
                raise ValueError(
                    f"artifact byte count is not an exact integer for {name}"
                )
            if type(metadata["sha256"]) is not str or len(metadata["sha256"]) != 64:
                raise ValueError(f"artifact digest is invalid for {name}")
            if name == "summary.json":
                content = summary_bytes
            elif name == "config.json":
                content = config_bytes
            else:
                content = _read_regular_bytes(output_dir / name, name)
            artifact_bytes[name] = content
            checks.require(
                len(content) == metadata["bytes"],
                f"artifact size mismatch for {name}",
            )
            checks.require(
                hashlib.sha256(content).hexdigest() == metadata["sha256"],
                f"artifact hash mismatch for {name}",
            )

        with np.load(
            io.BytesIO(artifact_bytes["evidence.npz"]), allow_pickle=False
        ) as archive:
            evidence = {name: archive[name] for name in archive.files}
        if set(evidence) != EXPECTED_EVIDENCE_MEMBERS:
            raise ValueError("evidence member set is incomplete or unexpected")
        checks.require(
            all(array.dtype != object for array in evidence.values()),
            "evidence contains an object-dtype array",
        )
        checks.require(
            all(np.isfinite(array).all() for array in evidence.values()),
            "evidence contains a nonfinite value",
        )
        training_count = int(summary["config"]["training_trajectories"])
        held_out_count = int(summary["config"]["held_out_trajectories"])
        trajectory_points = int(summary["config"]["num_points_per_trajectory"])
        generated_points = int(summary["config"]["generated_points"])
        n_steps = int(summary["config"]["n_steps"])
        batch_size = int(summary["config"]["batch_size"])
        total_count = training_count + held_out_count
        expected_shapes = {
            "orbital_parameters": (total_count, 3),
            "trajectory_ids": (total_count,),
            "train_ids": (training_count,),
            "held_out_ids": (held_out_count,),
            "released_random500_indices": (500,),
            "train_trajectories": (training_count, trajectory_points, 2),
            "held_out_trajectories": (held_out_count, trajectory_points, 2),
            "train_generated": (training_count, trajectory_points, 2),
            "held_out_generated": (held_out_count, trajectory_points, 2),
            "train_per_step_error": (training_count, generated_points),
            "held_out_per_step_error": (held_out_count, generated_points),
            "train_per_trajectory_error": (training_count,),
            "held_out_per_trajectory_error": (held_out_count,),
            "released_random500_per_trajectory_error": (500,),
            "train_per_trajectory_r2_x": (training_count,),
            "train_per_trajectory_r2_y": (training_count,),
            "held_out_per_trajectory_r2_x": (held_out_count,),
            "held_out_per_trajectory_r2_y": (held_out_count,),
            "train_losses": (n_steps,),
            "test_losses": (n_steps,),
            "learning_rates": (n_steps,),
            "final_test_batch_indices": (batch_size,),
        }
        for name, expected_shape in expected_shapes.items():
            checks.require(
                evidence[name].shape == expected_shape,
                f"evidence shape mismatch for {name}",
            )
        expected_dtypes = {
            "orbital_parameters": "float64",
            "trajectory_ids": "int64",
            "train_ids": "int64",
            "held_out_ids": "int64",
            "released_random500_indices": "int64",
            "train_trajectories": "float64",
            "held_out_trajectories": "float64",
            "train_generated": "float32",
            "held_out_generated": "float32",
            "train_per_step_error": "float64",
            "held_out_per_step_error": "float64",
            "train_per_trajectory_error": "float64",
            "held_out_per_trajectory_error": "float64",
            "released_random500_per_trajectory_error": "float64",
            "train_per_trajectory_r2_x": "float64",
            "train_per_trajectory_r2_y": "float64",
            "held_out_per_trajectory_r2_x": "float64",
            "held_out_per_trajectory_r2_y": "float64",
            "train_losses": "float64",
            "test_losses": "float64",
            "learning_rates": "float64",
            "final_test_batch_indices": "int64",
        }
        for name, expected_dtype in expected_dtypes.items():
            checks.require(
                str(evidence[name].dtype) == expected_dtype,
                f"evidence dtype mismatch for {name}",
            )
        held_out_label = f"held_out_full{held_out_count}"
        expected_metric_keys = {
            "train_full",
            held_out_label,
            "held_out_released_random500_with_replacement",
            "released_random500_evaluation_seed",
            "next_state_test_mse_final",
        }
        if set(summary["metrics"]) != expected_metric_keys:
            raise ValueError("summary metrics keys are incomplete or unexpected")
        if type(summary["metrics"]["released_random500_evaluation_seed"]) is not int:
            raise ValueError(
                "released-random500 evaluation seed must be an exact JSON integer"
            )
        _as_float(
            summary["metrics"]["next_state_test_mse_final"],
            "final next-state test MSE",
        )
        endpoint_keys = {
            "per_trajectory_r2_x_finite_count",
            "per_trajectory_r2_y_finite_count",
            "per_trajectory_r2_x_nan_count",
            "per_trajectory_r2_y_nan_count",
            "mean_per_trajectory_r2_x_finite",
            "mean_per_trajectory_r2_y_finite",
            "mean_position_error",
            "median_position_error",
            "position_error_quantiles",
            "r2_x",
            "r2_y",
            "generated_points",
        }
        for endpoint_name in (
            "train_full",
            held_out_label,
            "held_out_released_random500_with_replacement",
        ):
            endpoint_value = summary["metrics"][endpoint_name]
            if set(endpoint_value) != endpoint_keys:
                raise ValueError(f"metric endpoint schema mismatch for {endpoint_name}")
            if set(endpoint_value["position_error_quantiles"]) != {
                "q05",
                "q25",
                "q75",
                "q95",
            }:
                raise ValueError(f"metric quantile schema mismatch for {endpoint_name}")

        truth = np.asarray(evidence["held_out_trajectories"], dtype=np.float64)
        generated = np.asarray(evidence["held_out_generated"], dtype=np.float64)
        conditioning = int(summary["config"]["conditioning_points"])
        held_out_metrics = _independent_metrics(
            generated,
            truth,
            conditioning_points=conditioning,
        )
        held_out_array_checks = {
            "per_step_position_error": "held_out_per_step_error",
            "per_trajectory_mean_position_error": "held_out_per_trajectory_error",
            "per_trajectory_r2_x": "held_out_per_trajectory_r2_x",
            "per_trajectory_r2_y": "held_out_per_trajectory_r2_y",
        }
        for metric_name, evidence_name in held_out_array_checks.items():
            checks.require(
                np.allclose(
                    np.asarray(held_out_metrics[metric_name]),
                    evidence[evidence_name],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                f"saved held-out {metric_name} does not recompute",
            )
        endpoint = summary["metrics"][f"held_out_full{held_out_count}"]
        _check_metric_endpoint(
            checks,
            label="held-out full endpoint",
            endpoint=endpoint,
            recomputed=held_out_metrics,
        )

        random_indices = evidence["released_random500_indices"]
        expected_random_indices = np.random.default_rng(8497).integers(
            0, held_out_count, size=500, dtype=np.int64
        )
        checks.require(
            np.array_equal(random_indices, expected_random_indices),
            "released-random500 indices do not match seed 8497 semantics",
        )
        checks.require(
            summary["metrics"]["released_random500_evaluation_seed"] == 8497,
            "released-random500 evaluation seed is not 8497",
        )
        random_metrics = _independent_metrics(
            generated[random_indices],
            truth[random_indices],
            conditioning_points=conditioning,
        )
        random_errors = np.asarray(random_metrics["per_trajectory_mean_position_error"])
        checks.require(
            np.allclose(
                random_errors,
                evidence["released_random500_per_trajectory_error"],
                rtol=1e-12,
                atol=1e-12,
            ),
            "released-random500 trajectory errors do not recompute",
        )
        random_endpoint = summary["metrics"][
            "held_out_released_random500_with_replacement"
        ]
        _check_metric_endpoint(
            checks,
            label="released-random500 endpoint",
            endpoint=random_endpoint,
            recomputed=random_metrics,
        )

        train_metrics = _independent_metrics(
            evidence["train_generated"],
            evidence["train_trajectories"],
            conditioning_points=conditioning,
        )
        train_array_checks = {
            "per_step_position_error": "train_per_step_error",
            "per_trajectory_mean_position_error": "train_per_trajectory_error",
            "per_trajectory_r2_x": "train_per_trajectory_r2_x",
            "per_trajectory_r2_y": "train_per_trajectory_r2_y",
        }
        for metric_name, evidence_name in train_array_checks.items():
            checks.require(
                np.allclose(
                    np.asarray(train_metrics[metric_name]),
                    evidence[evidence_name],
                    rtol=1e-12,
                    atol=1e-12,
                ),
                f"saved train {metric_name} does not recompute",
            )
        _check_metric_endpoint(
            checks,
            label="train full endpoint",
            endpoint=summary["metrics"]["train_full"],
            recomputed=train_metrics,
        )

        data_manifest = summary["data_manifest"]
        expected_data_manifest_keys = {
            "orbital_parameters",
            "all_trajectories",
            "train_ids",
            "held_out_ids",
            "final_test_batch_indices",
            "split_rule",
        }
        if set(data_manifest) != expected_data_manifest_keys:
            raise ValueError("data manifest keys are incomplete or unexpected")
        expected_split_rule = (
            f"train=[0,{training_count}); "
            f"held_out=[{training_count},{training_count + held_out_count})"
        )
        if data_manifest["split_rule"] != expected_split_rule:
            raise ValueError("data manifest split rule is not canonical")
        expected_trajectory_ids = np.arange(
            training_count + held_out_count, dtype=np.int64
        )
        expected_parameters = sample_orbital_parameters(
            training_count + held_out_count,
            seed=int(summary["config"]["seed"]),
        )
        checks.require(
            np.array_equal(evidence["orbital_parameters"], expected_parameters),
            "orbital parameters do not match the sealed deterministic sampler",
        )
        checks.require(
            np.array_equal(evidence["trajectory_ids"], expected_trajectory_ids),
            "trajectory IDs are not the expected ordered range",
        )
        checks.require(
            np.array_equal(
                evidence["train_ids"], expected_trajectory_ids[:training_count]
            ),
            "training IDs do not match the preregistered prefix split",
        )
        checks.require(
            np.array_equal(
                evidence["held_out_ids"], expected_trajectory_ids[training_count:]
            ),
            "held-out IDs do not match the preregistered suffix split",
        )
        all_trajectories = np.concatenate(
            (evidence["train_trajectories"], evidence["held_out_trajectories"]),
            axis=0,
        )
        arrays = {
            "orbital_parameters": evidence["orbital_parameters"],
            "all_trajectories": all_trajectories,
            "train_ids": evidence["train_ids"],
            "held_out_ids": evidence["held_out_ids"],
            "final_test_batch_indices": evidence["final_test_batch_indices"],
        }
        for name, array in arrays.items():
            metadata = data_manifest[name]
            if set(metadata) != {"sha256", "shape", "dtype", "finite"}:
                raise ValueError(f"data manifest metadata schema mismatch for {name}")
            if metadata["finite"] is not True:
                raise ValueError(
                    f"data manifest finite flag is not exact true for {name}"
                )
            if type(metadata["sha256"]) is not str or len(metadata["sha256"]) != 64:
                raise ValueError(f"data manifest digest is invalid for {name}")
            if not isinstance(metadata["shape"], list) or not all(
                type(dimension) is int for dimension in metadata["shape"]
            ):
                raise ValueError(f"data manifest shape is invalid for {name}")
            if type(metadata["dtype"]) is not str:
                raise ValueError(f"data manifest dtype is invalid for {name}")
            checks.require(
                _array_hash(array) == metadata["sha256"],
                f"data hash mismatch for {name}",
            )
            checks.require(
                list(array.shape) == metadata["shape"],
                f"data shape mismatch for {name}",
            )
            checks.require(
                str(array.dtype) == metadata["dtype"],
                f"data dtype mismatch for {name}",
            )

        learning_rates = evidence["learning_rates"]
        lr_trace = summary["learning_rate_trace"]
        drop_step = int(summary["config"]["lr_drop_step"])
        initial_lr = float(summary["config"]["initial_lr"])
        reduced_lr = initial_lr * float(summary["config"]["lr_multiplier"])
        expected_learning_rates = np.concatenate(
            (
                np.full(drop_step, initial_lr, dtype=np.float64),
                np.full(n_steps - drop_step, reduced_lr, dtype=np.float64),
            )
        )
        checks.require(
            np.array_equal(learning_rates, expected_learning_rates),
            "learning-rate sequence does not match the sealed two-phase schedule",
        )
        expected_lr_trace = {
            "initial_lr": initial_lr,
            "initial_lr_updates": drop_step,
            "reduced_lr": reduced_lr,
            "reduced_lr_updates": n_steps - drop_step,
            "drop_step_zero_indexed": drop_step,
            "total_updates": n_steps,
        }
        checks.require(
            json.dumps(
                lr_trace,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            == json.dumps(
                expected_lr_trace,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ),
            "summary learning-rate trace does not match the sealed schedule",
        )
        checks.require(
            len(evidence["train_losses"]) == n_steps
            and len(evidence["test_losses"]) == n_steps,
            "loss trace length does not match the sealed update count",
        )
        checks.require(
            float(evidence["test_losses"][-1])
            == _as_float(
                summary["metrics"]["next_state_test_mse_final"],
                "final next-state test MSE",
            ),
            "final next-state test MSE differs from the saved loss trace",
        )
        final_test_indices = evidence["final_test_batch_indices"]
        checks.require(
            final_test_indices.shape == (int(summary["config"]["batch_size"]),),
            "final test-batch index shape does not match batch size",
        )
        checks.require(
            bool(
                np.all(
                    (0 <= final_test_indices) & (final_test_indices < held_out_count)
                )
            ),
            "final test-batch indices fall outside the held-out split",
        )

        checkpoint = torch.load(
            io.BytesIO(artifact_bytes["checkpoint.pt"]),
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(checkpoint, dict) or set(checkpoint) != {
            "initial_model",
            "model",
            "config",
            "source_commit",
            "initial_state_sha256",
            "final_state_sha256",
        }:
            raise ValueError("checkpoint schema keys are incomplete or unexpected")
        for state_name in ("initial_model", "model"):
            state = checkpoint[state_name]
            if not isinstance(state, dict) or not state:
                raise ValueError(f"checkpoint {state_name} state is empty or invalid")
            if not all(type(name) is str for name in state):
                raise ValueError(
                    f"checkpoint {state_name} has a non-string tensor name"
                )
            if not all(isinstance(tensor, torch.Tensor) for tensor in state.values()):
                raise ValueError(f"checkpoint {state_name} has a non-tensor value")
            if not all(bool(torch.isfinite(tensor).all()) for tensor in state.values()):
                raise ValueError(f"checkpoint {state_name} contains a nonfinite tensor")
        checks.require(
            checkpoint["source_commit"] == summary_provenance["source_commit"],
            "checkpoint and summary source commits differ",
        )
        checkpoint_config_serialized = json.dumps(
            checkpoint["config"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        checks.require(
            checkpoint_config_serialized == expected_config_serialized,
            "checkpoint config is not the exact sealed run configuration",
        )
        if set(summary["model_state"]) != {"initial_sha256", "final_sha256"}:
            raise ValueError("summary model-state schema is incomplete or unexpected")
        if not all(
            type(summary["model_state"][name]) is str
            and len(summary["model_state"][name]) == 64
            for name in ("initial_sha256", "final_sha256")
        ):
            raise ValueError("summary model-state digest is invalid")
        checks.require(
            _state_hash(checkpoint["initial_model"])
            == checkpoint["initial_state_sha256"]
            == summary["model_state"]["initial_sha256"],
            "initial model-state hash mismatch",
        )
        checks.require(
            _state_hash(checkpoint["model"])
            == summary["model_state"]["final_sha256"]
            == checkpoint["final_state_sha256"],
            "final model-state hash mismatch",
        )
        sources = load_verified_k2_sources(upstream_root, manifest_path)
        regenerated_trajectories = generate_position_trajectories(
            evidence["orbital_parameters"],
            trajectory_fn=sources.generator_module.generate_kepler_trajectory,
            gravitational_parameter=1.0,
            dt=expected_config.dt,
            num_points=expected_config.num_points_per_trajectory,
        )
        saved_trajectories = np.concatenate(
            (evidence["train_trajectories"], evidence["held_out_trajectories"]),
            axis=0,
        )
        checks.require(
            np.array_equal(regenerated_trajectories, saved_trajectories),
            "saved trajectories do not match authenticated deterministic generation",
        )

        replay_model = create_k2_model(sources.model_module, expected_config)
        seeded_initial_state = {
            name: tensor.detach().cpu()
            for name, tensor in replay_model.state_dict().items()
        }
        checks.require(
            _state_hash(seeded_initial_state)
            == _state_hash(checkpoint["initial_model"])
            == checkpoint["initial_state_sha256"],
            "checkpoint initial state is not the canonical seeded model",
        )
        replay_model.load_state_dict(checkpoint["model"], strict=True)
        replay_train = generate_k2_predictions(
            replay_model,
            evidence["train_trajectories"],
            config=expected_config,
            batch_size=min(500, training_count),
        )
        replay_held_out = generate_k2_predictions(
            replay_model,
            evidence["held_out_trajectories"],
            config=expected_config,
            batch_size=min(500, held_out_count),
        )
        checks.require(
            np.allclose(
                replay_train,
                evidence["train_generated"],
                rtol=1e-6,
                atol=1e-6,
            ),
            "saved train predictions are not reproduced by the checkpoint",
        )
        checks.require(
            np.allclose(
                replay_held_out,
                evidence["held_out_generated"],
                rtol=1e-6,
                atol=1e-6,
            ),
            "saved held-out predictions are not reproduced by the checkpoint",
        )
        final_test_batch = torch.as_tensor(
            evidence["held_out_trajectories"][evidence["final_test_batch_indices"]],
            dtype=torch.float32,
            device=expected_config.device,
        )
        with torch.no_grad():
            _, final_test_loss = replay_model(
                final_test_batch[:, :-1, :], final_test_batch[:, 1:, :]
            )
        recomputed_final_test_mse = float(final_test_loss.detach().cpu())
        checks.require(
            bool(
                np.isclose(
                    recomputed_final_test_mse,
                    float(evidence["test_losses"][-1]),
                    rtol=1e-6,
                    atol=1e-9,
                )
            ),
            "final checkpoint/test batch does not reproduce final test MSE",
        )
    except Exception as exc:  # noqa: BLE001
        # A verifier must convert every malformed/unreadable artifact into a failed report.
        checks.failures.append(f"verification raised {type(exc).__name__}: {exc}")

    return K2VerificationReport(
        passed=not checks.failures,
        checks_passed=checks.passed,
        checks_failed=len(checks.failures),
        failures=tuple(checks.failures),
    )
