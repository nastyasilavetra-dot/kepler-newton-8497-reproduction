from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import r2_score

CANONICAL_K2_CONFIG_SHA256 = (
    "eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26"
)
CANONICAL_SOURCE_ENTRYPOINT = (
    "independent_k2_adapter_over_pinned_model_cv_and_generate_kepler_cv"
)
CANONICAL_UPSTREAM_MANIFEST_SHA256 = (
    "7819efdfa949d767ff1ef8d3deaf50be6e940b9a830b7867bb48f18c011b1788"
)


class K2ConfigError(ValueError):
    """Raised when the preregistered K2 configuration is malformed."""


def sample_orbital_parameters(count: int, *, seed: int) -> np.ndarray:
    """Sample paper-specified (eccentricity, semi-major axis, angle) identities."""
    random_values = np.random.RandomState(seed).random_sample((count, 3))
    parameters = np.empty_like(random_values, dtype=np.float64)
    parameters[:, 0] = 0.8 * random_values[:, 0]
    parameters[:, 1] = 0.5 + 1.5 * random_values[:, 1]
    parameters[:, 2] = 2.0 * np.pi * random_values[:, 2]
    return parameters


def generate_position_trajectories(
    parameters: np.ndarray,
    *,
    trajectory_fn: Callable[..., tuple[object, object]],
    gravitational_parameter: float,
    dt: float,
    num_points: int,
) -> np.ndarray:
    """Generate position trajectories for fixed orbital identities."""
    parameter_matrix = np.asarray(parameters, dtype=np.float64)
    if parameter_matrix.ndim != 2 or parameter_matrix.shape[1] != 3:
        raise ValueError("orbital parameters must have shape (n, 3)")
    if not np.isfinite(parameter_matrix).all():
        raise ValueError("orbital parameters must be finite")
    trajectories: list[np.ndarray] = []
    for eccentricity, semi_major_axis, angle in parameter_matrix:
        positions, _ = trajectory_fn(
            eccentricity=float(eccentricity),
            semi_major_axis=float(semi_major_axis),
            angle=float(angle),
            GM=gravitational_parameter,
            dt=dt,
            num_points=num_points,
        )
        position_array = np.asarray(positions, dtype=np.float64)
        if position_array.shape != (num_points, 2):
            raise ValueError(
                "generated positions must have shape "
                f"({num_points}, 2), got {position_array.shape}"
            )
        if not np.isfinite(position_array).all():
            raise ValueError("generated positions must be finite")
        trajectories.append(position_array)
    return np.stack(trajectories)


def _trajectory_r2(true: np.ndarray, predicted: np.ndarray) -> float:
    centered = true - true.mean()
    denominator = float(np.square(centered).sum())
    if denominator == 0.0:
        return float("nan")
    residual = float(np.square(true - predicted).sum())
    return 1.0 - residual / denominator


def evaluate_generated_trajectories(
    generated: np.ndarray, true: np.ndarray, *, conditioning_points: int
) -> dict[str, object]:
    """Score only the autoregressively generated suffix of each trajectory."""
    generated_array = np.asarray(generated, dtype=np.float64)
    true_array = np.asarray(true, dtype=np.float64)
    if generated_array.shape != true_array.shape:
        raise ValueError("generated and true trajectories must have identical shapes")
    if generated_array.ndim != 3 or generated_array.shape[2] != 2:
        raise ValueError("trajectory arrays must have shape (n, points, 2)")
    if not np.isfinite(generated_array).all() or not np.isfinite(true_array).all():
        raise ValueError("generated and true trajectories must be finite")
    if conditioning_points <= 0 or conditioning_points >= generated_array.shape[1]:
        raise ValueError("conditioning_points must leave a non-empty generated suffix")
    generated_suffix = generated_array[:, conditioning_points:]
    true_suffix = true_array[:, conditioning_points:]
    point_errors = np.linalg.norm(generated_suffix - true_suffix, axis=2)
    per_trajectory = point_errors.mean(axis=1)
    per_trajectory_r2_x = np.array(
        [
            _trajectory_r2(true_row[:, 0], generated_row[:, 0])
            for true_row, generated_row in zip(
                true_suffix, generated_suffix, strict=True
            )
        ],
        dtype=np.float64,
    )
    per_trajectory_r2_y = np.array(
        [
            _trajectory_r2(true_row[:, 1], generated_row[:, 1])
            for true_row, generated_row in zip(
                true_suffix, generated_suffix, strict=True
            )
        ],
        dtype=np.float64,
    )
    finite_x = np.isfinite(per_trajectory_r2_x)
    finite_y = np.isfinite(per_trajectory_r2_y)
    quantiles = np.quantile(per_trajectory, [0.05, 0.25, 0.75, 0.95])
    flattened_generated = generated_suffix.reshape(-1, 2)
    flattened_true = true_suffix.reshape(-1, 2)
    return {
        "per_step_position_error": point_errors,
        "per_trajectory_mean_position_error": per_trajectory,
        "per_trajectory_r2_x": per_trajectory_r2_x,
        "per_trajectory_r2_y": per_trajectory_r2_y,
        "per_trajectory_r2_x_finite_count": int(finite_x.sum()),
        "per_trajectory_r2_y_finite_count": int(finite_y.sum()),
        "per_trajectory_r2_x_nan_count": int((~finite_x).sum()),
        "per_trajectory_r2_y_nan_count": int((~finite_y).sum()),
        "mean_per_trajectory_r2_x_finite": (
            float(per_trajectory_r2_x[finite_x].mean()) if finite_x.any() else None
        ),
        "mean_per_trajectory_r2_y_finite": (
            float(per_trajectory_r2_y[finite_y].mean()) if finite_y.any() else None
        ),
        "mean_position_error": float(per_trajectory.mean()),
        "median_position_error": float(np.median(per_trajectory)),
        "position_error_quantiles": {
            "q05": float(quantiles[0]),
            "q25": float(quantiles[1]),
            "q75": float(quantiles[2]),
            "q95": float(quantiles[3]),
        },
        "r2_x": float(r2_score(flattened_true[:, 0], flattened_generated[:, 0])),
        "r2_y": float(r2_score(flattened_true[:, 1], flattened_generated[:, 1])),
        "generated_points": int(point_errors.shape[1]),
    }


@dataclass(frozen=True)
class K2RunConfig:
    claim_id: str
    source_entrypoint: str
    source_config_sha256: str
    is_canonical_protocol: bool
    run_kind: str
    supports_claim_verdict: bool
    eligible_for_confirmatory_aggregate: bool
    noise_scale: float
    training_trajectories: int
    held_out_trajectories: int
    n_layer: int
    n_head: int
    n_embd: int
    num_points_per_trajectory: int
    dt: float
    n_steps: int
    batch_size: int
    seed: int
    optimizer_beta1: float
    optimizer_beta2: float
    optimizer_epsilon: float
    weight_decay: float
    initial_lr: float
    lr_multiplier: float
    lr_drop_step: int
    evaluation_frequency_steps: int
    conditioning_points: int
    generated_points: int
    device: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def learning_rate_for_step(config: K2RunConfig, step: int) -> float:
    """Return the preregistered two-phase learning rate for one update."""
    if step < 0 or step >= config.n_steps:
        raise ValueError(f"step must be in [0, {config.n_steps})")
    if step < config.lr_drop_step:
        return config.initial_lr
    return config.initial_lr * config.lr_multiplier


@dataclass(frozen=True)
class K2ExperimentConfig:
    claim_id: str
    source_entrypoint: str
    source_config_sha256: str
    is_canonical_protocol: bool
    confirmatory_noise_scales: tuple[float, ...]
    confirmatory_training_trajectories: int
    confirmatory_held_out_trajectories: int
    n_layer: int
    n_head: int
    n_embd: int
    num_points_per_trajectory: int
    dt: float
    n_steps: int
    batch_size: int
    seed: int
    optimizer_beta1: float
    optimizer_beta2: float
    optimizer_epsilon: float
    weight_decay: float
    initial_lr: float
    lr_multiplier: float
    lr_drop_step: int
    evaluation_frequency_steps: int
    conditioning_points: int
    generated_points: int
    smoke_training_trajectories: int
    smoke_held_out_trajectories: int
    smoke_noise_scale: float
    smoke_n_steps: int
    smoke_batch_size: int
    smoke_initial_lr: float
    smoke_lr_multiplier: float
    smoke_lr_drop_step: int
    smoke_evaluation_frequency_steps: int
    smoke_device: str

    def smoke_run(self) -> K2RunConfig:
        return K2RunConfig(
            claim_id=self.claim_id,
            source_entrypoint=self.source_entrypoint,
            source_config_sha256=self.source_config_sha256,
            is_canonical_protocol=self.is_canonical_protocol,
            run_kind="smoke",
            supports_claim_verdict=False,
            eligible_for_confirmatory_aggregate=False,
            noise_scale=self.smoke_noise_scale,
            training_trajectories=self.smoke_training_trajectories,
            held_out_trajectories=self.smoke_held_out_trajectories,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            num_points_per_trajectory=self.num_points_per_trajectory,
            dt=self.dt,
            n_steps=self.smoke_n_steps,
            batch_size=self.smoke_batch_size,
            seed=self.seed,
            optimizer_beta1=self.optimizer_beta1,
            optimizer_beta2=self.optimizer_beta2,
            optimizer_epsilon=self.optimizer_epsilon,
            weight_decay=self.weight_decay,
            initial_lr=self.smoke_initial_lr,
            lr_multiplier=self.smoke_lr_multiplier,
            lr_drop_step=self.smoke_lr_drop_step,
            evaluation_frequency_steps=self.smoke_evaluation_frequency_steps,
            conditioning_points=self.conditioning_points,
            generated_points=self.generated_points,
            device=self.smoke_device,
        )

    def confirmatory_run(
        self, *, noise_scale: float, device: str = "cuda"
    ) -> K2RunConfig:
        if not self.is_canonical_protocol:
            raise K2ConfigError(
                "confirmatory runs require the canonical K2 config digest "
                f"{CANONICAL_K2_CONFIG_SHA256}"
            )
        if isinstance(noise_scale, bool) or type(noise_scale) not in (int, float):
            raise K2ConfigError("noise_scale must be a real numeric grid value")
        requested_noise_scale = float(noise_scale)
        matching_scales = tuple(
            scale
            for scale in self.confirmatory_noise_scales
            if requested_noise_scale == scale
        )
        if not matching_scales:
            raise K2ConfigError(
                f"noise_scale={noise_scale} is outside the preregistered grid "
                f"{self.confirmatory_noise_scales}"
            )
        canonical_noise_scale = matching_scales[0]
        if device != "cuda":
            raise K2ConfigError("canonical confirmatory device must be 'cuda'")
        return K2RunConfig(
            claim_id=self.claim_id,
            source_entrypoint=self.source_entrypoint,
            source_config_sha256=self.source_config_sha256,
            is_canonical_protocol=self.is_canonical_protocol,
            run_kind="confirmatory",
            supports_claim_verdict=False,
            eligible_for_confirmatory_aggregate=True,
            noise_scale=canonical_noise_scale,
            training_trajectories=self.confirmatory_training_trajectories,
            held_out_trajectories=self.confirmatory_held_out_trajectories,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            num_points_per_trajectory=self.num_points_per_trajectory,
            dt=self.dt,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            seed=self.seed,
            optimizer_beta1=self.optimizer_beta1,
            optimizer_beta2=self.optimizer_beta2,
            optimizer_epsilon=self.optimizer_epsilon,
            weight_decay=self.weight_decay,
            initial_lr=self.initial_lr,
            lr_multiplier=self.lr_multiplier,
            lr_drop_step=self.lr_drop_step,
            evaluation_frequency_steps=self.evaluation_frequency_steps,
            conditioning_points=self.conditioning_points,
            generated_points=self.generated_points,
            device=device,
        )


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise K2ConfigError(f"{path} must be an object")
    return value


def _string(mapping: dict[str, Any], key: str, path: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise K2ConfigError(f"{path}.{key} must be a non-empty string")
    return value


def _integer(mapping: dict[str, Any], key: str, path: str, *, minimum: int = 1) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise K2ConfigError(f"{path}.{key} must be an integer >= {minimum}")
    return value


def _number(
    mapping: dict[str, Any], key: str, path: str, *, minimum: float = 0.0
) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise K2ConfigError(f"{path}.{key} must be numeric")
    result = float(value)
    if result < minimum:
        raise K2ConfigError(f"{path}.{key} must be >= {minimum}")
    return result


def _schedule(
    mapping: dict[str, Any], path: str, *, n_steps: int
) -> tuple[float, float, int]:
    initial_lr = _number(mapping, "initial_lr", path)
    multiplier = _number(mapping, "multiply_by", path)
    drop_step = _integer(mapping, "at_step", path)
    if initial_lr <= 0 or multiplier <= 0 or multiplier >= 1:
        raise K2ConfigError(f"{path} must define a positive decreasing LR schedule")
    if drop_step >= n_steps:
        raise K2ConfigError(f"{path}.at_step must occur before n_steps={n_steps}")
    return initial_lr, multiplier, drop_step


def load_k2_experiment_config(path: Path) -> K2ExperimentConfig:
    try:
        config_bytes = path.read_bytes()
        raw = json.loads(config_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise K2ConfigError(f"cannot read K2 config {path}: {exc}") from exc
    source_hash = hashlib.sha256(config_bytes).hexdigest()
    root = _object(raw, "root")
    claim_id = _string(root, "claim_id", "root")
    if claim_id != "K2":
        raise K2ConfigError("root.claim_id must be 'K2'")
    source_entrypoint = _string(root, "source_entrypoint", "root")
    if source_entrypoint != CANONICAL_SOURCE_ENTRYPOINT:
        raise K2ConfigError(
            f"root.source_entrypoint must be {CANONICAL_SOURCE_ENTRYPOINT!r}"
        )
    source_provenance = _object(root.get("source_provenance"), "source_provenance")
    manifest_hash = _string(
        source_provenance, "upstream_manifest_sha256", "source_provenance"
    )
    if manifest_hash != CANONICAL_UPSTREAM_MANIFEST_SHA256:
        raise K2ConfigError(
            "source_provenance.upstream_manifest_sha256 must match the sealed digest"
        )

    common = _object(root.get("common"), "common")
    n_layer = _integer(common, "n_layer", "common")
    n_head = _integer(common, "n_head", "common")
    n_embd = _integer(common, "n_embd", "common")
    if n_embd % n_head:
        raise K2ConfigError("common.n_embd must be divisible by common.n_head")
    num_points = _integer(common, "num_points_per_trajectory", "common", minimum=2)
    dt = _number(common, "nominal_dt_argument", "common")
    n_steps = _integer(common, "n_steps", "common")
    batch_size = _integer(common, "batch_size", "common")
    seed = _integer(common, "seed", "common", minimum=0)
    if _string(common, "optimizer", "common") != "torch.optim.AdamW":
        raise K2ConfigError("common.optimizer must be 'torch.optim.AdamW'")
    raw_betas = common.get("optimizer_betas")
    if (
        not isinstance(raw_betas, list)
        or len(raw_betas) != 2
        or any(isinstance(value, bool) for value in raw_betas)
        or not all(isinstance(value, (int, float)) for value in raw_betas)
    ):
        raise K2ConfigError("common.optimizer_betas must contain two numeric values")
    optimizer_beta1, optimizer_beta2 = (float(value) for value in raw_betas)
    if not (0.0 <= optimizer_beta1 < 1.0 and 0.0 <= optimizer_beta2 < 1.0):
        raise K2ConfigError("common.optimizer_betas values must lie in [0, 1)")
    optimizer_epsilon = _number(common, "optimizer_epsilon", "common")
    if optimizer_epsilon <= 0.0:
        raise K2ConfigError("common.optimizer_epsilon must be positive")
    weight_decay = _number(common, "weight_decay", "common")
    evaluation_frequency = _integer(
        common, "released_evaluation_frequency_steps", "common"
    )
    conditioning_points = _integer(common, "conditioning_points", "common")
    generated_points = _integer(common, "generated_points", "common")
    if conditioning_points + generated_points != num_points:
        raise K2ConfigError(
            "conditioning_points + generated_points must equal num_points_per_trajectory"
        )
    common_schedule = _object(common.get("lr_schedule"), "common.lr_schedule")
    initial_lr, multiplier, drop_step = _schedule(
        common_schedule, "common.lr_schedule", n_steps=n_steps
    )

    confirmatory = _object(root.get("confirmatory"), "confirmatory")
    raw_scales = confirmatory.get("noise_scale")
    if not isinstance(raw_scales, list) or not raw_scales:
        raise K2ConfigError("confirmatory.noise_scale must be a non-empty array")
    scales = tuple(float(value) for value in raw_scales)
    if scales != (0.0, 0.01, 0.03, 0.1, 0.3, 1.0):
        raise K2ConfigError(
            "confirmatory.noise_scale must match the sealed six-level grid"
        )
    train_count = _integer(confirmatory, "training_trajectories", "confirmatory")
    heldout_count = _integer(confirmatory, "held_out_trajectories", "confirmatory")

    smoke = _object(root.get("smoke"), "smoke")
    smoke_steps = _integer(smoke, "n_steps", "smoke")
    smoke_schedule = _object(smoke.get("lr_schedule"), "smoke.lr_schedule")
    smoke_lr, smoke_multiplier, smoke_drop = _schedule(
        smoke_schedule, "smoke.lr_schedule", n_steps=smoke_steps
    )
    smoke_device = _string(smoke, "device", "smoke")
    if smoke_device != "cpu":
        raise K2ConfigError("canonical K2 smoke must use CPU")

    return K2ExperimentConfig(
        claim_id=claim_id,
        source_entrypoint=source_entrypoint,
        source_config_sha256=source_hash,
        is_canonical_protocol=source_hash == CANONICAL_K2_CONFIG_SHA256,
        confirmatory_noise_scales=scales,
        confirmatory_training_trajectories=train_count,
        confirmatory_held_out_trajectories=heldout_count,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        num_points_per_trajectory=num_points,
        dt=dt,
        n_steps=n_steps,
        batch_size=batch_size,
        seed=seed,
        optimizer_beta1=optimizer_beta1,
        optimizer_beta2=optimizer_beta2,
        optimizer_epsilon=optimizer_epsilon,
        weight_decay=weight_decay,
        initial_lr=initial_lr,
        lr_multiplier=multiplier,
        lr_drop_step=drop_step,
        evaluation_frequency_steps=evaluation_frequency,
        conditioning_points=conditioning_points,
        generated_points=generated_points,
        smoke_training_trajectories=_integer(smoke, "training_trajectories", "smoke"),
        smoke_held_out_trajectories=_integer(smoke, "held_out_trajectories", "smoke"),
        smoke_noise_scale=_number(smoke, "noise_scale", "smoke"),
        smoke_n_steps=smoke_steps,
        smoke_batch_size=_integer(smoke, "batch_size", "smoke"),
        smoke_initial_lr=smoke_lr,
        smoke_lr_multiplier=smoke_multiplier,
        smoke_lr_drop_step=smoke_drop,
        smoke_evaluation_frequency_steps=_integer(
            smoke, "released_evaluation_frequency_steps", "smoke"
        ),
        smoke_device=smoke_device,
    )
