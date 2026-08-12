from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


CANONICAL_K1_CONFIG_SHA256 = (
    "677ffdcb9c0b3ea72031bff556af6a01f2f934be65bcbe415efdc93b6b859de0"
)
CANONICAL_SOURCE_ENTRYPOINT = "sine.py:train_one_model"
CANONICAL_PROBE_PRIMARY = "embedding_coordinate_r2_heldout_interleaved_5fold"
CANONICAL_PROBE_COMPARATOR = "embedding_coordinate_r2_upstream_in_sample"


class K1ConfigError(ValueError):
    """Raised when the preregistered K1 configuration is malformed."""


@dataclass(frozen=True)
class K1RunConfig:
    claim_id: str
    source_entrypoint: str
    source_config_sha256: str
    is_canonical_protocol: bool
    run_kind: str
    supports_claim_verdict: bool
    eligible_for_confirmatory_aggregate: bool
    n_layer: int
    n_head: int
    n_embd: int
    num_points_per_trajectory: int
    vocab_size: int
    num_trajectories: int
    n_steps: int
    batch_size: int
    seed: int
    initial_lr: float
    lr_multiplier: float
    lr_drop_step: int
    device: str
    probe_folds: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class K1ExperimentConfig:
    claim_id: str
    source_entrypoint: str
    source_config_sha256: str
    is_canonical_protocol: bool
    n_layer: int
    n_head: int
    n_embd: int
    num_points_per_trajectory: int
    n_steps: int
    batch_size: int
    seed: int
    confirmatory_vocab_sizes: tuple[int, ...]
    confirmatory_num_trajectories: tuple[int, ...]
    confirmatory_initial_lr: float
    confirmatory_lr_multiplier: float
    confirmatory_lr_drop_step: int
    smoke_vocab_size: int
    smoke_num_trajectories: int
    smoke_n_steps: int
    smoke_batch_size: int
    smoke_initial_lr: float
    smoke_lr_multiplier: float
    smoke_lr_drop_step: int
    smoke_device: str
    probe_folds: int

    def smoke_run(self) -> K1RunConfig:
        return K1RunConfig(
            claim_id=self.claim_id,
            source_entrypoint=self.source_entrypoint,
            source_config_sha256=self.source_config_sha256,
            is_canonical_protocol=self.is_canonical_protocol,
            run_kind="smoke",
            supports_claim_verdict=False,
            eligible_for_confirmatory_aggregate=False,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            num_points_per_trajectory=self.num_points_per_trajectory,
            vocab_size=self.smoke_vocab_size,
            num_trajectories=self.smoke_num_trajectories,
            n_steps=self.smoke_n_steps,
            batch_size=self.smoke_batch_size,
            seed=self.seed,
            initial_lr=self.smoke_initial_lr,
            lr_multiplier=self.smoke_lr_multiplier,
            lr_drop_step=self.smoke_lr_drop_step,
            device=self.smoke_device,
            probe_folds=self.probe_folds,
        )

    def confirmatory_run(
        self,
        *,
        vocab_size: int,
        num_trajectories: int,
        device: str = "cuda",
    ) -> K1RunConfig:
        if not self.is_canonical_protocol:
            raise K1ConfigError(
                "confirmatory runs require the canonical K1 config digest "
                f"{CANONICAL_K1_CONFIG_SHA256}"
            )
        if vocab_size not in self.confirmatory_vocab_sizes:
            raise K1ConfigError(
                f"vocab_size={vocab_size} is outside the preregistered grid "
                f"{self.confirmatory_vocab_sizes}"
            )
        if num_trajectories not in self.confirmatory_num_trajectories:
            raise K1ConfigError(
                f"num_trajectories={num_trajectories} is outside the preregistered grid "
                f"{self.confirmatory_num_trajectories}"
            )
        if device not in {"cpu", "cuda"}:
            raise K1ConfigError("device must be 'cpu' or 'cuda'")
        return K1RunConfig(
            claim_id=self.claim_id,
            source_entrypoint=self.source_entrypoint,
            source_config_sha256=self.source_config_sha256,
            is_canonical_protocol=self.is_canonical_protocol,
            run_kind="confirmatory",
            supports_claim_verdict=False,
            eligible_for_confirmatory_aggregate=True,
            n_layer=self.n_layer,
            n_head=self.n_head,
            n_embd=self.n_embd,
            num_points_per_trajectory=self.num_points_per_trajectory,
            vocab_size=vocab_size,
            num_trajectories=num_trajectories,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            seed=self.seed,
            initial_lr=self.confirmatory_initial_lr,
            lr_multiplier=self.confirmatory_lr_multiplier,
            lr_drop_step=self.confirmatory_lr_drop_step,
            device=device,
            probe_folds=self.probe_folds,
        )


@dataclass(frozen=True)
class EmbeddingProbeResult:
    independent_float64_in_sample_r2: float
    heldout_r2: float
    fold_r2: tuple[float, ...]
    folds: int
    n_bins: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise K1ConfigError(f"{path} must be an object")
    return value


def _string(mapping: dict[str, Any], key: str, path: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value:
        raise K1ConfigError(f"{path}.{key} must be a non-empty string")
    return value


def _integer(
    mapping: dict[str, Any], key: str, path: str, *, minimum: int = 1
) -> int:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise K1ConfigError(f"{path}.{key} must be an integer >= {minimum}")
    return value


def _number(
    mapping: dict[str, Any], key: str, path: str, *, minimum_exclusive: float = 0.0
) -> float:
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise K1ConfigError(f"{path}.{key} must be numeric")
    result = float(value)
    if not np.isfinite(result) or result <= minimum_exclusive:
        raise K1ConfigError(f"{path}.{key} must be > {minimum_exclusive}")
    return result


def _integer_tuple(mapping: dict[str, Any], key: str, path: str) -> tuple[int, ...]:
    value = mapping.get(key)
    if not isinstance(value, list) or not value:
        raise K1ConfigError(f"{path}.{key} must be a non-empty integer array")
    result: list[int] = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise K1ConfigError(f"{path}.{key}[{index}] must be an integer >= 1")
        result.append(item)
    if len(set(result)) != len(result):
        raise K1ConfigError(f"{path}.{key} must not contain duplicates")
    return tuple(result)


def _schedule(
    mapping: dict[str, Any], path: str, *, n_steps: int
) -> tuple[float, float, int]:
    initial_lr = _number(mapping, "initial_lr", path)
    multiplier = _number(mapping, "multiply_by", path)
    if multiplier >= 1.0:
        raise K1ConfigError(f"{path}.multiply_by must be < 1")
    drop_step = _integer(mapping, "at_step", path)
    if drop_step >= n_steps:
        raise K1ConfigError(f"{path}.at_step must occur before n_steps={n_steps}")
    return initial_lr, multiplier, drop_step


def load_k1_experiment_config(path: Path) -> K1ExperimentConfig:
    try:
        config_bytes = path.read_bytes()
        raw = json.loads(config_bytes.decode("utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise K1ConfigError(f"cannot read K1 config {path}: {exc}") from exc
    source_config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    is_canonical_protocol = source_config_sha256 == CANONICAL_K1_CONFIG_SHA256
    root = _object(raw, "root")
    claim_id = _string(root, "claim_id", "root")
    if claim_id != "K1":
        raise K1ConfigError("root.claim_id must be 'K1'")
    source_entrypoint = _string(root, "source_entrypoint", "root")
    if source_entrypoint != CANONICAL_SOURCE_ENTRYPOINT:
        raise K1ConfigError(
            f"root.source_entrypoint must be {CANONICAL_SOURCE_ENTRYPOINT!r}"
        )

    common = _object(root.get("common"), "common")
    n_layer = _integer(common, "n_layer", "common")
    n_head = _integer(common, "n_head", "common")
    n_embd = _integer(common, "n_embd", "common")
    if n_embd % n_head:
        raise K1ConfigError("common.n_embd must be divisible by common.n_head")
    num_points = _integer(
        common, "num_points_per_trajectory", "common", minimum=2
    )
    n_steps = _integer(common, "n_steps", "common")
    batch_size = _integer(common, "batch_size", "common")
    seed = _integer(common, "seed", "common", minimum=0)

    confirmatory = _object(root.get("confirmatory"), "confirmatory")
    vocab_sizes = _integer_tuple(confirmatory, "vocab_size", "confirmatory")
    trajectory_sizes = _integer_tuple(
        confirmatory, "num_trajectories", "confirmatory"
    )
    confirmatory_schedule = _object(
        confirmatory.get("lr_schedule"), "confirmatory.lr_schedule"
    )
    confirmatory_lr, confirmatory_multiplier, confirmatory_drop = _schedule(
        confirmatory_schedule, "confirmatory.lr_schedule", n_steps=n_steps
    )

    probe = _object(root.get("probe"), "probe")
    if _string(probe, "primary_metric", "probe") != CANONICAL_PROBE_PRIMARY:
        raise K1ConfigError(f"probe.primary_metric must be {CANONICAL_PROBE_PRIMARY!r}")
    probe_folds = _integer(probe, "folds", "probe", minimum=2)
    if probe_folds != 5:
        raise K1ConfigError("probe.folds must be exactly 5")
    if _string(probe, "fold_assignment", "probe") != "token_id_mod_folds":
        raise K1ConfigError("probe.fold_assignment must be 'token_id_mod_folds'")
    if (
        _string(probe, "target_coordinates", "probe")
        != "linspace_-1_to_1_matching_upstream"
    ):
        raise K1ConfigError(
            "probe.target_coordinates must match the preregistered upstream comparator"
        )
    if _string(probe, "comparator_metric", "probe") != CANONICAL_PROBE_COMPARATOR:
        raise K1ConfigError(
            f"probe.comparator_metric must be {CANONICAL_PROBE_COMPARATOR!r}"
        )

    smoke = _object(root.get("smoke"), "smoke")
    smoke_vocab = _integer(smoke, "vocab_size", "smoke", minimum=2)
    smoke_trajectories = _integer(
        smoke, "num_trajectories", "smoke", minimum=2
    )
    smoke_steps = _integer(smoke, "n_steps", "smoke")
    smoke_batch = _integer(smoke, "batch_size", "smoke")
    use_cpu = smoke.get("use_cpu")
    if not isinstance(use_cpu, bool):
        raise K1ConfigError("smoke.use_cpu must be boolean")
    smoke_schedule = _object(smoke.get("lr_schedule"), "smoke.lr_schedule")
    smoke_lr, smoke_multiplier, smoke_drop = _schedule(
        smoke_schedule, "smoke.lr_schedule", n_steps=smoke_steps
    )

    if probe_folds > smoke_vocab // 2:
        raise K1ConfigError("probe.folds must leave at least two bins in each smoke fold")
    if any(probe_folds > vocab_size // 2 for vocab_size in vocab_sizes):
        raise K1ConfigError(
            "probe.folds must leave at least two bins in each confirmatory vocabulary fold"
        )

    return K1ExperimentConfig(
        claim_id=claim_id,
        source_entrypoint=source_entrypoint,
        source_config_sha256=source_config_sha256,
        is_canonical_protocol=is_canonical_protocol,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        num_points_per_trajectory=num_points,
        n_steps=n_steps,
        batch_size=batch_size,
        seed=seed,
        confirmatory_vocab_sizes=vocab_sizes,
        confirmatory_num_trajectories=trajectory_sizes,
        confirmatory_initial_lr=confirmatory_lr,
        confirmatory_lr_multiplier=confirmatory_multiplier,
        confirmatory_lr_drop_step=confirmatory_drop,
        smoke_vocab_size=smoke_vocab,
        smoke_num_trajectories=smoke_trajectories,
        smoke_n_steps=smoke_steps,
        smoke_batch_size=smoke_batch,
        smoke_initial_lr=smoke_lr,
        smoke_lr_multiplier=smoke_multiplier,
        smoke_lr_drop_step=smoke_drop,
        smoke_device="cpu" if use_cpu else "cuda",
        probe_folds=probe_folds,
    )


def evaluate_embedding_probes(
    embeddings: NDArray[np.floating[Any]], *, folds: int
) -> EmbeddingProbeResult:
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional matrix")
    n_bins = matrix.shape[0]
    if folds < 2 or folds > n_bins // 2:
        raise ValueError("folds must be between 2 and half the number of bins")
    if not np.isfinite(matrix).all():
        raise ValueError("embeddings must contain only finite values")

    coordinates = np.linspace(-1.0, 1.0, n_bins, dtype=np.float64)
    in_sample = LinearRegression().fit(matrix, coordinates)
    independent_float64_in_sample_r2 = float(in_sample.score(matrix, coordinates))

    token_ids = np.arange(n_bins)
    heldout_predictions = np.empty(n_bins, dtype=np.float64)
    fold_scores: list[float] = []
    for fold in range(folds):
        test_mask = token_ids % folds == fold
        train_mask = ~test_mask
        regression = LinearRegression().fit(matrix[train_mask], coordinates[train_mask])
        predictions = regression.predict(matrix[test_mask])
        heldout_predictions[test_mask] = predictions
        fold_scores.append(float(r2_score(coordinates[test_mask], predictions)))

    return EmbeddingProbeResult(
        independent_float64_in_sample_r2=independent_float64_in_sample_r2,
        heldout_r2=float(r2_score(coordinates, heldout_predictions)),
        fold_r2=tuple(fold_scores),
        folds=folds,
        n_bins=n_bins,
    )
