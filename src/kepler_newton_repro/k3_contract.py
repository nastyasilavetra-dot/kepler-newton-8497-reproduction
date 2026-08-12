from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
import stat
from typing import Any


CANONICAL_BLOCK_SIZES = (1, 2, 5, 10, 20, 50, 100)
CANONICAL_NEWTONIAN_ENDPOINT = 2
CANONICAL_KEPLERIAN_ENDPOINT = 100
CANONICAL_HIGH_THRESHOLD = 0.90
CANONICAL_ABSENCE_THRESHOLD = 0.50
CANONICAL_CROSSOVER_GAP_THRESHOLD = 0.20
CANONICAL_NUM_TRAJECTORIES = 10000
CANONICAL_NUM_POINTS_PER_TRAJECTORY = 100
CANONICAL_NOISE_SCALE = 0.1
CANONICAL_N_LAYER = 2
CANONICAL_N_HEAD = 1
CANONICAL_N_EMBD = 32
CANONICAL_INPUT_DIM = 2
CANONICAL_ATTENTION_ALPHA = 0.0
CANONICAL_BIAS = True
CANONICAL_DROPOUT = 0.0
CANONICAL_N_STEPS = 20001
CANONICAL_LEARNING_RATE = 0.001
CANONICAL_LR_MULTIPLIER = 0.1
CANONICAL_LR_DROP_STEP = 10000
CANONICAL_PROBE_FREQUENCY = 100
CANONICAL_LOSS_MASK = "all"
CANONICAL_BASE_BATCH_SIZE = 128
CANONICAL_OPTIMIZER = "torch.optim.AdamW"
CANONICAL_OPTIMIZER_BETAS = (0.9, 0.999)
CANONICAL_OPTIMIZER_EPSILON = 1e-8
CANONICAL_WEIGHT_DECAY = 0.0
CANONICAL_SEED = 1
CANONICAL_SMOKE_BLOCK_SIZE = 20
CANONICAL_SMOKE_NUM_TRAJECTORIES = 64
CANONICAL_SMOKE_N_STEPS = 51
CANONICAL_SMOKE_PROBE_FREQUENCY = 50
CANONICAL_SMOKE_BASE_BATCH_SIZE = 16
CANONICAL_CONFIG_SHA256 = (
    "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e"
)
K3_SENSITIVITY_CONFIG_SHA256 = (
    "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d"
)
K3_SENSITIVITY_BLOCK_SIZES = (2, 100)
K3_SENSITIVITY_SEEDS = (1, 2, 3, 4, 5)
K3_SENSITIVITY_PARENT_RUN_ID = "k3-confirmatory-20260811t105710z-65ed122"
K3_SENSITIVITY_PARENT_PROJECT_COMMIT = "65ed122b8a5c89a61e6a33c978a2cc954b9d0712"
K3_SENSITIVITY_PARENT_PROJECT_BUNDLE_SHA256 = (
    "55f6d4cbe75699e89ec3bd1b0df567473358733ff8ee2deec3d4890172fab154"
)
K3_SENSITIVITY_PARENT_ENDPOINT_ARTIFACT_SHA256 = (
    (
        2,
        (
            ("artifacts.json", "0c083116430ec28476a4083cf53499b5bdf9a1637d313238e4c304c41be15472"),
            ("checkpoint.pt", "2d62bed1877105cc2073914ac7671c24533bb4ab86e449e2280089d4c4a7e24d"),
            ("config.json", "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e"),
            ("diagnostic.png", "19e06bc441173b8ce695a44330d697fe725199782c6619695bb7c9f0d06f578d"),
            ("evidence.npz", "aa74f2c25aae3e887dc652f2d652aa14195b33f83ac7a0adc76ba352fde3591f"),
            ("summary.json", "1bf1e31db2d89e9ad23a346962b20c6890d8a7d76a39234314ead991ce043038"),
        ),
    ),
    (
        100,
        (
            ("artifacts.json", "3d04254b5a02de065cf2feeaaf893117f6a62331874d85538ffee88fe970c86c"),
            ("checkpoint.pt", "77c731d27a13157c60c91bf00a73693e98d5e7df6559194b4a46fcaf157a1786"),
            ("config.json", "387b78f959e473037e12b21e5d52b39e33099cf42bd35920c8f151eb49b9de5e"),
            ("diagnostic.png", "d79fc3feb07af307e1fa8449d4606dabd3f037193ba1bdb0c702b097719bd1a7"),
            ("evidence.npz", "8e20a7e5b1a26cbd2521d95c4ce95222c985174bcef7f345263c9284c4d43e1c"),
            ("summary.json", "f29e9b36b462bbc7684043412fb3b74aace6a4919b6beff30a8d0dddd21c3341"),
        ),
    ),
)
CANONICAL_PAPER_STYLE_LAYER_SELECTION = "maximum_same_sample_r2_last_per_target"
CANONICAL_HELD_OUT_LAYER_SELECTION = "training_r2_last"
CANONICAL_HELD_OUT_ROLE = "secondary_non_verdict_bearing"
CANONICAL_PROBE_ALIASES = (
    ("force_magnitude", "F_magnitude"),
    ("force_x", "Fx"),
    ("force_y", "Fy"),
    ("semi_major_axis", "a"),
    ("semi_minor_axis", "b"),
    ("lrl_x", "LRL_x"),
    ("lrl_y", "LRL_y"),
)
CANONICAL_HOOK_INVENTORY = (
    "block_0_attn_output",
    "block_0_after_attn_merge",
    "block_0_mlp_output",
    "block_0_after_mlp_merge",
    "block_0_mlp_hidden",
    "block_1_attn_output",
    "block_1_after_attn_merge",
    "block_1_mlp_output",
    "block_1_after_mlp_merge",
    "block_1_mlp_hidden",
    "input_embed",
    "after_pos_emb",
    "after_ln_f",
)


class K3ConfigError(ValueError):
    """Raised when the preregistered K3 configuration is malformed."""


@dataclass(frozen=True, slots=True)
class K3RunConfig:
    source_config_sha256: str
    run_kind: str
    block_size: int
    device: str
    num_trajectories: int
    num_points_per_trajectory: int
    noise_scale: float
    n_layer: int
    n_head: int
    n_embd: int
    input_dim: int
    attention_alpha: float
    bias: bool
    dropout: float
    n_steps: int
    learning_rate: float
    lr_drop_step: int
    lr_multiplier: float
    probe_frequency: int
    loss_mask: str
    base_batch_size: int
    effective_batch_size: int
    optimizer: str
    optimizer_betas: tuple[float, float]
    optimizer_epsilon: float
    weight_decay: float
    seed: int

    @property
    def supports_claim_verdict(self) -> bool:
        """Individual K3 source runs never have claim-verdict authority."""
        return False


def canonical_k3_run_config_json(run_config: K3RunConfig) -> str:
    """Encode every exact run-config field as deterministic compact JSON."""
    if type(run_config) is not K3RunConfig:
        raise K3ConfigError("canonical run config encoding requires K3RunConfig")
    values = {
        field.name: object.__getattribute__(run_config, field.name)
        for field in fields(run_config)
    }
    return json.dumps(
        values,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_k3_run_config_sha256(run_config: K3RunConfig) -> str:
    """Hash the complete canonical K3 run-config JSON scalar."""
    encoded = canonical_k3_run_config_json(run_config).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class K3Contract:
    source_config_sha256: str
    block_sizes: tuple[int, ...]
    newtonian_endpoint: int
    keplerian_endpoint: int
    high_threshold: float
    absence_threshold: float
    crossover_gap_threshold: float
    probe_aliases: tuple[tuple[str, str], ...]
    hook_inventory: tuple[str, ...]
    held_out_layer_selection: str
    held_out_layer_selection_uses_held_out_scores: bool
    held_out_role: str

    def confirmatory_run(self, *, block_size: int, device: str) -> K3RunConfig:
        """Reconstruct one fixed confirmatory run from its two runtime selectors."""
        _require_authentic_contract(self)
        if type(block_size) is not int:
            raise K3ConfigError(
                "block_size must be an exact integer, not bool or float"
            )
        if block_size not in self.block_sizes:
            raise K3ConfigError(
                f"block_size must be a canonical block size in {self.block_sizes!r}"
            )
        if type(device) is not str or device != "cuda":
            raise K3ConfigError("confirmatory device must be 'cuda'")
        return K3RunConfig(
            source_config_sha256=self.source_config_sha256,
            run_kind="confirmatory",
            block_size=block_size,
            device=device,
            num_trajectories=CANONICAL_NUM_TRAJECTORIES,
            num_points_per_trajectory=CANONICAL_NUM_POINTS_PER_TRAJECTORY,
            noise_scale=CANONICAL_NOISE_SCALE,
            n_layer=CANONICAL_N_LAYER,
            n_head=CANONICAL_N_HEAD,
            n_embd=CANONICAL_N_EMBD,
            input_dim=CANONICAL_INPUT_DIM,
            attention_alpha=CANONICAL_ATTENTION_ALPHA,
            bias=CANONICAL_BIAS,
            dropout=CANONICAL_DROPOUT,
            n_steps=CANONICAL_N_STEPS,
            learning_rate=CANONICAL_LEARNING_RATE,
            lr_drop_step=CANONICAL_LR_DROP_STEP,
            lr_multiplier=CANONICAL_LR_MULTIPLIER,
            probe_frequency=CANONICAL_PROBE_FREQUENCY,
            loss_mask=CANONICAL_LOSS_MASK,
            base_batch_size=CANONICAL_BASE_BATCH_SIZE,
            effective_batch_size=(CANONICAL_BASE_BATCH_SIZE * 100 // block_size),
            optimizer=CANONICAL_OPTIMIZER,
            optimizer_betas=CANONICAL_OPTIMIZER_BETAS,
            optimizer_epsilon=CANONICAL_OPTIMIZER_EPSILON,
            weight_decay=CANONICAL_WEIGHT_DECAY,
            seed=CANONICAL_SEED,
        )

    def smoke_run(self, *, device: str) -> K3RunConfig:
        """Reconstruct the exact sealed non-verdict smoke run."""
        _require_authentic_contract(self)
        if type(device) is not str or device != "cpu":
            raise K3ConfigError("smoke device must be 'cpu'")
        return K3RunConfig(
            source_config_sha256=self.source_config_sha256,
            run_kind="smoke",
            block_size=CANONICAL_SMOKE_BLOCK_SIZE,
            device=device,
            num_trajectories=CANONICAL_SMOKE_NUM_TRAJECTORIES,
            num_points_per_trajectory=CANONICAL_NUM_POINTS_PER_TRAJECTORY,
            noise_scale=CANONICAL_NOISE_SCALE,
            n_layer=CANONICAL_N_LAYER,
            n_head=CANONICAL_N_HEAD,
            n_embd=CANONICAL_N_EMBD,
            input_dim=CANONICAL_INPUT_DIM,
            attention_alpha=CANONICAL_ATTENTION_ALPHA,
            bias=CANONICAL_BIAS,
            dropout=CANONICAL_DROPOUT,
            n_steps=CANONICAL_SMOKE_N_STEPS,
            learning_rate=CANONICAL_LEARNING_RATE,
            lr_drop_step=CANONICAL_SMOKE_N_STEPS // 2,
            lr_multiplier=CANONICAL_LR_MULTIPLIER,
            probe_frequency=CANONICAL_SMOKE_PROBE_FREQUENCY,
            loss_mask=CANONICAL_LOSS_MASK,
            base_batch_size=CANONICAL_SMOKE_BASE_BATCH_SIZE,
            effective_batch_size=(
                CANONICAL_SMOKE_BASE_BATCH_SIZE * 100 // CANONICAL_SMOKE_BLOCK_SIZE
            ),
            optimizer=CANONICAL_OPTIMIZER,
            optimizer_betas=CANONICAL_OPTIMIZER_BETAS,
            optimizer_epsilon=CANONICAL_OPTIMIZER_EPSILON,
            weight_decay=CANONICAL_WEIGHT_DECAY,
            seed=CANONICAL_SEED,
        )


@dataclass(frozen=True, slots=True)
class K3SensitivityContract:
    """Prospectively sealed endpoint/seed selectors for the K3 sensitivity study."""

    source_config_sha256: str
    block_sizes: tuple[int, ...]
    seeds: tuple[int, ...]
    parent_run_id: str
    parent_project_commit: str
    parent_project_bundle_sha256: str
    parent_endpoint_artifact_sha256: tuple[
        tuple[int, tuple[tuple[str, str], ...]], ...
    ]

    def sensitivity_run(
        self, *, block_size: int, seed: int, device: str
    ) -> K3RunConfig:
        _require_authentic_sensitivity_contract(self)
        if type(block_size) is not int:
            raise K3ConfigError("block_size must be an exact integer, not bool or float")
        if block_size not in self.block_sizes:
            raise K3ConfigError(
                f"block_size must be a sensitivity endpoint in {self.block_sizes!r}"
            )
        if type(seed) is not int:
            raise K3ConfigError("seed must be an exact integer, not bool or float")
        if seed not in self.seeds:
            raise K3ConfigError(f"seed must be sealed in {self.seeds!r}")
        if type(device) is not str or device != "cuda":
            raise K3ConfigError("sensitivity device must be 'cuda'")
        return K3RunConfig(
            source_config_sha256=self.source_config_sha256,
            run_kind="sensitivity",
            block_size=block_size,
            device=device,
            num_trajectories=CANONICAL_NUM_TRAJECTORIES,
            num_points_per_trajectory=CANONICAL_NUM_POINTS_PER_TRAJECTORY,
            noise_scale=CANONICAL_NOISE_SCALE,
            n_layer=CANONICAL_N_LAYER,
            n_head=CANONICAL_N_HEAD,
            n_embd=CANONICAL_N_EMBD,
            input_dim=CANONICAL_INPUT_DIM,
            attention_alpha=CANONICAL_ATTENTION_ALPHA,
            bias=CANONICAL_BIAS,
            dropout=CANONICAL_DROPOUT,
            n_steps=CANONICAL_N_STEPS,
            learning_rate=CANONICAL_LEARNING_RATE,
            lr_drop_step=CANONICAL_LR_DROP_STEP,
            lr_multiplier=CANONICAL_LR_MULTIPLIER,
            probe_frequency=CANONICAL_PROBE_FREQUENCY,
            loss_mask=CANONICAL_LOSS_MASK,
            base_batch_size=CANONICAL_BASE_BATCH_SIZE,
            effective_batch_size=(CANONICAL_BASE_BATCH_SIZE * 100 // block_size),
            optimizer=CANONICAL_OPTIMIZER,
            optimizer_betas=CANONICAL_OPTIMIZER_BETAS,
            optimizer_epsilon=CANONICAL_OPTIMIZER_EPSILON,
            weight_decay=CANONICAL_WEIGHT_DECAY,
            seed=seed,
        )


def _canonical_sensitivity_contract() -> K3SensitivityContract:
    return K3SensitivityContract(
        source_config_sha256=K3_SENSITIVITY_CONFIG_SHA256,
        block_sizes=K3_SENSITIVITY_BLOCK_SIZES,
        seeds=K3_SENSITIVITY_SEEDS,
        parent_run_id=K3_SENSITIVITY_PARENT_RUN_ID,
        parent_project_commit=K3_SENSITIVITY_PARENT_PROJECT_COMMIT,
        parent_project_bundle_sha256=K3_SENSITIVITY_PARENT_PROJECT_BUNDLE_SHA256,
        parent_endpoint_artifact_sha256=(
            K3_SENSITIVITY_PARENT_ENDPOINT_ARTIFACT_SHA256
        ),
    )


def _require_authentic_sensitivity_contract(contract: K3SensitivityContract) -> None:
    if not _strict_dataclass_equal(contract, _canonical_sensitivity_contract()):
        raise K3ConfigError(
            "K3 sensitivity contract authenticity check failed; reload sealed config bytes"
        )


def _canonical_contract() -> K3Contract:
    return K3Contract(
        source_config_sha256=CANONICAL_CONFIG_SHA256,
        block_sizes=CANONICAL_BLOCK_SIZES,
        newtonian_endpoint=CANONICAL_NEWTONIAN_ENDPOINT,
        keplerian_endpoint=CANONICAL_KEPLERIAN_ENDPOINT,
        high_threshold=CANONICAL_HIGH_THRESHOLD,
        absence_threshold=CANONICAL_ABSENCE_THRESHOLD,
        crossover_gap_threshold=CANONICAL_CROSSOVER_GAP_THRESHOLD,
        probe_aliases=CANONICAL_PROBE_ALIASES,
        hook_inventory=CANONICAL_HOOK_INVENTORY,
        held_out_layer_selection=CANONICAL_HELD_OUT_LAYER_SELECTION,
        held_out_layer_selection_uses_held_out_scores=False,
        held_out_role=CANONICAL_HELD_OUT_ROLE,
    )


def _strict_value_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(actual) == len(expected) and all(
            _strict_value_equal(actual_item, expected_item)
            for actual_item, expected_item in zip(actual, expected, strict=True)
        )
    if type(expected) in {str, int, float, bool, type(None)}:
        return bool(actual == expected)
    raise TypeError(f"unsupported canonical field type {type(expected).__name__}")


def _strict_dataclass_equal(actual: Any, expected: Any) -> bool:
    if type(actual) is not type(expected):
        return False
    return all(
        _strict_value_equal(
            object.__getattribute__(actual, field.name),
            object.__getattribute__(expected, field.name),
        )
        for field in fields(expected)
    )


def _require_authentic_contract(contract: K3Contract) -> None:
    if not _strict_dataclass_equal(contract, _canonical_contract()):
        raise K3ConfigError(
            "K3 contract authenticity check failed; reload the sealed config bytes"
        )


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise K3ConfigError(f"{path} must be an object")
    return value


def _read_regular_config_bytes(path: Path) -> bytes:
    if not isinstance(path, Path):
        raise K3ConfigError("K3 config path must be a Path")
    try:
        before = path.lstat()
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
            raise K3ConfigError("K3 config path must be a regular non-symlink file")
        no_follow = getattr(os, "O_NOFOLLOW", 0)

        def opener(raw_path: str, flags: int) -> int:
            return os.open(raw_path, flags | no_follow)

        with open(path, "rb", opener=opener) as handle:
            opened = os.fstat(handle.fileno())
            content = handle.read()
        after = path.lstat()
    except OSError as exc:
        raise K3ConfigError(f"cannot read K3 config {path}: {exc}") from exc
    if len(
        {
            (before.st_dev, before.st_ino),
            (opened.st_dev, opened.st_ino),
            (after.st_dev, after.st_ino),
        }
    ) != 1 or not stat.S_ISREG(opened.st_mode):
        raise K3ConfigError("K3 config path changed while it was read")
    return content


def load_k3_sensitivity_contract(path: Path) -> K3SensitivityContract:
    """Load the exact prospectively sealed K3 endpoint seed-sensitivity contract."""
    try:
        config_bytes = _read_regular_config_bytes(path)
        raw = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise K3ConfigError(f"cannot read K3 sensitivity config {path}: {exc}") from exc
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    if config_sha256 != K3_SENSITIVITY_CONFIG_SHA256:
        raise K3ConfigError(
            "K3 sensitivity config SHA-256 mismatch: "
            f"expected {K3_SENSITIVITY_CONFIG_SHA256}, got {config_sha256}"
        )
    root = _object(raw, "root")
    if root.get("claim_id") != "K3-S" or root.get("run_kind") != "sensitivity":
        raise K3ConfigError("K3 sensitivity config semantic identity mismatch")
    sensitivity = _object(root.get("sensitivity"), "sensitivity")
    if tuple(sensitivity.get("block_size", ())) != K3_SENSITIVITY_BLOCK_SIZES:
        raise K3ConfigError("K3 sensitivity endpoint grid mismatch")
    if tuple(sensitivity.get("seed", ())) != K3_SENSITIVITY_SEEDS:
        raise K3ConfigError("K3 sensitivity seed grid mismatch")
    if root.get("parent_run_id") != K3_SENSITIVITY_PARENT_RUN_ID:
        raise K3ConfigError("K3 sensitivity parent run identity mismatch")
    if root.get("parent_project_commit") != K3_SENSITIVITY_PARENT_PROJECT_COMMIT:
        raise K3ConfigError("K3 sensitivity parent project commit mismatch")
    if (
        root.get("parent_project_bundle_sha256")
        != K3_SENSITIVITY_PARENT_PROJECT_BUNDLE_SHA256
    ):
        raise K3ConfigError("K3 sensitivity parent project bundle mismatch")
    raw_parent_artifacts = _object(
        root.get("parent_endpoint_artifact_sha256"),
        "parent_endpoint_artifact_sha256",
    )
    if set(raw_parent_artifacts) != {"2", "100"}:
        raise K3ConfigError("K3 sensitivity parent endpoint artifact grid mismatch")
    parent_artifacts = tuple(
        (
            block_size,
            tuple(
                sorted(
                    _object(
                        raw_parent_artifacts[str(block_size)],
                        f"parent_endpoint_artifact_sha256.{block_size}",
                    ).items()
                )
            ),
        )
        for block_size in K3_SENSITIVITY_BLOCK_SIZES
    )
    if parent_artifacts != K3_SENSITIVITY_PARENT_ENDPOINT_ARTIFACT_SHA256:
        raise K3ConfigError("K3 sensitivity parent endpoint artifacts mismatch")
    contract = _canonical_sensitivity_contract()
    _require_authentic_sensitivity_contract(contract)
    return contract


def load_k3_contract(path: Path) -> K3Contract:
    """Load and validate the sealed executable K3 contract."""
    try:
        config_bytes = _read_regular_config_bytes(path)
        raw = json.loads(config_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise K3ConfigError(f"cannot read K3 config {path}: {exc}") from exc

    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    if config_sha256 != CANONICAL_CONFIG_SHA256:
        raise K3ConfigError(
            "K3 config SHA-256 mismatch: "
            f"expected {CANONICAL_CONFIG_SHA256}, got {config_sha256}"
        )

    root = _object(raw, "root")
    aliases = _object(root.get("probe_aliases"), "probe_aliases")
    probe_aliases = tuple(aliases.items())
    if probe_aliases != CANONICAL_PROBE_ALIASES:
        raise K3ConfigError(
            "probe_aliases must match the sealed config-to-upstream map"
        )

    raw_hooks = root.get("hook_inventory")
    if not isinstance(raw_hooks, list):
        raise K3ConfigError("hook_inventory must be an array")
    hook_inventory = tuple(raw_hooks)
    if hook_inventory != CANONICAL_HOOK_INVENTORY:
        raise K3ConfigError("hook_inventory must match the sealed thirteen-site order")

    probe_selection = _object(root.get("probe_selection"), "probe_selection")
    expected_probe_selection = {
        "paper_style_layer_selection": CANONICAL_PAPER_STYLE_LAYER_SELECTION,
        "held_out_layer_selection": CANONICAL_HELD_OUT_LAYER_SELECTION,
        "held_out_layer_selection_uses_held_out_scores": False,
        "held_out_role": CANONICAL_HELD_OUT_ROLE,
        "held_out_reporting": (
            "For each target, select the layer with maximum training-split "
            "r2_last, then report held-out r2_last at that fixed layer. "
            "Held-out scores never select their own layer."
        ),
    }
    if probe_selection != expected_probe_selection:
        raise K3ConfigError(f"probe_selection must equal {expected_probe_selection!r}")

    confirmatory = _object(root.get("confirmatory"), "confirmatory")
    raw_block_sizes = confirmatory.get("block_size")
    if not isinstance(raw_block_sizes, list):
        raise K3ConfigError("confirmatory.block_size must be an array")
    block_sizes = tuple(raw_block_sizes)
    if block_sizes != CANONICAL_BLOCK_SIZES:
        raise K3ConfigError(
            "confirmatory.block_size must match the sealed seven-level grid"
        )

    expected_confirmatory_values = {
        "device": "cuda",
        "num_trajectories": CANONICAL_NUM_TRAJECTORIES,
        "num_points_per_trajectory": CANONICAL_NUM_POINTS_PER_TRAJECTORY,
        "noise_scale": CANONICAL_NOISE_SCALE,
        "n_layer": CANONICAL_N_LAYER,
        "n_head": CANONICAL_N_HEAD,
        "n_embd": CANONICAL_N_EMBD,
        "input_dim": CANONICAL_INPUT_DIM,
        "attention_alpha": CANONICAL_ATTENTION_ALPHA,
        "bias": CANONICAL_BIAS,
        "dropout": CANONICAL_DROPOUT,
        "n_steps": CANONICAL_N_STEPS,
        "lr": CANONICAL_LEARNING_RATE,
        "prob_freq": CANONICAL_PROBE_FREQUENCY,
        "loss_mask": CANONICAL_LOSS_MASK,
        "batch_size": CANONICAL_BASE_BATCH_SIZE,
        "effective_batch_size_formula": "batch_size * 100 // block_size",
        "optimizer": CANONICAL_OPTIMIZER,
        "optimizer_betas": list(CANONICAL_OPTIMIZER_BETAS),
        "optimizer_epsilon": CANONICAL_OPTIMIZER_EPSILON,
        "weight_decay": CANONICAL_WEIGHT_DECAY,
        "seed": CANONICAL_SEED,
    }
    for key, expected in expected_confirmatory_values.items():
        if confirmatory.get(key) != expected:
            raise K3ConfigError(f"confirmatory.{key} must equal {expected!r}")

    lr_schedule = _object(confirmatory.get("lr_schedule"), "confirmatory.lr_schedule")
    expected_schedule = {
        "multiply_by": CANONICAL_LR_MULTIPLIER,
        "at_step": CANONICAL_LR_DROP_STEP,
    }
    if lr_schedule != expected_schedule:
        raise K3ConfigError(
            f"confirmatory.lr_schedule must equal {expected_schedule!r}"
        )

    decision = _object(root.get("decision_rule"), "decision_rule")
    expected_decision_values = {
        "newtonian_endpoint": CANONICAL_NEWTONIAN_ENDPOINT,
        "keplerian_endpoint": CANONICAL_KEPLERIAN_ENDPOINT,
        "high_threshold": CANONICAL_HIGH_THRESHOLD,
        "absence_threshold": CANONICAL_ABSENCE_THRESHOLD,
        "minimum_crossover_gap": CANONICAL_CROSSOVER_GAP_THRESHOLD,
        "aggregate_required_for_verdict": True,
    }
    for key, expected in expected_decision_values.items():
        if decision.get(key) != expected:
            raise K3ConfigError(f"decision_rule.{key} must equal {expected!r}")

    return K3Contract(
        source_config_sha256=config_sha256,
        block_sizes=block_sizes,
        newtonian_endpoint=CANONICAL_NEWTONIAN_ENDPOINT,
        keplerian_endpoint=CANONICAL_KEPLERIAN_ENDPOINT,
        high_threshold=CANONICAL_HIGH_THRESHOLD,
        absence_threshold=CANONICAL_ABSENCE_THRESHOLD,
        crossover_gap_threshold=CANONICAL_CROSSOVER_GAP_THRESHOLD,
        probe_aliases=probe_aliases,
        hook_inventory=hook_inventory,
        held_out_layer_selection=CANONICAL_HELD_OUT_LAYER_SELECTION,
        held_out_layer_selection_uses_held_out_scores=False,
        held_out_role=CANONICAL_HELD_OUT_ROLE,
    )


def authenticate_k3_run_config(
    run_config: K3RunConfig, *, source_config_path: Path
) -> K3RunConfig:
    """Re-authenticate the complete run config at an execution boundary."""
    if type(run_config) is not K3RunConfig:
        raise K3ConfigError("K3 run config authentication requires K3RunConfig")

    try:
        if run_config.run_kind == "sensitivity":
            sensitivity_contract = load_k3_sensitivity_contract(source_config_path)
            expected = sensitivity_contract.sensitivity_run(
                block_size=run_config.block_size,
                seed=run_config.seed,
                device=run_config.device,
            )
        else:
            contract = load_k3_contract(source_config_path)
            if run_config.run_kind == "confirmatory":
                expected = contract.confirmatory_run(
                    block_size=run_config.block_size,
                    device=run_config.device,
                )
            elif run_config.run_kind == "smoke":
                expected = contract.smoke_run(device=run_config.device)
            else:
                raise K3ConfigError(
                    "run_kind must be 'confirmatory', 'smoke', or 'sensitivity'"
                )
    except K3ConfigError as exc:
        raise K3ConfigError(f"K3 run config authentication failed: {exc}") from exc

    if (
        not _strict_dataclass_equal(run_config, expected)
        or run_config.supports_claim_verdict is not False
    ):
        raise K3ConfigError(
            "K3 run config authentication failed: fields do not match the sealed run"
        )
    return expected
