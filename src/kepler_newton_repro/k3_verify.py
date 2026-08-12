"""Independent safe reader and final-probe replay verifier for K3 evidence."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from importlib.metadata import version
import os
from pathlib import Path
import stat
from types import MappingProxyType
from typing import Any, Mapping, cast
import zipfile

import numpy as np
from matplotlib import image as matplotlib_image
from sklearn.linear_model import LinearRegression
import torch

from kepler_newton_repro.k3_contract import (
    CANONICAL_CONFIG_SHA256,
    CANONICAL_HOOK_INVENTORY,
    K3_SENSITIVITY_CONFIG_SHA256,
    K3RunConfig,
    authenticate_k3_run_config,
    canonical_k3_run_config_json,
    canonical_k3_run_config_sha256,
)
from kepler_newton_repro.k3_dataset import K3Dataset, authenticate_k3_dataset
from kepler_newton_repro.k3_runner import (
    K3SequenceData,
    _capture_execution_provenance,
    _expected_k3_dataset_trajectory_count,
    _source_execution_provenance,
    authenticate_k3_sequence_data,
    load_verified_k3_sources,
)


K3_EVIDENCE_SCHEMA_VERSION = 1
K3_BUNDLE_INCOMPLETE_MARKER = ".k3-incomplete"
K3_BUNDLE_EXPECTED_ENTRIES = frozenset(
    {
        "artifacts.json",
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    }
)
_CANONICAL_TARGETS = (
    "F_magnitude",
    "F_direction_x",
    "F_direction_y",
    "Fx",
    "Fy",
    "r",
    "inv_r",
    "r_squared",
    "inv_r_squared",
    "inv_r_cubed",
    "x",
    "y",
    "e",
    "a",
    "b",
    "c",
    "average_radius",
    "LRL_x",
    "LRL_y",
    "LRL_magnitude",
    "LRL_angle",
    "n_x",
    "n_y",
    "1/a",
    "1/a^2",
    "1/b",
    "1/b^2",
)
_CANONICAL_SCHEME_KEYS = ("paper_style", "held_out")
_CANONICAL_SCHEME_LABELS = (
    "in_sample_r2_resubstitution",
    "held_out_r2_disjoint_orbital_identities",
)
_PAPER_SCORE_NAMES = ("r2", "r2_last")
_HELD_SCORE_NAMES = (
    "training_r2",
    "training_r2_last",
    "held_out_r2",
    "held_out_r2_last",
)
_FAMILY_LABELS = ("newtonian", "keplerian")
_FAMILY_TARGETS = (
    ("F_magnitude", "Fx", "Fy"),
    ("a", "b", "LRL_x", "LRL_y"),
)


def _validate_k3_bundle_directory(
    output_dir: Path, *, allow_incomplete: bool = False
) -> Path:
    """Validate directory identity and reject failed or incomplete transactions."""
    if type(allow_incomplete) is not bool:
        raise ValueError("allow_incomplete must be an exact boolean")
    output_dir = Path(os.path.abspath(output_dir))
    directory_stat = output_dir.lstat()
    if stat.S_ISLNK(directory_stat.st_mode) or not stat.S_ISDIR(directory_stat.st_mode):
        raise ValueError("K3 output must be a regular non-symlink directory")
    actual_entries = {path.name for path in output_dir.iterdir()}
    is_hidden_partial = (
        output_dir.name.startswith(".") and ".partial-" in output_dir.name
    )
    has_incomplete_marker = K3_BUNDLE_INCOMPLETE_MARKER in actual_entries
    if "failure.json" in actual_entries or (
        has_incomplete_marker and not allow_incomplete
    ):
        raise ValueError("failed/partial K3 bundle is not verifiable as success")
    if allow_incomplete:
        if not is_hidden_partial or not has_incomplete_marker:
            raise ValueError(
                "internal K3 candidate verification requires hidden partial identity "
                "and incomplete marker"
            )
    elif is_hidden_partial:
        raise ValueError("hidden partial K3 bundle is not verifiable as success")
    if allow_incomplete:
        actual_entries.remove(K3_BUNDLE_INCOMPLETE_MARKER)
    unexpected_entries = actual_entries - K3_BUNDLE_EXPECTED_ENTRIES
    if unexpected_entries:
        raise ValueError(
            f"unexpected K3 bundle entries: {sorted(unexpected_entries)!r}"
        )
    missing_entries = K3_BUNDLE_EXPECTED_ENTRIES - actual_entries
    if missing_entries:
        raise ValueError(f"missing K3 bundle entries: {sorted(missing_entries)!r}")
    return output_dir


def _read_k3_bundle_files(
    output_dir: Path, *, allow_incomplete: bool = False
) -> dict[str, bytes]:
    output_dir = _validate_k3_bundle_directory(
        output_dir,
        allow_incomplete=allow_incomplete,
    )
    path_before = output_dir.lstat()
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    directory_flags |= getattr(os, "O_NOFOLLOW", 0)
    directory_fd = os.open(output_dir, directory_flags)
    try:
        opened = os.fstat(directory_fd)
        if (opened.st_dev, opened.st_ino) != (
            path_before.st_dev,
            path_before.st_ino,
        ) or not stat.S_ISDIR(opened.st_mode):
            raise ValueError("K3 bundle directory identity changed before reading")
        expected_entries = set(K3_BUNDLE_EXPECTED_ENTRIES)
        if allow_incomplete:
            expected_entries.add(K3_BUNDLE_INCOMPLETE_MARKER)
        if set(os.listdir(directory_fd)) != expected_entries:
            raise ValueError("K3 bundle directory entries changed before reading")
        files = {
            name: _read_regular_bytes_at(directory_fd, name, name)
            for name in sorted(K3_BUNDLE_EXPECTED_ENTRIES)
        }
        if set(os.listdir(directory_fd)) != expected_entries:
            raise ValueError("K3 bundle directory entries changed while reading")
        path_after = output_dir.lstat()
        if (path_after.st_dev, path_after.st_ino) != (
            opened.st_dev,
            opened.st_ino,
        ) or not stat.S_ISDIR(path_after.st_mode):
            raise ValueError("K3 bundle directory identity changed while reading")
        return files
    finally:
        os.close(directory_fd)


def _json_object(content: bytes, label: str) -> dict[str, object]:
    def reject_constant(value: str) -> object:
        raise ValueError(f"{label} contains non-finite constant {value}")

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for name, value in pairs:
            if name in result:
                raise ValueError(f"{label} contains duplicate key {name!r}")
            result[name] = value
        return result

    try:
        value = json.loads(
            content.decode("utf-8"),
            parse_constant=reject_constant,
            object_pairs_hook=unique_object,
        )
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse {label}: {exc}") from exc
    if type(value) is not dict:
        raise ValueError(f"{label} must contain an exact JSON object")
    return value


def _validate_k3_artifact_manifest(files: Mapping[str, bytes]) -> dict[str, object]:
    """Parse the exact artifact-manifest schema for the other five bundle files."""
    if type(files) is not dict or set(files) != K3_BUNDLE_EXPECTED_ENTRIES:
        raise ValueError("K3 bundle file map is incomplete or unexpected")
    manifest = _json_object(files["artifacts.json"], "artifacts.json")
    if type(manifest) is not dict or set(manifest) != {"schema_version", "files"}:
        raise ValueError("K3 artifact manifest schema is incomplete or unexpected")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise ValueError("K3 artifact manifest schema_version must be exact integer 1")
    entries = manifest["files"]
    expected_names = K3_BUNDLE_EXPECTED_ENTRIES - {"artifacts.json"}
    if type(entries) is not dict or set(entries) != expected_names:
        raise ValueError("K3 artifact manifest file names are incomplete or unexpected")
    for name in sorted(expected_names):
        entry = entries[name]
        if type(entry) is not dict or set(entry) != {"bytes", "sha256"}:
            raise ValueError(f"K3 artifact manifest entry schema mismatch for {name}")
        if type(entry["bytes"]) is not int or entry["bytes"] < 0:
            raise ValueError(f"K3 artifact byte count is invalid for {name}")
        digest = entry["sha256"]
        if (
            type(digest) is not str
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(f"K3 artifact SHA-256 is invalid for {name}")
        content = files[name]
        if (
            type(content) is not bytes
            or entry["bytes"] != len(content)
            or digest != hashlib.sha256(content).hexdigest()
        ):
            raise ValueError(f"K3 artifact size/SHA-256 mismatch for {name}")
    return manifest


def _validate_k3_bundle_config(
    files: Mapping[str, bytes], context: K3EvidenceVerificationContext
) -> K3RunConfig:
    if type(context) is not K3EvidenceVerificationContext:
        raise ValueError("K3 bundle verification requires exact authenticated context")
    run_config = authenticate_k3_run_config(
        context.run_config,
        source_config_path=context.source_config_path,
    )
    source_config_bytes = _read_regular_bytes(
        context.source_config_path,
        "K3 source config",
    )
    config_sha256 = hashlib.sha256(source_config_bytes).hexdigest()
    if (
        config_sha256
        not in (CANONICAL_CONFIG_SHA256, K3_SENSITIVITY_CONFIG_SHA256)
        or run_config.source_config_sha256 != config_sha256
    ):
        raise ValueError("K3 source config does not match a canonical SHA-256 authority")
    if files.get("config.json") != source_config_bytes:
        raise ValueError("persisted K3 config bytes do not match sealed source config")
    return run_config


_K3_VERIFIER_CHECKPOINT_KEYS = {
    "schema_version",
    "settings",
    "initial_model",
    "model",
    "initial_state_sha256",
    "final_state_sha256",
    "train_losses",
    "test_losses",
    "learning_rates",
    "final_train_batch_indices",
    "final_test_batch_indices",
}


def _canonical_checkpoint_value_equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(expected) is float:
        return cast(float, actual).hex() == cast(float, expected).hex()
    if type(expected) is tuple:
        actual_tuple = cast(tuple[object, ...], actual)
        expected_tuple = cast(tuple[object, ...], expected)
        return len(actual_tuple) == len(expected_tuple) and all(
            _canonical_checkpoint_value_equal(left, right)
            for left, right in zip(actual_tuple, expected_tuple, strict=True)
        )
    return bool(actual == expected)


def _verifier_checkpoint_settings(run: K3RunConfig) -> dict[str, object]:
    return {
        "source_config_sha256": run.source_config_sha256,
        "run_kind": run.run_kind,
        "block_size": run.block_size,
        "device": run.device,
        "n_layer": run.n_layer,
        "n_head": run.n_head,
        "n_embd": run.n_embd,
        "input_dim": run.input_dim,
        "attention_alpha": run.attention_alpha,
        "bias": run.bias,
        "dropout": run.dropout,
        "n_steps": run.n_steps,
        "learning_rate": run.learning_rate,
        "lr_drop_step": run.lr_drop_step,
        "lr_multiplier": run.lr_multiplier,
        "probe_frequency": run.probe_frequency,
        "loss_mask": run.loss_mask,
        "effective_batch_size": run.effective_batch_size,
        "optimizer_betas": run.optimizer_betas,
        "optimizer_epsilon": run.optimizer_epsilon,
        "weight_decay": run.weight_decay,
        "noise_scale": run.noise_scale,
        "seed": run.seed,
    }


def _verifier_model_state_schema(
    run: K3RunConfig,
) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:
    embedding = run.n_embd
    schema = {
        "transformer.wpe.weight": ((run.block_size, embedding), torch.float32),
        "transformer.ln_f.weight": ((embedding,), torch.float32),
        "transformer.ln_f.bias": ((embedding,), torch.float32),
        "input_embedding.weight": ((embedding, run.input_dim), torch.float32),
        "input_embedding.bias": ((embedding,), torch.float32),
        "output_head.weight": ((run.input_dim, embedding), torch.float32),
        "output_head.bias": ((run.input_dim,), torch.float32),
    }
    for layer in range(run.n_layer):
        prefix = f"transformer.h.{layer}"
        schema.update(
            {
                f"{prefix}.ln_1.weight": ((embedding,), torch.float32),
                f"{prefix}.ln_1.bias": ((embedding,), torch.float32),
                f"{prefix}.attn.bias": (
                    (1, 1, run.block_size, run.block_size),
                    torch.float32,
                ),
                f"{prefix}.attn.c_attn.weight": (
                    (3 * embedding, embedding),
                    torch.float32,
                ),
                f"{prefix}.attn.c_attn.bias": ((3 * embedding,), torch.float32),
                f"{prefix}.attn.c_proj.weight": (
                    (embedding, embedding),
                    torch.float32,
                ),
                f"{prefix}.attn.c_proj.bias": ((embedding,), torch.float32),
                f"{prefix}.ln_2.weight": ((embedding,), torch.float32),
                f"{prefix}.ln_2.bias": ((embedding,), torch.float32),
                f"{prefix}.mlp.c_fc.weight": (
                    (4 * embedding, embedding),
                    torch.float32,
                ),
                f"{prefix}.mlp.c_fc.bias": ((4 * embedding,), torch.float32),
                f"{prefix}.mlp.c_proj.weight": (
                    (embedding, 4 * embedding),
                    torch.float32,
                ),
                f"{prefix}.mlp.c_proj.bias": ((embedding,), torch.float32),
            }
        )
    return schema


def _construct_verifier_model(
    context: K3EvidenceVerificationContext,
    run: K3RunConfig,
) -> Any:
    if not all(
        isinstance(path, Path)
        for path in (context.upstream_root, context.manifest_path)
    ):
        raise ValueError("K3 model verification requires pinned source authority")
    sources = load_verified_k3_sources(
        cast(Path, context.upstream_root),
        cast(Path, context.manifest_path),
    )
    cuda_devices: list[int] = []
    if run.device.startswith("cuda"):
        device = torch.device(run.device)
        cuda_devices = [0 if device.index is None else device.index]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(run.seed)
        model = sources.training_module.setup_model(
            block_size=run.block_size,
            n_layer=run.n_layer,
            n_embd=run.n_embd,
            device=torch.device(run.device),
        )
    return model


def _verifier_state_sha256(state: object, run: K3RunConfig, label: str) -> str:
    if type(state) is not dict:
        raise ValueError(f"checkpoint {label} must be an exact tensor dictionary")
    state_dict = cast(dict[object, object], state)
    schema = _verifier_model_state_schema(run)
    if set(state_dict) != set(schema) or any(
        type(name) is not str for name in state_dict
    ):
        raise ValueError(f"checkpoint {label} keys do not match the pinned model")
    digest = hashlib.sha256()
    for name in sorted(schema):
        shape, dtype = schema[name]
        tensor = state_dict[name]
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tuple(tensor.shape) != shape
            or tensor.dtype != dtype
        ):
            raise ValueError(f"checkpoint {label} tensor schema mismatch for {name}")
        value = tensor.detach().cpu().contiguous()
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"checkpoint {label} tensor {name} must be finite")
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _independently_validate_checkpoint_payload(
    payload: object, run: K3RunConfig
) -> dict[str, object]:
    if (
        type(payload) is not dict
        or set(payload) != _K3_VERIFIER_CHECKPOINT_KEYS
        or any(type(key) is not str for key in payload)
    ):
        raise ValueError("K3 checkpoint top-level schema mismatch")
    checkpoint = cast(dict[str, object], payload)
    if (
        type(checkpoint["schema_version"]) is not int
        or checkpoint["schema_version"] != 1
    ):
        raise ValueError("K3 checkpoint schema_version must be exact integer 1")
    expected_settings = _verifier_checkpoint_settings(run)
    saved_settings = checkpoint["settings"]
    if (
        type(saved_settings) is not dict
        or set(saved_settings) != set(expected_settings)
        or any(
            not _canonical_checkpoint_value_equal(saved_settings[name], expected)
            for name, expected in expected_settings.items()
        )
    ):
        raise ValueError("K3 checkpoint settings do not match authenticated settings")
    for state_name, digest_name in (
        ("initial_model", "initial_state_sha256"),
        ("model", "final_state_sha256"),
    ):
        observed_digest = checkpoint[digest_name]
        expected_digest = _verifier_state_sha256(
            checkpoint[state_name], run, state_name
        )
        if (
            type(observed_digest) is not str
            or len(observed_digest) != 64
            or observed_digest != expected_digest
        ):
            raise ValueError(f"K3 checkpoint {digest_name} mismatch")
    tensor_specs = {
        "train_losses": ((run.n_steps,), torch.float64),
        "test_losses": ((run.n_steps,), torch.float64),
        "learning_rates": ((run.n_steps,), torch.float64),
        "final_train_batch_indices": ((run.effective_batch_size,), torch.int64),
        "final_test_batch_indices": ((run.effective_batch_size,), torch.int64),
    }
    for name, (shape, dtype) in tensor_specs.items():
        tensor = checkpoint[name]
        if (
            type(tensor) is not torch.Tensor
            or tensor.device.type != "cpu"
            or tensor.layout != torch.strided
            or tuple(tensor.shape) != shape
            or tensor.dtype != dtype
        ):
            raise ValueError(f"K3 checkpoint tensor schema mismatch for {name}")
    train_losses = cast(torch.Tensor, checkpoint["train_losses"])
    test_losses = cast(torch.Tensor, checkpoint["test_losses"])
    if not bool(torch.isfinite(train_losses).all()) or not bool(
        torch.isfinite(test_losses).all()
    ):
        raise ValueError("K3 checkpoint losses must be finite")
    rates = np.empty(run.n_steps, dtype=np.float64)
    learning_rate = run.learning_rate
    for step in range(run.n_steps):
        if step == run.n_steps // 2:
            learning_rate *= run.lr_multiplier
        rates[step] = learning_rate
    if not torch.equal(
        cast(torch.Tensor, checkpoint["learning_rates"]), torch.from_numpy(rates)
    ):
        raise ValueError("K3 checkpoint learning-rate schedule mismatch")
    return checkpoint


def _validate_k3_bundle_checkpoint(
    content: bytes,
    *,
    context: K3EvidenceVerificationContext,
    authenticated_run: K3RunConfig,
) -> dict[str, object]:
    if type(content) is not bytes:
        raise ValueError("persisted K3 checkpoint must be exact bytes")
    if type(context) is not K3EvidenceVerificationContext:
        raise ValueError("K3 checkpoint verification requires exact context")
    if type(authenticated_run) is not K3RunConfig:
        raise ValueError("K3 checkpoint verification requires authenticated run")
    try:
        payload = torch.load(
            io.BytesIO(content),
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise ValueError(f"cannot safely load K3 checkpoint: {exc}") from exc
    checkpoint = _independently_validate_checkpoint_payload(
        payload,
        authenticated_run,
    )
    seeded_model = _construct_verifier_model(context, authenticated_run)
    seeded_model_state = {
        name: tensor.detach().cpu()
        for name, tensor in seeded_model.state_dict().items()
    }
    reconstructed_initial_sha256 = _verifier_state_sha256(
        seeded_model_state,
        authenticated_run,
        "seeded initial model",
    )
    if (
        checkpoint["initial_state_sha256"] != reconstructed_initial_sha256
        or _verifier_state_sha256(
            checkpoint["initial_model"],
            authenticated_run,
            "initial_model",
        )
        != reconstructed_initial_sha256
    ):
        raise ValueError("K3 checkpoint does not match seeded initial model")
    for name, population_size in (
        ("final_train_batch_indices", len(context.sequence_data.train_inputs)),
        ("final_test_batch_indices", len(context.sequence_data.test_inputs)),
    ):
        indices = cast(torch.Tensor, checkpoint[name])
        if bool((indices < 0).any()) or bool((indices >= population_size).any()):
            raise ValueError(f"K3 checkpoint {name} batch indices are out of range")
    return checkpoint


@dataclass(frozen=True, slots=True)
class K3EvidenceVerificationContext:
    """External authority required to verify one K3 evidence archive."""

    run_config: K3RunConfig
    source_config_path: Path
    probe_sample_size: int
    dataset: K3Dataset
    sequence_data: K3SequenceData
    project_root: Path | None = None
    upstream_root: Path | None = None
    manifest_path: Path | None = None


@dataclass(frozen=True, slots=True)
class K3VerifiedEvidence:
    """Validated canonical arrays and the non-verdict-bearing run aliases."""

    step: int
    step_index: int
    update_count: int
    history_count: int
    supports_claim_verdict: bool
    arrays: Mapping[str, np.ndarray]


@dataclass(frozen=True, slots=True)
class K3EvidenceVerificationReport:
    """Failure-safe verification result for one K3 evidence archive."""

    passed: bool
    checks_passed: int
    checks_failed: int
    failures: tuple[str, ...]
    supports_claim_verdict: bool = False


@dataclass(frozen=True, slots=True)
class K3RunBundleVerificationReport:
    """Failure-safe result for one complete K3 source bundle."""

    passed: bool
    checks_passed: int
    checks_failed: int
    failures: tuple[str, ...]
    supports_claim_verdict: bool = False


def _authenticate_checkpoint_model_evidence(
    checkpoint: Mapping[str, object],
    evidence: K3VerifiedEvidence,
    *,
    context: K3EvidenceVerificationContext,
    authenticated_run: K3RunConfig,
) -> None:
    if (
        type(checkpoint) is not dict
        or type(evidence) is not K3VerifiedEvidence
        or type(context) is not K3EvidenceVerificationContext
        or type(authenticated_run) is not K3RunConfig
    ):
        raise ValueError("K3 checkpoint/evidence model authority is malformed")
    if not all(
        isinstance(path, Path)
        for path in (context.upstream_root, context.manifest_path)
    ):
        raise ValueError("K3 checkpoint/evidence replay requires source authority")
    sources = load_verified_k3_sources(
        cast(Path, context.upstream_root),
        cast(Path, context.manifest_path),
    )
    model = _construct_verifier_model(context, authenticated_run)
    try:
        model.load_state_dict(checkpoint["model"], strict=True)
    except Exception as exc:
        raise ValueError(f"cannot load authenticated K3 final model: {exc}") from exc
    config_class = sources.training_module.GPTConfigCV
    previous_n_layer = config_class.n_layer
    try:
        config_class.n_layer = authenticated_run.n_layer
        hooks, activation_dict = sources.training_module.setup_activation_hooks(model)
    finally:
        config_class.n_layer = previous_n_layer
    if (
        type(hooks) not in (list, tuple)
        or len(hooks) != len(CANONICAL_HOOK_INVENTORY)
        or type(activation_dict) is not dict
    ):
        for hook in hooks if isinstance(hooks, (list, tuple)) else ():
            hook.remove()
        raise ValueError("authenticated K3 model hooks are malformed")
    try:
        device = next(model.parameters()).device
        model.eval()
        for split in ("train", "test"):
            activation_dict.clear()
            indices = torch.from_numpy(
                np.array(
                    evidence.arrays[f"final_{split}_sample_indices"],
                    copy=True,
                )
            )
            inputs = getattr(context.sequence_data, f"{split}_inputs")
            with torch.no_grad():
                model.forward(inputs[indices].to(device), None)
            if set(activation_dict) != set(CANONICAL_HOOK_INVENTORY):
                raise ValueError("K3 model activations are incomplete")
            for layer_index, layer in enumerate(CANONICAL_HOOK_INVENTORY):
                replayed = activation_dict[layer].detach().cpu().numpy()
                persisted = evidence.arrays[
                    f"final_{split}_activation_{layer_index:02d}"
                ]
                if not np.array_equal(replayed, persisted):
                    raise ValueError(
                        f"K3 model activations differ from evidence for {split}/{layer}"
                    )
    finally:
        for hook in hooks:
            hook.remove()


def _expected_k3_bundle_summary(
    *,
    run_config: K3RunConfig,
    evidence: K3VerifiedEvidence,
    checkpoint: Mapping[str, object],
    execution_provenance: Mapping[str, object],
) -> dict[str, object]:
    if type(run_config) is not K3RunConfig or type(evidence) is not K3VerifiedEvidence:
        raise ValueError("K3 bundle summary requires authenticated run and evidence")
    arrays = evidence.arrays
    target_labels = list(
        _exact_text(arrays["target_labels"], (len(_CANONICAL_TARGETS),), "targets")
    )
    family_labels = list(_exact_text(arrays["summary_family_labels"], (2,), "families"))

    def array_list(name: str) -> object:
        return arrays[name].tolist()

    train_losses = checkpoint["train_losses"]
    test_losses = checkpoint["test_losses"]
    if not isinstance(train_losses, torch.Tensor) or not isinstance(
        test_losses, torch.Tensor
    ):
        raise ValueError("validated K3 checkpoint loss traces are unavailable")
    train_losses = cast(torch.Tensor, train_losses)
    test_losses = cast(torch.Tensor, test_losses)
    if type(execution_provenance) is not dict or set(execution_provenance) != {
        "harness_files_sha256",
        "git",
        "source_commit",
        "upstream_manifest_sha256",
        "pinned_source_sha256",
    }:
        raise ValueError("K3 execution provenance authority is malformed")
    return {
        "schema_version": 1,
        "claim_id": "K3",
        "run_kind": run_config.run_kind,
        "block_size": run_config.block_size,
        "supports_claim_verdict": False,
        "eligible_for_confirmatory_aggregate": (
            run_config.run_kind == "confirmatory"
            and type(execution_provenance["git"]) is dict
            and execution_provenance["git"].get("dirty") is False
            and execution_provenance["git"].get("status") == []
        ),
        "run_config_sha256": canonical_k3_run_config_sha256(run_config),
        "source_config_sha256": run_config.source_config_sha256,
        "dataset_aggregate_sha256": _exact_scalar_text(
            arrays["dataset_aggregate_sha256"], "dataset aggregate"
        ),
        "sequence_content_sha256": _exact_scalar_text(
            arrays["sequence_content_sha256"], "sequence content"
        ),
        "provenance": {
            "source_commit": execution_provenance["source_commit"],
            "upstream_manifest_sha256": execution_provenance[
                "upstream_manifest_sha256"
            ],
            "pinned_source_sha256": execution_provenance["pinned_source_sha256"],
            "harness_files_sha256": execution_provenance["harness_files_sha256"],
            "git": execution_provenance["git"],
        },
        "model_state": {
            "initial_sha256": checkpoint["initial_state_sha256"],
            "final_sha256": checkpoint["final_state_sha256"],
        },
        "metrics": {
            "final_train_loss": float(train_losses[-1].item()),
            "final_test_loss": float(test_losses[-1].item()),
            "paper_style": {
                "target_labels": target_labels,
                "selected_layer_indices": array_list(
                    "summary_paper_selected_layer_index"
                ),
                "tie_mask": array_list("summary_paper_tie_mask"),
                "r2_last": array_list("summary_paper_r2_last"),
                "family_labels": family_labels,
                "family_mean_r2_last": array_list(
                    "summary_paper_style_family_mean_r2_last"
                ),
                "family_minimum_r2_last": array_list(
                    "summary_paper_style_family_minimum_r2_last"
                ),
            },
            "held_out": {
                "target_labels": target_labels,
                "selected_layer_indices": array_list(
                    "summary_held_out_selected_layer_index"
                ),
                "tie_mask": array_list("summary_held_out_tie_mask"),
                "training_r2_last": array_list("summary_held_out_training_r2_last"),
                "r2_last": array_list("summary_held_out_r2_last"),
                "family_labels": family_labels,
                "family_mean_r2_last": array_list(
                    "summary_held_out_family_mean_r2_last"
                ),
                "family_minimum_r2_last": array_list(
                    "summary_held_out_family_minimum_r2_last"
                ),
            },
        },
        "artifacts": {
            "checkpoint": "checkpoint.pt",
            "config": "config.json",
            "diagnostic": "diagnostic.png",
            "evidence": "evidence.npz",
        },
    }


def _strict_json_equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if type(expected) is float:
        return cast(float, actual).hex() == cast(float, expected).hex()
    if type(expected) is dict:
        actual_map = cast(dict[object, object], actual)
        expected_map = cast(dict[object, object], expected)
        return actual_map.keys() == expected_map.keys() and all(
            _strict_json_equal(actual_map[name], value)
            for name, value in expected_map.items()
        )
    if type(expected) is list:
        actual_list = cast(list[object], actual)
        expected_list = cast(list[object], expected)
        return len(actual_list) == len(expected_list) and all(
            _strict_json_equal(left, right)
            for left, right in zip(actual_list, expected_list, strict=True)
        )
    return bool(actual == expected)


def _validate_k3_bundle_summary(
    content: bytes,
    *,
    run_config: K3RunConfig,
    evidence: K3VerifiedEvidence,
    checkpoint: Mapping[str, object],
    execution_provenance: Mapping[str, object],
) -> dict[str, object]:
    observed = _json_object(content, "summary.json")
    expected = _expected_k3_bundle_summary(
        run_config=run_config,
        evidence=evidence,
        checkpoint=checkpoint,
        execution_provenance=execution_provenance,
    )
    if not _strict_json_equal(observed, expected):
        raise ValueError(
            "persisted K3 summary does not match independently reconstructed values"
        )
    return observed


def _validate_k3_diagnostic_png(content: bytes) -> None:
    if type(content) is not bytes or not content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("K3 diagnostic is not a PNG")
    try:
        image = matplotlib_image.imread(io.BytesIO(content), format="png")
    except Exception as exc:
        raise ValueError(f"cannot decode K3 diagnostic PNG: {exc}") from exc
    if (
        image.ndim not in (2, 3)
        or image.size == 0
        or not bool(np.isfinite(image).all())
    ):
        raise ValueError("K3 diagnostic PNG has invalid dimensions or values")


def _independently_authenticate_execution_provenance(
    context: K3EvidenceVerificationContext,
) -> dict[str, object]:
    if not all(
        isinstance(path, Path)
        for path in (context.project_root, context.upstream_root, context.manifest_path)
    ):
        raise ValueError(
            "K3 bundle verification requires project, upstream, and manifest authority"
        )
    project_root = cast(Path, context.project_root)
    upstream_root = cast(Path, context.upstream_root)
    manifest_path = cast(Path, context.manifest_path)
    provenance = _capture_execution_provenance(project_root)
    provenance.update(
        _source_execution_provenance(
            load_verified_k3_sources(upstream_root, manifest_path)
        )
    )
    return provenance


def _verify_k3_bundle(
    output_dir: Path,
    *,
    context: K3EvidenceVerificationContext,
    allow_incomplete: bool,
) -> K3RunBundleVerificationReport:
    """Independently replay one exact six-file K3 bundle without issuing a verdict."""
    checks_passed = 0
    try:
        if type(context) is not K3EvidenceVerificationContext:
            raise ValueError("K3 bundle verification requires exact context")
        execution_provenance = _independently_authenticate_execution_provenance(context)
        files = _read_k3_bundle_files(
            output_dir,
            allow_incomplete=allow_incomplete,
        )
        checks_passed += 1
        _validate_k3_artifact_manifest(files)
        checks_passed += 1
        run_config = _validate_k3_bundle_config(files, context)
        checks_passed += 1
        checkpoint = _validate_k3_bundle_checkpoint(
            files["checkpoint.pt"],
            context=context,
            authenticated_run=run_config,
        )
        checks_passed += 1
        evidence = load_k3_probe_evidence(files["evidence.npz"], context=context)
        checks_passed += 1
        _authenticate_checkpoint_model_evidence(
            checkpoint,
            evidence,
            context=context,
            authenticated_run=run_config,
        )
        checks_passed += 1
        _validate_k3_bundle_summary(
            files["summary.json"],
            run_config=run_config,
            evidence=evidence,
            checkpoint=checkpoint,
            execution_provenance=execution_provenance,
        )
        checks_passed += 1
        _validate_k3_diagnostic_png(files["diagnostic.png"])
        checks_passed += 1
    except Exception as exc:
        return K3RunBundleVerificationReport(
            passed=False,
            checks_passed=checks_passed,
            checks_failed=1,
            failures=(str(exc),),
        )
    return K3RunBundleVerificationReport(
        passed=True,
        checks_passed=checks_passed,
        checks_failed=0,
        failures=(),
    )


def _verify_k3_candidate_bundle(
    output_dir: Path, *, context: K3EvidenceVerificationContext
) -> K3RunBundleVerificationReport:
    """Inspect one marked hidden transaction candidate before promotion."""
    return _verify_k3_bundle(output_dir, context=context, allow_incomplete=True)


def verify_k3_run_bundle(
    output_dir: Path, *, context: K3EvidenceVerificationContext
) -> K3RunBundleVerificationReport:
    """Independently replay one completed exact-six-file K3 bundle."""
    return _verify_k3_bundle(output_dir, context=context, allow_incomplete=False)


def _expected_members() -> set[str]:
    names = {
        "schema_version",
        "supports_claim_verdict",
        "run_config_json",
        "run_config_sha256",
        "source_config_sha256",
        "run_kind",
        "block_size",
        "n_steps",
        "probe_frequency",
        "probe_sample_size",
        "n_embd",
        "dataset_aggregate_sha256",
        "sequence_content_sha256",
        "final_step",
        "final_step_index",
        "final_update_count",
        "layer_labels",
        "target_labels",
        "scheme_keys",
        "scheme_labels",
        "estimator_name",
        "estimator_sklearn_version",
        "estimator_r2_score_force_finite",
        "estimator_fit_intercept",
        "estimator_copy_X",
        "estimator_n_jobs_is_none",
        "estimator_positive",
        "final_train_sample_indices",
        "final_train_orbital_identities",
        "final_train_start_positions",
        "final_test_sample_indices",
        "final_test_orbital_identities",
        "final_test_start_positions",
        "final_diagnostic_train_indices",
        "final_diagnostic_test_indices",
        "history_step",
        "history_step_index",
        "history_update_count",
        "history_train_sample_indices",
        "history_train_orbital_identities",
        "history_train_start_positions",
        "history_test_sample_indices",
        "history_test_orbital_identities",
        "history_test_start_positions",
        "history_diagnostic_train_indices",
        "history_diagnostic_test_indices",
        "summary_family_labels",
        "summary_paper_selected_layer_index",
        "summary_paper_tie_mask",
        "summary_paper_r2_last",
        "summary_held_out_selected_layer_index",
        "summary_held_out_tie_mask",
        "summary_held_out_training_r2_last",
        "summary_held_out_r2_last",
        "summary_paper_style_family_mean_r2_last",
        "summary_paper_style_family_minimum_r2_last",
        "summary_held_out_family_mean_r2_last",
        "summary_held_out_family_minimum_r2_last",
    }
    for split in ("train", "test"):
        names.update(
            f"final_{split}_activation_{index:02d}"
            for index in range(len(CANONICAL_HOOK_INVENTORY))
        )
        names.update(
            f"final_{split}_target_{index:02d}"
            for index in range(len(_CANONICAL_TARGETS))
        )
    for prefix in ("final", "history"):
        names.update(f"{prefix}_paper_style_{name}" for name in _PAPER_SCORE_NAMES)
        names.update(f"{prefix}_held_out_{name}" for name in _HELD_SCORE_NAMES)
    return names


EXPECTED_K3_EVIDENCE_MEMBERS = frozenset(_expected_members())


def _authenticate_verification_context(
    context: K3EvidenceVerificationContext,
) -> tuple[K3RunConfig, K3Dataset, K3SequenceData]:
    if type(context) is not K3EvidenceVerificationContext:
        raise ValueError("context must be exact K3EvidenceVerificationContext")
    if not isinstance(context.source_config_path, Path):
        raise ValueError("context source_config_path must be a Path")
    if type(context.probe_sample_size) is not int or context.probe_sample_size < 2:
        raise ValueError(
            "context probe_sample_size must be an exact integer of at least two"
        )
    run_config = authenticate_k3_run_config(
        context.run_config,
        source_config_path=context.source_config_path,
    )
    dataset = authenticate_k3_dataset(context.dataset)
    data = authenticate_k3_sequence_data(context.sequence_data)
    if (
        dataset.metadata.num_trajectories
        != _expected_k3_dataset_trajectory_count(run_config)
        or dataset.metadata.num_points_per_trajectory
        != run_config.num_points_per_trajectory
    ):
        raise ValueError("authenticated dataset metadata does not match run config")
    expected_input_time = min(
        run_config.block_size, run_config.num_points_per_trajectory - 1
    )
    expected_target_time = (
        expected_input_time
        if run_config.block_size >= run_config.num_points_per_trajectory
        else 1
    )
    if any(
        tensor.ndim != 3
        or tensor.shape[1] != expected_time
        or tensor.shape[2] != run_config.input_dim
        for tensor, expected_time in (
            (data.train_inputs, expected_input_time),
            (data.test_inputs, expected_input_time),
            (data.train_targets, expected_target_time),
            (data.test_targets, expected_target_time),
        )
    ):
        raise ValueError(
            "authenticated sequence time dimension does not match run config"
        )
    canonical_sample_size = min(1000, len(data.train_inputs))
    if (
        run_config.run_kind in ("confirmatory", "sensitivity")
        and context.probe_sample_size != canonical_sample_size
    ):
        raise ValueError(
            "confirmatory probe_sample_size must equal canonical train-row sample"
        )
    return run_config, dataset, data


def _expected_k3_probe_steps(run_config: K3RunConfig) -> tuple[int, ...]:
    steps = tuple(
        range(
            0,
            run_config.n_steps,
            run_config.probe_frequency,
        )
    )
    final_step = run_config.n_steps - 1
    if not steps or steps[-1] != final_step:
        steps += (final_step,)
    return steps


def _read_regular_bytes_at(directory_fd: int, name: str, label: str) -> bytes:
    if type(directory_fd) is not int or type(name) is not str or "/" in name:
        raise ValueError("K3 descriptor-relative read authority is malformed")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        name_before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        file_fd = os.open(name, flags, dir_fd=directory_fd)
    except OSError as exc:
        raise ValueError(f"{label} must be a regular non-symlink file") from exc
    try:
        before = os.fstat(file_fd)
        if (name_before.st_dev, name_before.st_ino) != (
            before.st_dev,
            before.st_ino,
        ) or not stat.S_ISREG(before.st_mode):
            raise ValueError(f"{label} name binding changed before reading")
        with os.fdopen(os.dup(file_fd), "rb") as handle:
            content = handle.read()
        after = os.fstat(file_fd)
        try:
            name_after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except OSError as exc:
            raise ValueError(f"{label} name binding changed while reading") from exc

        def identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
            return (
                value.st_dev,
                value.st_ino,
                value.st_mode,
                value.st_size,
                value.st_mtime_ns,
                value.st_ctime_ns,
            )

        if (
            identity(before) != identity(after)
            or (name_after.st_dev, name_after.st_ino) != (after.st_dev, after.st_ino)
            or len(content) != before.st_size
        ):
            raise ValueError(f"{label} name binding changed while reading")
        return content
    finally:
        os.close(file_fd)


def _read_regular_bytes(path: Path, label: str = "K3 evidence path") -> bytes:
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} must be a regular non-symlink file")
    no_follow = getattr(os, "O_NOFOLLOW", 0)

    def opener(raw_path: str, flags: int) -> int:
        return os.open(raw_path, flags | no_follow)

    with open(path, "rb", opener=opener) as handle:
        opened = os.fstat(handle.fileno())
        content = handle.read()
    after = path.lstat()
    if len(
        {
            (before.st_dev, before.st_ino),
            (opened.st_dev, opened.st_ino),
            (after.st_dev, after.st_ino),
        }
    ) != 1 or not stat.S_ISREG(opened.st_mode):
        raise ValueError(f"{label} identity changed while reading")
    return content


def _source_bytes(source: Path | str | bytes | bytearray | memoryview) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, (bytearray, memoryview)):
        return bytes(source)
    if isinstance(source, (str, os.PathLike)):
        return _read_regular_bytes(Path(source))
    raise TypeError("K3 evidence source must be path-like or bytes-like")


def _load_npz_arrays(content: bytes) -> dict[str, np.ndarray]:
    try:
        with zipfile.ZipFile(io.BytesIO(content), mode="r") as archive:
            members = archive.infolist()
            member_names = [member.filename for member in members]
            if len(member_names) != len(set(member_names)):
                raise ValueError("K3 evidence contains duplicate NPZ members")
            if any(
                not name.endswith(".npy") or name.count("/") for name in member_names
            ):
                raise ValueError("K3 evidence contains a malformed NPZ member name")
            logical_names = [name[:-4] for name in member_names]
            if any(
                "history" in name and ("activation" in name or "target" in name)
                for name in logical_names
            ):
                raise ValueError("historical raw activations or targets are forbidden")
            if set(logical_names) != EXPECTED_K3_EVIDENCE_MEMBERS:
                raise ValueError("K3 evidence member set is incomplete or unexpected")
            arrays: dict[str, np.ndarray] = {}
            for logical_name, member in zip(logical_names, members, strict=True):
                with archive.open(member, mode="r") as handle:
                    payload = handle.read()
                try:
                    array = np.load(io.BytesIO(payload), allow_pickle=False)
                except ValueError as exc:
                    raise ValueError("object arrays and pickle are forbidden") from exc
                if type(array) is not np.ndarray or array.dtype.hasobject:
                    raise ValueError("object arrays and pickle are forbidden")
                arrays[logical_name] = array
    except (OSError, zipfile.BadZipFile) as exc:
        raise ValueError("K3 evidence is not a readable NPZ archive") from exc
    return arrays


def _require_array(
    arrays: Mapping[str, np.ndarray],
    name: str,
    *,
    dtype: np.dtype[object] | type[np.generic],
    shape: tuple[int, ...],
) -> np.ndarray:
    value = arrays[name]
    if value.dtype != np.dtype(dtype) or value.shape != shape:
        raise ValueError(f"K3 evidence dtype or shape mismatch for {name}")
    return value


def _exact_text(
    array: np.ndarray, shape: tuple[int, ...], label: str
) -> tuple[str, ...]:
    if array.dtype.kind != "U" or array.shape != shape:
        raise ValueError(f"K3 evidence text inventory malformed for {label}")
    return tuple(str(value) for value in array.reshape(-1))


def _exact_scalar_text(array: np.ndarray, label: str) -> str:
    values = _exact_text(array, (), label)
    return values[0]


def _validate_run_binding(
    arrays: Mapping[str, np.ndarray],
    *,
    context: K3EvidenceVerificationContext,
    run_config: K3RunConfig,
    dataset: K3Dataset,
    sequence_data: K3SequenceData,
) -> None:
    run_json = canonical_k3_run_config_json(run_config)
    expected_text = {
        "run_config_json": run_json,
        "run_config_sha256": canonical_k3_run_config_sha256(run_config),
        "source_config_sha256": run_config.source_config_sha256,
        "run_kind": run_config.run_kind,
        "dataset_aggregate_sha256": dataset.manifest.aggregate_sha256,
        "sequence_content_sha256": sequence_data._content_sha256,
    }
    expected_integers = {
        "block_size": run_config.block_size,
        "n_steps": run_config.n_steps,
        "probe_frequency": run_config.probe_frequency,
        "probe_sample_size": context.probe_sample_size,
        "n_embd": run_config.n_embd,
    }
    try:
        text_matches = all(
            _exact_scalar_text(arrays[name], name) == expected
            for name, expected in expected_text.items()
        )
        integer_matches = all(
            int(_require_array(arrays, name, dtype=np.int64, shape=())) == expected
            for name, expected in expected_integers.items()
        )
    except ValueError as exc:
        raise ValueError("authenticated run binding metadata is malformed") from exc
    if not text_matches or not integer_matches:
        raise ValueError("authenticated run binding does not match external context")


def _validate_metadata(
    arrays: Mapping[str, np.ndarray], run_config: K3RunConfig
) -> tuple[int, int, int]:
    schema = _require_array(arrays, "schema_version", dtype=np.int64, shape=())
    if int(schema) != K3_EVIDENCE_SCHEMA_VERSION:
        raise ValueError("K3 evidence schema version mismatch")
    verdict = _require_array(arrays, "supports_claim_verdict", dtype=np.bool_, shape=())
    if bool(verdict):
        raise ValueError("one K3 run cannot support a claim verdict")
    step = int(_require_array(arrays, "final_step", dtype=np.int64, shape=()))
    step_index = int(
        _require_array(arrays, "final_step_index", dtype=np.int64, shape=())
    )
    update_count = int(
        _require_array(arrays, "final_update_count", dtype=np.int64, shape=())
    )
    if step < 0 or step != step_index or update_count != step + 1:
        raise ValueError("final step/update aliases disagree")
    if step != run_config.n_steps - 1 or update_count != run_config.n_steps:
        raise ValueError("final step does not match authenticated run n_steps")
    if (
        _exact_text(arrays["layer_labels"], (len(CANONICAL_HOOK_INVENTORY),), "layers")
        != CANONICAL_HOOK_INVENTORY
    ):
        raise ValueError("canonical layer inventory or order drifted")
    if (
        _exact_text(arrays["target_labels"], (len(_CANONICAL_TARGETS),), "targets")
        != _CANONICAL_TARGETS
    ):
        raise ValueError("canonical target inventory or order drifted")
    if (
        _exact_text(arrays["scheme_keys"], (2,), "scheme keys")
        != _CANONICAL_SCHEME_KEYS
    ):
        raise ValueError("canonical scheme inventory or order drifted")
    if _exact_text(arrays["scheme_labels"], (2,), "scheme labels") != (
        _CANONICAL_SCHEME_LABELS
    ):
        raise ValueError("canonical scheme labels drifted")
    expected_estimator = {
        "estimator_name": "sklearn.linear_model.LinearRegression",
        "estimator_sklearn_version": version("scikit-learn"),
    }
    for name, expected in expected_estimator.items():
        if _exact_scalar_text(arrays[name], name) != expected:
            raise ValueError(f"malformed estimator metadata: {name}")
    for name in (
        "estimator_r2_score_force_finite",
        "estimator_fit_intercept",
        "estimator_copy_X",
        "estimator_n_jobs_is_none",
    ):
        if not bool(_require_array(arrays, name, dtype=np.bool_, shape=())):
            raise ValueError(f"malformed estimator metadata: {name}")
    if bool(_require_array(arrays, "estimator_positive", dtype=np.bool_, shape=())):
        raise ValueError("malformed estimator metadata: estimator_positive")
    return step, step_index, update_count


def _validate_provenance(
    arrays: Mapping[str, np.ndarray],
    step: int,
    *,
    run_config: K3RunConfig,
    probe_sample_size: int,
) -> tuple[int, int, int]:
    train_samples = arrays["final_train_sample_indices"]
    test_samples = arrays["final_test_sample_indices"]
    if (
        train_samples.dtype != np.int64
        or test_samples.dtype != np.int64
        or train_samples.ndim != 1
        or test_samples.ndim != 1
        or len(train_samples) != probe_sample_size
        or len(test_samples) != probe_sample_size
        or not np.array_equal(train_samples, test_samples)
    ):
        raise ValueError("train/test sequence-row mapping is unequal")
    sample_count = len(train_samples)
    for split in ("train", "test"):
        for suffix in ("sample_indices", "orbital_identities", "start_positions"):
            vector = _require_array(
                arrays,
                f"final_{split}_{suffix}",
                dtype=np.int64,
                shape=(sample_count,),
            )
            if bool((vector < 0).any()):
                raise ValueError("final sample provenance values must be nonnegative")
    if set(map(int, arrays["final_train_orbital_identities"])) & set(
        map(int, arrays["final_test_orbital_identities"])
    ):
        raise ValueError("train/test orbital identities overlap")
    for split in ("train", "test"):
        vector = arrays[f"final_diagnostic_{split}_indices"]
        if vector.dtype != np.int64 or vector.ndim != 1 or bool((vector < 0).any()):
            raise ValueError("diagnostic indices are malformed")

    history_step = arrays["history_step"]
    history_count = len(history_step) if history_step.ndim == 1 else 0
    for name in ("history_step", "history_step_index", "history_update_count"):
        _require_array(arrays, name, dtype=np.int64, shape=(history_count,))
    if history_count < 1:
        raise ValueError("historical probe curve must not be empty")
    expected_steps = np.asarray(_expected_k3_probe_steps(run_config), dtype=np.int64)
    if (
        not np.array_equal(history_step, expected_steps)
        or not np.array_equal(history_step, arrays["history_step_index"])
        or not np.array_equal(arrays["history_update_count"], history_step + 1)
        or bool((history_step < 0).any())
        or (history_count > 1 and not bool(np.all(np.diff(history_step) > 0)))
        or int(history_step[-1]) != step
    ):
        raise ValueError("historical probe schedule or step/update aliases disagree")
    for split in ("train", "test"):
        for suffix in ("sample_indices", "orbital_identities", "start_positions"):
            matrix = _require_array(
                arrays,
                f"history_{split}_{suffix}",
                dtype=np.int64,
                shape=(history_count, sample_count),
            )
            if bool((matrix < 0).any()):
                raise ValueError("historical sample provenance must be nonnegative")
        diagnostic_count = len(arrays[f"final_diagnostic_{split}_indices"])
        matrix = _require_array(
            arrays,
            f"history_diagnostic_{split}_indices",
            dtype=np.int64,
            shape=(history_count, diagnostic_count),
        )
        if bool((matrix < 0).any()):
            raise ValueError("historical diagnostic indices must be nonnegative")
        for suffix in ("sample_indices", "orbital_identities", "start_positions"):
            if not np.array_equal(
                arrays[f"history_{split}_{suffix}"][-1],
                arrays[f"final_{split}_{suffix}"],
            ):
                raise ValueError(
                    "final historical provenance differs from final evidence"
                )
        if not np.array_equal(
            arrays[f"history_diagnostic_{split}_indices"][-1],
            arrays[f"final_diagnostic_{split}_indices"],
        ):
            raise ValueError("final historical diagnostics differ from final evidence")
    if not np.array_equal(
        arrays["history_train_sample_indices"],
        arrays["history_test_sample_indices"],
    ):
        raise ValueError("historical train/test sequence-row mapping is unequal")
    for curve_index in range(history_count):
        if set(map(int, arrays["history_train_orbital_identities"][curve_index])) & set(
            map(int, arrays["history_test_orbital_identities"][curve_index])
        ):
            raise ValueError("historical train/test orbital identities overlap")
    return sample_count, history_count, len(arrays["final_diagnostic_train_indices"])


def _validate_raw_arrays(
    arrays: Mapping[str, np.ndarray],
    sample_count: int,
    *,
    run_config: K3RunConfig,
) -> tuple[int, int]:
    time_steps: int | None = None
    n_embd: int | None = None
    for split in ("train", "test"):
        for index, layer in enumerate(CANONICAL_HOOK_INVENTORY):
            value = arrays[f"final_{split}_activation_{index:02d}"]
            if (
                value.dtype != np.float32
                or value.ndim != 3
                or value.shape[0] != sample_count
            ):
                raise ValueError(
                    f"activation dtype or shape mismatch for {split}/{layer}"
                )
            if value.shape[1] < 1 or value.shape[2] < 1:
                raise ValueError(f"empty activation dimension for {split}/{layer}")
            if time_steps is None:
                time_steps = value.shape[1]
            elif value.shape[1] != time_steps:
                raise ValueError("activation time dimensions disagree")
            if not layer.endswith("_mlp_hidden") and n_embd is None:
                n_embd = value.shape[2]
            assert n_embd is not None
            expected_width = 4 * n_embd if layer.endswith("_mlp_hidden") else n_embd
            if value.shape[2] != expected_width:
                raise ValueError(
                    f"activation feature width mismatch for {split}/{layer}"
                )
    assert time_steps is not None and n_embd is not None
    expected_time_steps = min(
        run_config.block_size,
        run_config.num_points_per_trajectory - 1,
    )
    if time_steps != expected_time_steps or n_embd != run_config.n_embd:
        raise ValueError("activation dimensions do not match authenticated run")
    for split in ("train", "test"):
        for index, target in enumerate(_CANONICAL_TARGETS):
            value = _require_array(
                arrays,
                f"final_{split}_target_{index:02d}",
                dtype=np.float64,
                shape=(sample_count, time_steps),
            )
            if (
                float(np.ptp(value.reshape(-1))) == 0.0
                or float(np.ptp(value[:, -1])) == 0.0
            ):
                raise ValueError(f"constant target is invalid for {split}/{target}")
    for name, value in arrays.items():
        if value.dtype.kind in "fc" and not bool(np.isfinite(value).all()):
            raise ValueError(f"nonfinite K3 evidence values in {name}")
    return time_steps, n_embd


def _validate_trusted_sequence_rows(
    arrays: Mapping[str, np.ndarray],
    *,
    sequence_data: K3SequenceData,
) -> None:
    for split in ("train", "test"):
        trusted_identities = getattr(sequence_data, f"{split}_orbital_identities")
        trusted_starts = getattr(sequence_data, f"{split}_start_positions")
        for prefix in ("final", "history"):
            sample_indices = arrays[f"{prefix}_{split}_sample_indices"]
            if (
                bool((sample_indices < 0).any())
                or bool((sample_indices >= len(trusted_identities)).any())
                or not np.array_equal(
                    arrays[f"{prefix}_{split}_orbital_identities"],
                    trusted_identities[sample_indices],
                )
                or not np.array_equal(
                    arrays[f"{prefix}_{split}_start_positions"],
                    trusted_starts[sample_indices],
                )
            ):
                raise ValueError(
                    f"{prefix} {split} provenance does not match trusted sequence row"
                )
        trusted_orbit_count = len(np.unique(trusted_identities))
        for prefix in ("final", "history"):
            diagnostic_indices = arrays[f"{prefix}_diagnostic_{split}_indices"]
            if bool((diagnostic_indices < 0).any()) or bool(
                (diagnostic_indices >= trusted_orbit_count).any()
            ):
                raise ValueError(
                    f"{prefix} {split} index exceeds trusted diagnostic orbit range"
                )


def _independent_physical_targets(
    positions: np.ndarray,
    orbital_identities: np.ndarray,
    *,
    dataset: K3Dataset,
) -> dict[str, np.ndarray]:
    x = positions[:, :, 0]
    y = positions[:, :, 1]
    radius = np.sqrt(x**2 + y**2)
    radius_cubed = radius**3
    safe_radius_cubed = np.where(radius_cubed < 1e-10, 1e-10, radius_cubed)
    force_x = -x / safe_radius_cubed
    force_y = -y / safe_radius_cubed
    force_magnitude = np.sqrt(force_x**2 + force_y**2)
    targets = {
        "F_magnitude": force_magnitude,
        "F_direction_x": force_x / force_magnitude,
        "F_direction_y": force_y / force_magnitude,
        "Fx": force_x,
        "Fy": force_y,
        "r": radius,
        "inv_r": 1.0 / np.where(radius < 1e-10, 1e-10, radius),
        "r_squared": radius**2,
        "inv_r_squared": 1.0 / np.where(radius**2 < 1e-10, 1e-10, radius**2),
        "inv_r_cubed": 1.0 / np.where(radius**3 < 1e-10, 1e-10, radius**3),
        "x": x,
        "y": y,
    }
    geometry_names = _CANONICAL_TARGETS[12:23]
    key_indices = {
        name: dataset.orbital_parameters.keys.index(name) for name in geometry_names
    }
    for name in geometry_names:
        per_sample = dataset.orbital_parameters.values[
            orbital_identities,
            key_indices[name],
        ]
        targets[name] = np.repeat(per_sample[:, None], positions.shape[1], axis=1)
    targets["1/a"] = 1.0 / targets["a"]
    targets["1/a^2"] = 1.0 / (targets["a"] ** 2)
    targets["1/b"] = 1.0 / targets["b"]
    targets["1/b^2"] = 1.0 / (targets["b"] ** 2)
    if tuple(targets) != _CANONICAL_TARGETS or any(
        not bool(np.isfinite(value).all()) for value in targets.values()
    ):
        raise ValueError("trusted physical target reconstruction failed")
    return targets


def _validate_trusted_physical_targets(
    arrays: Mapping[str, np.ndarray],
    *,
    dataset: K3Dataset,
    sequence_data: K3SequenceData,
) -> None:
    for split in ("train", "test"):
        sample_indices = arrays[f"final_{split}_sample_indices"]
        positions = (
            getattr(sequence_data, f"{split}_inputs")[sample_indices]
            .detach()
            .cpu()
            .contiguous()
            .numpy()
        )
        orbital_identities = arrays[f"final_{split}_orbital_identities"]
        expected_targets = _independent_physical_targets(
            positions,
            orbital_identities,
            dataset=dataset,
        )
        for target_index, target in enumerate(_CANONICAL_TARGETS):
            observed = arrays[f"final_{split}_target_{target_index:02d}"]
            expected = np.asarray(expected_targets[target], dtype=np.float64)
            if not np.array_equal(observed, expected):
                raise ValueError(
                    f"final {split} {target} does not match trusted physical target"
                )


def _validate_score_shapes(
    arrays: Mapping[str, np.ndarray], history_count: int
) -> None:
    final_shape = (len(CANONICAL_HOOK_INVENTORY), len(_CANONICAL_TARGETS))
    history_shape = (history_count, *final_shape)
    for prefix, shape in (("final", final_shape), ("history", history_shape)):
        for name in _PAPER_SCORE_NAMES:
            _require_array(
                arrays, f"{prefix}_paper_style_{name}", dtype=np.float64, shape=shape
            )
        for name in _HELD_SCORE_NAMES:
            _require_array(
                arrays, f"{prefix}_held_out_{name}", dtype=np.float64, shape=shape
            )
    for name in (*_PAPER_SCORE_NAMES, *_HELD_SCORE_NAMES):
        family = "paper_style" if name in _PAPER_SCORE_NAMES else "held_out"
        if not np.array_equal(
            arrays[f"history_{family}_{name}"][-1], arrays[f"final_{family}_{name}"]
        ):
            raise ValueError("final historical score tables differ from final evidence")


def _assert_scores_close(
    observed: tuple[float, ...], expected: tuple[float, ...], label: str
) -> None:
    if not bool(np.allclose(observed, expected, rtol=1e-10, atol=1e-10)):
        raise ValueError(f"stored final probe score does not replay for {label}")


def _replay_final_scores(
    arrays: Mapping[str, np.ndarray], sample_count: int, time_steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    estimator_kwargs = {
        "fit_intercept": True,
        "copy_X": True,
        "n_jobs": None,
        "positive": False,
    }
    score_shape = (len(CANONICAL_HOOK_INVENTORY), len(_CANONICAL_TARGETS))
    paper_last = np.empty(score_shape, dtype=np.float64)
    held_training_last = np.empty(score_shape, dtype=np.float64)
    held_last = np.empty(score_shape, dtype=np.float64)
    for layer_index, layer in enumerate(CANONICAL_HOOK_INVENTORY):
        train_activation = arrays[f"final_train_activation_{layer_index:02d}"]
        test_activation = arrays[f"final_test_activation_{layer_index:02d}"]
        train_all = train_activation.reshape(sample_count * time_steps, -1)
        test_all = test_activation.reshape(sample_count * time_steps, -1)
        train_last = train_activation[:, -1, :]
        test_last = test_activation[:, -1, :]
        for target_index, target in enumerate(_CANONICAL_TARGETS):
            train_target = arrays[f"final_train_target_{target_index:02d}"]
            test_target = arrays[f"final_test_target_{target_index:02d}"]
            all_probe = LinearRegression(**estimator_kwargs).fit(
                train_all, train_target.reshape(-1)
            )
            last_probe = LinearRegression(**estimator_kwargs).fit(
                train_last, train_target[:, -1]
            )
            recomputed = (
                float(all_probe.score(train_all, train_target.reshape(-1))),
                float(last_probe.score(train_last, train_target[:, -1])),
                float(all_probe.score(test_all, test_target.reshape(-1))),
                float(last_probe.score(test_last, test_target[:, -1])),
            )
            observed = (
                float(arrays["final_paper_style_r2"][layer_index, target_index]),
                float(arrays["final_paper_style_r2_last"][layer_index, target_index]),
                float(arrays["final_held_out_held_out_r2"][layer_index, target_index]),
                float(
                    arrays["final_held_out_held_out_r2_last"][layer_index, target_index]
                ),
            )
            _assert_scores_close(observed, recomputed, f"{layer}/{target}")
            training_observed = (
                float(arrays["final_held_out_training_r2"][layer_index, target_index]),
                float(
                    arrays["final_held_out_training_r2_last"][layer_index, target_index]
                ),
            )
            _assert_scores_close(
                training_observed, recomputed[:2], f"held-out training {layer}/{target}"
            )
            paper_last[layer_index, target_index] = recomputed[1]
            held_training_last[layer_index, target_index] = recomputed[1]
            held_last[layer_index, target_index] = recomputed[3]
    return paper_last, held_training_last, held_last


def _validate_summary(
    arrays: Mapping[str, np.ndarray],
    replayed_scores: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    target_count = len(_CANONICAL_TARGETS)
    layer_count = len(CANONICAL_HOOK_INVENTORY)
    if _exact_text(arrays["summary_family_labels"], (2,), "summary families") != (
        _FAMILY_LABELS
    ):
        raise ValueError("summary family inventory drifted")
    paper_last, held_training, held_last = replayed_scores
    paper_selected = np.argmax(paper_last, axis=0).astype(np.int64)
    held_selected = np.argmax(held_training, axis=0).astype(np.int64)
    paper_best = paper_last[paper_selected, np.arange(target_count)]
    held_training_best = held_training[held_selected, np.arange(target_count)]
    held_best = held_last[held_selected, np.arange(target_count)]
    paper_ties = (paper_last == paper_best[None, :]).T
    held_ties = (held_training == held_training_best[None, :]).T
    exact_summary = {
        "summary_paper_selected_layer_index": (
            paper_selected,
            np.int64,
            (target_count,),
        ),
        "summary_paper_tie_mask": (paper_ties, np.bool_, (target_count, layer_count)),
        "summary_held_out_selected_layer_index": (
            held_selected,
            np.int64,
            (target_count,),
        ),
        "summary_held_out_tie_mask": (held_ties, np.bool_, (target_count, layer_count)),
    }
    for name, (expected, dtype, shape) in exact_summary.items():
        observed = _require_array(arrays, name, dtype=dtype, shape=shape)
        if not np.array_equal(observed, expected):
            raise ValueError(
                f"canonical first-tie selection or tie set mismatch in {name}"
            )
    score_summary = {
        "summary_paper_r2_last": paper_best,
        "summary_held_out_training_r2_last": held_training_best,
        "summary_held_out_r2_last": held_best,
    }
    for name, expected in score_summary.items():
        observed = _require_array(arrays, name, dtype=np.float64, shape=(target_count,))
        if not bool(np.allclose(observed, expected, rtol=1e-12, atol=1e-12)):
            raise ValueError(f"persisted target summary mismatch in {name}")
    target_indices = {name: index for index, name in enumerate(_CANONICAL_TARGETS)}
    for scheme, target_scores in (("paper_style", paper_best), ("held_out", held_best)):
        family_values = [
            np.asarray([target_scores[target_indices[name]] for name in family])
            for family in _FAMILY_TARGETS
        ]
        expected_mean = np.asarray([float(np.mean(value)) for value in family_values])
        expected_minimum = np.asarray([float(np.min(value)) for value in family_values])
        for reduction, expected in (
            ("mean", expected_mean),
            ("minimum", expected_minimum),
        ):
            name = f"summary_{scheme}_family_{reduction}_r2_last"
            observed = _require_array(arrays, name, dtype=np.float64, shape=(2,))
            if not bool(np.allclose(observed, expected, rtol=1e-12, atol=1e-12)):
                raise ValueError(f"persisted family summary mismatch in {name}")


def load_k3_probe_evidence(
    source: Path | str | bytes | bytearray | memoryview,
    *,
    context: K3EvidenceVerificationContext,
) -> K3VerifiedEvidence:
    """Safely load, structurally validate, and independently replay K3 evidence."""
    run_config, dataset, sequence_data = _authenticate_verification_context(context)
    arrays = _load_npz_arrays(_source_bytes(source))
    _validate_run_binding(
        arrays,
        context=context,
        run_config=run_config,
        dataset=dataset,
        sequence_data=sequence_data,
    )
    step, step_index, update_count = _validate_metadata(arrays, run_config)
    sample_count, history_count, _ = _validate_provenance(
        arrays,
        step,
        run_config=run_config,
        probe_sample_size=context.probe_sample_size,
    )
    _validate_trusted_sequence_rows(arrays, sequence_data=sequence_data)
    time_steps, _ = _validate_raw_arrays(arrays, sample_count, run_config=run_config)
    _validate_trusted_physical_targets(
        arrays,
        dataset=dataset,
        sequence_data=sequence_data,
    )
    _validate_score_shapes(arrays, history_count)
    replayed_scores = _replay_final_scores(arrays, sample_count, time_steps)
    _validate_summary(arrays, replayed_scores)
    frozen_arrays = MappingProxyType(
        {name: value.copy() for name, value in arrays.items()}
    )
    for value in frozen_arrays.values():
        value.flags.writeable = False
    return K3VerifiedEvidence(
        step=step,
        step_index=step_index,
        update_count=update_count,
        history_count=history_count,
        supports_claim_verdict=False,
        arrays=frozen_arrays,
    )


def verify_k3_probe_evidence(
    source: Path | str | bytes | bytearray | memoryview,
    *,
    context: K3EvidenceVerificationContext,
) -> K3EvidenceVerificationReport:
    """Convert malformed evidence and replay mismatches into a failed report."""
    try:
        load_k3_probe_evidence(source, context=context)
    except Exception as exc:  # noqa: BLE001 - verifier failures are data, not crashes.
        return K3EvidenceVerificationReport(
            passed=False,
            checks_passed=0,
            checks_failed=1,
            failures=(f"verification raised {type(exc).__name__}: {exc}",),
        )
    return K3EvidenceVerificationReport(
        passed=True,
        checks_passed=1,
        checks_failed=0,
        failures=(),
    )
