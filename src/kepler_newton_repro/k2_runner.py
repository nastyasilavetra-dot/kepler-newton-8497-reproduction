from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import platform
import resource
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import CodeType, ModuleType
from typing import Any, cast

import matplotlib
import numpy as np
import scipy
import torch

import kepler_newton_repro.k2 as k2_module
import kepler_newton_repro.upstream as upstream_module

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from kepler_newton_repro.k2 import (
    CANONICAL_UPSTREAM_MANIFEST_SHA256,
    K2RunConfig,
    evaluate_generated_trajectories,
    generate_position_trajectories,
    learning_rate_for_step,
    load_k2_experiment_config,
    sample_orbital_parameters,
)
from kepler_newton_repro.upstream import load_manifest_bytes, verify_upstream

HARNESS_RELATIVE_PATHS = (
    "configs/k2_noise.json",
    "references/upstream.json",
    "scripts/run_k2.py",
    "scripts/verify_k2_run.py",
    "src/kepler_newton_repro/k2.py",
    "src/kepler_newton_repro/k2_runner.py",
    "src/kepler_newton_repro/k2_verify.py",
    "src/kepler_newton_repro/upstream.py",
)
PINNED_SOURCE_FILENAMES = (
    "model_cv.py",
    "generate_kepler_cv.py",
    "kepler_cv.py",
)
TRACKIO_REMOTE_ENVIRONMENT_KEYS = (
    "TRACKIO_SPACE_ID",
    "TRACKIO_SERVER_URL",
    "TRACKIO_BUCKET_ID",
    "TRACKIO_DATASET_ID",
    "SPACE_REPO_NAME",
)
CANONICAL_PROJECT_ROOT = Path(__file__).resolve().parents[2]
INCOMPLETE_MARKER = ".k2-incomplete"


@dataclass(frozen=True)
class K2Sources:
    model_module: ModuleType
    generator_module: ModuleType
    training_module: ModuleType
    commit: str
    upstream_root: Path
    manifest_path: Path
    pinned_source_sha256: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class K2TrainingResult:
    train_losses: np.ndarray
    test_losses: np.ndarray
    learning_rates: np.ndarray
    final_test_indices: np.ndarray


def create_k2_model(model_module: ModuleType, config: K2RunConfig) -> Any:
    """Instantiate the pinned continuous GPT for one K2 run."""
    torch.manual_seed(config.seed)
    model_config = model_module.GPTConfigCV(
        block_size=config.num_points_per_trajectory,
        n_layer=config.n_layer,
        n_head=config.n_head,
        n_embd=config.n_embd,
        dropout=0.0,
        bias=True,
        input_dim=2,
        attention_alpha=0.0,
    )
    return model_module.GPTCV(model_config).to(config.device)


def hash_model_state(model: Any) -> str:
    """Hash ordered model tensors with names, dtypes, shapes, and raw bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(str(tuple(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def generate_k2_predictions(
    model: Any,
    trajectories: np.ndarray,
    *,
    config: K2RunConfig,
    batch_size: int,
) -> np.ndarray:
    """Free-run the model from the fixed conditioning prefix in bounded batches."""
    model.eval()
    generated_batches: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(trajectories), batch_size):
            stop = min(start + batch_size, len(trajectories))
            conditioning = torch.as_tensor(
                trajectories[start:stop, : config.conditioning_points],
                dtype=torch.float32,
                device=config.device,
            )
            generated = model.generate(
                conditioning, max_new_tokens=config.generated_points
            )
            generated_batches.append(generated.detach().cpu().numpy())
    return np.concatenate(generated_batches, axis=0)


def train_k2_updates(
    model: Any,
    train_trajectories: np.ndarray,
    test_trajectories: np.ndarray,
    *,
    config: K2RunConfig,
) -> K2TrainingResult:
    """Train the released K2 objective without unrelated periodic probing."""
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    train_tensor = torch.as_tensor(train_trajectories, dtype=torch.float32)
    test_tensor = torch.as_tensor(test_trajectories, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.initial_lr,
        betas=(config.optimizer_beta1, config.optimizer_beta2),
        eps=config.optimizer_epsilon,
        weight_decay=config.weight_decay,
    )
    train_losses = np.empty(config.n_steps, dtype=np.float64)
    test_losses = np.empty(config.n_steps, dtype=np.float64)
    learning_rates = np.empty(config.n_steps, dtype=np.float64)
    final_test_indices = np.empty(0, dtype=np.int64)

    for step in range(config.n_steps):
        learning_rate = learning_rate_for_step(config, step)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = learning_rate
        learning_rates[step] = learning_rate

        train_indices = torch.randint(0, len(train_tensor), (config.batch_size,))
        train_batch = train_tensor[train_indices].to(config.device)
        train_inputs = train_batch[:, :-1, :]
        targets = train_batch[:, 1:, :]
        noisy_inputs = train_inputs + (
            torch.randn_like(train_inputs) * config.noise_scale
        )

        model.train()
        optimizer.zero_grad()
        _, loss = model(noisy_inputs, targets)
        loss.backward()
        optimizer.step()
        train_losses[step] = float(loss.detach().cpu())

        test_indices = torch.randint(0, len(test_tensor), (config.batch_size,))
        final_test_indices = test_indices.numpy().astype(np.int64, copy=True)
        test_batch = test_tensor[test_indices].to(config.device)
        with torch.no_grad():
            _, test_loss = model(test_batch[:, :-1, :], test_batch[:, 1:, :])
        test_losses[step] = float(test_loss.detach().cpu())

    return K2TrainingResult(
        train_losses=train_losses,
        test_losses=test_losses,
        learning_rates=learning_rates,
        final_test_indices=final_test_indices,
    )


class _AuthenticatedSourceLoader(importlib.machinery.SourceFileLoader):
    """Compile only already-authenticated source bytes; never consult bytecode caches."""

    def __init__(self, module_name: str, path: Path, source_bytes: bytes) -> None:
        super().__init__(module_name, str(path))
        self._authenticated_source_bytes = source_bytes

    def get_code(self, fullname: str) -> Any:
        if fullname != self.name:
            raise ImportError(f"loader for {self.name!r} cannot load {fullname!r}")
        return self.source_to_code(self._authenticated_source_bytes, self.path)


def _load_module(module_name: str, path: Path, source_bytes: bytes) -> ModuleType:
    loader = _AuthenticatedSourceLoader(module_name, path, source_bytes)
    spec = importlib.util.spec_from_loader(module_name, loader, origin=str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create authenticated import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    missing = object()
    previous = sys.modules.get(module_name, missing)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous is missing:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous
    return module


def _read_authenticated_source(
    path: Path,
    *,
    relative_path: str,
    expected_sha256: str,
) -> bytes:
    try:
        before = path.lstat()
    except OSError as exc:
        raise RuntimeError(
            f"cannot inspect pinned source {relative_path}: {exc}"
        ) from exc
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise RuntimeError(f"pinned source is not a regular file: {relative_path}")
    no_follow = getattr(os, "O_NOFOLLOW", 0)

    def opener(raw_path: str, flags: int) -> int:
        return os.open(raw_path, flags | no_follow)

    try:
        with open(path, "rb", opener=opener) as handle:
            opened = os.fstat(handle.fileno())
            source_bytes = handle.read()
        after = path.lstat()
    except OSError as exc:
        raise RuntimeError(
            f"cannot safely read pinned source {relative_path}: {exc}"
        ) from exc
    identities = {
        (before.st_dev, before.st_ino),
        (opened.st_dev, opened.st_ino),
        (after.st_dev, after.st_ino),
    }
    if len(identities) != 1 or not stat.S_ISREG(opened.st_mode):
        raise RuntimeError(f"pinned source changed while reading: {relative_path}")
    actual_sha256 = hashlib.sha256(source_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            f"pinned source SHA-256 mismatch for {relative_path}: "
            f"expected {expected_sha256}, got {actual_sha256}"
        )
    return source_bytes


def load_verified_k2_sources(upstream_root: Path, manifest_path: Path) -> K2Sources:
    """Execute only exact source bytes authenticated by the canonical manifest."""
    upstream_root = upstream_root.resolve()
    manifest_path = Path(os.path.abspath(manifest_path))
    try:
        manifest_bytes = _read_authenticated_source(
            manifest_path,
            relative_path="references/upstream.json",
            expected_sha256=CANONICAL_UPSTREAM_MANIFEST_SHA256,
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"upstream manifest SHA-256 authentication failed: {exc}"
        ) from exc
    manifest = load_manifest_bytes(manifest_bytes, source=str(manifest_path))
    report = verify_upstream(manifest, upstream_root)
    manifest_hashes = {entry.path: entry.sha256 for entry in manifest.files}
    authenticated_sources = {
        filename: _read_authenticated_source(
            upstream_root / filename,
            relative_path=filename,
            expected_sha256=manifest_hashes[filename],
        )
        for filename in PINNED_SOURCE_FILENAMES
    }
    model_module = _load_module(
        "_kepler_newton_k2_model_cv",
        upstream_root / "model_cv.py",
        authenticated_sources["model_cv.py"],
    )
    generator_module = _load_module(
        "_kepler_newton_k2_generator",
        upstream_root / "generate_kepler_cv.py",
        authenticated_sources["generate_kepler_cv.py"],
    )
    missing_model_cv = object()
    previous_model_cv = sys.modules.get("model_cv", missing_model_cv)
    sys.modules["model_cv"] = model_module
    try:
        training_module = _load_module(
            "_kepler_newton_k2_training",
            upstream_root / "kepler_cv.py",
            authenticated_sources["kepler_cv.py"],
        )
    finally:
        if previous_model_cv is missing_model_cv:
            sys.modules.pop("model_cv", None)
        else:
            sys.modules["model_cv"] = cast(Any, previous_model_cv)
    verify_upstream(manifest, upstream_root)
    pinned_source_sha256 = tuple(
        (filename, manifest_hashes[filename]) for filename in PINNED_SOURCE_FILENAMES
    )
    return K2Sources(
        model_module=model_module,
        generator_module=generator_module,
        training_module=training_module,
        commit=report.commit,
        upstream_root=upstream_root,
        manifest_path=manifest_path,
        pinned_source_sha256=pinned_source_sha256,
    )


@dataclass(frozen=True)
class K2RunResult:
    output_dir: Path
    config_path: Path
    summary_path: Path
    evidence_path: Path
    checkpoint_path: Path
    diagnostic_path: Path
    manifest_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_metadata(array: np.ndarray) -> dict[str, object]:
    contiguous = np.ascontiguousarray(array)
    return {
        "sha256": hashlib.sha256(contiguous.tobytes(order="C")).hexdigest(),
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "finite": bool(np.isfinite(contiguous).all()),
    }


def _assert_runtime_harness_matches_source() -> None:
    """Detect stale/mismatched bytecode for every evidence-critical harness callable."""
    critical_modules: tuple[tuple[ModuleType, tuple[Any, ...]], ...] = (
        (
            sys.modules[__name__],
            (
                load_verified_k2_sources,
                validate_k2_run_config,
                _execute_k2_run_body,
                execute_k2_run,
            ),
        ),
        (
            k2_module,
            (
                k2_module.K2ExperimentConfig.confirmatory_run,
                k2_module.load_k2_experiment_config,
                k2_module.generate_position_trajectories,
                k2_module.evaluate_generated_trajectories,
            ),
        ),
        (
            upstream_module,
            (
                upstream_module.load_manifest_bytes,
                upstream_module.verify_upstream,
            ),
        ),
    )
    for module, callables in critical_modules:
        module_path = getattr(module, "__file__", None)
        if not isinstance(module_path, str):
            raise TypeError(
                f"critical harness module {module.__name__} has no source path"
            )
        source_bytes = Path(module_path).read_bytes()
        root_code = compile(
            source_bytes,
            module_path,
            "exec",
            dont_inherit=True,
            optimize=sys.flags.optimize,
        )
        compiled_codes: dict[str, CodeType] = {}

        def collect(code: CodeType, code_map: dict[str, CodeType]) -> None:
            code_map[code.co_qualname] = code
            for constant in code.co_consts:
                if isinstance(constant, CodeType):
                    collect(constant, code_map)

        collect(root_code, compiled_codes)
        for callable_object in callables:
            runtime_code = getattr(callable_object, "__code__", None)
            expected_code = compiled_codes.get(callable_object.__qualname__)
            if runtime_code is None or runtime_code != expected_code:
                raise RuntimeError(
                    "executing harness bytecode differs from source for "
                    f"{module.__name__}.{callable_object.__qualname__}"
                )


def _peak_rss_bytes() -> int:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(raw if sys.platform == "darwin" else raw * 1024)


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _find_trackio_logbook(workdir: Path) -> Path | None:
    resolved = workdir.resolve()
    for directory in (resolved, *resolved.parents):
        candidate = directory / ".trackio"
        if (candidate / "logbook" / "pages" / "index.md").is_file():
            return candidate
    return None


def assert_trackio_isolated(
    project_root: Path, *, current_workdir: Path | None = None
) -> None:
    """Refuse every inherited Trackio route that can publish or mutate a logbook."""
    inherited_remote = [
        key for key in TRACKIO_REMOTE_ENVIRONMENT_KEYS if os.environ.get(key)
    ]
    if inherited_remote:
        raise RuntimeError(
            "Trackio remote-target environment is forbidden for local K2 tracking: "
            + ", ".join(inherited_remote)
        )
    workdir = (current_workdir or Path.cwd()).resolve()
    discovered_logbook = _find_trackio_logbook(workdir)
    if discovered_logbook is not None:
        root = project_root.resolve()
        location = (
            "project" if discovered_logbook == root / ".trackio" else "unrelated parent"
        )
        raise RuntimeError(
            f"discovered Trackio logbook at {discovered_logbook} ({location}); "
            "run from an isolated working directory or disable Trackio"
        )


def assert_trackio_process_isolated(trackio_module: Any) -> None:
    """Refuse inherited process-global Trackio runs or remote destinations."""
    context = getattr(trackio_module, "context_vars", None)
    if context is None:
        raise RuntimeError(
            "Trackio context state is unavailable; refusing local K2 tracking"
        )
    active: list[str] = []
    for name in (
        "current_run",
        "current_server",
        "current_space_id",
        "current_server_write_token",
    ):
        variable = getattr(context, name, None)
        if variable is None or not callable(getattr(variable, "get", None)):
            raise RuntimeError(f"Trackio context variable {name} is unavailable")
        if variable.get() is not None:
            active.append(name)
    if active:
        raise RuntimeError(
            "pre-existing process-global Trackio state is forbidden: "
            + ", ".join(active)
        )


def _git_provenance(project_root: Path) -> dict[str, object]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    return {"commit": commit, "dirty": bool(status), "status": status}


def _harness_file_hashes(project_root: Path) -> dict[str, str]:
    return {
        relative_path: _sha256(project_root / relative_path)
        for relative_path in HARNESS_RELATIVE_PATHS
    }


def _capture_execution_provenance(
    project_root: Path,
    sources: K2Sources,
) -> dict[str, object]:
    return {
        "source_commit": sources.commit,
        "upstream_manifest_sha256": CANONICAL_UPSTREAM_MANIFEST_SHA256,
        "harness_files_sha256": _harness_file_hashes(project_root),
        "pinned_source_sha256": dict(sources.pinned_source_sha256),
        "git": _git_provenance(project_root),
    }


def _validate_execution_provenance(
    config: K2RunConfig,
    execution_provenance: dict[str, object],
) -> None:
    harness_hashes = execution_provenance["harness_files_sha256"]
    if not isinstance(harness_hashes, dict):
        raise TypeError("K2 execution provenance has malformed harness hashes")
    if harness_hashes.get("configs/k2_noise.json") != config.source_config_sha256:
        raise RuntimeError("K2 config changed before execution provenance was captured")
    git = execution_provenance["git"]
    if not isinstance(git, dict):
        raise TypeError("K2 execution provenance has malformed Git state")
    if config.eligible_for_confirmatory_aggregate and git.get("dirty") is not False:
        raise RuntimeError(
            "aggregate-eligible K2 execution requires a clean captured Git state"
        )


def _assert_execution_inputs_unchanged(
    execution_provenance: dict[str, object],
    *,
    project_root: Path,
    sources: K2Sources,
) -> None:
    if (
        _harness_file_hashes(project_root)
        != execution_provenance["harness_files_sha256"]
    ):
        raise RuntimeError("K2 harness files changed during execution")
    if _git_provenance(project_root) != execution_provenance["git"]:
        raise RuntimeError("K2 Git state changed during execution")
    manifest_bytes = _read_authenticated_source(
        sources.manifest_path,
        relative_path="references/upstream.json",
        expected_sha256=CANONICAL_UPSTREAM_MANIFEST_SHA256,
    )
    manifest = load_manifest_bytes(manifest_bytes, source=str(sources.manifest_path))
    report = verify_upstream(manifest, sources.upstream_root)
    if report.commit != sources.commit:
        raise RuntimeError("K2 upstream commit changed during execution")
    current_source_hashes = {
        filename: _sha256(sources.upstream_root / filename)
        for filename in PINNED_SOURCE_FILENAMES
    }
    if current_source_hashes != execution_provenance["pinned_source_sha256"]:
        raise RuntimeError("K2 pinned sources changed during execution")


def validate_k2_run_config(config: K2RunConfig, project_root: Path) -> bytes:
    """Require an exact run reconstructed from sealed bytes in this harness."""
    project_root = project_root.resolve()
    if project_root != CANONICAL_PROJECT_ROOT:
        raise RuntimeError(
            f"K2 project root must be the executing harness at {CANONICAL_PROJECT_ROOT}"
        )
    config_path = project_root / "configs" / "k2_noise.json"
    experiment = load_k2_experiment_config(config_path)
    config_bytes = config_path.read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != experiment.source_config_sha256:
        raise RuntimeError("project K2 configuration changed while validating")
    if not experiment.is_canonical_protocol:
        raise RuntimeError("project K2 configuration is not canonical")
    if config.run_kind == "smoke":
        expected = experiment.smoke_run()
        description = "exact canonical smoke configuration"
    elif config.run_kind == "confirmatory":
        expected = experiment.confirmatory_run(
            noise_scale=config.noise_scale,
            device="cuda",
        )
        description = "exact canonical confirmatory configuration"
    else:
        raise RuntimeError(f"unknown K2 run kind {config.run_kind!r}")
    try:
        actual_serialized = json.dumps(
            config.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        expected_serialized = json.dumps(
            expected.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "K2 run configuration contains a noncanonical value"
        ) from exc
    if actual_serialized != expected_serialized:
        raise RuntimeError(
            f"K2 run must equal the {description} with exact value types"
        )
    if config.run_kind == "confirmatory":
        provenance = _git_provenance(project_root)
        if provenance["dirty"]:
            raise RuntimeError(
                "confirmatory K2 execution requires a clean committed harness"
            )
    return config_bytes


def _scalar_metrics(metrics: dict[str, object]) -> dict[str, object]:
    scalar: dict[str, object] = {}
    for key, value in metrics.items():
        if isinstance(value, np.ndarray):
            continue
        if isinstance(value, np.generic):
            scalar[key] = value.item()
        else:
            scalar[key] = value
    return scalar


def _require_finite_metric_arrays(
    metric_groups: dict[str, dict[str, object]],
) -> None:
    for group_name, metrics in metric_groups.items():
        for metric_name, value in metrics.items():
            if isinstance(value, np.ndarray) and not np.isfinite(value).all():
                raise RuntimeError(
                    f"K2 {group_name} metric {metric_name} contains nonfinite values"
                )


def _plot_diagnostic(
    path: Path,
    *,
    training: K2TrainingResult,
    true_held_out: np.ndarray,
    generated_held_out: np.ndarray,
    held_out_errors: np.ndarray,
    conditioning_points: int,
    noise_scale: float,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    steps = np.arange(len(training.train_losses))
    axes[0, 0].plot(steps, training.train_losses, label="train MSE")
    axes[0, 0].plot(steps, training.test_losses, label="clean test MSE")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_xlabel("update index")
    axes[0, 0].set_ylabel("MSE")
    axes[0, 0].legend()

    truth = true_held_out[0]
    prediction = generated_held_out[0]
    axes[0, 1].plot(truth[:, 0], truth[:, 1], color="black", label="truth")
    axes[0, 1].plot(
        prediction[:conditioning_points, 0],
        prediction[:conditioning_points, 1],
        color="#2a9d8f",
        label="conditioning",
    )
    axes[0, 1].plot(
        prediction[conditioning_points:, 0],
        prediction[conditioning_points:, 1],
        color="#e76f51",
        label="generated",
    )
    axes[0, 1].set_aspect("equal", adjustable="box")
    axes[0, 1].set_title("held-out trajectory 0")
    axes[0, 1].legend()

    true_suffix = true_held_out[:, conditioning_points:].reshape(-1, 2)
    generated_suffix = generated_held_out[:, conditioning_points:].reshape(-1, 2)
    axes[1, 0].scatter(true_suffix[:, 0], generated_suffix[:, 0], s=2, alpha=0.25)
    axes[1, 0].set_xlabel("true x")
    axes[1, 0].set_ylabel("generated x")
    axes[1, 0].set_title("generated coordinate fidelity")

    axes[1, 1].hist(held_out_errors, bins=min(30, len(held_out_errors)))
    axes[1, 1].set_xlabel("trajectory mean position error")
    axes[1, 1].set_ylabel("count")
    axes[1, 1].set_title("held-out error distribution")
    fig.suptitle(f"K2 noisy-context run, sigma={noise_scale:g}")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _execute_k2_run_body(
    *,
    config: K2RunConfig,
    sources: K2Sources,
    output_dir: Path,
    project_root: Path,
    config_bytes: bytes,
    execution_provenance: dict[str, object],
    tracker: Any | None,
) -> K2RunResult:
    """Execute one prevalidated K2 run inside an existing partial directory."""
    enable_trackio = tracker is not None
    started = time.perf_counter()
    total_trajectories = config.training_trajectories + config.held_out_trajectories
    data_started = time.perf_counter()
    parameters = sample_orbital_parameters(total_trajectories, seed=config.seed)
    trajectories = generate_position_trajectories(
        parameters,
        trajectory_fn=sources.generator_module.generate_kepler_trajectory,
        gravitational_parameter=1.0,
        dt=config.dt,
        num_points=config.num_points_per_trajectory,
    )
    train_trajectories = trajectories[: config.training_trajectories]
    held_out_trajectories = trajectories[config.training_trajectories :]
    trajectory_ids = np.arange(total_trajectories, dtype=np.int64)
    train_ids = trajectory_ids[: config.training_trajectories]
    held_out_ids = trajectory_ids[config.training_trajectories :]
    data_seconds = time.perf_counter() - data_started

    model = create_k2_model(sources.model_module, config)
    initial_model_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    initial_state_hash = hash_model_state(model)
    training_started = time.perf_counter()
    training = train_k2_updates(
        model,
        train_trajectories,
        held_out_trajectories,
        config=config,
    )
    training_seconds = time.perf_counter() - training_started
    if (
        not np.isfinite(training.train_losses).all()
        or not np.isfinite(training.test_losses).all()
    ):
        raise RuntimeError("K2 training produced a nonfinite loss")
    final_state_hash = hash_model_state(model)

    evaluation_started = time.perf_counter()
    generation_batch_size = min(500, config.held_out_trajectories)
    generated_train = generate_k2_predictions(
        model,
        train_trajectories,
        config=config,
        batch_size=min(500, config.training_trajectories),
    )
    generated_held_out = generate_k2_predictions(
        model,
        held_out_trajectories,
        config=config,
        batch_size=generation_batch_size,
    )
    train_metrics = evaluate_generated_trajectories(
        generated_train,
        train_trajectories,
        conditioning_points=config.conditioning_points,
    )
    held_out_metrics = evaluate_generated_trajectories(
        generated_held_out,
        held_out_trajectories,
        conditioning_points=config.conditioning_points,
    )
    released_random500_indices = np.random.default_rng(8497).integers(
        0, config.held_out_trajectories, size=500, dtype=np.int64
    )
    released_random500_metrics = evaluate_generated_trajectories(
        generated_held_out[released_random500_indices],
        held_out_trajectories[released_random500_indices],
        conditioning_points=config.conditioning_points,
    )
    _require_finite_metric_arrays(
        {
            "train": train_metrics,
            "held_out": held_out_metrics,
            "released_random500": released_random500_metrics,
        }
    )
    evaluation_seconds = time.perf_counter() - evaluation_started

    checkpoint_path = output_dir / "checkpoint.pt"
    evidence_path = output_dir / "evidence.npz"
    config_artifact_path = output_dir / "config.json"
    summary_path = output_dir / "summary.json"
    diagnostic_path = output_dir / "diagnostic.png"
    manifest_path = output_dir / "artifacts.json"
    config_artifact_path.write_bytes(config_bytes)
    if _sha256(config_artifact_path) != config.source_config_sha256:
        raise RuntimeError("copied K2 config bytes do not match the run-config digest")

    torch.save(
        {
            "initial_model": initial_model_state,
            "model": {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            },
            "config": config.to_dict(),
            "source_commit": sources.commit,
            "initial_state_sha256": initial_state_hash,
            "final_state_sha256": final_state_hash,
        },
        checkpoint_path,
    )
    np.savez_compressed(
        evidence_path,
        orbital_parameters=parameters,
        trajectory_ids=trajectory_ids,
        train_ids=train_ids,
        held_out_ids=held_out_ids,
        released_random500_indices=released_random500_indices,
        train_trajectories=train_trajectories,
        held_out_trajectories=held_out_trajectories,
        train_generated=generated_train,
        held_out_generated=generated_held_out,
        train_per_step_error=np.asarray(train_metrics["per_step_position_error"]),
        held_out_per_step_error=np.asarray(held_out_metrics["per_step_position_error"]),
        train_per_trajectory_error=np.asarray(
            train_metrics["per_trajectory_mean_position_error"]
        ),
        held_out_per_trajectory_error=np.asarray(
            held_out_metrics["per_trajectory_mean_position_error"]
        ),
        released_random500_per_trajectory_error=np.asarray(
            released_random500_metrics["per_trajectory_mean_position_error"]
        ),
        train_per_trajectory_r2_x=np.asarray(train_metrics["per_trajectory_r2_x"]),
        train_per_trajectory_r2_y=np.asarray(train_metrics["per_trajectory_r2_y"]),
        held_out_per_trajectory_r2_x=np.asarray(
            held_out_metrics["per_trajectory_r2_x"]
        ),
        held_out_per_trajectory_r2_y=np.asarray(
            held_out_metrics["per_trajectory_r2_y"]
        ),
        train_losses=training.train_losses,
        test_losses=training.test_losses,
        learning_rates=training.learning_rates,
        final_test_batch_indices=training.final_test_indices,
    )
    _plot_diagnostic(
        diagnostic_path,
        training=training,
        true_held_out=held_out_trajectories,
        generated_held_out=generated_held_out,
        held_out_errors=np.asarray(
            held_out_metrics["per_trajectory_mean_position_error"]
        ),
        conditioning_points=config.conditioning_points,
        noise_scale=config.noise_scale,
    )

    elapsed_seconds = time.perf_counter() - started
    _assert_execution_inputs_unchanged(
        execution_provenance,
        project_root=project_root,
        sources=sources,
    )
    lr_trace = {
        "initial_lr": config.initial_lr,
        "initial_lr_updates": int(
            np.count_nonzero(training.learning_rates == config.initial_lr)
        ),
        "reduced_lr": config.initial_lr * config.lr_multiplier,
        "reduced_lr_updates": int(
            np.count_nonzero(
                training.learning_rates == config.initial_lr * config.lr_multiplier
            )
        ),
        "drop_step_zero_indexed": config.lr_drop_step,
        "total_updates": config.n_steps,
    }
    data_manifest = {
        "orbital_parameters": _array_metadata(parameters),
        "all_trajectories": _array_metadata(trajectories),
        "train_ids": _array_metadata(train_ids),
        "held_out_ids": _array_metadata(held_out_ids),
        "final_test_batch_indices": _array_metadata(training.final_test_indices),
        "split_rule": (
            f"train=[0,{config.training_trajectories}); "
            f"held_out=[{config.training_trajectories},{total_trajectories})"
        ),
    }
    held_out_endpoint_label = f"held_out_full{config.held_out_trajectories}"
    summary = {
        "schema_version": 1,
        "claim_id": "K2",
        "run_kind": config.run_kind,
        "supports_claim_verdict": config.supports_claim_verdict,
        "eligible_for_confirmatory_aggregate": config.eligible_for_confirmatory_aggregate,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "config": config.to_dict(),
        "metrics": {
            "train_full": _scalar_metrics(train_metrics),
            held_out_endpoint_label: _scalar_metrics(held_out_metrics),
            "held_out_released_random500_with_replacement": _scalar_metrics(
                released_random500_metrics
            ),
            "released_random500_evaluation_seed": 8497,
            "next_state_test_mse_final": float(training.test_losses[-1]),
        },
        "data_manifest": data_manifest,
        "model_state": {
            "initial_sha256": initial_state_hash,
            "final_sha256": final_state_hash,
        },
        "learning_rate_trace": lr_trace,
        "timing_seconds": {
            "data_generation": data_seconds,
            "training": training_seconds,
            "evaluation": evaluation_seconds,
            "total": elapsed_seconds,
        },
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "scikit_learn": _package_version("scikit-learn"),
            "trackio": _package_version("trackio"),
            "device": config.device,
            "device_name": (
                torch.cuda.get_device_name()
                if config.device == "cuda" and torch.cuda.is_available()
                else platform.processor()
            ),
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "deterministic_algorithms_enabled": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "peak_rss_bytes": _peak_rss_bytes(),
        },
        "provenance": {
            "source_commit": execution_provenance["source_commit"],
            "source_config_sha256": config.source_config_sha256,
            "upstream_manifest_sha256": execution_provenance[
                "upstream_manifest_sha256"
            ],
            "harness_files_sha256": execution_provenance["harness_files_sha256"],
            "pinned_source_sha256": execution_provenance["pinned_source_sha256"],
            "process_argv": list(sys.argv),
            "git": execution_provenance["git"],
        },
        "artifacts": {
            "config": config_artifact_path.name,
            "checkpoint": checkpoint_path.name,
            "evidence": evidence_path.name,
            "diagnostic": diagnostic_path.name,
        },
        "trackio_enabled": enable_trackio,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )

    artifact_files = [
        summary_path,
        evidence_path,
        checkpoint_path,
        diagnostic_path,
        config_artifact_path,
    ]
    manifest = {
        "schema_version": 1,
        "files": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in artifact_files
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    return K2RunResult(
        output_dir=output_dir,
        config_path=config_artifact_path,
        summary_path=summary_path,
        evidence_path=evidence_path,
        checkpoint_path=checkpoint_path,
        diagnostic_path=diagnostic_path,
        manifest_path=manifest_path,
    )


def _log_k2_trackio_candidate(
    tracker: Any,
    result: K2RunResult,
    config: K2RunConfig,
) -> None:
    """Log non-evidence telemetry only after the first complete provenance gate."""
    summary = json.loads(result.summary_path.read_text())
    held_out_label = f"held_out_full{config.held_out_trajectories}"
    tracker.log(
        {
            "telemetry_is_aggregate_evidence": 0,
            "test_mse_final": summary["metrics"]["next_state_test_mse_final"],
            "train_generation_mean_error": summary["metrics"]["train_full"][
                "mean_position_error"
            ],
            "heldout_generation_mean_error": summary["metrics"][held_out_label][
                "mean_position_error"
            ],
            "heldout_generation_r2_x": summary["metrics"][held_out_label]["r2_x"],
            "heldout_generation_r2_y": summary["metrics"][held_out_label]["r2_y"],
            "elapsed_seconds": summary["timing_seconds"]["total"],
        },
        step=config.n_steps,
    )
    tracker.log_artifact(result.diagnostic_path)


def execute_k2_run(
    *,
    config: K2RunConfig,
    upstream_root: Path,
    manifest_path: Path,
    output_dir: Path,
    project_root: Path,
    enable_trackio: bool,
) -> K2RunResult:
    """Authenticate inputs and transactionally execute one isolated K2 run."""
    _assert_runtime_harness_matches_source()
    project_root = project_root.resolve()
    config_bytes = validate_k2_run_config(config, project_root)
    if enable_trackio:
        assert_trackio_isolated(project_root)
    output_dir = output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite K2 output directory {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    partial_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.partial-",
            dir=output_dir.parent,
        )
    )
    incomplete_marker = partial_dir / INCOMPLETE_MARKER
    incomplete_marker.write_text("K2 transaction incomplete\n")

    tracker: Any | None = None
    sources: K2Sources | None = None
    missing_environment = object()
    previous_autonote: object | str = missing_environment
    try:
        sources = load_verified_k2_sources(upstream_root, manifest_path)
        execution_provenance = _capture_execution_provenance(project_root, sources)
        _validate_execution_provenance(config, execution_provenance)
        if enable_trackio:
            previous_autonote = os.environ.get(
                "TRACKIO_LOGBOOK_AUTONOTE", missing_environment
            )
            os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = "0"
            import trackio

            assert_trackio_process_isolated(trackio)
            project = (
                "kepler-newton-k2-smoke"
                if config.run_kind == "smoke"
                else "kepler-newton-k2"
            )
            try:
                tracker = trackio.init(
                    project=project,
                    name=output_dir.name,
                    group=config.run_kind,
                    space_id=None,
                    server_url=None,
                    dataset_id=None,
                    bucket_id=None,
                    private=True,
                    config=config.to_dict(),
                    resume="never",
                    embed=False,
                    auto_log_gpu=False,
                    auto_log_cpu=False,
                )
            except BaseException:
                leaked_run = trackio.context_vars.current_run.get()
                try:
                    if leaked_run is not None:
                        leaked_run.finish()
                finally:
                    for context_name in (
                        "current_run",
                        "current_project",
                        "current_server",
                        "current_space_id",
                        "current_server_write_token",
                    ):
                        getattr(trackio.context_vars, context_name).set(None)
                raise

        partial_result = _execute_k2_run_body(
            config=config,
            sources=sources,
            output_dir=partial_dir,
            project_root=project_root,
            config_bytes=config_bytes,
            execution_provenance=execution_provenance,
            tracker=tracker,
        )
        _assert_execution_inputs_unchanged(
            execution_provenance,
            project_root=project_root,
            sources=sources,
        )
        if tracker is not None:
            _log_k2_trackio_candidate(tracker, partial_result, config)
            _assert_execution_inputs_unchanged(
                execution_provenance,
                project_root=project_root,
                sources=sources,
            )
            tracker.finish()
            tracker = None
            _assert_execution_inputs_unchanged(
                execution_provenance,
                project_root=project_root,
                sources=sources,
            )
        incomplete_marker.unlink()
        try:
            partial_dir.replace(output_dir)
        except BaseException as promotion_exc:
            try:
                incomplete_marker.write_text("K2 transaction incomplete\n")
            except OSError as marker_exc:
                raise BaseExceptionGroup(
                    "K2 promotion and incomplete-marker restoration both failed",
                    [promotion_exc, marker_exc],
                ) from None
            raise
    except BaseException as exc:
        failure = {
            "schema_version": 1,
            "claim_id": "K2",
            "attempt_id": partial_dir.name,
            "run_kind": config.run_kind,
            "noise_scale": config.noise_scale,
            "source_config_sha256": config.source_config_sha256,
            "upstream_manifest_sha256": CANONICAL_UPSTREAM_MANIFEST_SHA256,
            "source_commit": sources.commit if sources is not None else None,
            "failed_at_utc": datetime.now(UTC).isoformat(),
            "exception_type": type(exc).__name__,
            "exception_message": str(exc),
            "eligible_for_confirmatory_aggregate": False,
        }
        try:
            (partial_dir / "failure.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        except OSError:
            pass
        if tracker is not None:
            failed_tracker = tracker
            tracker = None
            try:
                failed_tracker.finish()
            except BaseException as finish_exc:  # noqa: BLE001
                raise BaseExceptionGroup(
                    "K2 execution and Trackio cleanup both failed",
                    [exc, finish_exc],
                ) from None
        raise
    finally:
        if previous_autonote is missing_environment:
            os.environ.pop("TRACKIO_LOGBOOK_AUTONOTE", None)
        else:
            os.environ["TRACKIO_LOGBOOK_AUTONOTE"] = str(previous_autonote)

    return K2RunResult(
        output_dir=output_dir,
        config_path=output_dir / "config.json",
        summary_path=output_dir / "summary.json",
        evidence_path=output_dir / "evidence.npz",
        checkpoint_path=output_dir / "checkpoint.pt",
        diagnostic_path=output_dir / "diagnostic.png",
        manifest_path=output_dir / "artifacts.json",
    )
