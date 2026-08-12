from __future__ import annotations

from dataclasses import fields, replace
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any, cast
import zipfile

import numpy as np
import pytest
import torch
from matplotlib import pyplot as plt
import kepler_newton_repro.k3_runner as k3_runner_module
import kepler_newton_repro.k3_verify as k3_verify_module

from kepler_newton_repro.k3_contract import (
    CANONICAL_HOOK_INVENTORY,
    load_k3_contract,
    load_k3_sensitivity_contract,
)
from kepler_newton_repro.k3_data import build_dataset_manifest
from kepler_newton_repro.k3_dataset import (
    K3Dataset,
    K3DatasetExpectations,
    load_k3_dataset,
)
from kepler_newton_repro.k3_runner import (
    K3EvidenceRunBinding,
    K3ProbeCallback,
    K3ProbeCurvePoint,
    K3ProbeEvidence,
    K3SequenceData,
    K3TrainingResult,
    build_k3_training_settings,
    compute_k3_geometry_targets,
    compute_k3_newtonian_targets,
    create_k3_model,
    fit_k3_probe_evidence,
    hash_model_state,
    load_verified_k3_sources,
    prepare_k3_sequence_data,
    save_k3_checkpoint,
    serialize_k3_probe_evidence as _serialize_k3_probe_evidence,
)
from kepler_newton_repro.k3_source import load_verified_k3_generator
from kepler_newton_repro.k3_verify import (
    K3EvidenceVerificationContext,
    load_k3_probe_evidence as _load_k3_probe_evidence,
    verify_k3_probe_evidence as _verify_k3_probe_evidence,
)


PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
SENSITIVITY_CONFIG = PROJECT_ROOT / "configs" / "k3_seed_sensitivity.json"
MANIFEST = PROJECT_ROOT / "references" / "upstream.json"


def test_bundle_config_authentication_accepts_sealed_sensitivity_authority() -> None:
    run = load_k3_sensitivity_contract(SENSITIVITY_CONFIG).sensitivity_run(
        block_size=100, seed=5, device="cuda"
    )
    context = K3EvidenceVerificationContext(
        run_config=run,
        source_config_path=SENSITIVITY_CONFIG,
        probe_sample_size=1000,
        dataset=cast(Any, object()),
        sequence_data=cast(Any, object()),
    )

    assert k3_verify_module._validate_k3_bundle_config(
        {"config.json": SENSITIVITY_CONFIG.read_bytes()}, context
    ) == run


def _make_unparsed_bundle(path: Path) -> None:
    path.mkdir()
    for name in (
        "artifacts.json",
        "checkpoint.pt",
        "config.json",
        "diagnostic.png",
        "evidence.npz",
        "summary.json",
    ):
        (path / name).write_bytes(b"not parsed")


def test_bundle_admission_rejects_incomplete_marker_before_parsing(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "k3-smoke"
    _make_unparsed_bundle(bundle)
    (bundle / ".k3-incomplete").write_text("incomplete\n")

    with pytest.raises(ValueError, match="failed/partial K3 bundle"):
        k3_verify_module._validate_k3_bundle_directory(bundle)


def test_bundle_admission_can_explicitly_inspect_incomplete_candidate(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / ".k3-smoke.partial-test"
    _make_unparsed_bundle(bundle)
    (bundle / ".k3-incomplete").write_text("incomplete\n")

    validated = k3_verify_module._validate_k3_bundle_directory(
        bundle,
        allow_incomplete=True,
    )

    assert validated == bundle.absolute()


def test_public_bundle_verifier_exposes_no_incomplete_override(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="allow_incomplete"):
        k3_verify_module.verify_k3_run_bundle(
            tmp_path / ".k3-smoke.partial-test",
            context=CONTEXT,
            allow_incomplete=True,
        )


def test_bundle_admission_rejects_markerless_hidden_partial_publicly(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / ".k3-smoke.partial-test"
    _make_unparsed_bundle(bundle)

    with pytest.raises(ValueError, match="hidden partial"):
        k3_verify_module._validate_k3_bundle_directory(bundle)


def test_bundle_admission_rejects_unknown_files(tmp_path: Path) -> None:
    bundle = tmp_path / "k3-smoke"
    _make_unparsed_bundle(bundle)
    (bundle / "surprise.txt").write_text("nope\n")

    with pytest.raises(ValueError, match="unexpected K3 bundle entries"):
        k3_verify_module._validate_k3_bundle_directory(bundle)


def test_bundle_admission_rejects_missing_entry_before_parsing(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / "k3-smoke"
    _make_unparsed_bundle(bundle)
    (bundle / "checkpoint.pt").unlink()

    with pytest.raises(ValueError, match="missing K3 bundle entries"):
        k3_verify_module._validate_k3_bundle_directory(bundle)


def test_bundle_reader_rejects_symlink_entry_before_parsing(tmp_path: Path) -> None:
    bundle = tmp_path / "k3-smoke"
    _make_unparsed_bundle(bundle)
    outside = tmp_path / "outside-config.json"
    outside.write_bytes(b"not parsed")
    (bundle / "config.json").unlink()
    (bundle / "config.json").symlink_to(outside)

    with pytest.raises(ValueError, match="regular non-symlink file"):
        k3_verify_module._read_k3_bundle_files(bundle)


def test_bundle_reader_can_read_marked_candidate_without_marker_bytes(
    tmp_path: Path,
) -> None:
    bundle = tmp_path / ".k3-smoke.partial-test"
    _make_unparsed_bundle(bundle)
    (bundle / ".k3-incomplete").write_text("incomplete\n")

    files = k3_verify_module._read_k3_bundle_files(
        bundle,
        allow_incomplete=True,
    )

    assert set(files) == k3_verify_module.K3_BUNDLE_EXPECTED_ENTRIES


def test_descriptor_relative_bundle_read_is_nonblocking_and_close_on_exec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "config.json").write_bytes(b"sealed bytes")
    directory_fd = os.open(bundle, os.O_RDONLY)
    observed_flags: list[int] = []

    def inspect_open(
        path: str,
        flags: int,
        *,
        dir_fd: int | None = None,
    ) -> int:
        observed_flags.append(flags)
        raise OSError("stop after flag inspection")

    monkeypatch.setattr(os, "open", inspect_open)
    try:
        with pytest.raises(ValueError, match="regular non-symlink"):
            k3_verify_module._read_regular_bytes_at(
                directory_fd,
                "config.json",
                "config.json",
            )
    finally:
        os.close(directory_fd)

    assert observed_flags
    assert observed_flags[0] & os.O_NONBLOCK
    assert observed_flags[0] & os.O_CLOEXEC


def test_descriptor_relative_read_rejects_name_to_inode_rebinding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "config.json").write_bytes(b"sealed bytes")
    directory_fd = os.open(bundle, os.O_RDONLY)
    original_stat = os.stat
    binding_checks = 0

    def rebinding_stat(
        path: str | bytes | int | os.PathLike[str] | os.PathLike[bytes],
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        nonlocal binding_checks
        result = original_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)
        if path == "config.json" and dir_fd == directory_fd:
            binding_checks += 1
            if binding_checks >= 2:
                fields = list(result)
                fields[1] += 1
                return os.stat_result(fields)
        return result

    monkeypatch.setattr(os, "stat", rebinding_stat)
    try:
        with pytest.raises(ValueError, match="name binding changed"):
            k3_verify_module._read_regular_bytes_at(
                directory_fd,
                "config.json",
                "config.json",
            )
    finally:
        os.close(directory_fd)

    assert binding_checks >= 2


def test_bundle_reader_rejects_directory_swap_between_file_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = tmp_path / "k3-smoke"
    displaced = tmp_path / "displaced"
    _make_unparsed_bundle(bundle)
    original_read = k3_verify_module._read_regular_bytes_at
    read_count = 0

    def swap_after_first_read(directory_fd: int, name: str, label: str) -> bytes:
        nonlocal read_count
        content = original_read(directory_fd, name, label)
        read_count += 1
        if read_count == 1:
            bundle.rename(displaced)
            _make_unparsed_bundle(bundle)
        return content

    monkeypatch.setattr(
        k3_verify_module, "_read_regular_bytes_at", swap_after_first_read
    )

    with pytest.raises(ValueError, match="directory identity changed"):
        k3_verify_module._read_k3_bundle_files(bundle)


def _seal_bundle_manifest(files: dict[str, bytes]) -> None:
    manifest = {
        "schema_version": 1,
        "files": {
            name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in files.items()
            if name != "artifacts.json"
        },
    }
    files["artifacts.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def _bundle_files_with_manifest() -> dict[str, bytes]:
    files: dict[str, bytes] = {
        "checkpoint.pt": b"checkpoint",
        "config.json": b"config",
        "diagnostic.png": b"diagnostic",
        "evidence.npz": b"evidence",
        "summary.json": b"summary",
    }
    _seal_bundle_manifest(files)
    return files


def test_artifact_manifest_accepts_exact_five_file_hash_map() -> None:
    files = _bundle_files_with_manifest()

    manifest = k3_verify_module._validate_k3_artifact_manifest(files)

    assert set(manifest["files"]) == k3_verify_module.K3_BUNDLE_EXPECTED_ENTRIES - {
        "artifacts.json"
    }


def test_artifact_manifest_rejects_duplicate_json_keys() -> None:
    files = _bundle_files_with_manifest()
    files["artifacts.json"] = b'{"schema_version":1,"schema_version":1,"files":{}}'

    with pytest.raises(ValueError, match="duplicate key 'schema_version'"):
        k3_verify_module._validate_k3_artifact_manifest(files)


def test_artifact_manifest_rejects_mutated_file_bytes() -> None:
    files = _bundle_files_with_manifest()
    files["summary.json"] += b"tampered"

    with pytest.raises(ValueError, match="size/SHA-256 mismatch for summary.json"):
        k3_verify_module._validate_k3_artifact_manifest(files)


def test_bundle_config_reconstructs_exact_authenticated_run() -> None:
    files = _bundle_files_with_manifest()
    files["config.json"] = CONFIG.read_bytes()
    _seal_bundle_manifest(files)

    reconstructed = k3_verify_module._validate_k3_bundle_config(files, CONTEXT)

    assert reconstructed == RUN_CONFIG


def test_bundle_config_rejects_resealed_mutated_config_bytes() -> None:
    files = _bundle_files_with_manifest()
    files["config.json"] = CONFIG.read_bytes() + b" "
    _seal_bundle_manifest(files)

    with pytest.raises(ValueError, match="do not match sealed source config"):
        k3_verify_module._validate_k3_bundle_config(files, CONTEXT)


def test_bundle_config_rejects_source_path_swap_after_authentication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = _bundle_files_with_manifest()
    files["config.json"] = b"forged config"
    monkeypatch.setattr(
        k3_verify_module,
        "authenticate_k3_run_config",
        lambda run_config, source_config_path: run_config,
    )
    monkeypatch.setattr(
        k3_verify_module,
        "_read_regular_bytes",
        lambda path, label: b"forged config",
    )

    with pytest.raises(ValueError, match="canonical SHA-256"):
        k3_verify_module._validate_k3_bundle_config(files, CONTEXT)


def _write_authentic_smoke_checkpoint(path: Path) -> str:
    settings = build_k3_training_settings(RUN_CONFIG, source_config_path=CONFIG)
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    state_sha256 = hash_model_state(model)
    learning_rates = np.full(
        settings.n_steps,
        settings.learning_rate,
        dtype=np.float64,
    )
    learning_rates[settings.n_steps // 2 :] *= settings.lr_multiplier
    training = K3TrainingResult(
        train_losses=np.zeros(settings.n_steps, dtype=np.float64),
        test_losses=np.zeros(settings.n_steps, dtype=np.float64),
        learning_rates=learning_rates,
        final_train_batch_indices=np.zeros(
            settings.effective_batch_size,
            dtype=np.int64,
        ),
        final_test_batch_indices=np.zeros(
            settings.effective_batch_size,
            dtype=np.int64,
        ),
        initial_state_sha256=state_sha256,
        final_state_sha256=state_sha256,
        initial_model_state=state,
        final_model_state={name: tensor.clone() for name, tensor in state.items()},
    )
    save_k3_checkpoint(
        path,
        model=model,
        training=training,
        settings=settings,
        source_config_path=CONFIG,
    )
    return state_sha256


def test_bundle_checkpoint_loads_weights_only_with_authenticated_settings(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    expected_state_sha256 = _write_authentic_smoke_checkpoint(checkpoint_path)

    checkpoint = k3_verify_module._validate_k3_bundle_checkpoint(
        checkpoint_path.read_bytes(),
        context=CONTEXT,
        authenticated_run=CONTEXT.run_config,
    )

    assert checkpoint["final_state_sha256"] == expected_state_sha256


def test_bundle_checkpoint_normalizes_reconstructed_seed_state_before_hashing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    class DeviceBoundTensor:
        def __init__(self) -> None:
            self.detach_calls = 0
            self.cpu_calls = 0

        def detach(self) -> DeviceBoundTensor:
            self.detach_calls += 1
            return self

        def cpu(self) -> torch.Tensor:
            self.cpu_calls += 1
            return torch.zeros(1)

    tensor = DeviceBoundTensor()

    class DeviceBoundModel:
        @staticmethod
        def state_dict() -> dict[str, DeviceBoundTensor]:
            return {"device_bound": tensor}

    real_state_sha256 = k3_verify_module._verifier_state_sha256

    def assert_seed_state_is_cpu(
        state: object,
        run: Any,
        label: str,
    ) -> str:
        if label == "seeded initial model":
            assert type(state) is dict
            assert all(
                type(candidate) is torch.Tensor
                and candidate.device.type == "cpu"
                for candidate in state.values()
            )
            return payload["initial_state_sha256"]
        return real_state_sha256(state, run, label)

    monkeypatch.setattr(
        k3_verify_module,
        "_construct_verifier_model",
        lambda context, run: DeviceBoundModel(),
    )
    monkeypatch.setattr(
        k3_verify_module,
        "_verifier_state_sha256",
        assert_seed_state_is_cpu,
    )

    k3_verify_module._validate_k3_bundle_checkpoint(
        checkpoint_path.read_bytes(),
        context=CONTEXT,
        authenticated_run=CONTEXT.run_config,
    )

    assert tensor.detach_calls == 1
    assert tensor.cpu_calls == 1


def test_bundle_checkpoint_rejects_nonfinite_model_tensor(tmp_path: Path) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_state = payload["model"]
    first_name = sorted(model_state)[0]
    model_state[first_name].view(-1)[0] = float("nan")
    payload["final_state_sha256"] = k3_runner_module._hash_state_dict(model_state)
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    with pytest.raises(ValueError, match="finite"):
        k3_verify_module._validate_k3_bundle_checkpoint(
            buffer.getvalue(),
            context=CONTEXT,
            authenticated_run=CONTEXT.run_config,
        )


def test_bundle_checkpoint_rejects_self_hashed_wrong_initial_state(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    initial_state = payload["initial_model"]
    first_name = sorted(initial_state)[0]
    initial_state[first_name].view(-1)[0] += 1.0
    payload["initial_state_sha256"] = k3_runner_module._hash_state_dict(initial_state)
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    with pytest.raises(ValueError, match="seeded initial model"):
        k3_verify_module._validate_k3_bundle_checkpoint(
            buffer.getvalue(),
            context=CONTEXT,
            authenticated_run=CONTEXT.run_config,
        )


def test_bundle_checkpoint_rejects_out_of_range_final_batch_index(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    payload["final_train_batch_indices"][0] = len(CONTEXT.sequence_data.train_inputs)
    buffer = io.BytesIO()
    torch.save(payload, buffer)

    with pytest.raises(ValueError, match="batch indices"):
        k3_verify_module._validate_k3_bundle_checkpoint(
            buffer.getvalue(),
            context=CONTEXT,
            authenticated_run=CONTEXT.run_config,
        )


def test_checkpoint_model_must_reproduce_persisted_final_activations(
    tmp_path: Path,
    serialized_evidence: bytes,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    checkpoint = k3_verify_module._validate_k3_bundle_checkpoint(
        checkpoint_path.read_bytes(),
        context=CONTEXT,
        authenticated_run=CONTEXT.run_config,
    )
    evidence = load_k3_probe_evidence(serialized_evidence)

    with pytest.raises(ValueError, match="model activations"):
        k3_verify_module._authenticate_checkpoint_model_evidence(
            checkpoint,
            evidence,
            context=CONTEXT,
            authenticated_run=CONTEXT.run_config,
        )


def test_bundle_checkpoint_rejects_colluding_negative_zero_context(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    payload["settings"]["dropout"] = -0.0
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    colluding_context = replace(
        CONTEXT,
        run_config=replace(CONTEXT.run_config, dropout=-0.0),
    )
    authenticated_run = k3_verify_module._validate_k3_bundle_config(
        {"config.json": CONFIG.read_bytes()},
        colluding_context,
    )
    assert authenticated_run.dropout.hex() == (0.0).hex()

    with pytest.raises(ValueError, match="settings"):
        k3_verify_module._validate_k3_bundle_checkpoint(
            buffer.getvalue(),
            context=colluding_context,
            authenticated_run=authenticated_run,
        )


def test_bundle_checkpoint_does_not_trust_runner_validator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    payload.pop("model")
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    monkeypatch.setattr(
        k3_runner_module,
        "_validate_checkpoint_payload",
        lambda candidate, *, settings: candidate,
    )

    with pytest.raises(ValueError, match="checkpoint"):
        k3_verify_module._validate_k3_bundle_checkpoint(
            buffer.getvalue(),
            context=CONTEXT,
            authenticated_run=CONTEXT.run_config,
        )


UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"
RUN_CONFIG = load_k3_contract(CONFIG).smoke_run(device="cpu")
EXECUTION_PROVENANCE = k3_runner_module._capture_execution_provenance(PROJECT_ROOT)
EXECUTION_PROVENANCE.update(
    k3_runner_module._source_execution_provenance(
        load_verified_k3_sources(UPSTREAM, MANIFEST)
    )
)
BINDING: K3EvidenceRunBinding
CONTEXT: K3EvidenceVerificationContext
AUTHENTICATED_DATASET: K3Dataset
AUTHENTICATED_SEQUENCE_DATA: K3SequenceData


@pytest.fixture(scope="module", autouse=True)
def authenticated_authorities(tmp_path_factory: pytest.TempPathFactory) -> None:
    if not UPSTREAM.is_dir():
        pytest.skip("pinned upstream cache is absent")
    dataset_dir = tmp_path_factory.mktemp("k3-verify-dataset") / "data_cv"
    generator = load_verified_k3_generator(UPSTREAM, MANIFEST)
    generator.module.generate_and_save_dataset(
        num_trajectories=RUN_CONFIG.num_trajectories,
        output_dir=str(dataset_dir),
        chunk_size=32,
    )
    manifest = build_dataset_manifest(dataset_dir, chunk_count=2)
    dataset = load_k3_dataset(
        dataset_dir,
        expectations=K3DatasetExpectations(
            num_trajectories=RUN_CONFIG.num_trajectories,
            chunk_size=32,
            num_points_per_trajectory=RUN_CONFIG.num_points_per_trajectory,
            dt=0.2,
            seed=RUN_CONFIG.seed,
        ),
        expected_aggregate_sha256=manifest.aggregate_sha256,
    )
    data = prepare_k3_sequence_data(
        dataset.trajectories,
        block_size=RUN_CONFIG.block_size,
        seed=RUN_CONFIG.seed,
    )
    global BINDING, CONTEXT, AUTHENTICATED_DATASET, AUTHENTICATED_SEQUENCE_DATA
    AUTHENTICATED_DATASET = dataset
    AUTHENTICATED_SEQUENCE_DATA = data
    BINDING = K3EvidenceRunBinding(
        run_config=RUN_CONFIG,
        source_config_path=CONFIG,
        probe_sample_size=6,
        dataset=dataset,
        sequence_data=data,
    )
    CONTEXT = K3EvidenceVerificationContext(
        run_config=RUN_CONFIG,
        source_config_path=CONFIG,
        probe_sample_size=6,
        dataset=dataset,
        sequence_data=data,
        project_root=PROJECT_ROOT,
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
    )


def serialize_k3_probe_evidence(
    evidence: K3ProbeEvidence, history: tuple[K3ProbeCurvePoint, ...]
) -> bytes:
    return _serialize_k3_probe_evidence(evidence, history, binding=BINDING)


def load_k3_probe_evidence(source: object):
    return _load_k3_probe_evidence(source, context=CONTEXT)  # type: ignore[arg-type]


def verify_k3_probe_evidence(source: object):
    return _verify_k3_probe_evidence(source, context=CONTEXT)  # type: ignore[arg-type]


def _unpack_npz(content: bytes) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(io.BytesIO(content), mode="r") as archive:
        for member in archive.infolist():
            assert member.filename.endswith(".npy")
            with archive.open(member, mode="r") as handle:
                arrays[member.filename.removesuffix(".npy")] = np.load(
                    io.BytesIO(handle.read()), allow_pickle=False
                )
    return arrays


def _repack_npz(
    arrays: dict[str, np.ndarray], *, object_members: frozenset[str] = frozenset()
) -> bytes:
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(
        archive_buffer, mode="w", compression=zipfile.ZIP_STORED
    ) as archive:
        for name in sorted(arrays):
            member_buffer = io.BytesIO()
            np.lib.format.write_array(
                member_buffer,
                np.asarray(arrays[name]),
                allow_pickle=name in object_members,
            )
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(info, member_buffer.getvalue())
    return archive_buffer.getvalue()


def _mutate_npz_array(
    content: bytes, name: str, index: object, replacement: object
) -> bytes:
    arrays = _unpack_npz(content)
    mutated = arrays[name].copy()
    mutated[index] = replacement
    arrays[name] = mutated
    return _repack_npz(arrays)


@pytest.fixture(scope="module")
def serialized_evidence() -> bytes:
    evidence, history = _evidence_fixture()
    return serialize_k3_probe_evidence(evidence, history)


@pytest.fixture(scope="module")
def serialized_model_evidence() -> bytes:
    settings = build_k3_training_settings(RUN_CONFIG, source_config_path=CONFIG)
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    with torch.random.fork_rng():
        model = create_k3_model(sources, settings, source_config_path=CONFIG)
        callback = K3ProbeCallback(
            sources=sources,
            settings=settings,
            source_config_path=CONFIG,
            data=AUTHENTICATED_SEQUENCE_DATA,
            dataset=AUTHENTICATED_DATASET,
            trajectories=None,
            orbital_params=None,
            sample_size=6,
        )
        steps = tuple(range(0, RUN_CONFIG.n_steps, RUN_CONFIG.probe_frequency))
        if steps[-1] != RUN_CONFIG.n_steps - 1:
            steps += (RUN_CONFIG.n_steps - 1,)
        for step in steps:
            callback(step, model)
    assert callback.final_evidence is not None
    return serialize_k3_probe_evidence(
        callback.final_evidence,
        tuple(callback.evaluations),
    )


def test_strict_json_equality_distinguishes_signed_zero() -> None:
    assert not k3_verify_module._strict_json_equal(-0.0, 0.0)
    assert not k3_verify_module._strict_json_equal(
        {"value": [-0.0]},
        {"value": [0.0]},
    )


def test_confirmatory_summary_is_ineligible_when_git_is_dirty(
    serialized_evidence: bytes,
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    checkpoint = k3_verify_module._validate_k3_bundle_checkpoint(
        checkpoint_path.read_bytes(),
        context=CONTEXT,
        authenticated_run=CONTEXT.run_config,
    )
    evidence = load_k3_probe_evidence(serialized_evidence)
    provenance = dict(EXECUTION_PROVENANCE)
    provenance["git"] = {
        "commit": "a" * 40,
        "dirty": True,
        "status": [" M src/kepler_newton_repro/k3_verify.py"],
    }

    summary = k3_verify_module._expected_k3_bundle_summary(
        run_config=replace(RUN_CONFIG, run_kind="confirmatory"),
        evidence=evidence,
        checkpoint=checkpoint,
        execution_provenance=provenance,
    )

    assert summary["eligible_for_confirmatory_aggregate"] is False


def test_bundle_summary_is_deterministic_projection_of_checkpoint_and_evidence(
    tmp_path: Path,
    serialized_evidence: bytes,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    state_sha256 = _write_authentic_smoke_checkpoint(checkpoint_path)
    checkpoint = k3_verify_module._validate_k3_bundle_checkpoint(
        checkpoint_path.read_bytes(),
        context=CONTEXT,
        authenticated_run=CONTEXT.run_config,
    )
    evidence = load_k3_probe_evidence(serialized_evidence)

    summary = k3_verify_module._expected_k3_bundle_summary(
        run_config=RUN_CONFIG,
        evidence=evidence,
        checkpoint=checkpoint,
        execution_provenance=EXECUTION_PROVENANCE,
    )

    assert summary["schema_version"] == 1
    assert summary["claim_id"] == "K3"
    assert summary["supports_claim_verdict"] is False
    assert summary["eligible_for_confirmatory_aggregate"] is False
    assert (
        summary["provenance"]["harness_files_sha256"]
        == EXECUTION_PROVENANCE["harness_files_sha256"]
    )
    assert summary["model_state"] == {
        "initial_sha256": state_sha256,
        "final_sha256": state_sha256,
    }
    assert summary["metrics"]["paper_style"]["target_labels"] == [
        str(value) for value in evidence.arrays["target_labels"]
    ]
    assert summary["artifacts"] == {
        "checkpoint": "checkpoint.pt",
        "config": "config.json",
        "diagnostic": "diagnostic.png",
        "evidence": "evidence.npz",
    }


def test_bundle_summary_rejects_resealed_semantic_mutation(
    tmp_path: Path,
    serialized_evidence: bytes,
) -> None:
    checkpoint_path = tmp_path / "checkpoint.pt"
    _write_authentic_smoke_checkpoint(checkpoint_path)
    checkpoint = k3_verify_module._validate_k3_bundle_checkpoint(
        checkpoint_path.read_bytes(),
        context=CONTEXT,
        authenticated_run=CONTEXT.run_config,
    )
    evidence = load_k3_probe_evidence(serialized_evidence)
    summary = k3_verify_module._expected_k3_bundle_summary(
        run_config=RUN_CONFIG,
        evidence=evidence,
        checkpoint=checkpoint,
        execution_provenance=EXECUTION_PROVENANCE,
    )
    summary["supports_claim_verdict"] = True
    content = json.dumps(summary, sort_keys=True, allow_nan=False).encode()

    with pytest.raises(ValueError, match="does not match independently reconstructed"):
        k3_verify_module._validate_k3_bundle_summary(
            content,
            run_config=RUN_CONFIG,
            evidence=evidence,
            checkpoint=checkpoint,
            execution_provenance=EXECUTION_PROVENANCE,
        )


def _write_authentic_k3_bundle(
    bundle: Path,
    *,
    serialized_evidence: bytes,
    incomplete: bool = False,
    execution_provenance: dict[str, object] = EXECUTION_PROVENANCE,
) -> None:
    bundle.mkdir()
    if incomplete:
        (bundle / ".k3-incomplete").write_text("K3 transaction incomplete\n")
    (bundle / "config.json").write_bytes(CONFIG.read_bytes())
    _write_authentic_smoke_checkpoint(bundle / "checkpoint.pt")
    (bundle / "evidence.npz").write_bytes(serialized_evidence)
    checkpoint = k3_verify_module._validate_k3_bundle_checkpoint(
        (bundle / "checkpoint.pt").read_bytes(),
        context=CONTEXT,
        authenticated_run=CONTEXT.run_config,
    )
    evidence = load_k3_probe_evidence(serialized_evidence)
    summary = k3_verify_module._expected_k3_bundle_summary(
        run_config=RUN_CONFIG,
        evidence=evidence,
        checkpoint=checkpoint,
        execution_provenance=execution_provenance,
    )
    (bundle / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    figure, axis = plt.subplots(figsize=(3, 2))
    axis.plot([0, 1], [0, 1])
    figure.savefig(bundle / "diagnostic.png")
    plt.close(figure)
    files = {
        name: (bundle / name).read_bytes()
        for name in k3_verify_module.K3_BUNDLE_EXPECTED_ENTRIES
        if name != "artifacts.json"
    }
    files["artifacts.json"] = b""
    _seal_bundle_manifest(files)
    (bundle / "artifacts.json").write_bytes(files["artifacts.json"])


def test_verify_k3_run_bundle_accepts_complete_independently_replayed_bundle(
    tmp_path: Path,
    serialized_model_evidence: bytes,
) -> None:
    bundle = tmp_path / "k3-smoke"
    _write_authentic_k3_bundle(
        bundle,
        serialized_evidence=serialized_model_evidence,
    )

    report = k3_verify_module.verify_k3_run_bundle(bundle, context=CONTEXT)

    assert report.passed is True
    assert report.checks_failed == 0
    assert report.supports_claim_verdict is False


def test_verify_k3_run_bundle_rejects_caller_authored_provenance(
    tmp_path: Path,
    serialized_model_evidence: bytes,
) -> None:
    forged_provenance = dict(EXECUTION_PROVENANCE)
    forged_provenance["harness_files_sha256"] = {"forged.py": "f" * 64}
    bundle = tmp_path / "k3-forged-provenance"
    _write_authentic_k3_bundle(
        bundle,
        serialized_evidence=serialized_model_evidence,
        execution_provenance=forged_provenance,
    )

    report = k3_verify_module.verify_k3_run_bundle(bundle, context=CONTEXT)

    assert report.passed is False
    assert "independently reconstructed" in report.failures[0]


def _evidence_fixture() -> tuple[K3ProbeEvidence, tuple[K3ProbeCurvePoint, ...]]:
    sample_count = 6
    time_steps = RUN_CONFIG.block_size
    sample_indices = np.arange(0, sample_count * 5, 5, dtype=np.int64)
    train_identities = AUTHENTICATED_SEQUENCE_DATA.train_orbital_identities[
        sample_indices
    ]
    test_identities = AUTHENTICATED_SEQUENCE_DATA.test_orbital_identities[
        sample_indices
    ]
    train_positions = (
        AUTHENTICATED_SEQUENCE_DATA.train_inputs[sample_indices].detach().cpu().numpy()
    )
    test_positions = (
        AUTHENTICATED_SEQUENCE_DATA.test_inputs[sample_indices].detach().cpu().numpy()
    )
    orbital_params = [
        dict(zip(AUTHENTICATED_DATASET.orbital_parameters.keys, row, strict=True))
        for row in AUTHENTICATED_DATASET.orbital_parameters.values
    ]
    train_targets = {
        **compute_k3_newtonian_targets(train_positions),
        **compute_k3_geometry_targets(
            orbital_params,
            train_identities,
            time_steps=time_steps,
        ),
    }
    test_targets = {
        **compute_k3_newtonian_targets(test_positions),
        **compute_k3_geometry_targets(
            orbital_params,
            test_identities,
            time_steps=time_steps,
        ),
    }
    train_activations: dict[str, np.ndarray] = {}
    test_activations: dict[str, np.ndarray] = {}
    train_signal = np.zeros(
        (sample_count, time_steps, RUN_CONFIG.n_embd), dtype=np.float32
    )
    test_signal = np.zeros(
        (sample_count, time_steps, RUN_CONFIG.n_embd), dtype=np.float32
    )
    train_signal[:, :, 0] = train_targets["F_magnitude"].astype(np.float32)
    test_signal[:, :, 0] = test_targets["F_magnitude"].astype(np.float32)
    for layer_index, label in enumerate(CANONICAL_HOOK_INVENTORY):
        if layer_index in (0, 1):
            train_value = train_signal.copy()
            test_value = test_signal.copy()
        else:
            train_value = np.zeros_like(train_signal)
            test_value = np.zeros_like(test_signal)
        if label.endswith("_mlp_hidden"):
            train_value = np.concatenate((train_value,) * 4, axis=-1)
            test_value = np.concatenate((test_value,) * 4, axis=-1)
        train_activations[label] = train_value
        test_activations[label] = test_value
    evidence = fit_k3_probe_evidence(
        step=RUN_CONFIG.n_steps - 1,
        n_embd=RUN_CONFIG.n_embd,
        layer_labels=CANONICAL_HOOK_INVENTORY,
        train_sample_indices=sample_indices,
        train_orbital_identities=train_identities,
        train_start_positions=AUTHENTICATED_SEQUENCE_DATA.train_start_positions[
            sample_indices
        ],
        train_activations=train_activations,
        train_targets=train_targets,
        test_sample_indices=sample_indices.copy(),
        test_orbital_identities=test_identities,
        test_start_positions=AUTHENTICATED_SEQUENCE_DATA.test_start_positions[
            sample_indices
        ],
        test_activations=test_activations,
        test_targets=test_targets,
        diagnostic_train_indices=np.array([1, 3], dtype=np.int64),
        diagnostic_test_indices=np.array([0, 2], dtype=np.int64),
    )
    steps = tuple(range(0, RUN_CONFIG.n_steps, RUN_CONFIG.probe_frequency))
    if steps[-1] != RUN_CONFIG.n_steps - 1:
        steps += (RUN_CONFIG.n_steps - 1,)
    history = tuple(
        K3ProbeCurvePoint(
            step_index=step,
            update_count=step + 1,
            train_sample_indices=evidence.train.sample_indices.copy(),
            train_orbital_identities=evidence.train.orbital_identities.copy(),
            train_start_positions=evidence.train.start_positions.copy(),
            test_sample_indices=evidence.test.sample_indices.copy(),
            test_orbital_identities=evidence.test.orbital_identities.copy(),
            test_start_positions=evidence.test.start_positions.copy(),
            diagnostic_train_indices=evidence.diagnostic_train_indices.copy(),
            diagnostic_test_indices=evidence.diagnostic_test_indices.copy(),
            paper_style=evidence.paper_style,
            held_out=evidence.held_out,
        )
        for step in steps
    )
    return evidence, history


def test_evidence_apis_require_external_binding_and_context() -> None:
    evidence, history = _evidence_fixture()
    with pytest.raises(TypeError):
        _serialize_k3_probe_evidence(evidence, history)

    content = serialize_k3_probe_evidence(evidence, history)
    with pytest.raises(TypeError):
        _load_k3_probe_evidence(content)
    with pytest.raises(TypeError):
        _verify_k3_probe_evidence(content)


def test_evidence_authorities_reject_caller_supplied_source_hashes() -> None:
    authority_kwargs = {
        "run_config": RUN_CONFIG,
        "source_config_path": CONFIG,
        "probe_sample_size": 6,
        "dataset": AUTHENTICATED_DATASET,
        "sequence_data": AUTHENTICATED_SEQUENCE_DATA,
        "dataset_aggregate_sha256": "a" * 64,
        "sequence_content_sha256": "b" * 64,
    }

    forbidden = {"dataset_aggregate_sha256", "sequence_content_sha256"}
    assert forbidden.isdisjoint(field.name for field in fields(K3EvidenceRunBinding))
    assert forbidden.isdisjoint(
        field.name for field in fields(K3EvidenceVerificationContext)
    )
    with pytest.raises(TypeError):
        K3EvidenceRunBinding(**authority_kwargs)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        K3EvidenceVerificationContext(**authority_kwargs)  # type: ignore[arg-type]


def test_mutated_authenticated_sources_are_rejected_at_both_boundaries() -> None:
    evidence, history = _evidence_fixture()
    forged_dataset = replace(
        AUTHENTICATED_DATASET,
        metadata=replace(AUTHENTICATED_DATASET.metadata, seed=2),
    )
    forged_sequence = replace(
        AUTHENTICATED_SEQUENCE_DATA,
        train_inputs=AUTHENTICATED_SEQUENCE_DATA.train_inputs.clone(),
    )
    forged_sequence.train_inputs[0, 0, 0] += 1.0

    for field_name, forged_source in (
        ("dataset", forged_dataset),
        ("sequence_data", forged_sequence),
    ):
        with pytest.raises((RuntimeError, ValueError), match="authentication"):
            _serialize_k3_probe_evidence(
                evidence,
                history,
                binding=replace(BINDING, **{field_name: forged_source}),
            )
        report = _verify_k3_probe_evidence(
            b"not an archive",
            context=replace(CONTEXT, **{field_name: forged_source}),
        )
        assert report.passed is False
        assert "authentication" in report.failures[0]
        assert "readable NPZ archive" not in report.failures[0]


def test_complete_authenticated_run_binding_and_exact_schedule_are_persisted() -> None:
    evidence, history = _evidence_fixture()
    arrays = _unpack_npz(serialize_k3_probe_evidence(evidence, history))
    run_json = str(arrays["run_config_json"])

    assert set(json.loads(run_json)) == set(RUN_CONFIG.__dataclass_fields__)
    assert (
        str(arrays["run_config_sha256"])
        == hashlib.sha256(run_json.encode("utf-8")).hexdigest()
    )
    assert str(arrays["source_config_sha256"]) == RUN_CONFIG.source_config_sha256
    assert str(arrays["run_kind"]) == "smoke"
    assert int(arrays["block_size"]) == 20
    assert int(arrays["n_steps"]) == 51
    assert int(arrays["probe_frequency"]) == 50
    assert int(arrays["probe_sample_size"]) == 6
    assert int(arrays["n_embd"]) == 32
    assert (
        str(arrays["dataset_aggregate_sha256"])
        == AUTHENTICATED_DATASET.manifest.aggregate_sha256
    )
    assert (
        str(arrays["sequence_content_sha256"])
        == AUTHENTICATED_SEQUENCE_DATA._content_sha256
    )
    expected = np.asarray((0, 50), dtype=np.int64)
    np.testing.assert_array_equal(arrays["history_step"], expected)
    np.testing.assert_array_equal(arrays["history_update_count"], expected + 1)
    assert tuple(range(0, 51, 50)) == (0, 50)


def test_final_dimensions_use_sequence_length_at_full_trajectory_block() -> None:
    evidence, history = _evidence_fixture()
    full_trajectory_run = replace(
        RUN_CONFIG,
        block_size=RUN_CONFIG.num_points_per_trajectory,
        num_points_per_trajectory=RUN_CONFIG.block_size + 1,
    )

    k3_runner_module._validate_evidence_run_dimensions(
        evidence,
        history,
        run_config=full_trajectory_run,
        probe_sample_size=6,
    )


def test_verifier_dimensions_use_sequence_length_at_full_trajectory_block(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    full_trajectory_run = replace(
        RUN_CONFIG,
        block_size=RUN_CONFIG.num_points_per_trajectory,
        num_points_per_trajectory=RUN_CONFIG.block_size + 1,
    )

    assert k3_verify_module._validate_raw_arrays(
        arrays,
        6,
        run_config=full_trajectory_run,
    ) == (RUN_CONFIG.block_size, RUN_CONFIG.n_embd)


@pytest.mark.parametrize(
    ("name", "replacement"),
    (
        ("run_kind", "confirmatory"),
        ("block_size", np.int64(10)),
        ("run_config_json", "{}"),
        ("run_config_sha256", "0" * 64),
    ),
)
def test_archive_run_binding_mutations_are_rejected(
    serialized_evidence: bytes, name: str, replacement: object
) -> None:
    report = verify_k3_probe_evidence(
        _mutate_npz_array(serialized_evidence, name, (), replacement)
    )

    assert report.passed is False
    assert "authenticated run binding" in report.failures[0]


def test_archive_schedule_mutation_is_rejected(serialized_evidence: bytes) -> None:
    report = verify_k3_probe_evidence(
        _mutate_npz_array(serialized_evidence, "history_step", 0, np.int64(98))
    )

    assert report.passed is False
    assert "historical probe schedule" in report.failures[0]


def test_replaced_run_configs_fail_external_reauthentication() -> None:
    evidence, history = _evidence_fixture()
    forged = replace(RUN_CONFIG, block_size=10)
    with pytest.raises(ValueError, match="run config authentication"):
        _serialize_k3_probe_evidence(
            evidence, history, binding=replace(BINDING, run_config=forged)
        )

    content = serialize_k3_probe_evidence(evidence, history)
    report = _verify_k3_probe_evidence(
        content, context=replace(CONTEXT, run_config=forged)
    )
    assert report.passed is False
    assert "run config authentication" in report.failures[0]


def test_serialize_rejects_forged_estimator_settings_before_returning_bytes() -> None:
    evidence, history = _evidence_fixture()
    canonical = evidence.estimator_settings.copy()
    forged_settings = (
        {**canonical, "fit_intercept": 1},
        {**canonical, "positive": ""},
        {**canonical, "unexpected": False},
        {key: value for key, value in canonical.items() if key != "copy_X"},
    )

    for forged in forged_settings:
        evidence.estimator_settings.clear()
        evidence.estimator_settings.update(forged)
        with pytest.raises(ValueError, match="estimator settings"):
            serialize_k3_probe_evidence(evidence, history)


def test_real_probe_round_trip_is_deterministic_and_replay_verified(
    tmp_path: Path,
) -> None:
    evidence, history = _evidence_fixture()

    first = serialize_k3_probe_evidence(evidence, history)
    second = serialize_k3_probe_evidence(evidence, history)
    path = tmp_path / "evidence.npz"
    path.write_bytes(first)
    verified_bytes = load_k3_probe_evidence(first)
    verified_path = load_k3_probe_evidence(path)

    assert first == second
    assert verified_bytes.step == verified_path.step == 50
    assert verified_bytes.step_index == 50
    assert verified_bytes.update_count == 51
    assert verified_bytes.history_count == 2
    assert verified_bytes.supports_claim_verdict is False
    assert verify_k3_probe_evidence(first).passed is True


def test_mutated_final_stored_r2_is_rejected_by_independent_replay(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    changed = arrays["final_paper_style_r2"][0, 0] - 0.25
    arrays["final_paper_style_r2"][0, 0] = changed
    arrays["history_paper_style_r2"][-1, 0, 0] = changed
    mutated = _repack_npz(arrays)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "stored final probe score does not replay" in report.failures[0]


def test_mutated_raw_activation_is_rejected_by_independent_replay(
    serialized_evidence: bytes,
) -> None:
    observed = _unpack_npz(serialized_evidence)["final_test_activation_00"][0, 0, 0]
    mutated = _mutate_npz_array(
        serialized_evidence,
        "final_test_activation_00",
        (0, 0, 0),
        np.float32(observed + 1000.0),
    )

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "stored final probe score does not replay" in report.failures[0]


def test_mutated_raw_target_is_rejected_by_independent_replay(
    serialized_evidence: bytes,
) -> None:
    observed = _unpack_npz(serialized_evidence)["final_test_target_00"][0, 0]
    mutated = _mutate_npz_array(
        serialized_evidence, "final_test_target_00", (0, 0), observed + 500.0
    )

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "trusted physical target" in report.failures[0]


@pytest.mark.parametrize(
    ("name", "replacement"),
    (
        ("final_step", np.int64(99)),
        ("final_step_index", np.int64(99)),
        ("final_update_count", np.int64(100)),
    ),
)
def test_final_step_and_update_alias_disagreement_is_rejected(
    serialized_evidence: bytes, name: str, replacement: np.int64
) -> None:
    mutated = _mutate_npz_array(serialized_evidence, name, (), replacement)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "final step/update aliases disagree" in report.failures[0]


def test_canonical_layer_inventory_order_drift_is_rejected(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    arrays["layer_labels"] = arrays["layer_labels"][[1, 0, *range(2, 13)]]
    mutated = _repack_npz(arrays)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "canonical layer inventory or order drifted" in report.failures[0]


@pytest.mark.parametrize("mutation", ("missing", "extra"))
def test_exact_member_set_rejects_missing_or_extra_before_replay(
    serialized_evidence: bytes, mutation: str
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    if mutation == "missing":
        del arrays["final_train_activation_00"]
    else:
        arrays["unexpected_member"] = np.asarray(0, dtype=np.int64)
    mutated = _repack_npz(arrays)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "member set is incomplete or unexpected" in report.failures[0]
    assert "does not replay" not in report.failures[0]


def test_overlapping_train_and_test_orbital_identities_are_rejected(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    arrays["final_test_orbital_identities"] = arrays[
        "final_train_orbital_identities"
    ].copy()
    arrays["history_test_orbital_identities"] = arrays[
        "history_train_orbital_identities"
    ].copy()
    mutated = _repack_npz(arrays)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "train/test orbital identities overlap" in report.failures[0]


@pytest.mark.parametrize(
    ("name", "replacement"),
    (
        ("estimator_name", "malformed.LinearRegression"),
        ("estimator_fit_intercept", np.bool_(False)),
    ),
)
def test_malformed_estimator_metadata_is_rejected(
    serialized_evidence: bytes, name: str, replacement: object
) -> None:
    mutated = _mutate_npz_array(serialized_evidence, name, (), replacement)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "malformed estimator metadata" in report.failures[0]


def test_wrong_raw_array_dtype_is_rejected(serialized_evidence: bytes) -> None:
    arrays = _unpack_npz(serialized_evidence)
    arrays["final_train_activation_00"] = arrays["final_train_activation_00"].astype(
        np.float64
    )
    mutated = _repack_npz(arrays)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "activation dtype or shape mismatch" in report.failures[0]


def test_nonfinite_raw_array_value_is_rejected(serialized_evidence: bytes) -> None:
    mutated = _mutate_npz_array(
        serialized_evidence, "final_train_activation_00", (0, 0, 0), np.float32(np.nan)
    )

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "nonfinite K3 evidence values" in report.failures[0]


def test_wrong_raw_array_dimension_is_rejected(serialized_evidence: bytes) -> None:
    arrays = _unpack_npz(serialized_evidence)
    arrays["final_train_target_00"] = arrays["final_train_target_00"][:, :1]
    mutated = _repack_npz(arrays)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "dtype or shape mismatch for final_train_target_00" in report.failures[0]


def test_inserted_historical_raw_activation_member_is_rejected(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    arrays["history_train_activation_00"] = arrays["final_train_activation_00"][
        None, ...
    ]
    mutated = _repack_npz(arrays)

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "historical raw activations or targets are forbidden" in report.failures[0]


def test_final_summary_replays_first_exact_ties_and_family_reductions(
    serialized_evidence: bytes,
) -> None:
    arrays = load_k3_probe_evidence(serialized_evidence).arrays
    target_count = len(arrays["target_labels"])
    target_axis = np.arange(target_count)
    expected_target_scores: dict[str, np.ndarray] = {}
    for scheme, selection_table, selected_score_table in (
        (
            "paper",
            arrays["final_paper_style_r2_last"],
            arrays["final_paper_style_r2_last"],
        ),
        (
            "held_out",
            arrays["final_held_out_training_r2_last"],
            arrays["final_held_out_held_out_r2_last"],
        ),
    ):
        selected = np.argmax(selection_table, axis=0)
        best = selection_table[selected, target_axis]
        ties = (selection_table == best[None, :]).T
        np.testing.assert_array_equal(
            arrays[f"summary_{scheme}_selected_layer_index"], selected
        )
        np.testing.assert_array_equal(arrays[f"summary_{scheme}_tie_mask"], ties)
        assert bool(np.all(ties.sum(axis=1) == 2))
        if scheme == "paper":
            np.testing.assert_array_equal(arrays["summary_paper_r2_last"], best)
            expected_target_scores["paper_style"] = best
        else:
            held_scores = selected_score_table[selected, target_axis]
            np.testing.assert_array_equal(
                arrays["summary_held_out_training_r2_last"], best
            )
            np.testing.assert_array_equal(
                arrays["summary_held_out_r2_last"], held_scores
            )
            expected_target_scores["held_out"] = held_scores

    target_indices = {
        str(name): index for index, name in enumerate(arrays["target_labels"])
    }
    families = (
        ("F_magnitude", "Fx", "Fy"),
        ("a", "b", "LRL_x", "LRL_y"),
    )
    for scheme, target_scores in expected_target_scores.items():
        family_scores = tuple(
            target_scores[[target_indices[name] for name in family]]
            for family in families
        )
        np.testing.assert_array_equal(
            arrays[f"summary_{scheme}_family_mean_r2_last"],
            np.asarray([np.mean(scores) for scores in family_scores]),
        )
        np.testing.assert_array_equal(
            arrays[f"summary_{scheme}_family_minimum_r2_last"],
            np.asarray([np.min(scores) for scores in family_scores]),
        )


def test_sub_tolerance_score_attack_cannot_redefine_exact_ties(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    target_index = 0
    tied_layers = np.flatnonzero(arrays["summary_paper_tie_mask"][target_index])
    assert len(tied_layers) > 1
    attacked_layer = int(tied_layers[-1])
    arrays["final_paper_style_r2_last"][attacked_layer, target_index] += 5e-11
    arrays["history_paper_style_r2_last"][-1, attacked_layer, target_index] = arrays[
        "final_paper_style_r2_last"
    ][attacked_layer, target_index]

    stored_scores = arrays["final_paper_style_r2_last"]
    target_axis = np.arange(stored_scores.shape[1])
    stored_selected = np.argmax(stored_scores, axis=0).astype(np.int64)
    stored_best = stored_scores[stored_selected, target_axis]
    arrays["summary_paper_selected_layer_index"] = stored_selected
    arrays["summary_paper_tie_mask"] = (stored_scores == stored_best[None, :]).T
    arrays["summary_paper_r2_last"] = stored_best
    target_indices = {
        str(name): index for index, name in enumerate(arrays["target_labels"])
    }
    family_scores = tuple(
        stored_best[[target_indices[name] for name in family]]
        for family in (("F_magnitude", "Fx", "Fy"), ("a", "b", "LRL_x", "LRL_y"))
    )
    arrays["summary_paper_style_family_mean_r2_last"] = np.asarray(
        [np.mean(scores) for scores in family_scores]
    )
    arrays["summary_paper_style_family_minimum_r2_last"] = np.asarray(
        [np.min(scores) for scores in family_scores]
    )

    report = verify_k3_probe_evidence(_repack_npz(arrays))

    assert report.passed is False
    assert "canonical first-tie selection or tie set mismatch" in report.failures[0]


def test_self_consistent_orbital_identity_shift_is_rejected_by_trusted_rows(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    replacement = arrays["final_train_orbital_identities"][1]
    final_identities = arrays["final_train_orbital_identities"].copy()
    final_identities[0] = replacement
    history_identities = arrays["history_train_orbital_identities"].copy()
    history_identities[:, 0] = replacement
    arrays["final_train_orbital_identities"] = final_identities
    arrays["history_train_orbital_identities"] = history_identities

    report = verify_k3_probe_evidence(_repack_npz(arrays))

    assert report.passed is False
    assert any("trusted sequence row" in failure for failure in report.failures)


def test_serializer_rejects_evidence_identity_shift_against_trusted_rows() -> None:
    evidence, history = _evidence_fixture()
    forged_identities = evidence.train.orbital_identities.copy()
    forged_identities[0] = forged_identities[1]
    forged_evidence = replace(
        evidence,
        train=replace(evidence.train, orbital_identities=forged_identities),
    )

    with pytest.raises(ValueError, match="trusted sequence row"):
        serialize_k3_probe_evidence(forged_evidence, history)


def test_self_consistent_refit_with_forged_physical_target_cannot_serialize() -> None:
    evidence, _ = _evidence_fixture()
    train_targets = {
        name: value.copy() for name, value in evidence.train.targets.items()
    }
    test_targets = {name: value.copy() for name, value in evidence.test.targets.items()}
    train_targets["x"] += 0.25
    test_targets["x"] += 0.25
    forged = fit_k3_probe_evidence(
        step=evidence.step,
        n_embd=RUN_CONFIG.n_embd,
        layer_labels=evidence.layer_labels,
        train_sample_indices=evidence.train.sample_indices,
        train_orbital_identities=evidence.train.orbital_identities,
        train_start_positions=evidence.train.start_positions,
        train_activations=evidence.train.activations,
        train_targets=train_targets,
        test_sample_indices=evidence.test.sample_indices,
        test_orbital_identities=evidence.test.orbital_identities,
        test_start_positions=evidence.test.start_positions,
        test_activations=evidence.test.activations,
        test_targets=test_targets,
        diagnostic_train_indices=evidence.diagnostic_train_indices,
        diagnostic_test_indices=evidence.diagnostic_test_indices,
    )
    history = tuple(
        K3ProbeCurvePoint(
            step_index=step,
            update_count=step + 1,
            train_sample_indices=forged.train.sample_indices.copy(),
            train_orbital_identities=forged.train.orbital_identities.copy(),
            train_start_positions=forged.train.start_positions.copy(),
            test_sample_indices=forged.test.sample_indices.copy(),
            test_orbital_identities=forged.test.orbital_identities.copy(),
            test_start_positions=forged.test.start_positions.copy(),
            diagnostic_train_indices=forged.diagnostic_train_indices.copy(),
            diagnostic_test_indices=forged.diagnostic_test_indices.copy(),
            paper_style=forged.paper_style,
            held_out=forged.held_out,
        )
        for step in (0, RUN_CONFIG.n_steps - 1)
    )

    with pytest.raises(ValueError, match="trusted physical target"):
        serialize_k3_probe_evidence(forged, history)


def test_serializer_rejects_forged_physical_target() -> None:
    evidence, history = _evidence_fixture()
    forged_targets = {
        name: value.copy() for name, value in evidence.train.targets.items()
    }
    forged_targets["x"] += 0.25
    forged_evidence = replace(
        evidence,
        train=replace(evidence.train, targets=forged_targets),
    )

    with pytest.raises(ValueError, match="trusted physical target"):
        serialize_k3_probe_evidence(forged_evidence, history)


def test_self_consistent_out_of_range_diagnostic_index_is_rejected(
    serialized_evidence: bytes,
) -> None:
    arrays = _unpack_npz(serialized_evidence)
    replacement = len(np.unique(AUTHENTICATED_SEQUENCE_DATA.train_orbital_identities))
    final_indices = arrays["final_diagnostic_train_indices"].copy()
    final_indices[0] = replacement
    history_indices = arrays["history_diagnostic_train_indices"].copy()
    history_indices[:, 0] = replacement
    arrays["final_diagnostic_train_indices"] = final_indices
    arrays["history_diagnostic_train_indices"] = history_indices

    report = verify_k3_probe_evidence(_repack_npz(arrays))

    assert report.passed is False
    assert any("trusted diagnostic orbit range" in item for item in report.failures)


def test_serializer_rejects_out_of_range_diagnostic_index() -> None:
    evidence, history = _evidence_fixture()
    forged_indices = evidence.diagnostic_train_indices.copy()
    forged_indices[0] = len(
        np.unique(AUTHENTICATED_SEQUENCE_DATA.train_orbital_identities)
    )
    forged_evidence = replace(
        evidence,
        diagnostic_train_indices=forged_indices,
    )

    with pytest.raises(ValueError, match="trusted diagnostic orbit range"):
        serialize_k3_probe_evidence(forged_evidence, history)


def test_mutated_summary_selected_layer_is_rejected(
    serialized_evidence: bytes,
) -> None:
    observed = int(
        _unpack_npz(serialized_evidence)["summary_paper_selected_layer_index"][0]
    )
    replacement = np.int64((observed + 1) % len(CANONICAL_HOOK_INVENTORY))
    mutated = _mutate_npz_array(
        serialized_evidence,
        "summary_paper_selected_layer_index",
        0,
        replacement,
    )

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "canonical first-tie selection or tie set mismatch" in report.failures[0]


def test_mutated_summary_complete_tie_mask_is_rejected(
    serialized_evidence: bytes,
) -> None:
    observed = _unpack_npz(serialized_evidence)["summary_paper_tie_mask"][0, 0]
    mutated = _mutate_npz_array(
        serialized_evidence,
        "summary_paper_tie_mask",
        (0, 0),
        np.bool_(not bool(observed)),
    )

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "canonical first-tie selection or tie set mismatch" in report.failures[0]


def test_mutated_family_summary_is_rejected(serialized_evidence: bytes) -> None:
    observed = _unpack_npz(serialized_evidence)[
        "summary_held_out_family_minimum_r2_last"
    ][0]
    mutated = _mutate_npz_array(
        serialized_evidence,
        "summary_held_out_family_minimum_r2_last",
        0,
        np.float64(observed + 0.25),
    )

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "persisted family summary mismatch" in report.failures[0]


def test_one_run_cannot_claim_a_verdict(serialized_evidence: bytes) -> None:
    mutated = _mutate_npz_array(
        serialized_evidence,
        "supports_claim_verdict",
        (),
        np.bool_(True),
    )

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "one K3 run cannot support a claim verdict" in report.failures[0]
    assert report.supports_claim_verdict is False


def test_pickled_object_member_is_rejected(serialized_evidence: bytes) -> None:
    arrays = _unpack_npz(serialized_evidence)
    arrays["estimator_name"] = np.asarray(
        ["sklearn.linear_model.LinearRegression"], dtype=object
    )
    mutated = _repack_npz(arrays, object_members=frozenset({"estimator_name"}))

    report = verify_k3_probe_evidence(mutated)

    assert report.passed is False
    assert "object arrays and pickle are forbidden" in report.failures[0]
