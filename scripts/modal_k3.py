from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import site
import subprocess
import time
from pathlib import Path

import modal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_ROOT = PROJECT_ROOT / ".cache" / "modal-k3-payload"
PROJECT_BUNDLE = PAYLOAD_ROOT / "project.bundle"
PROJECT_BUNDLE_SHA256 = PAYLOAD_ROOT / "project_bundle.sha256"
PROJECT_COMMIT = PAYLOAD_ROOT / "project_commit.txt"
DATASET_ROOT = PROJECT_ROOT / "outputs" / "k3-dataset"
UPSTREAM_ROOT = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"

APP_NAME = "kepler-newton-k3-confirmatory"
VOLUME_NAME = "kepler-newton-k3-confirmatory"
GPU_TYPE = "T4"
BLOCK_SIZES = (1, 2, 5, 10, 20, 50, 100)
SENSITIVITY_BLOCK_SIZES = (2, 100)
SENSITIVITY_SEEDS = (1, 2, 3, 4, 5)
PARENT_RUN_ID = "k3-confirmatory-20260811t105710z-65ed122"
DATASET_SHA256 = "4c7f1e55618ab86f176244cebbff363b69feb205fc61443dcee3758f4e111144"
SENSITIVITY_CONFIG_SHA256 = (
    "94deb36ee2b348fd1ec89707d885d2cb693922c3606dcdaf6d72e99161c0eb3d"
)
BUNDLE_FILES = (
    "artifacts.json",
    "checkpoint.pt",
    "config.json",
    "diagnostic.png",
    "evidence.npz",
    "summary.json",
)
AGGREGATE_FILES = ("artifacts.json", "config.json", "summary.json")
RUN_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")
RESULT_MARKER = "K3_MODAL_RESULT="
VENV_PYTHON = "/repo/.venv/bin/python"
VENV_SITE_PACKAGES = Path("/repo/.venv/lib/python3.12/site-packages")
MAX_RECEIPT_BYTES = 1024 * 1024


def _local_git_output(argv: list[str]) -> str:
    return subprocess.run(
        argv,
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_local_payload() -> None:
    required = (
        PROJECT_BUNDLE,
        PROJECT_BUNDLE_SHA256,
        PROJECT_COMMIT,
        DATASET_ROOT / "preparation.json",
        DATASET_ROOT / "dataset_manifest.json",
        UPSTREAM_ROOT / "fig6_block_size_kepler_newton.ipynb",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"missing K3 Modal payload files: {missing}")

    expected_commit = PROJECT_COMMIT.read_text().strip()
    local_commit = _local_git_output(["git", "rev-parse", "HEAD"])
    if local_commit != expected_commit:
        raise RuntimeError("local HEAD does not match project_commit.txt")
    local_status = _local_git_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"]
    )
    if local_status:
        raise RuntimeError(f"local repository is dirty: {local_status}")
    bundle_heads = _local_git_output(
        ["git", "bundle", "list-heads", str(PROJECT_BUNDLE)]
    ).splitlines()
    if bundle_heads != [f"{expected_commit} refs/heads/main"]:
        raise RuntimeError(
            "project bundle does not contain exactly the pinned main ref"
        )
    _local_git_output(["git", "bundle", "verify", str(PROJECT_BUNDLE)])

    hash_record = PROJECT_BUNDLE_SHA256.read_text().splitlines()
    if len(hash_record) != 1:
        raise RuntimeError("project bundle SHA-256 sidecar is malformed")
    try:
        expected_bundle_sha256, bundle_name = hash_record[0].split("  ")
    except ValueError as exc:
        raise RuntimeError("project bundle SHA-256 sidecar is malformed") from exc
    bundle_sha256 = _sha256(PROJECT_BUNDLE)
    if (
        len(expected_bundle_sha256) != 64
        or any(
            character not in "0123456789abcdef" for character in expected_bundle_sha256
        )
        or bundle_name != "project.bundle"
        or bundle_sha256 != expected_bundle_sha256
    ):
        raise RuntimeError("project bundle SHA-256 does not match its sidecar")


if modal.is_local():
    _require_local_payload()

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install("uv==0.10.8")
    .add_local_file(PROJECT_BUNDLE, "/payload/project.bundle", copy=True)
    .add_local_file(
        PROJECT_BUNDLE_SHA256,
        "/payload/project_bundle.sha256",
        copy=True,
    )
    .add_local_file(PROJECT_COMMIT, "/payload/project_commit.txt", copy=True)
    .run_commands(
        "cd /payload && sha256sum -c project_bundle.sha256",
        "git clone --branch main /payload/project.bundle /repo",
        "cd /repo && git checkout --detach $(cat /payload/project_commit.txt)",
        'cd /repo && test -z "$(git status --porcelain=v1 --untracked-files=all)"',
    )
    .add_local_dir(DATASET_ROOT, "/repo/outputs/k3-dataset", copy=True)
    .add_local_dir(
        UPSTREAM_ROOT,
        "/repo/.cache/upstream/newton-kepler",
        copy=True,
    )
    .run_commands("cd /repo && uv sync --frozen --no-dev --no-install-project")
    .env(
        {
            "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": "/repo/src",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

app = modal.App(APP_NAME)
results_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _checked_output(argv: list[str]) -> str:
    return subprocess.run(
        argv,
        cwd="/repo",
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _activate_repo_venv() -> None:
    if not VENV_SITE_PACKAGES.is_dir():
        raise RuntimeError(f"missing repository venv site-packages: {VENV_SITE_PACKAGES}")
    site.addsitedir(str(VENV_SITE_PACKAGES))


def _verify_remote_project() -> tuple[str, str]:
    expected_commit = Path("/payload/project_commit.txt").read_text().strip()
    observed_commit = _checked_output(["git", "rev-parse", "HEAD"])
    if observed_commit != expected_commit:
        raise RuntimeError(
            f"project commit mismatch: expected {expected_commit}, got {observed_commit}"
        )
    git_status = _checked_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"]
    )
    if git_status:
        raise RuntimeError(
            f"remote project tree is dirty before K3 operation: {git_status}"
        )
    bundle_record = Path("/payload/project_bundle.sha256").read_text().split()
    if len(bundle_record) != 2 or bundle_record[1] != "project.bundle":
        raise RuntimeError("remote project bundle SHA-256 sidecar is malformed")
    return observed_commit, bundle_record[0]


def _validate_run_id(run_id: str) -> None:
    if RUN_ID_PATTERN.fullmatch(run_id) is None:
        raise ValueError(f"invalid run id: {run_id!r}")


def _receipt_paths(run_id: str) -> tuple[Path, Path, Path]:
    run_root = Path("/results") / run_id
    receipt_root = run_root / "receipts"
    reservation_root = run_root / "reservations"
    return run_root, receipt_root, reservation_root


def _write_json_no_replace(path: Path, payload: dict[str, object]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)


def _read_json_receipt(path: Path) -> dict[str, object]:
    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"missing or non-regular K3 receipt: {path}")
    size = path.stat().st_size
    if size < 2 or size > MAX_RECEIPT_BYTES:
        raise RuntimeError(f"invalid K3 receipt size: {path} ({size} bytes)")
    value = json.loads(path.read_bytes())
    if type(value) is not dict:
        raise RuntimeError(f"K3 receipt must contain one JSON object: {path}")
    return value


def _parse_probe_stdout(stdout: str, *, expected_mode: str) -> dict[str, object]:
    marked = [
        line.removeprefix(RESULT_MARKER)
        for line in stdout.splitlines()
        if line.startswith(RESULT_MARKER)
    ]
    if len(marked) != 1:
        raise RuntimeError(
            f"K3 probe emitted {len(marked)} marked reports, expected exactly one"
        )
    report = json.loads(marked[0])
    if type(report) is not dict or report.get("mode") != expected_mode:
        raise RuntimeError("K3 probe report has the wrong schema or mode")
    return report


def _run_probe(
    mode: str,
    *,
    block_size: int = 100,
    seed: int | None = None,
    output_dir: Path | None = None,
    timeout_seconds: int | None = None,
) -> dict[str, object]:
    config_path = (
        "/repo/configs/k3_context.json"
        if seed is None
        else "/repo/configs/k3_seed_sensitivity.json"
    )
    command = [
        VENV_PYTHON,
        "scripts/modal_k3_probe.py",
        mode,
        "--block-size",
        str(block_size),
        "--project-root",
        "/repo",
        "--config",
        config_path,
        "--prepared-dataset-root",
        "/repo/outputs/k3-dataset",
        "--dataset-sha256",
        DATASET_SHA256,
        "--upstream-root",
        "/repo/.cache/upstream/newton-kepler",
        "--manifest",
        "/repo/references/upstream.json",
    ]
    if seed is not None:
        command.extend(("--seed", str(seed)))
    if output_dir is not None:
        command.extend(("--output-dir", str(output_dir)))
    completed = subprocess.run(
        command,
        cwd="/repo",
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        diagnostic = (completed.stdout + "\n" + completed.stderr)[-12000:]
        raise RuntimeError(
            f"K3 {mode} probe failed with exit {completed.returncode}: {diagnostic}"
        )
    report = _parse_probe_stdout(completed.stdout, expected_mode=mode)
    if (
        report.get("passed") is not True
        or report.get("supports_claim_verdict") is not False
    ):
        raise RuntimeError(f"K3 {mode} probe did not return a non-verdict-bearing pass")
    return report


def _bind_remote_identity(
    report: dict[str, object],
    *,
    project_commit: str,
    project_bundle_sha256: str,
) -> dict[str, object]:
    if "project_commit" in report or "project_bundle_sha256" in report:
        raise RuntimeError("K3 probe attempted to supply wrapper-owned Git identity")
    return {
        **report,
        "dataset_aggregate_sha256": DATASET_SHA256,
        "modal_function_call_id": modal.current_function_call_id(),
        "modal_input_id": modal.current_input_id(),
        "project_bundle_sha256": project_bundle_sha256,
        "project_commit": project_commit,
    }


def _require_preflight_receipt(
    path: Path,
    *,
    mode: str,
    project_commit: str,
    project_bundle_sha256: str,
) -> dict[str, object]:
    receipt = _read_json_receipt(path)
    expected = {
        "dataset_aggregate_sha256": DATASET_SHA256,
        "mode": mode,
        "passed": True,
        "project_bundle_sha256": project_bundle_sha256,
        "project_commit": project_commit,
        "supports_claim_verdict": False,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"K3 {mode} preflight receipt does not match this execution")
    if receipt.get("checks_failed") != 0 or not isinstance(
        receipt.get("checks_passed"), int
    ):
        raise RuntimeError(f"K3 {mode} preflight receipt has invalid check counts")
    return receipt


def _artifact_hashes(bundle_dir: Path) -> dict[str, str]:
    observed_files = {path.name for path in bundle_dir.iterdir()}
    if observed_files != set(BUNDLE_FILES):
        raise RuntimeError(
            f"unexpected K3 bundle membership: expected {sorted(BUNDLE_FILES)}, "
            f"got {sorted(observed_files)}"
        )
    return {name: _sha256(bundle_dir / name) for name in sorted(BUNDLE_FILES)}


def _aggregate_hashes(aggregate_dir: Path) -> dict[str, str]:
    observed_files = {path.name for path in aggregate_dir.iterdir()}
    if observed_files != set(AGGREGATE_FILES):
        raise RuntimeError(
            "unexpected K3 aggregate membership: "
            f"expected {sorted(AGGREGATE_FILES)}, got {sorted(observed_files)}"
        )
    return {name: _sha256(aggregate_dir / name) for name in AGGREGATE_FILES}


def _run_json_cli(
    command: list[str], *, expected_keys: set[str], timeout_seconds: int
) -> dict[str, object]:
    completed = subprocess.run(
        command,
        cwd="/repo",
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
    )
    if completed.returncode != 0:
        diagnostic = (completed.stdout + "\n" + completed.stderr)[-12000:]
        raise RuntimeError(
            f"K3 aggregate command failed with exit {completed.returncode}: {diagnostic}"
        )
    report = json.loads(completed.stdout)
    if type(report) is not dict or set(report) != expected_keys:
        raise RuntimeError("K3 aggregate command returned the wrong JSON schema")
    return report


def _aggregate_common_arguments(run_id: str) -> list[str]:
    return [
        *(
            str(Path("/results") / run_id / f"k3-b{block_size}")
            for block_size in BLOCK_SIZES
        ),
        "--prepared-dataset-root",
        "/repo/outputs/k3-dataset",
        "--dataset-sha256",
        DATASET_SHA256,
        "--upstream-root",
        "/repo/.cache/upstream/newton-kepler",
        "--manifest",
        "/repo/references/upstream.json",
        "--config",
        "/repo/configs/k3_context.json",
        "--probe-sample-size",
        "1000",
    ]


def _require_verified_source_receipts(
    receipt_root: Path,
    *,
    run_id: str,
    project_commit: str,
    project_bundle_sha256: str,
) -> None:
    for block_size in BLOCK_SIZES:
        producer = _read_json_receipt(receipt_root / f"producer-b{block_size}.json")
        verifier = _read_json_receipt(receipt_root / f"verifier-b{block_size}.json")
        expected = {
            "artifact_sha256": producer.get("artifact_sha256"),
            "block_size": block_size,
            "dataset_aggregate_sha256": DATASET_SHA256,
            "mode": "fresh-verifier",
            "passed": True,
            "project_bundle_sha256": project_bundle_sha256,
            "project_commit": project_commit,
            "run_id": run_id,
            "supports_claim_verdict": False,
        }
        if any(verifier.get(key) != value for key, value in expected.items()):
            raise RuntimeError(
                f"K3 block {block_size} lacks a matching fresh-verifier receipt"
            )


@app.function(
    image=image,
    cpu=1.0,
    memory=4096,
    timeout=600,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def context_preflight(run_id: str) -> dict[str, object]:
    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, _ = _receipt_paths(run_id)
    receipt_path = receipt_root / "preflight-context.json"
    if receipt_path.exists():
        raise FileExistsError(f"refusing duplicate K3 operation: {receipt_path}")
    report = _bind_remote_identity(
        _run_probe("context"),
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    _write_json_no_replace(receipt_path, report)
    results_volume.commit()
    return report


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=600,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def cuda_preflight(run_id: str) -> dict[str, object]:
    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, _ = _receipt_paths(run_id)
    receipt_path = receipt_root / "preflight-cuda.json"
    if receipt_path.exists():
        raise FileExistsError(f"refusing duplicate K3 operation: {receipt_path}")
    _require_preflight_receipt(
        receipt_root / "preflight-context.json",
        mode="context",
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    report = _bind_remote_identity(
        _run_probe("cuda", block_size=1),
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    if report["effective_batch_size"] != 12800:
        raise RuntimeError("T4 preflight did not exercise effective batch 12800")
    if type(report.get("cuda_device")) is not str or "T4" not in report["cuda_device"]:
        raise RuntimeError(f"sealed GPU is T4, got {report.get('cuda_device')!r}")
    _write_json_no_replace(receipt_path, report)
    results_volume.commit()
    return report


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def sensitivity_parent_preflight(run_id: str) -> dict[str, object]:
    _activate_repo_venv()
    from kepler_newton_repro.k3_contract import load_k3_sensitivity_contract
    from kepler_newton_repro.k3_sensitivity_aggregate import (
        _load_parent_snapshot_subprocess,
    )

    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, _ = _receipt_paths(run_id)
    receipt_path = receipt_root / "preflight-sensitivity-parent.json"
    if receipt_path.exists():
        raise FileExistsError(f"refusing duplicate K3 operation: {receipt_path}")
    for mode in ("context", "cuda"):
        _require_preflight_receipt(
            receipt_root / f"preflight-{mode}.json",
            mode=mode,
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
        )
    contract = load_k3_sensitivity_contract(
        Path("/repo/configs/k3_seed_sensitivity.json")
    )
    parent_run_root, parent_receipt_root, _ = _receipt_paths(contract.parent_run_id)
    _require_verified_source_receipts(
        parent_receipt_root,
        run_id=contract.parent_run_id,
        project_commit=contract.parent_project_commit,
        project_bundle_sha256=contract.parent_project_bundle_sha256,
    )
    expected_artifacts = {
        block_size: dict(artifacts)
        for block_size, artifacts in contract.parent_endpoint_artifact_sha256
    }
    parent_worktree = _materialize_parent_worktree(contract.parent_project_commit)
    try:
        observed_artifacts: dict[str, dict[str, str]] = {}
        for block_size in SENSITIVITY_BLOCK_SIZES:
            snapshot = _load_parent_snapshot_subprocess(
                parent_run_root / f"k3-b{block_size}",
                block_size=block_size,
                parent_project_root=parent_worktree,
                parent_project_commit=contract.parent_project_commit,
                extension_project_root=Path("/repo"),
                prepared_dataset_root=Path("/repo/outputs/k3-dataset"),
                expected_dataset_aggregate_sha256=DATASET_SHA256,
                upstream_root=Path("/repo/.cache/upstream/newton-kepler"),
            )
            artifacts = {
                "artifacts.json": snapshot.artifact_manifest_sha256,
                **dict(snapshot.artifact_sha256),
            }
            if artifacts != expected_artifacts[block_size]:
                raise RuntimeError(
                    f"parent preflight artifact mismatch for B={block_size}"
                )
            observed_artifacts[str(block_size)] = artifacts
    finally:
        _remove_parent_worktree(parent_worktree)
    report = _bind_remote_identity(
        {
            "checks_failed": 0,
            "checks_passed": len(SENSITIVITY_BLOCK_SIZES),
            "mode": "sensitivity-parent",
            "parent_artifact_sha256": observed_artifacts,
            "parent_project_bundle_sha256": contract.parent_project_bundle_sha256,
            "parent_project_commit": contract.parent_project_commit,
            "parent_run_id": contract.parent_run_id,
            "passed": True,
            "run_id": run_id,
            "supports_claim_verdict": False,
        },
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    _write_json_no_replace(receipt_path, report)
    results_volume.commit()
    return report


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=900,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def profile_runtime(run_id: str) -> dict[str, object]:
    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, reservation_root = _receipt_paths(run_id)
    receipt_path = receipt_root / "profile-b100.json"
    failure_path = receipt_root / "profile-failure-b100.json"
    if receipt_path.exists() and failure_path.exists():
        raise RuntimeError(
            "contradictory K3 runtime profile receipts require manual audit"
        )
    if receipt_path.exists():
        raise FileExistsError(f"refusing duplicate K3 operation: {receipt_path}")
    if failure_path.exists():
        raise FileExistsError(
            f"refusing K3 runtime profile after recorded failure: {failure_path}"
        )

    reservation_root.mkdir(parents=True, exist_ok=True)
    reservation_dir = reservation_root / "profile-b100"
    reservation_dir.mkdir(exist_ok=False)
    _write_json_no_replace(
        reservation_dir / "started.json",
        {
            "block_size": 100,
            "dataset_aggregate_sha256": DATASET_SHA256,
            "modal_function_call_id": modal.current_function_call_id(),
            "modal_input_id": modal.current_input_id(),
            "modal_task_id": os.environ.get("MODAL_TASK_ID"),
            "project_bundle_sha256": bundle_sha256,
            "project_commit": project_commit,
            "run_id": run_id,
            "state": "profile_reserved",
            "supports_claim_verdict": False,
        },
    )
    results_volume.commit()

    try:
        report = _bind_remote_identity(
            _run_probe("profile", block_size=100, timeout_seconds=600),
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
        )
        if report["effective_batch_size"] != 128:
            raise RuntimeError(
                "K3 runtime profile did not exercise effective batch 128"
            )
        cuda_device = report.get("cuda_device")
        if type(cuda_device) is not str or "T4" not in cuda_device:
            raise RuntimeError(f"K3 runtime profile requires T4, got {cuda_device!r}")
        report.update({"run_id": run_id})
    except Exception as exc:
        failure_report = {
            "block_size": 100,
            "exception_message": str(exc),
            "exception_type": type(exc).__name__,
            "modal_function_call_id": modal.current_function_call_id(),
            "modal_input_id": modal.current_input_id(),
            "modal_task_id": os.environ.get("MODAL_TASK_ID"),
            "project_bundle_sha256": bundle_sha256,
            "project_commit": project_commit,
            "run_id": run_id,
            "supports_claim_verdict": False,
        }
        _write_json_no_replace(failure_path, failure_report)
        results_volume.commit()
        raise

    _write_json_no_replace(receipt_path, report)
    results_volume.commit()
    return report


def _require_verified_sensitivity_receipts(
    receipt_root: Path,
    *,
    run_id: str,
    project_commit: str,
    project_bundle_sha256: str,
    seeds: tuple[int, ...],
) -> dict[int, dict[int, dict[str, str]]]:
    verified: dict[int, dict[int, dict[str, str]]] = {}
    for seed in seeds:
        verified[seed] = {}
        for block_size in SENSITIVITY_BLOCK_SIZES:
            producer = _read_json_receipt(
                receipt_root / f"producer-s{seed}-b{block_size}.json"
            )
            verifier = _read_json_receipt(
                receipt_root / f"verifier-s{seed}-b{block_size}.json"
            )
            expected = {
                "block_size": block_size,
                "dataset_aggregate_sha256": DATASET_SHA256,
                "passed": True,
                "project_bundle_sha256": project_bundle_sha256,
                "project_commit": project_commit,
                "run_id": run_id,
                "run_kind": "sensitivity",
                "seed": seed,
                "supports_claim_verdict": False,
            }
            if any(producer.get(key) != value for key, value in expected.items()):
                raise RuntimeError("sensitivity producer receipt identity mismatch")
            if any(verifier.get(key) != value for key, value in expected.items()):
                raise RuntimeError("sensitivity verifier receipt identity mismatch")
            if producer.get("mode") != "producer" or verifier.get("mode") != "fresh-verifier":
                raise RuntimeError("sensitivity source lacks producer/fresh-verifier pair")
            artifact_sha256 = verifier.get("artifact_sha256")
            if (
                type(artifact_sha256) is not dict
                or set(artifact_sha256) != set(BUNDLE_FILES)
                or artifact_sha256 != producer.get("artifact_sha256")
            ):
                raise RuntimeError("sensitivity source artifact receipts disagree")
            verified[seed][block_size] = artifact_sha256
    return verified


def _json_sensitivity_artifact_hashes(
    hashes: dict[int, dict[int, dict[str, str]]],
) -> dict[str, dict[str, dict[str, str]]]:
    return {
        str(seed): {
            str(block_size): artifact_hashes
            for block_size, artifact_hashes in endpoint_hashes.items()
        }
        for seed, endpoint_hashes in hashes.items()
    }


def _materialize_parent_worktree(parent_commit: str) -> Path:
    worktree = Path("/tmp/k3-parent-project")
    if worktree.exists():
        raise FileExistsError(f"refusing stale parent worktree: {worktree}")
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree), parent_commit],
        cwd="/repo",
        check=True,
        capture_output=True,
        text=True,
    )
    observed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=worktree,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if observed != parent_commit:
        raise RuntimeError("materialized parent worktree has wrong commit")
    return worktree


def _remove_parent_worktree(worktree: Path) -> None:
    subprocess.run(
        ["git", "worktree", "remove", "--force", str(worktree)],
        cwd="/repo",
        check=True,
        capture_output=True,
        text=True,
    )


def _require_sensitivity_stage1_pass(
    receipt_root: Path,
    *,
    run_id: str,
    project_commit: str,
    project_bundle_sha256: str,
) -> dict[str, object]:
    pass_path = receipt_root / "sensitivity-stage1-pass.json"
    stop_path = receipt_root / "sensitivity-stage1-stop.json"
    report_path = receipt_root.parent / "k3-sensitivity-stage1.json"
    if stop_path.exists():
        raise RuntimeError("K3 sensitivity Stage 1 stopped before later seeds")
    receipt = _read_json_receipt(pass_path)
    expected = {
        "mode": "sensitivity-stage1",
        "passed": True,
        "project_bundle_sha256": project_bundle_sha256,
        "project_commit": project_commit,
        "repeatability_passed": True,
        "run_id": run_id,
        "supports_claim_verdict": False,
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise RuntimeError("K3 sensitivity Stage-1 pass receipt identity mismatch")
    if receipt.get("stage1_report_sha256") != _sha256(report_path):
        raise RuntimeError("K3 sensitivity Stage-1 report hash mismatch")
    report = _read_json_receipt(report_path)
    if (
        report.get("config_sha256") != SENSITIVITY_CONFIG_SHA256
        or report.get("stage1_outcome") != "pass"
        or report.get("additional_seeds_authorized") is not True
    ):
        raise RuntimeError("K3 sensitivity Stage-1 report does not authorize later seeds")
    source_hashes = _require_verified_sensitivity_receipts(
        receipt_root,
        run_id=run_id,
        project_commit=project_commit,
        project_bundle_sha256=project_bundle_sha256,
        seeds=(1,),
    )
    expected_seed_one_hashes = _json_sensitivity_artifact_hashes(source_hashes)["1"]
    if receipt.get("seed_one_artifact_sha256") != expected_seed_one_hashes:
        raise RuntimeError("K3 sensitivity Stage-1 source hashes changed")
    return receipt


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def run_confirmatory(
    block_size: int, run_id: str, seed: int | None = None
) -> dict[str, object]:
    if seed is None and block_size not in BLOCK_SIZES:
        raise ValueError(f"block size must be one of {BLOCK_SIZES}, not {block_size}")
    if seed is not None and (
        block_size not in SENSITIVITY_BLOCK_SIZES or seed not in SENSITIVITY_SEEDS
    ):
        raise ValueError("sensitivity condition is outside the sealed endpoint/seed grid")
    run_kind = "confirmatory" if seed is None else "sensitivity"
    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, reservation_root = _receipt_paths(run_id)
    if seed is not None:
        _require_preflight_receipt(
            receipt_root / "preflight-sensitivity-parent.json",
            mode="sensitivity-parent",
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
        )
    if seed is not None and seed > 1:
        _require_sensitivity_stage1_pass(
            receipt_root,
            run_id=run_id,
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
        )
    producer_path = (
        receipt_root / f"producer-b{block_size}.json"
        if seed is None
        else receipt_root / f"producer-s{seed}-b{block_size}.json"
    )
    if producer_path.exists():
        raise FileExistsError(f"refusing duplicate K3 operation: {producer_path}")
    _require_preflight_receipt(
        receipt_root / "preflight-context.json",
        mode="context",
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    cuda_receipt = _require_preflight_receipt(
        receipt_root / "preflight-cuda.json",
        mode="cuda",
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    if cuda_receipt.get("effective_batch_size") != 12800:
        raise RuntimeError("persisted CUDA preflight did not exercise batch 12800")
    if (
        type(cuda_receipt.get("cuda_device")) is not str
        or "T4" not in cuda_receipt["cuda_device"]
    ):
        raise RuntimeError("persisted CUDA preflight did not authenticate a T4")

    reservation_root.mkdir(parents=True, exist_ok=True)
    reservation_dir = (
        reservation_root / f"b{block_size}"
        if seed is None
        else reservation_root / f"s{seed}-b{block_size}"
    )
    reservation_dir.mkdir(exist_ok=False)
    reservation_receipt = {
        "block_size": block_size,
        "modal_function_call_id": modal.current_function_call_id(),
        "modal_input_id": modal.current_input_id(),
        "modal_task_id": os.environ.get("MODAL_TASK_ID"),
        "project_bundle_sha256": bundle_sha256,
        "project_commit": project_commit,
        "run_id": run_id,
        "state": "reserved",
    }
    if seed is not None:
        reservation_receipt.update({"run_kind": run_kind, "seed": seed})
    _write_json_no_replace(reservation_dir / "started.json", reservation_receipt)
    results_volume.commit()

    if seed is None:
        native_output_dir = Path("/tmp/k3-native") / run_id / f"k3-b{block_size}"
        persisted_output_dir = Path("/results") / run_id / f"k3-b{block_size}"
    else:
        native_output_dir = Path("/tmp/k3-native") / run_id / f"k3-s{seed}-b{block_size}"
        persisted_output_dir = Path("/results") / run_id / f"k3-s{seed}-b{block_size}"
    if native_output_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite native K3 output: {native_output_dir}"
        )
    if persisted_output_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite persisted K3 output: {persisted_output_dir}"
        )
    native_output_dir.parent.mkdir(parents=True, exist_ok=True)
    persisted_output_dir.parent.mkdir(parents=True, exist_ok=True)

    config_path = (
        "/repo/configs/k3_context.json"
        if seed is None
        else "/repo/configs/k3_seed_sensitivity.json"
    )
    command = [
        VENV_PYTHON,
        "scripts/run_k3.py",
        str(native_output_dir),
        "--mode",
        run_kind,
        "--block-size",
        str(block_size),
        "--device",
        "cuda",
        "--prepared-dataset-root",
        "/repo/outputs/k3-dataset",
        "--dataset-sha256",
        DATASET_SHA256,
        "--upstream-root",
        "/repo/.cache/upstream/newton-kepler",
        "--manifest",
        "/repo/references/upstream.json",
        "--config",
        config_path,
    ]
    if seed is not None:
        command.extend(("--seed", str(seed)))
    environment = dict(os.environ)
    environment.update({"MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})
    scientific_bundle_completed_natively = False
    try:
        started = time.perf_counter()
        subprocess.run(
            command,
            cwd="/repo",
            env=environment,
            check=True,
            text=True,
        )
        run_wall_seconds = time.perf_counter() - started
        native_sha256 = _artifact_hashes(native_output_dir)
        scientific_bundle_completed_natively = True

        persistence_started = time.perf_counter()
        shutil.copytree(native_output_dir, persisted_output_dir)
        same_container_report = _run_probe("verify", block_size=block_size, seed=seed, output_dir=persisted_output_dir)
        persisted_sha256 = _artifact_hashes(persisted_output_dir)
        if persisted_sha256 != native_sha256:
            raise RuntimeError("persisted K3 artifact hashes differ from native bundle")
        persistence_wall_seconds = time.perf_counter() - persistence_started

        producer_receipt = _bind_remote_identity(
            same_container_report,
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
        )
        producer_receipt.update(
            {
                "artifact_sha256": persisted_sha256,
                "block_size": block_size,
                "bundle_files": sorted(BUNDLE_FILES),
                "dataset_aggregate_sha256": DATASET_SHA256,
                "mode": "producer",
                "persisted_verifier_checks_failed": same_container_report[
                    "checks_failed"
                ],
                "persisted_verifier_checks_passed": same_container_report[
                    "checks_passed"
                ],
                "persistence_verification_wall_seconds": persistence_wall_seconds,
                "run_id": run_id,
                "run_wall_seconds": run_wall_seconds,
                "supports_claim_verdict": False,
            }
        )
        if seed is not None:
            producer_receipt.update({"run_kind": run_kind, "seed": seed})
        _write_json_no_replace(producer_path, producer_receipt)
        results_volume.commit()
        return producer_receipt
    except Exception as exc:
        failure_receipt = {
            "block_size": block_size,
            "exception_message": str(exc),
            "exception_type": type(exc).__name__,
            "modal_function_call_id": modal.current_function_call_id(),
            "modal_input_id": modal.current_input_id(),
            "modal_task_id": os.environ.get("MODAL_TASK_ID"),
            "project_bundle_sha256": bundle_sha256,
            "project_commit": project_commit,
            "run_id": run_id,
            "scientific_bundle_completed_natively": scientific_bundle_completed_natively,
            "supports_claim_verdict": False,
        }
        if seed is not None:
            failure_receipt.update({"run_kind": run_kind, "seed": seed})
        failure_path = (
            receipt_root / f"producer-failure-b{block_size}.json"
            if seed is None
            else receipt_root / f"producer-failure-s{seed}-b{block_size}.json"
        )
        _write_json_no_replace(failure_path, failure_receipt)
        results_volume.commit()
        raise


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=600,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def verify_persisted(
    block_size: int, run_id: str, seed: int | None = None
) -> dict[str, object]:
    if seed is None and block_size not in BLOCK_SIZES:
        raise ValueError(f"block size must be one of {BLOCK_SIZES}, not {block_size}")
    if seed is not None and (
        block_size not in SENSITIVITY_BLOCK_SIZES or seed not in SENSITIVITY_SEEDS
    ):
        raise ValueError("sensitivity condition is outside the sealed endpoint/seed grid")
    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, _ = _receipt_paths(run_id)
    receipt_path = (
        receipt_root / f"verifier-b{block_size}.json"
        if seed is None
        else receipt_root / f"verifier-s{seed}-b{block_size}.json"
    )
    if receipt_path.exists():
        raise FileExistsError(f"refusing duplicate K3 operation: {receipt_path}")
    producer_path = (
        receipt_root / f"producer-b{block_size}.json"
        if seed is None
        else receipt_root / f"producer-s{seed}-b{block_size}.json"
    )
    producer_receipt = _read_json_receipt(producer_path)
    expected_producer = {
        "block_size": block_size,
        "dataset_aggregate_sha256": DATASET_SHA256,
        "mode": "producer",
        "passed": True,
        "project_bundle_sha256": bundle_sha256,
        "project_commit": project_commit,
        "run_id": run_id,
        "supports_claim_verdict": False,
    }
    if seed is not None:
        expected_producer.update({"run_kind": "sensitivity", "seed": seed})
    if any(
        producer_receipt.get(key) != value for key, value in expected_producer.items()
    ):
        raise RuntimeError("producer receipt does not match fresh K3 verification")

    output_name = (
        f"k3-b{block_size}" if seed is None else f"k3-s{seed}-b{block_size}"
    )
    persisted_output_dir = Path("/results") / run_id / output_name
    report = _bind_remote_identity(
        _run_probe(
            "verify",
            block_size=block_size,
            seed=seed,
            output_dir=persisted_output_dir,
        ),
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    if report["checks_failed"] != 0 or report["checks_passed"] < 1:
        raise RuntimeError("fresh K3 verifier returned invalid pass/fail counts")
    artifact_sha256 = _artifact_hashes(persisted_output_dir)
    if artifact_sha256 != producer_receipt["artifact_sha256"]:
        raise RuntimeError(
            "fresh verifier artifact hashes differ from producer receipt"
        )
    if report["modal_task_id"] == producer_receipt["modal_task_id"]:
        raise RuntimeError("fresh K3 verifier reused the producer container")
    report.update(
        {
            "artifact_sha256": artifact_sha256,
            "dataset_aggregate_sha256": DATASET_SHA256,
            "mode": "fresh-verifier",
            "producer_modal_task_id": producer_receipt["modal_task_id"],
            "run_id": run_id,
            "supports_claim_verdict": False,
        }
    )
    if seed is not None:
        report.update({"run_kind": "sensitivity", "seed": seed})
    _write_json_no_replace(receipt_path, report)
    results_volume.commit()
    return report


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=3600,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def run_sensitivity_stage1(run_id: str) -> dict[str, object]:
    _activate_repo_venv()
    from kepler_newton_repro.k3_contract import load_k3_sensitivity_contract
    from kepler_newton_repro.k3_sensitivity_aggregate import (
        execute_k3_sensitivity_report,
    )

    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    run_root, receipt_root, _ = _receipt_paths(run_id)
    _require_preflight_receipt(
        receipt_root / "preflight-sensitivity-parent.json",
        mode="sensitivity-parent",
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    pass_path = receipt_root / "sensitivity-stage1-pass.json"
    stop_path = receipt_root / "sensitivity-stage1-stop.json"
    report_path = run_root / "k3-sensitivity-stage1.json"
    if pass_path.exists() or stop_path.exists() or report_path.exists():
        raise FileExistsError("refusing duplicate K3 sensitivity Stage 1")

    seed_one_hashes = _json_sensitivity_artifact_hashes(
        _require_verified_sensitivity_receipts(
            receipt_root,
            run_id=run_id,
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
            seeds=(1,),
        )
    )["1"]
    contract = load_k3_sensitivity_contract(
        Path("/repo/configs/k3_seed_sensitivity.json")
    )
    parent_root, parent_receipt_root, _ = _receipt_paths(contract.parent_run_id)
    _require_verified_source_receipts(
        parent_receipt_root,
        run_id=contract.parent_run_id,
        project_commit=contract.parent_project_commit,
        project_bundle_sha256=contract.parent_project_bundle_sha256,
    )

    native_report = Path("/tmp/k3-sensitivity-stage1.json")
    parent_worktree = _materialize_parent_worktree(contract.parent_project_commit)
    try:
        report = execute_k3_sensitivity_report(
            mode="stage1",
            output_path=native_report,
            parent_run_root=parent_root,
            sensitivity_run_root=run_root,
            parent_project_root=parent_worktree,
            extension_project_root=Path("/repo"),
            prepared_dataset_root=Path("/repo/outputs/k3-dataset"),
            expected_dataset_aggregate_sha256=DATASET_SHA256,
            upstream_root=Path("/repo/.cache/upstream/newton-kepler"),
        )
    finally:
        _remove_parent_worktree(parent_worktree)
    repeat_sources = report.get("source_artifact_sha256")
    expected_repeat_sources = seed_one_hashes
    if (
        type(repeat_sources) is not dict
        or repeat_sources.get("repeat") != expected_repeat_sources
    ):
        raise RuntimeError("K3 sensitivity Stage-1 report source hashes disagree")
    _write_json_no_replace(report_path, report)
    if _sha256(native_report) != _sha256(report_path):
        raise RuntimeError("persisted K3 sensitivity Stage-1 report hash mismatch")

    repeatability_passed = report.get("additional_seeds_authorized") is True
    receipt = _bind_remote_identity(
        {
            "mode": "sensitivity-stage1",
            "parent_project_bundle_sha256": contract.parent_project_bundle_sha256,
            "parent_project_commit": contract.parent_project_commit,
            "parent_run_id": contract.parent_run_id,
            "passed": True,
            "repeatability_passed": repeatability_passed,
            "run_id": run_id,
            "seed_one_artifact_sha256": seed_one_hashes,
            "stage1_report_sha256": _sha256(report_path),
            "supports_claim_verdict": False,
        },
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    receipt_path = pass_path if repeatability_passed else stop_path
    _write_json_no_replace(receipt_path, receipt)
    results_volume.commit()
    return receipt


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=3600,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def run_sensitivity_final(run_id: str) -> dict[str, object]:
    _activate_repo_venv()
    from kepler_newton_repro.k3_contract import load_k3_sensitivity_contract
    from kepler_newton_repro.k3_sensitivity_aggregate import (
        execute_k3_sensitivity_report,
    )

    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    run_root, receipt_root, _ = _receipt_paths(run_id)
    report_path = run_root / "k3-sensitivity-final.json"
    producer_path = receipt_root / "sensitivity-final-producer.json"
    if report_path.exists() or producer_path.exists():
        raise FileExistsError("refusing duplicate K3 sensitivity final aggregate")
    _require_sensitivity_stage1_pass(
        receipt_root,
        run_id=run_id,
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    source_hashes = _json_sensitivity_artifact_hashes(
        _require_verified_sensitivity_receipts(
            receipt_root,
            run_id=run_id,
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
            seeds=SENSITIVITY_SEEDS,
        )
    )
    contract = load_k3_sensitivity_contract(
        Path("/repo/configs/k3_seed_sensitivity.json")
    )
    parent_root, parent_receipt_root, _ = _receipt_paths(contract.parent_run_id)
    _require_verified_source_receipts(
        parent_receipt_root,
        run_id=contract.parent_run_id,
        project_commit=contract.parent_project_commit,
        project_bundle_sha256=contract.parent_project_bundle_sha256,
    )

    native_report = Path("/tmp/k3-sensitivity-final-producer.json")
    parent_worktree = _materialize_parent_worktree(contract.parent_project_commit)
    try:
        report = execute_k3_sensitivity_report(
            mode="final",
            output_path=native_report,
            parent_run_root=parent_root,
            sensitivity_run_root=run_root,
            parent_project_root=parent_worktree,
            extension_project_root=Path("/repo"),
            prepared_dataset_root=Path("/repo/outputs/k3-dataset"),
            expected_dataset_aggregate_sha256=DATASET_SHA256,
            upstream_root=Path("/repo/.cache/upstream/newton-kepler"),
        )
    finally:
        _remove_parent_worktree(parent_worktree)
    _write_json_no_replace(report_path, report)
    if _sha256(native_report) != _sha256(report_path):
        raise RuntimeError("persisted K3 sensitivity final report hash mismatch")
    receipt = _bind_remote_identity(
        {
            "classification": report.get("classification"),
            "mode": "sensitivity-final-producer",
            "passed": True,
            "run_id": run_id,
            "sensitivity_artifact_sha256": source_hashes,
            "sensitivity_report_sha256": _sha256(report_path),
            "supports_claim_verdict": False,
        },
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    _write_json_no_replace(producer_path, receipt)
    results_volume.commit()
    return receipt


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=3600,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def verify_sensitivity_final(run_id: str) -> dict[str, object]:
    _activate_repo_venv()
    from kepler_newton_repro.k3_contract import load_k3_sensitivity_contract
    from kepler_newton_repro.k3_sensitivity_aggregate import (
        execute_k3_sensitivity_report,
    )

    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    run_root, receipt_root, _ = _receipt_paths(run_id)
    report_path = run_root / "k3-sensitivity-final.json"
    producer_path = receipt_root / "sensitivity-final-producer.json"
    verifier_path = receipt_root / "sensitivity-final-verifier.json"
    if verifier_path.exists():
        raise FileExistsError("refusing duplicate K3 sensitivity final verifier")
    producer = _read_json_receipt(producer_path)
    expected_producer = {
        "mode": "sensitivity-final-producer",
        "passed": True,
        "project_bundle_sha256": bundle_sha256,
        "project_commit": project_commit,
        "run_id": run_id,
        "supports_claim_verdict": False,
    }
    if any(producer.get(key) != value for key, value in expected_producer.items()):
        raise RuntimeError("K3 sensitivity final producer receipt identity mismatch")
    _require_sensitivity_stage1_pass(
        receipt_root,
        run_id=run_id,
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    source_hashes = _json_sensitivity_artifact_hashes(
        _require_verified_sensitivity_receipts(
            receipt_root,
            run_id=run_id,
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
            seeds=SENSITIVITY_SEEDS,
        )
    )
    if producer.get("sensitivity_artifact_sha256") != source_hashes:
        raise RuntimeError("K3 sensitivity final source receipts changed")
    if producer.get("sensitivity_report_sha256") != _sha256(report_path):
        raise RuntimeError("K3 sensitivity final producer report hash mismatch")

    contract = load_k3_sensitivity_contract(
        Path("/repo/configs/k3_seed_sensitivity.json")
    )
    parent_root, parent_receipt_root, _ = _receipt_paths(contract.parent_run_id)
    _require_verified_source_receipts(
        parent_receipt_root,
        run_id=contract.parent_run_id,
        project_commit=contract.parent_project_commit,
        project_bundle_sha256=contract.parent_project_bundle_sha256,
    )
    native_report = Path("/tmp/k3-sensitivity-final-verifier.json")
    parent_worktree = _materialize_parent_worktree(contract.parent_project_commit)
    try:
        report = execute_k3_sensitivity_report(
            mode="final",
            output_path=native_report,
            parent_run_root=parent_root,
            sensitivity_run_root=run_root,
            parent_project_root=parent_worktree,
            extension_project_root=Path("/repo"),
            prepared_dataset_root=Path("/repo/outputs/k3-dataset"),
            expected_dataset_aggregate_sha256=DATASET_SHA256,
            upstream_root=Path("/repo/.cache/upstream/newton-kepler"),
        )
    finally:
        _remove_parent_worktree(parent_worktree)
    if _sha256(native_report) != _sha256(report_path):
        raise RuntimeError("fresh K3 sensitivity final report differs from producer")
    if _read_json_receipt(report_path) != report:
        raise RuntimeError("fresh K3 sensitivity final JSON differs from producer")
    if producer.get("modal_task_id") == os.environ.get("MODAL_TASK_ID"):
        raise RuntimeError("fresh K3 sensitivity final verifier reused producer container")
    receipt = _bind_remote_identity(
        {
            "classification": report.get("classification"),
            "mode": "sensitivity-final-verifier",
            "passed": True,
            "producer_modal_task_id": producer.get("modal_task_id"),
            "run_id": run_id,
            "sensitivity_artifact_sha256": source_hashes,
            "sensitivity_report_sha256": _sha256(report_path),
            "supports_claim_verdict": True,
        },
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    _write_json_no_replace(verifier_path, receipt)
    results_volume.commit()
    return receipt


@app.function(
    image=image,
    cpu=4.0,
    memory=16384,
    timeout=1200,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def run_sensitivity_diagnostics(run_id: str) -> dict[str, object]:
    from kepler_newton_repro.k3_contract import load_k3_sensitivity_contract

    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    run_root, receipt_root, _ = _receipt_paths(run_id)
    receipt_path = receipt_root / "sensitivity-diagnostics.json"
    persisted_output = run_root / "k3-sensitivity-diagnostics.json"
    if receipt_path.exists() or persisted_output.exists():
        raise FileExistsError("refusing duplicate K3 sensitivity diagnostics")

    parent_root, parent_receipt_root, _ = _receipt_paths(PARENT_RUN_ID)
    parent_verifiers = {
        block_size: _read_json_receipt(
            parent_receipt_root / f"verifier-b{block_size}.json"
        )
        for block_size in SENSITIVITY_BLOCK_SIZES
    }
    contract = load_k3_sensitivity_contract(
        Path("/repo/configs/k3_seed_sensitivity.json")
    )
    if contract.parent_run_id != PARENT_RUN_ID:
        raise RuntimeError("parent K3 run constant differs from sealed sensitivity contract")
    parent_commit = contract.parent_project_commit
    parent_bundle_sha256 = contract.parent_project_bundle_sha256
    sealed_parent_artifacts = {
        block_size: dict(artifacts)
        for block_size, artifacts in contract.parent_endpoint_artifact_sha256
    }
    parent_artifact_sha256: dict[int, dict[str, str]] = {}
    for block_size, verifier in parent_verifiers.items():
        artifact_sha256 = verifier.get("artifact_sha256")
        if (
            type(artifact_sha256) is not dict
            or set(artifact_sha256) != set(BUNDLE_FILES)
            or any(type(value) is not str for value in artifact_sha256.values())
            or artifact_sha256 != sealed_parent_artifacts[block_size]
        ):
            raise RuntimeError("parent K3 verifier receipt has malformed artifact hashes")
        parent_artifact_sha256[block_size] = artifact_sha256
    _require_verified_source_receipts(
        parent_receipt_root,
        run_id=PARENT_RUN_ID,
        project_commit=parent_commit,
        project_bundle_sha256=parent_bundle_sha256,
    )

    native_output = Path("/tmp/k3-sensitivity-diagnostics.json")
    if native_output.exists():
        raise FileExistsError(f"refusing stale diagnostic output: {native_output}")
    started = time.perf_counter()
    completed = subprocess.run(
        [
            VENV_PYTHON,
            "scripts/analyze_k3_seed_sensitivity.py",
            str(parent_root),
            str(native_output),
            "--project-root",
            "/repo",
        ],
        cwd="/repo",
        check=True,
        capture_output=True,
        text=True,
    )
    wall_seconds = time.perf_counter() - started
    analysis = json.loads(native_output.read_text(encoding="utf-8"))
    if (
        type(analysis) is not dict
        or analysis.get("analysis_id") != "K3-S-local"
        or analysis.get("supports_claim_verdict") is not False
    ):
        raise RuntimeError("K3 sensitivity diagnostic output is malformed")
    for block_size in SENSITIVITY_BLOCK_SIZES:
        if (
            analysis["endpoints"][str(block_size)]["artifact_sha256"]
            != parent_artifact_sha256[block_size]
        ):
            raise RuntimeError(
                "diagnostic parent artifact hashes differ from fresh-verifier receipt"
            )
    run_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(native_output, persisted_output)
    if _sha256(native_output) != _sha256(persisted_output):
        raise RuntimeError("persisted K3 sensitivity diagnostics hash mismatch")

    receipt = _bind_remote_identity(
        {
            "analysis_sha256": _sha256(persisted_output),
            "dataset_aggregate_sha256": DATASET_SHA256,
            "mode": "sensitivity-diagnostics",
            "parent_project_bundle_sha256": parent_bundle_sha256,
            "parent_project_commit": parent_commit,
            "parent_artifact_sha256": parent_artifact_sha256,
            "parent_run_id": PARENT_RUN_ID,
            "passed": True,
            "run_id": run_id,
            "stdout": completed.stdout.strip(),
            "supports_claim_verdict": False,
            "wall_seconds": wall_seconds,
        },
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    receipt_root.mkdir(parents=True, exist_ok=True)
    _write_json_no_replace(receipt_path, receipt)
    results_volume.commit()
    return receipt


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=1200,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def run_aggregate(run_id: str) -> dict[str, object]:
    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, reservation_root = _receipt_paths(run_id)
    receipt_path = receipt_root / "aggregate-producer.json"
    failure_path = receipt_root / "aggregate-producer-failure.json"
    if receipt_path.exists() or failure_path.exists():
        raise FileExistsError("refusing duplicate K3 aggregate production")
    _require_verified_source_receipts(
        receipt_root,
        run_id=run_id,
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )

    reservation_root.mkdir(parents=True, exist_ok=True)
    reservation_dir = reservation_root / "aggregate"
    reservation_dir.mkdir(exist_ok=False)
    _write_json_no_replace(
        reservation_dir / "started.json",
        {
            "dataset_aggregate_sha256": DATASET_SHA256,
            "modal_function_call_id": modal.current_function_call_id(),
            "modal_input_id": modal.current_input_id(),
            "modal_task_id": os.environ.get("MODAL_TASK_ID"),
            "project_bundle_sha256": bundle_sha256,
            "project_commit": project_commit,
            "run_id": run_id,
            "state": "aggregate_reserved",
        },
    )
    results_volume.commit()

    native_output_dir = Path("/tmp/k3-native") / run_id / "k3-aggregate"
    persisted_output_dir = Path("/results") / run_id / "k3-aggregate"
    if native_output_dir.exists() or persisted_output_dir.exists():
        raise FileExistsError("refusing to overwrite K3 aggregate output")
    native_output_dir.parent.mkdir(parents=True, exist_ok=True)
    common_arguments = _aggregate_common_arguments(run_id)
    try:
        producer = _run_json_cli(
            [
                VENV_PYTHON,
                "scripts/aggregate_k3.py",
                *common_arguments,
                "--output-dir",
                str(native_output_dir),
            ],
            expected_keys={"manifest", "output_dir", "summary", "verdict"},
            timeout_seconds=540,
        )
        native_sha256 = _aggregate_hashes(native_output_dir)
        shutil.copytree(native_output_dir, persisted_output_dir)
        same_container_report = _run_json_cli(
            [
                VENV_PYTHON,
                "scripts/verify_k3_aggregate.py",
                str(persisted_output_dir),
                *common_arguments,
            ],
            expected_keys={
                "checks_failed",
                "checks_passed",
                "failures",
                "passed",
            },
            timeout_seconds=540,
        )
        if (
            same_container_report["passed"] is not True
            or same_container_report["checks_failed"] != 0
            or type(same_container_report["checks_passed"]) is not int
            or same_container_report["checks_passed"] < 1
        ):
            raise RuntimeError("persisted K3 aggregate replay failed")
        persisted_sha256 = _aggregate_hashes(persisted_output_dir)
        if persisted_sha256 != native_sha256:
            raise RuntimeError(
                "persisted K3 aggregate hashes differ from native output"
            )
        receipt = _bind_remote_identity(
            same_container_report,
            project_commit=project_commit,
            project_bundle_sha256=bundle_sha256,
        )
        receipt.update(
            {
                "artifact_sha256": persisted_sha256,
                "bundle_files": sorted(AGGREGATE_FILES),
                "modal_task_id": os.environ.get("MODAL_TASK_ID"),
                "mode": "aggregate-producer",
                "primary_verdict": producer["verdict"],
                "run_id": run_id,
                "supports_claim_verdict": True,
            }
        )
    except Exception as exc:
        _write_json_no_replace(
            failure_path,
            {
                "exception_message": str(exc),
                "exception_type": type(exc).__name__,
                "modal_function_call_id": modal.current_function_call_id(),
                "modal_input_id": modal.current_input_id(),
                "modal_task_id": os.environ.get("MODAL_TASK_ID"),
                "project_bundle_sha256": bundle_sha256,
                "project_commit": project_commit,
                "run_id": run_id,
                "supports_claim_verdict": False,
            },
        )
        results_volume.commit()
        raise
    _write_json_no_replace(receipt_path, receipt)
    results_volume.commit()
    return receipt


@app.function(
    image=image,
    gpu="T4",
    cpu=4.0,
    memory=16384,
    timeout=600,
    startup_timeout=1200,
    retries=0,
    max_containers=1,
    volumes={"/results": results_volume},
    single_use_containers=True,
)
def verify_aggregate(run_id: str) -> dict[str, object]:
    _validate_run_id(run_id)
    results_volume.reload()
    project_commit, bundle_sha256 = _verify_remote_project()
    _, receipt_root, _ = _receipt_paths(run_id)
    receipt_path = receipt_root / "aggregate-verifier.json"
    if receipt_path.exists():
        raise FileExistsError(f"refusing duplicate K3 operation: {receipt_path}")
    _require_verified_source_receipts(
        receipt_root,
        run_id=run_id,
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    producer_receipt = _read_json_receipt(receipt_root / "aggregate-producer.json")
    expected_producer = {
        "dataset_aggregate_sha256": DATASET_SHA256,
        "mode": "aggregate-producer",
        "passed": True,
        "project_bundle_sha256": bundle_sha256,
        "project_commit": project_commit,
        "run_id": run_id,
        "supports_claim_verdict": True,
    }
    if any(
        producer_receipt.get(key) != value for key, value in expected_producer.items()
    ):
        raise RuntimeError("aggregate producer receipt does not match fresh replay")

    persisted_output_dir = Path("/results") / run_id / "k3-aggregate"
    report = _run_json_cli(
        [
            VENV_PYTHON,
            "scripts/verify_k3_aggregate.py",
            str(persisted_output_dir),
            *_aggregate_common_arguments(run_id),
        ],
        expected_keys={"checks_failed", "checks_passed", "failures", "passed"},
        timeout_seconds=540,
    )
    if (
        report["passed"] is not True
        or report["checks_failed"] != 0
        or type(report["checks_passed"]) is not int
        or report["checks_passed"] < 1
    ):
        raise RuntimeError("fresh K3 aggregate verifier returned invalid counts")
    aggregate_sha256 = _aggregate_hashes(persisted_output_dir)
    if aggregate_sha256 != producer_receipt["artifact_sha256"]:
        raise RuntimeError("fresh K3 aggregate hashes differ from producer receipt")
    report = _bind_remote_identity(
        report,
        project_commit=project_commit,
        project_bundle_sha256=bundle_sha256,
    )
    report["modal_task_id"] = os.environ.get("MODAL_TASK_ID")
    if report["modal_task_id"] == producer_receipt["modal_task_id"]:
        raise RuntimeError("fresh K3 aggregate verifier reused the producer container")
    report.update(
        {
            "artifact_sha256": aggregate_sha256,
            "mode": "aggregate-verifier",
            "primary_verdict": producer_receipt["primary_verdict"],
            "producer_modal_task_id": producer_receipt["modal_task_id"],
            "run_id": run_id,
            "supports_claim_verdict": True,
        }
    )
    _write_json_no_replace(receipt_path, report)
    results_volume.commit()
    return report
