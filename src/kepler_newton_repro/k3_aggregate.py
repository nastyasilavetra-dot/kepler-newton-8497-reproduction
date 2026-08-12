"""Sealed seven-run K3 crossover aggregate producer."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import stat
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kepler_newton_repro.k3_aggregate_verify import (
    K3AggregateVerificationReport,
    _verify_k3_aggregate_payload_at,
    _verify_k3_candidate_aggregate_payload_at,
)
from kepler_newton_repro.k3_contract import (
    CANONICAL_ABSENCE_THRESHOLD,
    CANONICAL_BLOCK_SIZES,
    CANONICAL_CONFIG_SHA256,
    CANONICAL_CROSSOVER_GAP_THRESHOLD,
    CANONICAL_HIGH_THRESHOLD,
    CANONICAL_KEPLERIAN_ENDPOINT,
    CANONICAL_NEWTONIAN_ENDPOINT,
    K3RunConfig,
    authenticate_k3_run_config,
    canonical_k3_run_config_sha256,
    load_k3_contract,
    load_k3_sensitivity_contract,
)
from kepler_newton_repro.k3_runner import (
    _git_provenance,
    build_k3_verification_context,
    verify_k3_run_bundle_guarded,
)


def _capture_runtime_authority_graph(authority: object) -> tuple[object, object]:
    """Capture one callable identity and its immutable executing code object."""
    code = getattr(authority, "__code__", None)
    if code is None:
        raise TypeError("K3 runtime authority must expose a Python code object")
    return authority, code


def _require_runtime_authority_graph(
    live_authority: object,
    sealed_authority: object,
    token: tuple[object, object],
    *,
    label: str,
) -> None:
    if (
        type(token) is not tuple
        or len(token) != 2
        or token[0] is not sealed_authority
        or live_authority is not sealed_authority
        or getattr(sealed_authority, "__code__", None) is not token[1]
    ):
        raise K3AggregateError(f"{label} runtime authority changed")


_GUARDED_K3_VERIFIER_AUTHORITY = verify_k3_run_bundle_guarded
_GUARDED_K3_VERIFIER_AUTHORITY_TOKEN = _capture_runtime_authority_graph(
    verify_k3_run_bundle_guarded
)
_GIT_PROVENANCE_AUTHORITY = _git_provenance
_GIT_PROVENANCE_AUTHORITY_TOKEN = _capture_runtime_authority_graph(_git_provenance)
_K3_AGGREGATE_VERIFIER_AUTHORITY = _verify_k3_aggregate_payload_at
_K3_AGGREGATE_VERIFIER_AUTHORITY_TOKEN = _capture_runtime_authority_graph(
    _verify_k3_aggregate_payload_at
)
_K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY = _verify_k3_candidate_aggregate_payload_at
_K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY_TOKEN = _capture_runtime_authority_graph(
    _verify_k3_candidate_aggregate_payload_at
)
_K3_AGGREGATE_REPORT_AUTHORITY = K3AggregateVerificationReport
_K3_AGGREGATE_REPORT_NEW_AUTHORITY = K3AggregateVerificationReport.__new__

CANONICAL_TARGETS = (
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


CANONICAL_NEWTONIAN_TARGETS = ("F_magnitude", "Fx", "Fy")
CANONICAL_KEPLERIAN_TARGETS = ("a", "b", "LRL_x", "LRL_y")
ONE_SEED_LIMITATION = (
    "All seven source runs use one shared seed and have no training or seed "
    "replicates; this aggregate does not estimate run-to-run or seed-to-seed "
    "uncertainty."
)
K3_AGGREGATE_INCOMPLETE_MARKER = ".k3-aggregate-incomplete"


class K3AggregateError(RuntimeError):
    """Raised when K3 sources cannot support a sealed aggregate."""


@dataclass(frozen=True, slots=True)
class K3SourceSnapshot:
    output_dir: Path
    source_id: str
    block_size: int
    summary: dict[str, Any]
    artifact_manifest_sha256: str
    artifact_sha256: dict[str, str]
    paper_r2_last: tuple[float, ...]
    held_out_r2_last: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class K3AggregateResult:
    output_dir: Path
    config_path: Path
    summary_path: Path
    manifest_path: Path


_SOURCE_ARTIFACT_NAMES = {
    "checkpoint.pt",
    "config.json",
    "diagnostic.png",
    "evidence.npz",
    "summary.json",
}
_SOURCE_BUNDLE_NAMES = _SOURCE_ARTIFACT_NAMES | {"artifacts.json"}


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _atomic_promote_k3_aggregate_no_replace(
    source: Path,
    destination: Path,
    *,
    expected_source: os.stat_result | None = None,
) -> None:
    """Atomically promote one K3 aggregate without replacing any destination."""
    source_bytes = os.fsencode(source)
    destination_bytes = os.fsencode(destination)
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename_exclusive = getattr(libc, "renamex_np", None)
        if rename_exclusive is None:
            raise K3AggregateError(
                "atomic K3 aggregate promotion is unavailable on macOS"
            )
        rename_exclusive.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename_exclusive.restype = ctypes.c_int
        result = rename_exclusive(source_bytes, destination_bytes, 0x00000004)
    elif sys.platform.startswith("linux"):
        rename_no_replace = getattr(libc, "renameat2", None)
        if rename_no_replace is None:
            raise K3AggregateError(
                "atomic K3 aggregate promotion is unavailable on Linux"
            )
        rename_no_replace.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename_no_replace.restype = ctypes.c_int
        result = rename_no_replace(-100, source_bytes, -100, destination_bytes, 1)
    else:
        raise K3AggregateError(
            f"atomic K3 aggregate promotion is unsupported on {sys.platform}"
        )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
            raise FileExistsError(
                error_number,
                f"refusing to overwrite K3 aggregate {destination}",
                destination,
            )
        raise OSError(error_number, os.strerror(error_number), destination)
    if expected_source is None:
        return

    published = destination.lstat()
    expected_identity = (expected_source.st_dev, expected_source.st_ino)
    published_identity = (published.st_dev, published.st_ino)
    if stat.S_ISDIR(published.st_mode) and published_identity == expected_identity:
        return

    substitution_error = K3AggregateError(
        "K3 aggregate source directory was substituted during atomic promotion"
    )
    quarantine_error: BaseException | None = None
    for _ in range(8):
        quarantine = destination.with_name(
            f".{destination.name}.rejected-{secrets.token_hex(12)}"
        )
        try:
            _atomic_promote_k3_aggregate_no_replace(destination, quarantine)
        except FileExistsError:
            continue
        except BaseException as exc:
            quarantine_error = exc
            break
        quarantined = quarantine.lstat()
        if (
            quarantined.st_dev,
            quarantined.st_ino,
        ) == published_identity and not os.path.lexists(destination):
            raise substitution_error
        quarantine_error = K3AggregateError(
            "K3 aggregate substituted inode changed during quarantine"
        )
        break
    if quarantine_error is None:
        quarantine_error = K3AggregateError(
            "K3 aggregate substituted inode could not be assigned a quarantine name"
        )
    raise BaseExceptionGroup(
        "K3 aggregate source substitution and quarantine both failed",
        [substitution_error, quarantine_error],
    )


def _read_regular_bytes(path: Path, label: str) -> bytes:
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise K3AggregateError(f"{label} is not a regular non-symlink file")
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
        raise K3AggregateError(f"{label} changed while it was being read")
    return content


def _open_pinned_directory(path: Path, label: str) -> tuple[int, os.stat_result]:
    before = path.lstat()
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(before.st_mode):
        raise K3AggregateError(f"{label} must be a regular non-symlink directory")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    directory_fd = os.open(path, flags)
    try:
        opened = os.fstat(directory_fd)
        after = path.lstat()
        identities = {
            (before.st_dev, before.st_ino),
            (opened.st_dev, opened.st_ino),
            (after.st_dev, after.st_ino),
        }
        if len(identities) != 1 or not stat.S_ISDIR(opened.st_mode):
            raise K3AggregateError(f"{label} changed while it was being pinned")
        return directory_fd, opened
    except BaseException:
        os.close(directory_fd)
        raise


def _require_directory_binding(
    path: Path, expected: os.stat_result, *, source_id: str
) -> None:
    current = path.lstat()
    if (
        stat.S_ISLNK(current.st_mode)
        or not stat.S_ISDIR(current.st_mode)
        or (current.st_dev, current.st_ino) != (expected.st_dev, expected.st_ino)
    ):
        raise K3AggregateError(
            f"source run {source_id} directory changed during aggregate snapshot"
        )


def _read_regular_bytes_at(directory_fd: int, name: str, label: str) -> bytes:
    if type(name) is not str or not name or "/" in name or name in {".", ".."}:
        raise K3AggregateError(f"{label} has an unsafe descriptor-relative name")
    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if stat.S_ISLNK(before.st_mode) or not stat.S_ISREG(before.st_mode):
        raise K3AggregateError(f"{label} is not a regular non-symlink file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NONBLOCK", 0)
    file_fd = os.open(name, flags, dir_fd=directory_fd)
    try:
        opened = os.fstat(file_fd)
        with os.fdopen(file_fd, "rb", closefd=False) as handle:
            content = handle.read()
        after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    finally:
        os.close(file_fd)
    identities = {
        (before.st_dev, before.st_ino),
        (opened.st_dev, opened.st_ino),
        (after.st_dev, after.st_ino),
    }
    if len(identities) != 1 or not stat.S_ISREG(opened.st_mode):
        raise K3AggregateError(f"{label} changed while it was being read")
    return content


def _write_private_regular_file(directory_fd: int, name: str, content: bytes) -> None:
    if type(name) is not str or not name or "/" in name or name in {".", ".."}:
        raise K3AggregateError("private K3 snapshot has an unsafe artifact name")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_fd = os.open(name, flags, 0o600, dir_fd=directory_fd)
    try:
        view = memoryview(content)
        while view:
            written = os.write(file_fd, view)
            if written <= 0:
                raise OSError("short write while creating private K3 snapshot")
            view = view[written:]
        os.fsync(file_fd)
    finally:
        os.close(file_fd)


def _remove_directory_contents_at(directory_fd: int, label: str) -> None:
    for name in os.listdir(directory_fd):
        if type(name) is not str or not name or "/" in name or name in {".", ".."}:
            raise K3AggregateError(f"{label} has an unsafe cleanup entry")
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        if stat.S_ISDIR(before.st_mode):
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            child_fd = os.open(name, flags, dir_fd=directory_fd)
            try:
                opened = os.fstat(child_fd)
                if (before.st_dev, before.st_ino) != (opened.st_dev, opened.st_ino):
                    raise K3AggregateError(f"{label} changed during cleanup")
                _remove_directory_contents_at(child_fd, label)
            finally:
                os.close(child_fd)
            after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                raise K3AggregateError(f"{label} changed during cleanup")
            os.rmdir(name, dir_fd=directory_fd)
        else:
            os.unlink(name, dir_fd=directory_fd)
    if os.listdir(directory_fd):
        raise K3AggregateError(f"{label} could not be emptied during cleanup")


def _open_directory_path(directory_fd: int, label: str) -> Path:
    try:
        decoded = os.readlink(f"/proc/self/fd/{directory_fd}")
    except OSError:
        command = getattr(fcntl, "F_GETPATH", 50)
        raw_path = fcntl.fcntl(directory_fd, command, b"\0" * 1024)
        decoded = os.fsdecode(raw_path.split(b"\0", 1)[0])
    path = Path(decoded)
    if not path.is_absolute() or not path.name:
        raise K3AggregateError(f"cannot resolve owned {label} directory")
    return path


def _cleanup_owned_directory(
    directory_fd: int,
    expected: os.stat_result,
    *,
    label: str,
) -> None:
    _remove_directory_contents_at(directory_fd, label)
    current_path = _open_directory_path(directory_fd, label)
    opened = os.fstat(directory_fd)
    observed = current_path.lstat()
    expected_identity = (expected.st_dev, expected.st_ino)
    if (
        (opened.st_dev, opened.st_ino) != expected_identity
        or (observed.st_dev, observed.st_ino) != expected_identity
        or not stat.S_ISDIR(observed.st_mode)
    ):
        raise K3AggregateError(f"owned {label} directory identity changed")
    parent_fd, _ = _open_pinned_directory(current_path.parent, f"{label} parent")
    try:
        child = os.stat(
            current_path.name,
            dir_fd=parent_fd,
            follow_symlinks=False,
        )
        if (child.st_dev, child.st_ino) != expected_identity:
            raise K3AggregateError(f"owned {label} directory binding changed")
        os.rmdir(current_path.name, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)


def _load_json_bytes(content: bytes, label: str) -> dict[str, Any]:
    def reject_constant(value: str) -> object:
        raise ValueError(f"non-finite constant {value}")

    def finite_float(value: str) -> float:
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError(f"non-finite float {value}")
        return parsed

    def unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
        parsed: dict[str, object] = {}
        for name, value in pairs:
            if name in parsed:
                raise ValueError(f"duplicate key {name!r}")
            parsed[name] = value
        return parsed

    try:
        parsed = json.loads(
            content.decode("utf-8"),
            parse_constant=reject_constant,
            parse_float=finite_float,
            object_pairs_hook=unique_object,
        )
    except (UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise K3AggregateError(f"cannot parse {label}: {exc}") from exc
    if type(parsed) is not dict:
        raise K3AggregateError(f"{label} must contain an exact JSON object")
    return parsed


def _require_passed_guarded_report(
    report: object, *, source_id: str, stage: str
) -> None:
    passed = getattr(report, "passed", None)
    checks_passed = getattr(report, "checks_passed", None)
    checks_failed = getattr(report, "checks_failed", None)
    failures = getattr(report, "failures", None)
    supports_claim_verdict = getattr(report, "supports_claim_verdict", None)
    if (
        type(passed) is not bool
        or type(checks_passed) is not int
        or checks_passed < 0
        or type(checks_failed) is not int
        or checks_failed < 0
        or type(failures) is not tuple
        or any(type(failure) is not str for failure in failures)
        or supports_claim_verdict is not False
        or (passed and (checks_failed != 0 or failures != ()))
        or (not passed and checks_failed == 0)
    ):
        raise K3AggregateError(
            f"source run {source_id} returned a malformed guarded verifier report"
        )
    if not passed:
        detail = "; ".join(failures) or "unknown verification failure"
        raise K3AggregateError(
            f"source run {source_id} did not verify during {stage}: {detail}"
        )


def _is_lower_digest(value: object, length: int) -> bool:
    return (
        type(value) is str and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None
    )


def _is_digest_map(value: object) -> bool:
    return (
        type(value) is dict
        and bool(value)
        and all(type(name) is str and name for name in value)
        and all(_is_lower_digest(digest, 64) for digest in value.values())
    )


def _validate_snapshot_structure(snapshot: K3SourceSnapshot) -> None:
    summary = snapshot.summary
    if not _is_lower_digest(snapshot.artifact_manifest_sha256, 64):
        raise K3AggregateError(
            f"source run {snapshot.source_id} has a malformed manifest digest"
        )
    if (
        type(snapshot.artifact_sha256) is not dict
        or set(snapshot.artifact_sha256) != _SOURCE_ARTIFACT_NAMES
        or not all(
            _is_lower_digest(digest, 64) for digest in snapshot.artifact_sha256.values()
        )
    ):
        raise K3AggregateError(
            f"source run {snapshot.source_id} has malformed artifact digests"
        )
    if (
        type(summary.get("schema_version")) is not int
        or summary["schema_version"] != 1
        or summary.get("claim_id") != "K3"
        or type(summary.get("block_size")) is not int
        or summary["block_size"] != snapshot.block_size
        or not _is_lower_digest(summary.get("run_config_sha256"), 64)
        or not _is_lower_digest(summary.get("source_config_sha256"), 64)
        or not _is_lower_digest(summary.get("dataset_aggregate_sha256"), 64)
        or not _is_lower_digest(summary.get("sequence_content_sha256"), 64)
    ):
        raise K3AggregateError(
            f"source run {snapshot.source_id} has malformed summary identity"
        )

    provenance = summary.get("provenance")
    if type(provenance) is not dict:
        raise K3AggregateError(
            f"source run {snapshot.source_id} has malformed provenance"
        )
    git = provenance.get("git")
    if (
        not _is_lower_digest(provenance.get("source_commit"), 40)
        or not _is_lower_digest(provenance.get("upstream_manifest_sha256"), 64)
        or not _is_digest_map(provenance.get("pinned_source_sha256"))
        or not _is_digest_map(provenance.get("harness_files_sha256"))
        or type(git) is not dict
        or not _is_lower_digest(git.get("commit"), 40)
        or git.get("dirty") is not False
        or type(git.get("status")) is not list
        or git["status"] != []
    ):
        raise K3AggregateError(
            f"source run {snapshot.source_id} has malformed provenance"
        )

    model_state = summary.get("model_state")
    if (
        type(model_state) is not dict
        or not _is_lower_digest(model_state.get("initial_sha256"), 64)
        or not _is_lower_digest(model_state.get("final_sha256"), 64)
    ):
        raise K3AggregateError(
            f"source run {snapshot.source_id} has malformed model identity"
        )

    metrics = summary.get("metrics")
    if type(metrics) is not dict:
        raise K3AggregateError(f"source run {snapshot.source_id} has malformed metrics")
    for scheme, values in (
        ("paper_style", snapshot.paper_r2_last),
        ("held_out", snapshot.held_out_r2_last),
    ):
        saved = metrics.get(scheme)
        if (
            type(saved) is not dict
            or type(saved.get("target_labels")) is not list
            or saved["target_labels"] != list(CANONICAL_TARGETS)
            or type(saved.get("r2_last")) is not list
            or len(saved["r2_last"]) != len(CANONICAL_TARGETS)
            or any(
                type(value) is not float or not math.isfinite(value)
                for value in saved["r2_last"]
            )
            or saved["r2_last"] != list(values)
        ):
            raise K3AggregateError(
                f"source run {snapshot.source_id} has malformed {scheme} metrics"
            )


def load_verified_k3_source_snapshot(
    output_dir: Path,
    *,
    run_config: K3RunConfig,
    source_config_path: Path,
    prepared_dataset_root: Path,
    expected_dataset_aggregate_sha256: str,
    project_root: Path,
    upstream_root: Path,
    manifest_path: Path,
    probe_sample_size: int | None = None,
    _authority_checker: Any = _require_runtime_authority_graph,
    _authority_checker_code: object = _require_runtime_authority_graph.__code__,
) -> K3SourceSnapshot:
    """Authenticate one canonical K3 run and snapshot its exact source bytes."""
    if (
        _require_runtime_authority_graph is not _authority_checker
        or getattr(_authority_checker, "__code__", None) is not _authority_checker_code
    ):
        raise K3AggregateError("K3 runtime authority checker changed")
    if type(run_config) is not K3RunConfig:
        raise K3AggregateError("K3 source loading requires exact K3RunConfig")
    guarded_verifier = _GUARDED_K3_VERIFIER_AUTHORITY
    guarded_verifier_token = _GUARDED_K3_VERIFIER_AUTHORITY_TOKEN
    _authority_checker(
        verify_k3_run_bundle_guarded,
        guarded_verifier,
        guarded_verifier_token,
        label="K3 guarded verifier",
    )
    if not _is_lower_digest(expected_dataset_aggregate_sha256, 64):
        raise K3AggregateError("expected K3 dataset aggregate SHA-256 is malformed")
    try:
        authenticated_run = authenticate_k3_run_config(
            run_config,
            source_config_path=source_config_path,
        )
    except (OSError, ValueError) as exc:
        raise K3AggregateError(f"K3 source run authentication failed: {exc}") from exc
    if authenticated_run.run_kind not in {"confirmatory", "sensitivity"} or (
        authenticated_run.device != "cuda"
    ):
        raise K3AggregateError(
            "K3 aggregate sources must use a canonical confirmatory or sensitivity CUDA run"
        )

    output_dir = Path(os.path.abspath(output_dir))
    source_id = output_dir.name
    context = build_k3_verification_context(
        run_config=authenticated_run,
        source_config_path=source_config_path,
        prepared_dataset_root=prepared_dataset_root,
        expected_dataset_aggregate_sha256=expected_dataset_aggregate_sha256,
        project_root=project_root,
        upstream_root=upstream_root,
        manifest_path=manifest_path,
        probe_sample_size=probe_sample_size,
    )
    directory_fd, _ = _open_pinned_directory(output_dir, "K3 source output")
    try:
        return _snapshot_and_verify_k3_source_from_pinned_directory(
            output_dir=output_dir,
            source_id=source_id,
            authenticated_run=authenticated_run,
            context=context,
            project_root=project_root,
            directory_fd=directory_fd,
            guarded_verifier=guarded_verifier,
            guarded_verifier_token=guarded_verifier_token,
            authority_checker=_authority_checker,
            authority_checker_code=_authority_checker_code,
        )
    finally:
        os.close(directory_fd)


def _snapshot_and_verify_k3_source_from_pinned_directory(
    *,
    output_dir: Path,
    source_id: str,
    authenticated_run: K3RunConfig,
    context: object,
    project_root: Path,
    directory_fd: int,
    guarded_verifier: Callable[..., object],
    guarded_verifier_token: tuple[object, object],
    authority_checker: Callable[..., None],
    authority_checker_code: object,
) -> K3SourceSnapshot:
    if (
        _require_runtime_authority_graph is not authority_checker
        or getattr(authority_checker, "__code__", None) is not authority_checker_code
    ):
        raise K3AggregateError("K3 runtime authority checker changed")
    actual_entries = set(os.listdir(directory_fd))
    if actual_entries != _SOURCE_BUNDLE_NAMES:
        raise K3AggregateError(
            f"source run {source_id} entries are incomplete or unexpected"
        )

    manifest_bytes = _read_regular_bytes_at(
        directory_fd, "artifacts.json", "artifacts.json"
    )
    manifest = _load_json_bytes(manifest_bytes, "artifacts.json")
    if (
        set(manifest) != {"schema_version", "files"}
        or type(manifest["schema_version"]) is not int
        or manifest["schema_version"] != 1
    ):
        raise K3AggregateError("source artifact manifest schema is not exact version 1")
    files = manifest["files"]
    if type(files) is not dict or set(files) != _SOURCE_ARTIFACT_NAMES:
        raise K3AggregateError("source artifact manifest file set is not exact")

    artifact_bytes: dict[str, bytes] = {}
    artifact_sha256: dict[str, str] = {}
    for name in sorted(_SOURCE_ARTIFACT_NAMES):
        metadata = files[name]
        if type(metadata) is not dict or set(metadata) != {"bytes", "sha256"}:
            raise K3AggregateError(
                f"source artifact metadata schema mismatch for {name}"
            )
        content = _read_regular_bytes_at(directory_fd, name, name)
        digest = _sha256_bytes(content)
        if (
            type(metadata["bytes"]) is not int
            or metadata["bytes"] < 0
            or not _is_lower_digest(metadata["sha256"], 64)
        ):
            raise K3AggregateError(f"source artifact metadata is malformed for {name}")
        if metadata["bytes"] != len(content) or metadata["sha256"] != digest:
            raise K3AggregateError(
                f"source artifact bytes do not match manifest for {name}"
            )
        artifact_bytes[name] = content
        artifact_sha256[name] = digest

    summary = _load_json_bytes(artifact_bytes["summary.json"], "summary.json")
    metrics = summary.get("metrics")
    if type(metrics) is not dict:
        raise K3AggregateError(f"source run {source_id} has malformed metrics")
    score_values: dict[str, tuple[float, ...]] = {}
    for scheme in ("paper_style", "held_out"):
        saved = metrics.get(scheme)
        if (
            type(saved) is not dict
            or type(saved.get("target_labels")) is not list
            or saved["target_labels"] != list(CANONICAL_TARGETS)
            or type(saved.get("r2_last")) is not list
            or len(saved["r2_last"]) != len(CANONICAL_TARGETS)
            or any(
                type(value) is not float or not math.isfinite(value)
                for value in saved["r2_last"]
            )
        ):
            raise K3AggregateError(
                f"source run {source_id} has malformed {scheme} metrics"
            )
        score_values[scheme] = tuple(saved["r2_last"])

    snapshot = K3SourceSnapshot(
        output_dir=output_dir,
        source_id=source_id,
        block_size=authenticated_run.block_size,
        summary=summary,
        artifact_manifest_sha256=_sha256_bytes(manifest_bytes),
        artifact_sha256=artifact_sha256,
        paper_r2_last=score_values["paper_style"],
        held_out_r2_last=score_values["held_out"],
    )
    _validate_snapshot_structure(snapshot)

    if authenticated_run.run_kind == "confirmatory":
        contract = load_k3_contract(Path(project_root) / "configs" / "k3_context.json")
        project_run = contract.confirmatory_run(
            block_size=authenticated_run.block_size,
            device="cuda",
        )
    else:
        sensitivity_contract = load_k3_sensitivity_contract(
            Path(project_root) / "configs" / "k3_seed_sensitivity.json"
        )
        project_run = sensitivity_contract.sensitivity_run(
            block_size=authenticated_run.block_size,
            seed=authenticated_run.seed,
            device="cuda",
        )
    if project_run != authenticated_run:
        raise K3AggregateError(
            f"source run {source_id} does not match the canonical project contract"
        )

    bundle_bytes = {"artifacts.json": manifest_bytes, **artifact_bytes}
    if set(os.listdir(directory_fd)) != _SOURCE_BUNDLE_NAMES:
        raise K3AggregateError(
            f"source run {source_id} directory changed during aggregate snapshot"
        )
    for name, expected_content in bundle_bytes.items():
        final_content = _read_regular_bytes_at(directory_fd, name, name)
        if final_content != expected_content:
            raise K3AggregateError(
                f"source run {source_id} artifact changed during snapshot: {name}"
            )

    candidate = Path(tempfile.mkdtemp(prefix="k3-aggregate-source-"))
    candidate_fd, candidate_stat = _open_pinned_directory(
        candidate, "private K3 source snapshot"
    )
    try:
        for name in sorted(bundle_bytes):
            _write_private_regular_file(candidate_fd, name, bundle_bytes[name])
        for stage in ("initial verification", "final verification"):
            authority_checker(
                verify_k3_run_bundle_guarded,
                _GUARDED_K3_VERIFIER_AUTHORITY,
                guarded_verifier_token,
                label="K3 guarded verifier",
            )
            report = guarded_verifier(candidate, context=context)
            authority_checker(
                verify_k3_run_bundle_guarded,
                _GUARDED_K3_VERIFIER_AUTHORITY,
                guarded_verifier_token,
                label="K3 guarded verifier",
            )
            _require_passed_guarded_report(
                report,
                source_id=source_id,
                stage=stage,
            )
            _require_directory_binding(
                candidate,
                candidate_stat,
                source_id=source_id,
            )
            if set(os.listdir(candidate_fd)) != _SOURCE_BUNDLE_NAMES:
                raise K3AggregateError(
                    f"source run {source_id} private snapshot changed during verification"
                )
            for name, expected_content in bundle_bytes.items():
                verified_content = _read_regular_bytes_at(candidate_fd, name, name)
                if verified_content != expected_content:
                    raise K3AggregateError(
                        f"source run {source_id} artifact changed during snapshot: {name}"
                    )
    finally:
        try:
            _cleanup_owned_directory(
                candidate_fd,
                candidate_stat,
                label="private K3 source snapshot",
            )
        finally:
            os.close(candidate_fd)
    return snapshot


_K3_SOURCE_LOADER_AUTHORITY = load_verified_k3_source_snapshot
_K3_SOURCE_LOADER_AUTHORITY_TOKEN = _capture_runtime_authority_graph(
    load_verified_k3_source_snapshot
)


def _order_structurally_valid_k3_snapshots(
    snapshots: Sequence[K3SourceSnapshot],
) -> tuple[K3SourceSnapshot, ...]:
    if len(snapshots) != len(CANONICAL_BLOCK_SIZES):
        raise K3AggregateError("K3 aggregate requires exactly seven source runs")
    if any(type(snapshot) is not K3SourceSnapshot for snapshot in snapshots):
        raise K3AggregateError("K3 aggregate sources must be exact snapshots")
    if any(
        type(snapshot.source_id) is not str or not snapshot.source_id
        for snapshot in snapshots
    ):
        raise K3AggregateError("K3 source identities must be non-empty exact strings")
    if len({snapshot.source_id for snapshot in snapshots}) != len(snapshots):
        raise K3AggregateError("K3 source identities must be unique")
    by_block: dict[int, K3SourceSnapshot] = {}
    for snapshot in snapshots:
        if (
            type(snapshot.block_size) is not int
            or snapshot.block_size not in CANONICAL_BLOCK_SIZES
        ):
            raise K3AggregateError("K3 source block size is outside the sealed grid")
        if snapshot.block_size in by_block:
            raise K3AggregateError(
                f"duplicate K3 source for block size {snapshot.block_size}"
            )
        if type(snapshot.summary) is not dict:
            raise K3AggregateError(
                f"source run {snapshot.source_id} has no exact summary"
            )
        if (
            snapshot.summary.get("run_kind") != "confirmatory"
            or snapshot.summary.get("supports_claim_verdict") is not False
            or snapshot.summary.get("eligible_for_confirmatory_aggregate") is not True
        ):
            raise K3AggregateError(
                f"source run {snapshot.source_id} is not aggregate-eligible"
            )
        _validate_snapshot_structure(snapshot)
        by_block[snapshot.block_size] = snapshot
    if set(by_block) != set(CANONICAL_BLOCK_SIZES):
        raise K3AggregateError("K3 aggregate source grid is incomplete")
    return tuple(by_block[block_size] for block_size in CANONICAL_BLOCK_SIZES)


def _source_shared_identities(snapshot: K3SourceSnapshot) -> dict[str, object]:
    summary = snapshot.summary
    provenance = summary["provenance"]
    return {
        "source_config_sha256": summary["source_config_sha256"],
        "dataset_aggregate_sha256": summary["dataset_aggregate_sha256"],
        "source_commit": provenance["source_commit"],
        "upstream_manifest_sha256": provenance["upstream_manifest_sha256"],
        "pinned_source_sha256": provenance["pinned_source_sha256"],
        "harness_files_sha256": provenance["harness_files_sha256"],
        "git": provenance["git"],
    }


def validate_k3_source_snapshots(
    snapshots: Sequence[K3SourceSnapshot], *, project_root: Path
) -> tuple[tuple[K3SourceSnapshot, ...], dict[str, object]]:
    """Validate caller snapshots against the sealed contract and shared fields.

    This validates values but does not authenticate caller-constructed
    dataclasses; the later bundle loader owns filesystem and verifier authority.
    """
    ordered = _order_structurally_valid_k3_snapshots(snapshots)

    contract = load_k3_contract(Path(project_root) / "configs" / "k3_context.json")
    if contract.source_config_sha256 != CANONICAL_CONFIG_SHA256:
        raise K3AggregateError("executing K3 aggregate config is not canonical")
    for block_size, snapshot in zip(CANONICAL_BLOCK_SIZES, ordered, strict=True):
        expected_run = contract.confirmatory_run(block_size=block_size, device="cuda")
        if (
            snapshot.summary.get("run_kind") != "confirmatory"
            or snapshot.summary.get("block_size") != block_size
            or snapshot.summary.get("supports_claim_verdict") is not False
            or snapshot.summary.get("eligible_for_confirmatory_aggregate") is not True
            or snapshot.summary.get("run_config_sha256")
            != canonical_k3_run_config_sha256(expected_run)
        ):
            raise K3AggregateError(
                f"source run {snapshot.source_id} is not the sealed block-{block_size} run"
            )
    shared = _source_shared_identities(ordered[0])
    if shared["source_config_sha256"] != CANONICAL_CONFIG_SHA256:
        raise K3AggregateError("K3 source config identity is not canonical")
    git = shared["git"]
    if (
        type(git) is not dict
        or git.get("dirty") is not False
        or git.get("status") != []
    ):
        raise K3AggregateError("K3 aggregate sources must share one clean Git state")
    shared_json = json.dumps(
        shared, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    for snapshot in ordered[1:]:
        candidate = json.dumps(
            _source_shared_identities(snapshot),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        if candidate != shared_json:
            raise K3AggregateError(
                f"source run {snapshot.source_id} differs on a required shared identity"
            )
    return ordered, shared


def summarize_k3_source_scores(
    snapshots: Sequence[K3SourceSnapshot],
) -> dict[str, object]:
    """Recompute complete K3 curves from final per-target source values."""
    ordered = _order_structurally_valid_k3_snapshots(snapshots)
    target_indices = {target: index for index, target in enumerate(CANONICAL_TARGETS)}

    curves: dict[str, object] = {}
    for scheme, field_name in (
        ("paper_style", "paper_r2_last"),
        ("held_out", "held_out_r2_last"),
    ):
        rows: list[tuple[float, ...]] = []
        for snapshot in ordered:
            values = getattr(snapshot, field_name)
            if (
                type(values) is not tuple
                or len(values) != len(CANONICAL_TARGETS)
                or any(
                    type(value) is not float or not math.isfinite(value)
                    for value in values
                )
            ):
                raise K3AggregateError(
                    f"source run {snapshot.source_id} has malformed {scheme} target values"
                )
            rows.append(values)
        per_target = {
            target: [row[index] for row in rows]
            for index, target in enumerate(CANONICAL_TARGETS)
        }

        def family_curve(targets: tuple[str, ...]) -> list[float]:
            return [
                math.fsum(row[target_indices[target]] for target in targets)
                / len(targets)
                for row in rows
            ]

        def minimum_curve(targets: tuple[str, ...]) -> list[float]:
            return [
                min(row[target_indices[target]] for target in targets) for row in rows
            ]

        curves[scheme] = {
            "target_r2_last": per_target,
            "newtonian": family_curve(CANONICAL_NEWTONIAN_TARGETS),
            "keplerian": family_curve(CANONICAL_KEPLERIAN_TARGETS),
            "newtonian_minimum": minimum_curve(CANONICAL_NEWTONIAN_TARGETS),
            "keplerian_minimum": minimum_curve(CANONICAL_KEPLERIAN_TARGETS),
        }
    return {"block_sizes": list(CANONICAL_BLOCK_SIZES), "curves": curves}


def decide_k3_primary_verdict(
    *,
    newton_short: float,
    newton_long: float,
    kepler_short: float,
    kepler_long: float,
) -> str:
    """Apply the predeclared finite K3 endpoint decision."""
    values = (newton_short, newton_long, kepler_short, kepler_long)
    if any(type(value) is not float or not math.isfinite(value) for value in values):
        raise K3AggregateError("K3 endpoint scores must be exact finite floats")
    if (
        newton_short >= CANONICAL_HIGH_THRESHOLD
        and kepler_long >= CANONICAL_HIGH_THRESHOLD
        and newton_short - newton_long >= CANONICAL_CROSSOVER_GAP_THRESHOLD
        and kepler_long - kepler_short >= CANONICAL_CROSSOVER_GAP_THRESHOLD
    ):
        return "verified"
    if (
        newton_short < CANONICAL_ABSENCE_THRESHOLD
        or kepler_long < CANONICAL_ABSENCE_THRESHOLD
        or newton_long - newton_short >= CANONICAL_CROSSOVER_GAP_THRESHOLD
        or kepler_short - kepler_long >= CANONICAL_CROSSOVER_GAP_THRESHOLD
    ):
        return "refuted"
    return "inconclusive"


def build_k3_aggregate_report(
    snapshots: Sequence[K3SourceSnapshot],
) -> dict[str, object]:
    """Purely build K3 report semantics from already-authenticated snapshots.

    This function performs no filesystem or cryptographic authentication.  A
    caller must authenticate source bundles before constructing snapshots; the
    checks here only make the report fail closed on malformed aggregate input.
    """
    statistics = summarize_k3_source_scores(snapshots)
    ordered = _order_structurally_valid_k3_snapshots(snapshots)
    curves_by_scheme = statistics["curves"]
    if type(curves_by_scheme) is not dict:  # pragma: no cover - internal invariant
        raise K3AggregateError("K3 score reduction returned malformed curves")

    short_index = CANONICAL_BLOCK_SIZES.index(CANONICAL_NEWTONIAN_ENDPOINT)
    long_index = CANONICAL_BLOCK_SIZES.index(CANONICAL_KEPLERIAN_ENDPOINT)
    schemes: dict[str, object] = {}
    directional_results: dict[str, str] = {}
    for scheme_name in ("paper_style", "held_out"):
        scheme_curves = curves_by_scheme[scheme_name]
        if type(scheme_curves) is not dict:  # pragma: no cover - internal invariant
            raise K3AggregateError("K3 score reduction returned a malformed scheme")
        newtonian = scheme_curves["newtonian"]
        keplerian = scheme_curves["keplerian"]
        newtonian_minimum = scheme_curves["newtonian_minimum"]
        keplerian_minimum = scheme_curves["keplerian_minimum"]
        endpoint_scores = {
            "N2": newtonian[short_index],
            "K2": keplerian[short_index],
            "N100": newtonian[long_index],
            "K100": keplerian[long_index],
        }
        directional_result = decide_k3_primary_verdict(
            newton_short=endpoint_scores["N2"],
            newton_long=endpoint_scores["N100"],
            kepler_short=endpoint_scores["K2"],
            kepler_long=endpoint_scores["K100"],
        )
        directional_results[scheme_name] = directional_result
        schemes[scheme_name] = {
            "curves": {
                "newtonian": newtonian,
                "keplerian": keplerian,
            },
            "endpoint_scores": endpoint_scores,
            "signed_endpoint_gaps": {
                "N2-N100": endpoint_scores["N2"] - endpoint_scores["N100"],
                "K100-K2": endpoint_scores["K100"] - endpoint_scores["K2"],
            },
            "family_minimum_curves": {
                "newtonian": newtonian_minimum,
                "keplerian": keplerian_minimum,
            },
            "endpoint_minima": {
                "N2": newtonian_minimum[short_index],
                "K2": keplerian_minimum[short_index],
                "N100": newtonian_minimum[long_index],
                "K100": keplerian_minimum[long_index],
            },
            "per_target_values": scheme_curves["target_r2_last"],
            "directional_result": directional_result,
        }

    primary_verdict = directional_results["paper_style"]
    held_out_directional_result = directional_results["held_out"]
    display_conclusion = primary_verdict
    if primary_verdict == "verified" and held_out_directional_result != "verified":
        display_conclusion = "verified (in-sample) / not-replicated (held-out)"
    return {
        "schema_version": 1,
        "claim_id": "K3",
        "artifact_kind": "seven_source_crossover_aggregate",
        "supports_claim_verdict": True,
        "source_run_count": len(ordered),
        "block_sizes": list(CANONICAL_BLOCK_SIZES),
        "source_ids": [snapshot.source_id for snapshot in ordered],
        "schemes": schemes,
        "primary_verdict": primary_verdict,
        "held_out_directional_result": held_out_directional_result,
        "display_conclusion": display_conclusion,
        "one_seed_limitation": ONE_SEED_LIMITATION,
    }


def _k3_aggregate_source_records(
    snapshots: Sequence[K3SourceSnapshot],
) -> list[dict[str, object]]:
    ordered = _order_structurally_valid_k3_snapshots(snapshots)
    return [
        {
            "source_id": snapshot.source_id,
            "block_size": snapshot.block_size,
            "artifact_manifest_sha256": snapshot.artifact_manifest_sha256,
            "artifact_sha256": dict(snapshot.artifact_sha256),
        }
        for snapshot in ordered
    ]


def _canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def _write_k3_aggregate_body_at(
    *,
    snapshots: Sequence[K3SourceSnapshot],
    output_dir: Path,
    output_dir_fd: int,
    project_root: Path,
    config_bytes: bytes,
    git: dict[str, object],
) -> K3AggregateResult:
    """Write deterministic K3 aggregate payloads into an owned directory."""
    if _sha256_bytes(config_bytes) != CANONICAL_CONFIG_SHA256:
        raise K3AggregateError("K3 aggregate config bytes are not canonical")
    ordered, shared = validate_k3_source_snapshots(
        snapshots,
        project_root=project_root,
    )
    source_git = shared["git"]
    if json.dumps(
        source_git, sort_keys=True, separators=(",", ":"), allow_nan=False
    ) != json.dumps(git, sort_keys=True, separators=(",", ":"), allow_nan=False):
        raise K3AggregateError(
            "aggregate harness Git identity differs from producing source runs"
        )

    output_dir = Path(output_dir)
    config_path = output_dir / "config.json"
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "artifacts.json"
    _write_private_regular_file(output_dir_fd, "config.json", config_bytes)

    summary = build_k3_aggregate_report(ordered)
    summary["source_runs"] = _k3_aggregate_source_records(ordered)
    summary["shared_invariants"] = shared
    summary["provenance"] = {"git": git}
    summary["artifacts"] = {"config": "config.json"}
    summary_bytes = _canonical_json_bytes(summary)
    _write_private_regular_file(output_dir_fd, "summary.json", summary_bytes)

    manifest = {
        "schema_version": 1,
        "files": {
            "config.json": {
                "bytes": len(config_bytes),
                "sha256": _sha256_bytes(config_bytes),
            },
            "summary.json": {
                "bytes": len(summary_bytes),
                "sha256": _sha256_bytes(summary_bytes),
            },
        },
    }
    _write_private_regular_file(
        output_dir_fd,
        "artifacts.json",
        _canonical_json_bytes(manifest),
    )
    return K3AggregateResult(
        output_dir=output_dir,
        config_path=config_path,
        summary_path=summary_path,
        manifest_path=manifest_path,
    )


def _write_k3_aggregate_transaction_text_at(
    directory_fd: int,
    name: str,
    content: str,
) -> None:
    if type(name) is not str or not name or "/" in name or name in {".", ".."}:
        raise K3AggregateError(
            "K3 aggregate transaction filename must be one safe path component"
        )
    if type(content) is not str:
        raise TypeError("K3 aggregate transaction forensic content must be text")
    payload = content.encode("utf-8")
    if len(payload) > 1024 * 1024:
        raise K3AggregateError("K3 aggregate transaction forensic text is too large")

    expected: os.stat_result | None
    try:
        expected = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        expected = None
    if expected is not None and (
        not stat.S_ISREG(expected.st_mode)
        or expected.st_nlink != 1
        or expected.st_uid != os.geteuid()
        or stat.S_IMODE(expected.st_mode) != 0o600
    ):
        raise OSError(
            errno.EPERM,
            "K3 aggregate forensic entry is not one owned private regular file",
            name,
        )

    flags = (
        os.O_WRONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    if expected is None:
        flags |= os.O_CREAT | os.O_EXCL
    file_fd = os.open(name, flags, 0o600, dir_fd=directory_fd)
    try:
        opened = os.fstat(file_fd)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or opened.st_uid != os.geteuid()
            or stat.S_IMODE(opened.st_mode) != 0o600
            or (
                expected is not None
                and (opened.st_dev, opened.st_ino) != (expected.st_dev, expected.st_ino)
            )
        ):
            raise OSError(
                errno.EPERM,
                "K3 aggregate forensic entry is not one owned private regular file",
                name,
            )
        os.ftruncate(file_fd, 0)
        offset = 0
        while offset < len(payload):
            written = os.write(file_fd, payload[offset:])
            if written <= 0:
                raise OSError("short K3 aggregate transaction forensic write")
            offset += written
        os.fsync(file_fd)
    finally:
        os.close(file_fd)


def _require_passed_k3_aggregate_verification(report: Any, *, stage: str) -> None:
    if getattr(report, "passed", None) is True:
        return
    failures = getattr(report, "failures", ())
    detail = "; ".join(map(str, failures)) if failures else "unknown failure"
    raise K3AggregateError(f"K3 aggregate {stage} verification failed: {detail}")


def _execute_k3_aggregate_transaction(
    *,
    output_dir: Path,
    build_candidate: Callable[[int], None],
    verify_candidate: Callable[..., Any],
) -> K3AggregateResult:
    """Publish through a retained FD; sealed callbacks never receive its staging path."""
    if not callable(build_candidate) or not callable(verify_candidate):
        raise TypeError("K3 aggregate transaction callbacks must be callable")
    output_dir = Path(os.path.abspath(output_dir))
    if output_dir.name.startswith(".") or ".partial-" in output_dir.name:
        raise K3AggregateError("partial K3 aggregate identities cannot be produced")
    if os.path.lexists(output_dir):
        raise FileExistsError(f"refusing to overwrite K3 aggregate {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    partial_dir = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.partial-",
            dir=output_dir.parent,
        )
    )
    partial_fd, partial_stat = _open_pinned_directory(
        partial_dir,
        "K3 aggregate partial directory",
    )
    try:
        try:
            _write_k3_aggregate_transaction_text_at(
                partial_fd,
                K3_AGGREGATE_INCOMPLETE_MARKER,
                "K3 aggregate transaction incomplete\n",
            )
            build_candidate(partial_fd)
            _require_directory_binding(
                partial_dir,
                partial_stat,
                source_id="K3 aggregate partial directory",
            )
            _require_passed_k3_aggregate_verification(
                verify_candidate(partial_fd, candidate_mode=True),
                stage="pre-promotion",
            )
            _require_directory_binding(
                partial_dir,
                partial_stat,
                source_id="K3 aggregate partial directory",
            )
            os.unlink(K3_AGGREGATE_INCOMPLETE_MARKER, dir_fd=partial_fd)
            _require_directory_binding(
                partial_dir,
                partial_stat,
                source_id="K3 aggregate partial directory",
            )
            _atomic_promote_k3_aggregate_no_replace(
                partial_dir,
                output_dir,
                expected_source=partial_stat,
            )
            _require_directory_binding(
                output_dir,
                partial_stat,
                source_id="promoted K3 aggregate directory",
            )
            try:
                _require_passed_k3_aggregate_verification(
                    verify_candidate(partial_fd, candidate_mode=False),
                    stage="persisted-bundle",
                )
                _require_directory_binding(
                    output_dir,
                    partial_stat,
                    source_id="promoted K3 aggregate directory",
                )
            except BaseException as verification_exc:
                try:
                    _require_directory_binding(
                        output_dir,
                        partial_stat,
                        source_id="promoted K3 aggregate directory",
                    )
                    _atomic_promote_k3_aggregate_no_replace(
                        output_dir,
                        partial_dir,
                        expected_source=partial_stat,
                    )
                except BaseException as rollback_exc:
                    raise BaseExceptionGroup(
                        "K3 aggregate persisted verification and rollback both failed",
                        [verification_exc, rollback_exc],
                    ) from None
                _write_k3_aggregate_transaction_text_at(
                    partial_fd,
                    K3_AGGREGATE_INCOMPLETE_MARKER,
                    "K3 aggregate transaction incomplete\n",
                )
                raise
        except BaseException as exc:
            marker_exc: OSError | None = None
            try:
                _write_k3_aggregate_transaction_text_at(
                    partial_fd,
                    K3_AGGREGATE_INCOMPLETE_MARKER,
                    "K3 aggregate transaction incomplete\n",
                )
            except OSError as caught_marker_exc:
                marker_exc = caught_marker_exc
            failure = {
                "schema_version": 1,
                "claim_id": "K3",
                "artifact_kind": "seven_source_crossover_aggregate",
                "attempt_id": partial_dir.name,
                "exception_type": type(exc).__name__,
                "exception_message": str(exc),
                "supports_claim_verdict": False,
            }
            failure_record_exc: OSError | None = None
            try:
                _write_k3_aggregate_transaction_text_at(
                    partial_fd,
                    "failure.json",
                    json.dumps(failure, indent=2, sort_keys=True, allow_nan=False)
                    + "\n",
                )
            except OSError as caught_failure_record_exc:
                failure_record_exc = caught_failure_record_exc
            secondary_failures = [
                secondary
                for secondary in (marker_exc, failure_record_exc)
                if secondary is not None
            ]
            if secondary_failures:
                raise BaseExceptionGroup(
                    "K3 aggregate transaction failure and forensic retention also failed",
                    [exc, *secondary_failures],
                ) from None
            raise
    finally:
        os.close(partial_fd)
    return K3AggregateResult(
        output_dir=output_dir,
        config_path=output_dir / "config.json",
        summary_path=output_dir / "summary.json",
        manifest_path=output_dir / "artifacts.json",
    )


def execute_k3_aggregate(
    *,
    run_dirs_by_block_size: Mapping[int, Path],
    output_dir: Path,
    source_config_path: Path,
    prepared_dataset_root: Path,
    expected_dataset_aggregate_sha256: str,
    project_root: Path,
    upstream_root: Path,
    manifest_path: Path,
    probe_sample_size: int,
    _authority_checker: Any = _require_runtime_authority_graph,
    _authority_checker_code: object = _require_runtime_authority_graph.__code__,
    _aggregate_report_type: type[K3AggregateVerificationReport] = (
        K3AggregateVerificationReport
    ),
    _aggregate_report_new: object = K3AggregateVerificationReport.__new__,
) -> K3AggregateResult:
    """Authenticate seven source runs and transactionally publish their aggregate."""
    if (
        _require_runtime_authority_graph is not _authority_checker
        or getattr(_authority_checker, "__code__", None) is not _authority_checker_code
        or K3AggregateVerificationReport is not _aggregate_report_type
        or _K3_AGGREGATE_REPORT_AUTHORITY is not _aggregate_report_type
        or _K3_AGGREGATE_REPORT_NEW_AUTHORITY is not _aggregate_report_new
        or _aggregate_report_type.__new__ is not _aggregate_report_new
        or _aggregate_report_type._fields
        != ("passed", "checks_passed", "checks_failed", "failures")
    ):
        raise K3AggregateError("K3 aggregate runtime authority changed")
    if type(run_dirs_by_block_size) is not dict:
        raise K3AggregateError("K3 aggregate run mapping must be an exact dictionary")
    if any(type(block_size) is not int for block_size in run_dirs_by_block_size) or set(
        run_dirs_by_block_size
    ) != set(CANONICAL_BLOCK_SIZES):
        raise K3AggregateError(
            "K3 aggregate run mapping must cover the exact block grid"
        )
    if any(not isinstance(path, Path) for path in run_dirs_by_block_size.values()):
        raise K3AggregateError("K3 aggregate run directories must be pathlib paths")
    if type(probe_sample_size) is not int or probe_sample_size <= 0:
        raise K3AggregateError(
            "K3 aggregate probe sample size must be a positive integer"
        )
    if not _is_lower_digest(expected_dataset_aggregate_sha256, 64):
        raise K3AggregateError("expected K3 dataset aggregate SHA-256 is malformed")

    project_root = Path(os.path.abspath(project_root))
    source_config_path = Path(os.path.abspath(source_config_path))
    canonical_config_path = project_root / "configs" / "k3_context.json"
    if source_config_path != canonical_config_path:
        raise K3AggregateError(
            f"K3 aggregate source config must be {canonical_config_path}"
        )
    config_bytes = _read_regular_bytes(source_config_path, "K3 aggregate config")
    if _sha256_bytes(config_bytes) != CANONICAL_CONFIG_SHA256:
        raise K3AggregateError("K3 aggregate config bytes are not canonical")
    contract = load_k3_contract(source_config_path)

    source_loader = _K3_SOURCE_LOADER_AUTHORITY
    source_loader_token = _K3_SOURCE_LOADER_AUTHORITY_TOKEN
    aggregate_verifier = _K3_AGGREGATE_VERIFIER_AUTHORITY
    aggregate_verifier_token = _K3_AGGREGATE_VERIFIER_AUTHORITY_TOKEN
    candidate_verifier = _K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY
    candidate_verifier_token = _K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY_TOKEN
    git_provenance = _GIT_PROVENANCE_AUTHORITY
    git_provenance_token = _GIT_PROVENANCE_AUTHORITY_TOKEN
    _authority_checker(
        load_verified_k3_source_snapshot,
        source_loader,
        source_loader_token,
        label="K3 aggregate source-loader",
    )
    _authority_checker(
        _verify_k3_aggregate_payload_at,
        aggregate_verifier,
        aggregate_verifier_token,
        label="K3 aggregate persisted verifier",
    )
    _authority_checker(
        _verify_k3_candidate_aggregate_payload_at,
        candidate_verifier,
        candidate_verifier_token,
        label="K3 aggregate candidate verifier",
    )
    _authority_checker(
        _git_provenance,
        git_provenance,
        git_provenance_token,
        label="K3 aggregate Git provenance",
    )

    git = git_provenance(project_root)
    _authority_checker(
        _git_provenance,
        _GIT_PROVENANCE_AUTHORITY,
        git_provenance_token,
        label="K3 aggregate Git provenance",
    )
    if (
        type(git) is not dict
        or git.get("dirty") is not False
        or git.get("status") != []
    ):
        raise K3AggregateError("K3 aggregate execution requires a clean Git state")
    git_identity = json.dumps(
        git,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )

    snapshots_list: list[K3SourceSnapshot] = []
    for block_size in CANONICAL_BLOCK_SIZES:
        _authority_checker(
            load_verified_k3_source_snapshot,
            _K3_SOURCE_LOADER_AUTHORITY,
            source_loader_token,
            label="K3 aggregate source-loader",
        )
        run_config = contract.confirmatory_run(block_size=block_size, device="cuda")
        snapshot = source_loader(
            run_dirs_by_block_size[block_size],
            source_config_path=source_config_path,
            run_config=run_config,
            prepared_dataset_root=prepared_dataset_root,
            expected_dataset_aggregate_sha256=(expected_dataset_aggregate_sha256),
            project_root=project_root,
            upstream_root=upstream_root,
            manifest_path=manifest_path,
            probe_sample_size=probe_sample_size,
        )
        _authority_checker(
            load_verified_k3_source_snapshot,
            _K3_SOURCE_LOADER_AUTHORITY,
            source_loader_token,
            label="K3 aggregate source-loader",
        )
        snapshots_list.append(snapshot)
    snapshots = tuple(snapshots_list)
    ordered, shared = validate_k3_source_snapshots(
        snapshots,
        project_root=project_root,
    )
    if (
        json.dumps(
            shared["git"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        != git_identity
    ):
        raise K3AggregateError(
            "aggregate harness Git identity differs from producing source runs"
        )
    _authority_checker(
        _git_provenance,
        _GIT_PROVENANCE_AUTHORITY,
        git_provenance_token,
        label="K3 aggregate Git provenance",
    )
    current_git = git_provenance(project_root)
    _authority_checker(
        _git_provenance,
        _GIT_PROVENANCE_AUTHORITY,
        git_provenance_token,
        label="K3 aggregate Git provenance",
    )
    if (
        json.dumps(
            current_git,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        != git_identity
    ):
        raise K3AggregateError("K3 aggregate Git state changed during source loading")

    def build_candidate(candidate_fd: int) -> None:
        _write_k3_aggregate_body_at(
            snapshots=ordered,
            output_dir=output_dir,
            output_dir_fd=candidate_fd,
            project_root=project_root,
            config_bytes=config_bytes,
            git=git,
        )

    def verify_candidate(candidate_fd: int, *, candidate_mode: bool) -> Any:
        _authority_checker(
            _verify_k3_aggregate_payload_at,
            _K3_AGGREGATE_VERIFIER_AUTHORITY,
            aggregate_verifier_token,
            label="K3 aggregate persisted verifier",
        )
        _authority_checker(
            _verify_k3_candidate_aggregate_payload_at,
            _K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY,
            candidate_verifier_token,
            label="K3 aggregate candidate verifier",
        )
        _authority_checker(
            _git_provenance,
            _GIT_PROVENANCE_AUTHORITY,
            git_provenance_token,
            label="K3 aggregate Git provenance",
        )
        current_git = git_provenance(project_root)
        _authority_checker(
            _git_provenance,
            _GIT_PROVENANCE_AUTHORITY,
            git_provenance_token,
            label="K3 aggregate Git provenance",
        )
        if (
            json.dumps(
                current_git,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            != git_identity
        ):
            raise K3AggregateError("K3 aggregate Git state changed during execution")
        selected_verifier = candidate_verifier if candidate_mode else aggregate_verifier
        report = selected_verifier(
            candidate_fd,
            snapshots=ordered,
            expected_git=git,
        )
        if (
            K3AggregateVerificationReport is not _aggregate_report_type
            or _K3_AGGREGATE_REPORT_AUTHORITY is not _aggregate_report_type
            or _aggregate_report_type.__new__ is not _aggregate_report_new
            or type(report) is not _aggregate_report_type
            or type(report.passed) is not bool
            or type(report.checks_passed) is not int
            or report.checks_passed < 0
            or type(report.checks_failed) is not int
            or report.checks_failed < 0
            or type(report.failures) is not tuple
            or any(type(failure) is not str for failure in report.failures)
            or report.checks_failed != len(report.failures)
            or (report.passed and (report.checks_failed != 0 or report.failures))
            or (not report.passed and report.checks_failed == 0)
        ):
            raise K3AggregateError("K3 aggregate verifier returned a malformed report")
        _authority_checker(
            _verify_k3_aggregate_payload_at,
            _K3_AGGREGATE_VERIFIER_AUTHORITY,
            aggregate_verifier_token,
            label="K3 aggregate persisted verifier",
        )
        _authority_checker(
            _verify_k3_candidate_aggregate_payload_at,
            _K3_AGGREGATE_CANDIDATE_VERIFIER_AUTHORITY,
            candidate_verifier_token,
            label="K3 aggregate candidate verifier",
        )
        return report

    return _execute_k3_aggregate_transaction(
        output_dir=output_dir,
        build_candidate=build_candidate,
        verify_candidate=verify_candidate,
    )
