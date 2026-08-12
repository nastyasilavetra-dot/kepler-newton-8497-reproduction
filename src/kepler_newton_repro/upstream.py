"""Bootstrap and verify a license-safe checkout of the pinned upstream source."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


class UpstreamError(RuntimeError):
    """Base error for manifest, checkout, and verification failures."""


class ManifestError(UpstreamError):
    """Raised when an upstream manifest is unreadable or invalid."""


class CheckoutError(UpstreamError):
    """Raised when the pinned checkout cannot be prepared safely."""


class VerificationError(UpstreamError):
    """Raised when a checkout differs from the pinned manifest."""


@dataclass(frozen=True, slots=True)
class TrackedFile:
    """Expected metadata for one upstream tracked file."""

    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class UpstreamManifest:
    """Validated repository metadata needed to reproduce an upstream checkout."""

    repository_url: str
    commit: str
    license: str | None
    tracked_file_count: int
    files: tuple[TrackedFile, ...]


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Summary of a checkout proven to match its pinned manifest."""

    destination: Path
    commit: str
    tracked_file_count: int
    total_size_bytes: int


def load_manifest(path: Path) -> UpstreamManifest:
    """Load and validate upstream repository metadata from *path*."""
    try:
        manifest_bytes = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {path}: {exc}") from exc
    return load_manifest_bytes(manifest_bytes, source=str(path))


def load_manifest_bytes(
    manifest_bytes: bytes,
    *,
    source: str = "<authenticated manifest bytes>",
) -> UpstreamManifest:
    """Validate an upstream manifest from bytes already authenticated by a caller."""
    try:
        data: Any = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot parse manifest {source}: {exc}") from exc

    if not isinstance(data, Mapping):
        raise ManifestError("manifest root must be an object")
    repository = data.get("repository")
    if not isinstance(repository, Mapping):
        raise ManifestError("manifest repository must be an object")

    repository_url = repository.get("url")
    if not isinstance(repository_url, str) or not repository_url.strip():
        raise ManifestError("repository.url must be a non-empty string")

    commit = repository.get("commit")
    if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ManifestError("repository.commit must be a 40-character lowercase hex SHA")

    license_name = repository.get("license")
    if license_name is not None and not isinstance(license_name, str):
        raise ManifestError("repository.license must be a string or null")

    tracked_file_count = repository.get("tracked_file_count")
    if (
        not isinstance(tracked_file_count, int)
        or isinstance(tracked_file_count, bool)
        or tracked_file_count < 0
    ):
        raise ManifestError("repository.tracked_file_count must be a non-negative integer")

    raw_files = repository.get("files")
    if not isinstance(raw_files, list):
        raise ManifestError("repository.files must be an array")
    if tracked_file_count != len(raw_files):
        raise ManifestError(
            "repository.tracked_file_count does not match the number of files"
        )

    files: list[TrackedFile] = []
    seen_paths: set[str] = set()
    for index, entry in enumerate(raw_files):
        if not isinstance(entry, Mapping):
            raise ManifestError(f"repository.files[{index}] must be an object")

        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not _is_safe_repo_path(raw_path):
            raise ManifestError(
                f"repository.files[{index}].path must be a safe relative POSIX path"
            )
        if raw_path in seen_paths:
            raise ManifestError(f"repository.files contains duplicate path: {raw_path}")
        seen_paths.add(raw_path)

        size_bytes = entry.get("size_bytes")
        if (
            not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes < 0
        ):
            raise ManifestError(
                f"repository.files[{index}].size_bytes must be a non-negative integer"
            )

        sha256 = entry.get("sha256")
        if not isinstance(sha256, str) or re.fullmatch(r"[0-9a-f]{64}", sha256) is None:
            raise ManifestError(
                f"repository.files[{index}].sha256 must be a 64-character lowercase hex digest"
            )
        files.append(TrackedFile(path=raw_path, size_bytes=size_bytes, sha256=sha256))

    return UpstreamManifest(
        repository_url=repository_url,
        commit=commit,
        license=license_name,
        tracked_file_count=tracked_file_count,
        files=tuple(files),
    )


def _is_safe_repo_path(raw_path: str) -> bool:
    if not raw_path or "\\" in raw_path or "\x00" in raw_path:
        return False
    path = PurePosixPath(raw_path)
    return (
        not path.is_absolute()
        and str(path) == raw_path
        and raw_path != "."
        and ".." not in path.parts
    )


def _require_worktree_root(
    destination: Path, *, error_type: type[UpstreamError]
) -> None:
    raw_root = _run_git(
        destination,
        "rev-parse",
        "--show-toplevel",
        error_type=error_type,
    )
    try:
        actual_root = Path(raw_root.decode("utf-8").strip()).resolve(strict=True)
        requested_root = destination.resolve(strict=True)
    except (OSError, UnicodeDecodeError) as exc:
        raise error_type(f"cannot resolve Git worktree root at {destination}: {exc}") from exc
    if actual_root != requested_root:
        raise error_type(
            f"existing destination is not a Git worktree root: {destination} "
            f"(Git root: {actual_root})"
        )


def _hash_regular_file(file_path: Path, relative_path: str) -> tuple[int, str]:
    try:
        before = file_path.lstat()
    except OSError as exc:
        raise VerificationError(
            f"cannot inspect tracked file {relative_path}: {exc}"
        ) from exc
    if stat.S_ISLNK(before.st_mode):
        raise VerificationError(f"tracked symlink is not allowed: {relative_path}")
    if not stat.S_ISREG(before.st_mode):
        raise VerificationError(f"tracked path is not a regular file: {relative_path}")

    no_follow = getattr(os, "O_NOFOLLOW", 0)

    def opener(path: str, flags: int) -> int:
        return os.open(path, flags | no_follow)

    try:
        with open(file_path, "rb", opener=opener) as file_handle:
            opened = os.fstat(file_handle.fileno())
            after = file_path.lstat()
            before_identity = (before.st_dev, before.st_ino)
            opened_identity = (opened.st_dev, opened.st_ino)
            after_identity = (after.st_dev, after.st_ino)
            if (
                before_identity != opened_identity
                or after_identity != opened_identity
                or not stat.S_ISREG(opened.st_mode)
                or not stat.S_ISREG(after.st_mode)
            ):
                raise VerificationError(
                    f"tracked file changed while opening: {relative_path}"
                )
            digest = hashlib.file_digest(file_handle, "sha256").hexdigest()
    except VerificationError:
        raise
    except OSError as exc:
        raise VerificationError(
            f"cannot safely hash tracked file {relative_path}: {exc}"
        ) from exc
    return opened.st_size, digest


def bootstrap_upstream(
    manifest: UpstreamManifest, destination: Path
) -> VerificationReport:
    """Create *destination* at the manifest commit and verify every pinned file."""
    if not destination.exists():
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise CheckoutError(
                f"cannot create destination parent for {destination}: {exc}"
            ) from exc
        _run_git(
            destination.parent,
            "clone",
            "--quiet",
            "--no-checkout",
            "--",
            manifest.repository_url,
            destination.name,
            error_type=CheckoutError,
        )
        _ensure_commit_available(manifest, destination)
        _run_git(
            destination,
            "checkout",
            "--quiet",
            "--no-overwrite-ignore",
            "--detach",
            manifest.commit,
            error_type=CheckoutError,
        )
    else:
        _require_worktree_root(destination, error_type=CheckoutError)
        status = _run_git(
            destination,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            "-z",
            error_type=CheckoutError,
        )
        if status:
            raise CheckoutError(
                f"refusing to modify dirty upstream checkout at {destination}"
            )
        head = _run_git(
            destination, "rev-parse", "HEAD", error_type=CheckoutError
        ).decode("ascii").strip()
        if head != manifest.commit or not _head_is_detached(
            destination, error_type=CheckoutError
        ):
            _ensure_commit_available(manifest, destination)
            _run_git(
                destination,
                "checkout",
                "--quiet",
                "--no-overwrite-ignore",
                "--detach",
                manifest.commit,
                error_type=CheckoutError,
            )
    return verify_upstream(manifest, destination)


def verify_upstream(
    manifest: UpstreamManifest, destination: Path
) -> VerificationReport:
    """Verify repository state and file bytes against *manifest*."""
    _require_worktree_root(destination, error_type=VerificationError)
    head = _run_git(
        destination, "rev-parse", "HEAD", error_type=VerificationError
    ).decode("ascii").strip()
    if head != manifest.commit:
        raise VerificationError(
            f"HEAD mismatch at {destination}: expected {manifest.commit}, found {head}"
        )

    if not _head_is_detached(destination, error_type=VerificationError):
        branch = _run_git(
            destination,
            "symbolic-ref",
            "--quiet",
            "HEAD",
            error_type=VerificationError,
        ).decode("utf-8", errors="replace").strip()
        raise VerificationError(f"HEAD is not detached at {destination}: {branch}")

    status = _run_git(
        destination,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
        "-z",
        error_type=VerificationError,
    )
    if status:
        raise VerificationError(f"checkout is dirty at {destination}")

    raw_tracked_files = _run_git(
        destination, "ls-files", "-z", error_type=VerificationError
    )
    try:
        tracked_files = {
            item.decode("utf-8")
            for item in raw_tracked_files.split(b"\0")
            if item
        }
    except UnicodeDecodeError as exc:
        raise VerificationError("tracked file names must be valid UTF-8") from exc

    expected_files = {entry.path for entry in manifest.files}
    if tracked_files != expected_files:
        missing = sorted(expected_files - tracked_files)
        extra = sorted(tracked_files - expected_files)
        raise VerificationError(
            f"tracked-file set mismatch at {destination}: missing={missing!r}, extra={extra!r}"
        )

    total_size_bytes = 0
    for entry in manifest.files:
        file_path = destination / entry.path
        actual_size, actual_sha256 = _hash_regular_file(file_path, entry.path)
        if actual_size != entry.size_bytes:
            raise VerificationError(
                f"size mismatch for {entry.path}: expected {entry.size_bytes}, found {actual_size}"
            )
        if actual_sha256 != entry.sha256:
            raise VerificationError(
                f"SHA-256 mismatch for {entry.path}: expected {entry.sha256}, "
                f"found {actual_sha256}"
            )
        total_size_bytes += actual_size

    return VerificationReport(
        destination=destination,
        commit=head,
        tracked_file_count=len(tracked_files),
        total_size_bytes=total_size_bytes,
    )


def _ensure_commit_available(
    manifest: UpstreamManifest, destination: Path
) -> None:
    try:
        present = subprocess.run(
            ["git", "cat-file", "-e", f"{manifest.commit}^{{commit}}"],
            cwd=destination,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise CheckoutError(f"cannot execute git in {destination}: {exc}") from exc
    if present.returncode == 0:
        return
    _run_git(
        destination,
        "fetch",
        "--quiet",
        "origin",
        manifest.commit,
        error_type=CheckoutError,
    )


def _head_is_detached(
    destination: Path, *, error_type: type[UpstreamError]
) -> bool:
    try:
        result = subprocess.run(
            ["git", "symbolic-ref", "--quiet", "HEAD"],
            cwd=destination,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise error_type(f"cannot execute git in {destination}: {exc}") from exc
    if result.returncode == 0:
        return False
    if result.returncode == 1:
        return True
    detail = result.stderr.decode("utf-8", errors="replace").strip()
    raise error_type(f"cannot inspect HEAD at {destination}: {detail}")


def _run_git(
    cwd: Path,
    *arguments: str,
    error_type: type[UpstreamError],
) -> bytes:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=cwd,
            capture_output=True,
            check=False,
        )
    except OSError as exc:
        raise error_type(f"cannot execute git in {cwd}: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        command = " ".join(("git", *arguments))
        raise error_type(f"{command} failed in {cwd}: {detail}")
    return result.stdout
