from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

import kepler_newton_repro.upstream as upstream_module
from kepler_newton_repro.upstream import (
    CheckoutError,
    ManifestError,
    VerificationError,
    bootstrap_upstream,
    load_manifest,
    verify_upstream,
)


PROJECT_ROOT = Path(__file__).parents[1]
REAL_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
REAL_CHECKOUT = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"


@dataclass(frozen=True)
class FakeUpstream:
    manifest_path: Path
    pinned_commit: str
    later_commit: str
    total_size_bytes: int


def _git(repository: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _make_fake_upstream(tmp_path: Path) -> FakeUpstream:
    repository = tmp_path / "fake-origin"
    repository.mkdir()
    _git(repository, "init", "--quiet", "--initial-branch=main")
    _git(repository, "config", "user.name", "Kepler Test")
    _git(repository, "config", "user.email", "kepler@example.invalid")

    contents = {
        "source.py": b"print('pinned')\n",
        "data/values.txt": b"1\n2\n3\n",
    }
    for relative_path, content in contents.items():
        file_path = repository / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "-m", "pinned")
    pinned_commit = _git(repository, "rev-parse", "HEAD")

    files = [
        {
            "path": relative_path,
            "size_bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        for relative_path, content in sorted(contents.items())
    ]

    (repository / "source.py").write_text("print('later')\n", encoding="utf-8")
    (repository / "later.txt").write_text("not pinned\n", encoding="utf-8")
    _git(repository, "add", "--all")
    _git(repository, "commit", "--quiet", "-m", "later")
    later_commit = _git(repository, "rev-parse", "HEAD")

    manifest_path = tmp_path / "upstream.json"
    manifest_path.write_text(
        json.dumps(
            {
                "repository": {
                    "url": repository.resolve().as_uri(),
                    "commit": pinned_commit,
                    "license": None,
                    "tracked_file_count": len(files),
                    "files": files,
                }
            }
        ),
        encoding="utf-8",
    )
    return FakeUpstream(
        manifest_path=manifest_path,
        pinned_commit=pinned_commit,
        later_commit=later_commit,
        total_size_bytes=sum(len(content) for content in contents.values()),
    )


def test_load_manifest_parses_real_pinned_metadata() -> None:
    manifest = load_manifest(REAL_MANIFEST)

    assert manifest.repository_url == "https://github.com/KindXiaoming/newton-kepler.git"
    assert manifest.commit == "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
    assert manifest.license is None
    assert manifest.tracked_file_count == 25
    assert len(manifest.files) == 25


@pytest.mark.skipif(not REAL_CHECKOUT.exists(), reason="gitignored upstream cache is absent")
def test_real_cached_checkout_matches_pinned_manifest() -> None:
    report = verify_upstream(load_manifest(REAL_MANIFEST), REAL_CHECKOUT)

    assert report.destination == REAL_CHECKOUT
    assert report.commit == "d1e37bd3597ae507b1726e10d9b40ff942606ab3"
    assert report.tracked_file_count == 25
    assert report.total_size_bytes > 0


def _repository(**overrides: Any) -> dict[str, Any]:
    repository: dict[str, Any] = {
        "url": "file:///tmp/upstream.git",
        "commit": "a" * 40,
        "license": None,
        "tracked_file_count": 1,
        "files": [
            {
                "path": "source.py",
                "size_bytes": 4,
                "sha256": "0" * 64,
            }
        ],
    }
    repository.update(overrides)
    return repository


@pytest.mark.parametrize(
    ("repository", "message"),
    [
        pytest.param(_repository(url=""), "repository.url", id="empty-url"),
        pytest.param(_repository(commit="main"), "repository.commit", id="invalid-commit"),
        pytest.param(_repository(license=7), "repository.license", id="invalid-license"),
        pytest.param(
            _repository(tracked_file_count=2),
            "tracked_file_count",
            id="count-mismatch",
        ),
        pytest.param(
            _repository(
                files=[
                    {"path": "same.py", "size_bytes": 1, "sha256": "0" * 64},
                    {"path": "same.py", "size_bytes": 1, "sha256": "1" * 64},
                ],
                tracked_file_count=2,
            ),
            "duplicate",
            id="duplicate-path",
        ),
        pytest.param(
            _repository(
                files=[{"path": "../escape.py", "size_bytes": 1, "sha256": "0" * 64}]
            ),
            "safe relative POSIX path",
            id="unsafe-path",
        ),
        pytest.param(
            _repository(
                files=[{"path": "source.py", "size_bytes": -1, "sha256": "0" * 64}]
            ),
            "size_bytes",
            id="negative-size",
        ),
        pytest.param(
            _repository(
                files=[{"path": "source.py", "size_bytes": 1, "sha256": "bad"}]
            ),
            "sha256",
            id="invalid-sha256",
        ),
    ],
)
def test_load_manifest_rejects_invalid_repository_metadata(
    tmp_path: Path,
    repository: dict[str, Any],
    message: str,
) -> None:
    manifest_path = tmp_path / "upstream.json"
    manifest_path.write_text(json.dumps({"repository": repository}), encoding="utf-8")

    with pytest.raises(ManifestError, match=message):
        load_manifest(manifest_path)


def test_bootstrap_clones_and_verifies_exact_detached_commit(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    destination = tmp_path / "checkout"

    report = bootstrap_upstream(load_manifest(fake.manifest_path), destination)

    assert report.destination == destination
    assert report.commit == fake.pinned_commit
    assert report.tracked_file_count == 2
    assert report.total_size_bytes == fake.total_size_bytes
    assert _git(destination, "rev-parse", "HEAD") == fake.pinned_commit
    assert subprocess.run(
        ["git", "symbolic-ref", "--quiet", "HEAD"],
        cwd=destination,
        capture_output=True,
        check=False,
    ).returncode == 1
    assert not (destination / "later.txt").exists()


def test_bootstrap_clones_nested_relative_destination_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_upstream(tmp_path)
    monkeypatch.chdir(tmp_path)
    destination = Path("nested/checkout")

    report = bootstrap_upstream(load_manifest(fake.manifest_path), destination)

    assert report.destination == destination
    assert destination.is_dir()
    assert _git(destination, "rev-parse", "HEAD") == fake.pinned_commit
    assert not Path("nested/nested/checkout").exists()


def test_bootstrap_treats_dash_prefixed_repository_url_as_operand(
    tmp_path: Path,
) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest_data = json.loads(fake.manifest_path.read_text(encoding="utf-8"))
    dash_url = "-u/definitely-not-an-upload-pack"
    manifest_data["repository"]["url"] = dash_url
    fake.manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(CheckoutError) as caught:
        bootstrap_upstream(load_manifest(fake.manifest_path), tmp_path / "checkout")

    assert "You must specify a repository" not in str(caught.value)
    assert f"repository '{dash_url}' does not exist" in str(caught.value)


def test_bootstrap_refuses_to_modify_dirty_checkout(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    destination = tmp_path / "checkout"
    _git(tmp_path, "clone", "--quiet", manifest.repository_url, str(destination))
    dirty_content = "unsaved local work\n"
    (destination / "source.py").write_text(dirty_content, encoding="utf-8")

    with pytest.raises(CheckoutError, match="dirty"):
        bootstrap_upstream(manifest, destination)

    assert _git(destination, "rev-parse", "HEAD") == fake.later_commit
    assert (destination / "source.py").read_text(encoding="utf-8") == dirty_content


def test_bootstrap_wraps_destination_parent_creation_error(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("blocking file\n", encoding="utf-8")

    with pytest.raises(CheckoutError, match="cannot create destination parent"):
        bootstrap_upstream(manifest, parent_file / "checkout")


def test_bootstrap_refuses_nested_directory_inside_enclosing_repository(
    tmp_path: Path,
) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    enclosing = tmp_path / "enclosing"
    enclosing.mkdir()
    _git(enclosing, "init", "--quiet", "--initial-branch=main")
    _git(enclosing, "config", "user.name", "Enclosing Test")
    _git(enclosing, "config", "user.email", "enclosing@example.invalid")
    (enclosing / "keep.txt").write_text("must survive\n", encoding="utf-8")
    _git(enclosing, "add", "keep.txt")
    _git(enclosing, "commit", "--quiet", "-m", "enclosing")
    _git(enclosing, "remote", "add", "origin", manifest.repository_url)
    original_head = _git(enclosing, "rev-parse", "HEAD")
    destination = enclosing / "nested-destination"
    destination.mkdir()

    with pytest.raises(CheckoutError, match="not a Git worktree root"):
        bootstrap_upstream(manifest, destination)

    assert _git(enclosing, "rev-parse", "HEAD") == original_head
    assert _git(enclosing, "symbolic-ref", "--short", "HEAD") == "main"
    assert (enclosing / "keep.txt").read_text(encoding="utf-8") == "must survive\n"


def test_bootstrap_repairs_wrong_head_when_checkout_is_clean(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    destination = tmp_path / "checkout"
    _git(tmp_path, "clone", "--quiet", manifest.repository_url, str(destination))
    assert _git(destination, "rev-parse", "HEAD") == fake.later_commit

    report = bootstrap_upstream(manifest, destination)

    assert report.commit == fake.pinned_commit
    assert _git(destination, "rev-parse", "HEAD") == fake.pinned_commit
    assert subprocess.run(
        ["git", "symbolic-ref", "--quiet", "HEAD"],
        cwd=destination,
        capture_output=True,
        check=False,
    ).returncode == 1


def test_bootstrap_does_not_overwrite_ignored_file_during_checkout(
    tmp_path: Path,
) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    destination = tmp_path / "checkout"
    _git(tmp_path, "clone", "--quiet", manifest.repository_url, str(destination))
    _git(destination, "config", "user.name", "Ignored File Test")
    _git(destination, "config", "user.email", "ignored@example.invalid")
    _git(destination, "rm", "--quiet", "data/values.txt")
    _git(destination, "commit", "--quiet", "-m", "remove data file")
    original_head = _git(destination, "rev-parse", "HEAD")
    exclude_file = destination / ".git" / "info" / "exclude"
    with exclude_file.open("a", encoding="utf-8") as file_handle:
        file_handle.write("data/values.txt\n")
    ignored_file = destination / "data" / "values.txt"
    ignored_file.parent.mkdir(parents=True, exist_ok=True)
    ignored_file.write_text("local ignored bytes\n", encoding="utf-8")
    assert _git(destination, "status", "--porcelain=v1", "--untracked-files=all") == ""

    with pytest.raises(CheckoutError, match="checkout.*failed"):
        bootstrap_upstream(manifest, destination)

    assert _git(destination, "rev-parse", "HEAD") == original_head
    assert ignored_file.read_text(encoding="utf-8") == "local ignored bytes\n"


def test_bootstrap_detects_sha256_mismatch(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest_data = json.loads(fake.manifest_path.read_text(encoding="utf-8"))
    source_entry = next(
        entry
        for entry in manifest_data["repository"]["files"]
        if entry["path"] == "source.py"
    )
    source_entry["sha256"] = "0" * 64
    fake.manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(VerificationError, match=r"SHA-256 mismatch for source\.py"):
        bootstrap_upstream(load_manifest(fake.manifest_path), tmp_path / "checkout")


def test_verify_rejects_attached_head_at_pinned_commit(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    destination = tmp_path / "checkout"
    _git(tmp_path, "clone", "--quiet", manifest.repository_url, str(destination))
    _git(destination, "checkout", "--quiet", "-b", "pinned", fake.pinned_commit)

    with pytest.raises(VerificationError, match="HEAD is not detached"):
        verify_upstream(manifest, destination)


def test_verify_wraps_symbolic_ref_execution_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    destination = tmp_path / "checkout"
    bootstrap_upstream(manifest, destination)
    real_run = subprocess.run

    def fail_symbolic_ref(command: list[str], *args: Any, **kwargs: Any) -> Any:
        if command[:3] == ["git", "symbolic-ref", "--quiet"]:
            raise OSError("git vanished")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(upstream_module.subprocess, "run", fail_symbolic_ref)

    with pytest.raises(VerificationError, match="cannot execute git.*git vanished"):
        verify_upstream(manifest, destination)


def test_verify_rejects_dirty_untracked_file(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest = load_manifest(fake.manifest_path)
    destination = tmp_path / "checkout"
    bootstrap_upstream(manifest, destination)
    (destination / "untracked.txt").write_text("dirty\n", encoding="utf-8")

    with pytest.raises(VerificationError, match="checkout is dirty"):
        verify_upstream(manifest, destination)


def test_bootstrap_detects_tracked_file_set_mismatch(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest_data = json.loads(fake.manifest_path.read_text(encoding="utf-8"))
    manifest_data["repository"]["files"].pop()
    manifest_data["repository"]["tracked_file_count"] = 1
    fake.manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(VerificationError, match="tracked-file set mismatch"):
        bootstrap_upstream(load_manifest(fake.manifest_path), tmp_path / "checkout")


def test_bootstrap_detects_size_mismatch(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    manifest_data = json.loads(fake.manifest_path.read_text(encoding="utf-8"))
    source_entry = next(
        entry
        for entry in manifest_data["repository"]["files"]
        if entry["path"] == "source.py"
    )
    source_entry["size_bytes"] += 1
    fake.manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

    with pytest.raises(VerificationError, match="size mismatch for source.py"):
        bootstrap_upstream(load_manifest(fake.manifest_path), tmp_path / "checkout")


def test_bootstrap_rejects_tracked_symlink_outside_checkout(tmp_path: Path) -> None:
    repository = tmp_path / "symlink-origin"
    repository.mkdir()
    _git(repository, "init", "--quiet", "--initial-branch=main")
    _git(repository, "config", "user.name", "Symlink Test")
    _git(repository, "config", "user.email", "symlink@example.invalid")
    outside_bytes = b"outside checkout\n"
    outside_file = tmp_path / "outside.txt"
    outside_file.write_bytes(outside_bytes)
    symlink_path = repository / "escape.txt"
    try:
        symlink_path.symlink_to(outside_file)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable: {exc}")
    _git(repository, "add", "escape.txt")
    _git(repository, "commit", "--quiet", "-m", "symlink")
    pinned_commit = _git(repository, "rev-parse", "HEAD")
    manifest_path = tmp_path / "symlink-upstream.json"
    manifest_path.write_text(
        json.dumps(
            {
                "repository": {
                    "url": repository.resolve().as_uri(),
                    "commit": pinned_commit,
                    "license": None,
                    "tracked_file_count": 1,
                    "files": [
                        {
                            "path": "escape.txt",
                            "size_bytes": len(outside_bytes),
                            "sha256": hashlib.sha256(outside_bytes).hexdigest(),
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(VerificationError, match="tracked symlink is not allowed"):
        bootstrap_upstream(load_manifest(manifest_path), tmp_path / "checkout")


def test_cli_bootstraps_and_reports_verified_checkout(tmp_path: Path) -> None:
    fake = _make_fake_upstream(tmp_path)
    destination = tmp_path / "cli-checkout"

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "bootstrap_upstream.py"),
            "--manifest",
            str(fake.manifest_path),
            "--destination",
            str(destination),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "verified upstream checkout" in result.stdout
    assert fake.pinned_commit in result.stdout
    assert "2 tracked files" in result.stdout
    assert f"{fake.total_size_bytes} bytes" in result.stdout


def test_cli_returns_clean_nonzero_error_for_invalid_manifest(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "bootstrap_upstream.py"),
            "--manifest",
            str(tmp_path / "missing.json"),
            "--destination",
            str(tmp_path / "checkout"),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith("upstream verification failed:")
    assert "Traceback" not in result.stderr


def test_cli_returns_clean_nonzero_error_for_uncreatable_destination(
    tmp_path: Path,
) -> None:
    fake = _make_fake_upstream(tmp_path)
    parent_file = tmp_path / "not-a-directory"
    parent_file.write_text("blocking file\n", encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "bootstrap_upstream.py"),
            "--manifest",
            str(fake.manifest_path),
            "--destination",
            str(parent_file / "checkout"),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.startswith("upstream verification failed:")
    assert "cannot create destination parent" in result.stderr
    assert "Traceback" not in result.stderr
