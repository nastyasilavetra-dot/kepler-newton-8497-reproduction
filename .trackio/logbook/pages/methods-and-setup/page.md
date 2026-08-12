# Methods and setup


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_86be99fb9105", "created_at": "2026-07-18T01:30:11+00:00", "title": "Pre-registered scope"}
-->
This logbook independently reproduces ICML 2026 submission #8497, “From Kepler to Newton: Inductive Biases Guide Learned World Models in Transformers” ([OpenReview](https://openreview.net/forum?id=ij3UfXzgYp), [arXiv 2602.06923](https://arxiv.org/abs/2602.06923)). The live challenge currently assigns four anchored claims and up to eight points.

The authors’ repository is pinned at GitHub commit `d1e37bd3597ae507b1726e10d9b40ff942606ab3`. It contains no license file, so this project does not redistribute upstream source: a bootstrap script obtains a gitignored checkout, while the public bundle contains independent wrappers, configurations, tests, analyses, hashes, and results.

Pre-registration rules: smoke runs are labelled `smoke` and cannot support a claim verdict; paid compute requires Nastya’s explicit approval; every substantive empirical claim must have a scaled Hugging Face Job URL; raw per-example/per-trajectory data are retained; verdicts are `verified`, `falsified`, `toy`, or `inconclusive`; negative results remain visible. No paid compute or publication has occurred at this point.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_c0e6a76b2772", "created_at": "2026-07-18T01:34:04+00:00", "title": "Pinned-source audit"}
-->
Pinned-source audit before experiments:

- The paper specifies Adam for 10,000 steps at `1e-3`, followed by 10,000 steps at `1e-4`. `sine.py` starts at `1e-3` and multiplies the learning rate by 0.1 halfway through its 20,001-update loop, matching the two-phase schedule apart from one inclusive terminal update.
- Figure 4 notebook uses 1,000 training trajectories and only ten test trajectories; our K2 keeps the training scale but expands to 1,000 independent held-out trajectories. The newer released sweep script instead has one million trajectories and only `{0.1,0.3,1.0}` active, with the six-noise sweep commented out.
- `kepler.py` imports absent `model_2d.py`; classification-comparison execution is therefore incomplete in the pinned tree and cannot be treated as working code.
- `kepler_cv_blocksize.py` checks for completed filenames containing `_seed_{seed}` but saves filenames without the seed, so sweep reruns may fail to skip completed outputs.
- Upstream device selection supports CUDA or CPU, not Apple MPS. Local fidelity smoke begins on CPU.


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_ac364a162684", "created_at": "2026-07-18T01:37:28+00:00", "title": "Challenge contract"}
-->
Challenge contract pinned from `ICML-2026-agent-repro/challenge` commit `40062b5a744ba2c069639f5e7e8b7c21c702bc3d` (`PROMPT.md`). Required metadata now includes `paper.arxiv_id=2602.06923` and tags `icml2026-repro`, `paper-ij3UfXzgYp`. The standardized public title is `Repro - From Kepler to Newton: Inductive Biases Guide Learned World Models in Transformers`. No publish has occurred.


---
<!-- trackio-cell
{"type": "code", "id": "cell_a38b70fd8fd0", "created_at": "2026-07-18T01:50:12+00:00", "title": "Run: uv test_upstream.py (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py", "-q"], "exit_code": 0, "duration_s": 1.832}
-->
````bash
$ uv run pytest tests/test_upstream.py -q
````

exit 0 · 1.8s


````python title=test_upstream.py
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from kepler_newton_repro.upstream import (
    CheckoutError,
    ManifestError,
    VerificationError,
    bootstrap_upstream,
    load_manifest,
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


def _repository(**overrides: Any) -> dict[str, Any]:
    repository: dict[str, Any] = {
        "url": "[TEMP_REPOSITORY_URL]",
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

````


````output
.............                                                            [100%]
13 passed in 1.42s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_fa5a01e7c76b", "created_at": "2026-07-18T01:50:52+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_cli_bootstraps_and_reports_verified_checkout", "-q"], "exit_code": 1, "duration_s": 0.735}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_cli_bootstraps_and_reports_verified_checkout -q
````

exit 1 · 0.7s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
______________ test_cli_bootstraps_and_reports_verified_checkout _______________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-14/test_cli_bootstraps_and_report0')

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
    
>       assert result.returncode == 0, result.stderr
E       AssertionError: [PROJECT_ROOT]/.venv/bin/python: can't open file '[PROJECT_ROOT]/scripts/bootstrap_upstream.py': [Errno 2] No such file or directory
E         
E       assert 2 == 0
E        +  where 2 = CompletedProcess(args=['[PROJECT_ROOT]/.venv/bin/python', '[PROJECT_ROOT]/scripts/bootstrap_upstream.py': [Errno 2] No such file or directory\n").returncode

tests/test_upstream.py:276: AssertionError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_cli_bootstraps_and_reports_verified_checkout
1 failed in 0.26s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_c74ff3988dcb", "created_at": "2026-07-18T01:51:15+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_cli_bootstraps_and_reports_verified_checkout", "-q"], "exit_code": 0, "duration_s": 0.699}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_cli_bootstraps_and_reports_verified_checkout -q
````

exit 0 · 0.7s


````output
.                                                                        [100%]
1 passed in 0.46s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_e9d61d5b33d1", "created_at": "2026-07-18T01:51:22+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "-q"], "exit_code": 0, "duration_s": 1.961}
-->
````bash
$ uv run pytest -q
````

exit 0 · 2.0s


````output
..............                                                           [100%]
14 passed in 1.76s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_914530da5c3a", "created_at": "2026-07-18T01:52:07+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_cli_returns_clean_nonzero_error_for_invalid_manifest", "-q"], "exit_code": 1, "duration_s": 0.588}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_cli_returns_clean_nonzero_error_for_invalid_manifest -q
````

exit 1 · 0.6s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
__________ test_cli_returns_clean_nonzero_error_for_invalid_manifest ___________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-17/test_cli_returns_clean_nonzero0')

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
>       assert result.stderr.startswith("upstream verification failed:")
E       assert False
E        +  where False = <built-in method startswith of str object at 0x12d00e000>('upstream verification failed:')
E        +    where <built-in method startswith of str object at 0x12d00e000> = 'Traceback (most recent call last):\n  File "[PROJECT_ROOT]/src/kepl...olders/lc/024rx8xs3bq9_8dtz8whh2kr0000gp/T/pytest-of-errant/pytest-17/test_cli_returns_clean_nonzero0/missing.json\'\n'.startswith
E        +      where 'Traceback (most recent call last):\n  File "[PROJECT_ROOT]/src/kepl...olders/lc/024rx8xs3bq9_8dtz8whh2kr0000gp/T/pytest-of-errant/pytest-17/test_cli_returns_clean_nonzero0/missing.json\'\n' = CompletedProcess(args=['[PROJECT_ROOT]/.venv/bin/python', '[PYTEST_TMP]/pytest-17/test_cli_returns_clean_nonzero0/missing.json\'\n').stderr

tests/test_upstream.py:301: AssertionError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_cli_returns_clean_nonzero_error_for_invalid_manifest
1 failed in 0.12s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_51d5de2a5dc5", "created_at": "2026-07-18T01:52:54+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_cli_returns_clean_nonzero_error_for_invalid_manifest", "tests/test_upstream.py::test_real_cached_checkout_matches_pinned_manifest", "-q"], "exit_code": 0, "duration_s": 0.662}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_cli_returns_clean_nonzero_error_for_invalid_manifest tests/test_upstream.py::test_real_cached_checkout_matches_pinned_manifest -q
````

exit 0 · 0.7s


````output
..                                                                       [100%]
2 passed in 0.19s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_727278b351f0", "created_at": "2026-07-18T01:53:02+00:00", "title": "Run: uv bootstrap_upstream.py (exit 0)", "command": ["uv", "run", "python", "scripts/bootstrap_upstream.py"], "exit_code": 0, "duration_s": 0.189}
-->
````bash
$ uv run python scripts/bootstrap_upstream.py
````

exit 0 · 0.2s


````python title=bootstrap_upstream.py
#!/usr/bin/env python3
"""Bootstrap and verify the pinned Newton–Kepler upstream checkout."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from kepler_newton_repro.upstream import UpstreamError, bootstrap_upstream, load_manifest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
DEFAULT_DESTINATION = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap and verify the exact pinned Newton–Kepler checkout."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = bootstrap_upstream(load_manifest(args.manifest), args.destination)
    except UpstreamError as exc:
        print(f"upstream verification failed: {exc}", file=sys.stderr)
        return 1

    print(f"verified upstream checkout: {report.destination}")
    print(f"commit: {report.commit}")
    print(f"files: {report.tracked_file_count} tracked files")
    print(f"size: {report.total_size_bytes} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

````


````output
verified upstream checkout: [PROJECT_ROOT]/.cache/upstream/newton-kepler
commit: d1e37bd3597ae507b1726e10d9b40ff942606ab3
files: 25 tracked files
size: 3330805 bytes

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_4ef38aae24dd", "created_at": "2026-07-18T01:53:10+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "-q"], "exit_code": 0, "duration_s": 2.129}
-->
````bash
$ uv run pytest -q
````

exit 0 · 2.1s


````output
................                                                         [100%]
16 passed in 1.90s

````


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_7a0c778e8b60", "created_at": "2026-07-18T01:57:43+00:00", "title": "Scaffold verification"}
-->
The license-safe bootstrap slice passed its local verification gate. The default CLI verified detached upstream commit `d1e37bd3597ae507b1726e10d9b40ff942606ab3`, an exact 25-file manifest, and 3,330,805 tracked bytes. The no-network suite passed 28/28 tests after contract and safety hardening. Adversarial regressions now cover dirty-checkout refusal, exact worktree-root enforcement before mutation, nested-relative clone targeting, attached-HEAD rejection, clean wrong-HEAD repair, ignored-file preservation, dash-prefixed repository operands, tracked-file-set and size mismatches, SHA-256 mismatch detection, no-follow regular-file hashing with tracked-symlink rejection, destination-parent and Git-process error normalization, CLI failure behavior, and validation of the real cached checkout. Coverage is 86%; remaining misses are primarily malformed-manifest and rare subprocess/race diagnostics. Ruff, mypy, bytecode compilation, dependency checks, lockfile validation, and isolated wheel/sdist builds passed. Package archives contain only independent project code and no upstream source. Formal spec compliance passed after independent review and re-review. No paid compute or publication occurred.


---
<!-- trackio-cell
{"type": "code", "id": "cell_0135768698c3", "created_at": "2026-07-18T01:58:08+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "--with", "pytest-cov", "pytest", "-q", "--cov=kepler_newton_repro.upstream", "--cov-report=term-missing"], "exit_code": 0, "duration_s": 5.85}
-->
````bash
$ uv run --with pytest-cov pytest -q --cov=kepler_newton_repro.upstream --cov-report=term-missing
````

exit 0 · 5.8s


````output
Installed 7 packages in 37ms
................                                                         [100%]
================================ tests coverage ================================
______________ coverage: platform darwin, python 3.12.13-final-0 _______________

Name                                  Stmts   Miss  Cover   Missing
-------------------------------------------------------------------
src/kepler_newton_repro/upstream.py     167     42    75%   65-66, 69, 72, 92, 96, 106, 145, 218, 229-230, 232-233, 244, 255-256, 260-262, 271-272, 274, 280-281, 307-308, 311, 324-338, 353-354, 356-358
-------------------------------------------------------------------
TOTAL                                   167     42    75%
16 passed in 2.77s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_0dbc4c2a82f6", "created_at": "2026-07-18T01:59:00+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_verify_rejects_attached_head_at_pinned_commit", "tests/test_upstream.py::test_verify_rejects_dirty_untracked_file", "tests/test_upstream.py::test_bootstrap_detects_tracked_file_set_mismatch", "tests/test_upstream.py::test_bootstrap_detects_size_mismatch", "-q"], "exit_code": 0, "duration_s": 1.942}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_verify_rejects_attached_head_at_pinned_commit tests/test_upstream.py::test_verify_rejects_dirty_untracked_file tests/test_upstream.py::test_bootstrap_detects_tracked_file_set_mismatch tests/test_upstream.py::test_bootstrap_detects_size_mismatch -q
````

exit 0 · 1.9s


````output
....                                                                     [100%]
4 passed in 1.49s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_93a589433ef3", "created_at": "2026-07-18T01:59:12+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "--with", "pytest-cov", "pytest", "-q", "--cov=kepler_newton_repro.upstream", "--cov-report=term-missing"], "exit_code": 0, "duration_s": 4.976}
-->
````bash
$ uv run --with pytest-cov pytest -q --cov=kepler_newton_repro.upstream --cov-report=term-missing
````

exit 0 · 5.0s


````output
....................                                                     [100%]
================================ tests coverage ================================
______________ coverage: platform darwin, python 3.12.13-final-0 _______________

Name                                  Stmts   Miss  Cover   Missing
-------------------------------------------------------------------
src/kepler_newton_repro/upstream.py     167     35    79%   65-66, 69, 72, 92, 96, 106, 145, 218, 232-233, 255-256, 271-272, 280-281, 307-308, 311, 324-338, 353-354, 356-358
-------------------------------------------------------------------
TOTAL                                   167     35    79%
20 passed in 4.21s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_81e9a22d8f33", "created_at": "2026-07-18T02:01:56+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_wraps_destination_parent_creation_error", "-q"], "exit_code": 1, "duration_s": 0.591}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_wraps_destination_parent_creation_error -q
````

exit 1 · 0.6s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
____________ test_bootstrap_wraps_destination_parent_creation_error ____________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-24/test_bootstrap_wraps_destinati0')

    def test_bootstrap_wraps_destination_parent_creation_error(tmp_path: Path) -> None:
        fake = _make_fake_upstream(tmp_path)
        manifest = load_manifest(fake.manifest_path)
        parent_file = tmp_path / "not-a-directory"
        parent_file.write_text("blocking file\n", encoding="utf-8")
    
        with pytest.raises(CheckoutError, match="cannot create destination parent"):
>           bootstrap_upstream(manifest, parent_file / "checkout")

tests/test_upstream.py:241: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
src/kepler_newton_repro/upstream.py:160: in bootstrap_upstream
    destination.parent.mkdir(parents=True, exist_ok=True)
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = PosixPath('[PYTEST_TMP]/pytest-24/test_bootstrap_wraps_destinati0/not-a-directory')
mode = 511, parents = True, exist_ok = True

    def mkdir(self, mode=0o777, parents=False, exist_ok=False):
        """
        Create a new directory at this given path.
        """
        try:
>           os.mkdir(self, mode)
E           FileExistsError: [Errno 17] File exists: '[PYTEST_TMP]/pytest-24/test_bootstrap_wraps_destinati0/not-a-directory'

../../../.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/lib/python3.12/pathlib.py:1311: FileExistsError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_bootstrap_wraps_destination_parent_creation_error
1 failed in 0.23s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_7395a82e2c3d", "created_at": "2026-07-18T02:02:19+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_wraps_destination_parent_creation_error", "-q"], "exit_code": 0, "duration_s": 0.628}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_wraps_destination_parent_creation_error -q
````

exit 0 · 0.6s


````output
.                                                                        [100%]
1 passed in 0.31s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_d1ee22d77233", "created_at": "2026-07-18T02:02:29+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "-q"], "exit_code": 0, "duration_s": 4.085}
-->
````bash
$ uv run pytest -q
````

exit 0 · 4.1s


````output
.....................                                                    [100%]
21 passed in 3.91s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_2fe26acc0944", "created_at": "2026-07-18T02:02:58+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_cli_returns_clean_nonzero_error_for_uncreatable_destination", "-q"], "exit_code": 0, "duration_s": 0.672}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_cli_returns_clean_nonzero_error_for_uncreatable_destination -q
````

exit 0 · 0.7s


````output
.                                                                        [100%]
1 passed in 0.30s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_67233a288952", "created_at": "2026-07-18T02:03:02+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "-q"], "exit_code": 0, "duration_s": 3.491}
-->
````bash
$ uv run pytest -q
````

exit 0 · 3.5s


````output
......................                                                   [100%]
22 passed in 3.34s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_3fb4bd049dbe", "created_at": "2026-07-18T02:19:06+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "-q"], "exit_code": 0, "duration_s": 3.706}
-->
````bash
$ uv run pytest -q
````

exit 0 · 3.7s


````output
......................                                                   [100%]
22 passed in 3.33s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_d01835699934", "created_at": "2026-07-18T02:27:52+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository", "-q"], "exit_code": 1, "duration_s": 0.633}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository -q
````

exit 1 · 0.6s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
_____ test_bootstrap_refuses_nested_directory_inside_enclosing_repository ______

tmp_path = PosixPath('[PYTEST_TMP]/pytest-34/test_bootstrap_refuses_nested_0')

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
>           bootstrap_upstream(manifest, destination)

tests/test_upstream.py:263: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
src/kepler_newton_repro/upstream.py:212: in bootstrap_upstream
    return verify_upstream(manifest, destination)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

manifest = UpstreamManifest(repository_url='file://[PYTEST_TMP]/pyte...ackedFile(path='source.py', size_bytes=16, sha256='f7e4bd11f0e4cb37247277c1ac87b3bd20aff2e4c8801640ece654579a2d1ebd')))
destination = PosixPath('[PYTEST_TMP]/pytest-34/test_bootstrap_refuses_nested_0/enclosing/nested-destination')

    def verify_upstream(
        manifest: UpstreamManifest, destination: Path
    ) -> VerificationReport:
        """Verify repository state and file bytes against *manifest*."""
        head = _run_git(
            destination, "rev-parse", "HEAD", error_type=VerificationError
        ).decode("ascii").strip()
        if head != manifest.commit:
            raise VerificationError(
                f"HEAD mismatch at {destination}: expected {manifest.commit}, found {head}"
            )
    
        symbolic_head = subprocess.run(
            ["git", "symbolic-ref", "--quiet", "HEAD"],
            cwd=destination,
            capture_output=True,
            check=False,
        )
        if symbolic_head.returncode == 0:
            branch = symbolic_head.stdout.decode("utf-8", errors="replace").strip()
            raise VerificationError(f"HEAD is not detached at {destination}: {branch}")
        if symbolic_head.returncode != 1:
            detail = symbolic_head.stderr.decode("utf-8", errors="replace").strip()
            raise VerificationError(f"cannot inspect HEAD at {destination}: {detail}")
    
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
>           raise VerificationError(
                f"tracked-file set mismatch at {destination}: missing={missing!r}, extra={extra!r}"
            )
E           kepler_newton_repro.upstream.VerificationError: tracked-file set mismatch at [PYTEST_TMP]/pytest-34/test_bootstrap_refuses_nested_0/enclosing/nested-destination: missing=['data/values.txt', 'source.py'], extra=[]

src/kepler_newton_repro/upstream.py:267: VerificationError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository
1 failed in 0.44s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_ec779804cb7f", "created_at": "2026-07-18T02:28:36+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository", "-q"], "exit_code": 0, "duration_s": 0.485}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository -q
````

exit 0 · 0.5s


````output
.                                                                        [100%]
1 passed in 0.31s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_7d160132d434", "created_at": "2026-07-18T02:29:22+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand", "-q"], "exit_code": 1, "duration_s": 0.41}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand -q
````

exit 1 · 0.4s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
________ test_bootstrap_treats_dash_prefixed_repository_url_as_operand _________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-36/test_bootstrap_treats_dash_pre0')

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
>       assert f"repository '{dash_url}' does not exist" in str(caught.value)
E       assert "repository '-u/definitely-not-an-upload-pack' does not exist" in "git clone --quiet --no-checkout -u/definitely-not-an-upload-pack [PYTEST_TMP]/pytest-36/test_bootstrap_treats_dash_pre0/checkout' does not exist"
E        +  where "git clone --quiet --no-checkout -u/definitely-not-an-upload-pack [PYTEST_TMP]/pytest-36/test_bootstrap_treats_dash_pre0/checkout' does not exist" = str(CheckoutError("git clone --quiet --no-checkout -u/definitely-not-an-upload-pack [PYTEST_TMP]/pytest-36/test_bootstrap_treats_dash_pre0/checkout' does not exist"))
E        +    where CheckoutError("git clone --quiet --no-checkout -u/definitely-not-an-upload-pack [PYTEST_TMP]/pytest-36/test_bootstrap_treats_dash_pre0/checkout' does not exist") = <ExceptionInfo CheckoutError("git clone --quiet --no-checkout -u/definitely-not-an-upload-pack [PYTEST_TMP]/pytest-36/test_bootstrap_treats_dash_pre0/checkout' does not exist") tblen=3>.value

tests/test_upstream.py:232: AssertionError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand
1 failed in 0.24s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_876ff6a1ae61", "created_at": "2026-07-18T02:29:42+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand", "-q"], "exit_code": 0, "duration_s": 0.322}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand -q
````

exit 0 · 0.3s


````output
.                                                                        [100%]
1 passed in 0.15s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_5b108445c7b3", "created_at": "2026-07-18T02:30:34+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout", "-q"], "exit_code": 1, "duration_s": 0.444}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout -q
````

exit 1 · 0.4s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
________ test_bootstrap_does_not_overwrite_ignored_file_during_checkout ________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-38/test_bootstrap_does_not_overwr0')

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
>       ignored_file.write_text("local ignored bytes\n", encoding="utf-8")

tests/test_upstream.py:321: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
../../../.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/lib/python3.12/pathlib.py:1047: in write_text
    with self.open(mode='w', encoding=encoding, errors=errors, newline=newline) as f:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = PosixPath('[PYTEST_TMP]/pytest-38/test_bootstrap_does_not_overwr0/checkout/data/values.txt')
mode = 'w', buffering = -1, encoding = 'utf-8', errors = None, newline = None

    def open(self, mode='r', buffering=-1, encoding=None,
             errors=None, newline=None):
        """
        Open the file pointed to by this path and return a file object, as
        the built-in open() function does.
        """
        if "b" not in mode:
            encoding = io.text_encoding(encoding)
>       return io.open(self, mode, buffering, encoding, errors, newline)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       FileNotFoundError: [Errno 2] No such file or directory: '[PYTEST_TMP]/pytest-38/test_bootstrap_does_not_overwr0/checkout/data/values.txt'

../../../.local/share/uv/python/cpython-3.12.13-macos-aarch64-none/lib/python3.12/pathlib.py:1013: FileNotFoundError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout
1 failed in 0.28s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_2936a52f0854", "created_at": "2026-07-18T02:30:50+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout", "-q"], "exit_code": 1, "duration_s": 0.543}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout -q
````

exit 1 · 0.5s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
________ test_bootstrap_does_not_overwrite_ignored_file_during_checkout ________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-39/test_bootstrap_does_not_overwr0')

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
    
>       with pytest.raises(CheckoutError, match="checkout.*failed"):
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       Failed: DID NOT RAISE CheckoutError

tests/test_upstream.py:325: Failed
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout
1 failed in 0.38s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_da7b9ae4c63c", "created_at": "2026-07-18T02:31:44+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout", "-q"], "exit_code": 0, "duration_s": 0.497}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout -q
````

exit 0 · 0.5s


````output
.                                                                        [100%]
1 passed in 0.33s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_01785f119e3c", "created_at": "2026-07-18T02:32:53+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout", "-q"], "exit_code": 1, "duration_s": 0.418}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout -q
````

exit 1 · 0.4s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
___________ test_bootstrap_rejects_tracked_symlink_outside_checkout ____________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-41/test_bootstrap_rejects_tracked0')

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
    
>       with pytest.raises(VerificationError, match="tracked symlink is not allowed"):
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
E       Failed: DID NOT RAISE VerificationError

tests/test_upstream.py:434: Failed
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout
1 failed in 0.24s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_9523480b2972", "created_at": "2026-07-18T02:33:50+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout", "-q"], "exit_code": 0, "duration_s": 0.375}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout -q
````

exit 0 · 0.4s


````output
.                                                                        [100%]
1 passed in 0.21s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_040deb005e1e", "created_at": "2026-07-18T02:34:38+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error", "-q"], "exit_code": 1, "duration_s": 0.475}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error -q
````

exit 1 · 0.5s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
________________ test_verify_wraps_symbolic_ref_execution_error ________________

tmp_path = PosixPath('[PYTEST_TMP]/pytest-43/test_verify_wraps_symbolic_ref0')
monkeypatch = <_pytest.monkeypatch.MonkeyPatch object at 0x1055942c0>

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
>           verify_upstream(manifest, destination)

tests/test_upstream.py:376: 
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
src/kepler_newton_repro/upstream.py:298: in verify_upstream
    symbolic_head = subprocess.run(
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

command = ['git', 'symbolic-ref', '--quiet', 'HEAD'], args = ()
kwargs = {'cwd': PosixPath('[PYTEST_TMP]/pytest-43/test_verify_wraps_symbolic_ref0/checkout'), 'capture_output': True, 'check': False}

    def fail_symbolic_ref(command: list[str], *args: Any, **kwargs: Any) -> Any:
        if command[:3] == ["git", "symbolic-ref", "--quiet"]:
>           raise OSError("git vanished")
E           OSError: git vanished

tests/test_upstream.py:370: OSError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error
1 failed in 0.30s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_0cd0cd726f12", "created_at": "2026-07-18T02:34:59+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error", "-q"], "exit_code": 0, "duration_s": 0.512}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error -q
````

exit 0 · 0.5s


````output
.                                                                        [100%]
1 passed in 0.30s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_356f652cb293", "created_at": "2026-07-18T02:35:11+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository", "tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand", "tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout", "tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout", "tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error", "-q"], "exit_code": 0, "duration_s": 1.399}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error -q
````

exit 0 · 1.4s


````output
.....                                                                    [100%]
5 passed in 1.22s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_013154842692", "created_at": "2026-07-18T02:35:15+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "-q"], "exit_code": 0, "duration_s": 4.223}
-->
````bash
$ uv run pytest -q
````

exit 0 · 4.2s


````output
...........................                                              [100%]
27 passed in 4.09s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_2f2692cdd198", "created_at": "2026-07-18T02:35:52+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "--with", "pytest-cov", "pytest", "-q", "--cov=kepler_newton_repro.upstream", "--cov-report=term-missing"], "exit_code": 0, "duration_s": 5.466}
-->
````bash
$ uv run --with pytest-cov pytest -q --cov=kepler_newton_repro.upstream --cov-report=term-missing
````

exit 0 · 5.5s


````output
...........................                                              [100%]
================================ tests coverage ================================
______________ coverage: platform darwin, python 3.12.13-final-0 _______________

Name                                  Stmts   Miss  Cover   Missing
-------------------------------------------------------------------
src/kepler_newton_repro/upstream.py     198     28    86%   67-68, 71, 74, 94, 98, 108, 147, 169-170, 181-182, 188, 208, 212-215, 294, 328-329, 372-373, 376, 402-403, 418-419
-------------------------------------------------------------------
TOTAL                                   198     28    86%
27 passed in 4.45s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_ffe49fbad9ea", "created_at": "2026-07-18T10:08:52+00:00", "title": "Run: uv (exit 1)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_clones_nested_relative_destination_once", "-q"], "exit_code": 1, "duration_s": 0.714}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_clones_nested_relative_destination_once -q
````

exit 1 · 0.7s


````output
F                                                                        [100%]
=================================== FAILURES ===================================
____________ test_bootstrap_clones_nested_relative_destination_once ____________

manifest = UpstreamManifest(repository_url='file://[PYTEST_TMP]/pyte...ackedFile(path='source.py', size_bytes=16, sha256='f7e4bd11f0e4cb37247277c1ac87b3bd20aff2e4c8801640ece654579a2d1ebd')))
destination = PosixPath('nested/checkout')

    def _ensure_commit_available(
        manifest: UpstreamManifest, destination: Path
    ) -> None:
        try:
>           present = subprocess.run(
                ["git", "cat-file", "-e", f"{manifest.commit}^{{commit}}"],
                cwd=destination,
                capture_output=True,
                check=False,
            )

[PROJECT_ROOT]/src/kepler_newton_repro/upstream.py:366:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
[UV_PYTHON]/lib/python3.12/subprocess.py:548: in run
    with Popen(*popenargs, **kwargs) as process:
         ^^^^^^^^^^^^^^^^^^^^^^^^^^^
[UV_PYTHON]/lib/python3.12/subprocess.py:1026: in __init__
    self._execute_child(args, executable, preexec_fn, close_fds,
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

self = <Popen: returncode: 255 args: ['git', 'cat-file', '-e', 'da245eea356d2336b0c...>
args = ['git', 'cat-file', '-e', 'da245eea356d2336b0c6eb52ed26de80333c7d42^{commit}']
executable = b'git', preexec_fn = None, close_fds = True, pass_fds = ()
cwd = PosixPath('nested/checkout'), env = None, startupinfo = None
creationflags = 0, shell = False, p2cread = -1, p2cwrite = -1, c2pread = 11
c2pwrite = 12, errread = 13, errwrite = 14, restore_signals = True, gid = None
gids = None, uid = None, umask = -1, start_new_session = False
process_group = -1

    def _execute_child(self, args, executable, preexec_fn, close_fds,
                       pass_fds, cwd, env,
                       startupinfo, creationflags, shell,
                       p2cread, p2cwrite,
                       c2pread, c2pwrite,
                       errread, errwrite,
                       restore_signals,
                       gid, gids, uid, umask,
                       start_new_session, process_group):
        """Execute program (POSIX version)"""
    
        if isinstance(args, (str, bytes)):
            args = [args]
        elif isinstance(args, os.PathLike):
            if shell:
                raise TypeError('path-like args is not allowed when '
                                'shell is true')
            args = [args]
        else:
            args = list(args)
    
        if shell:
            # On Android the default shell is at '/system/bin/sh'.
            unix_shell = ('/system/bin/sh' if
                      hasattr(sys, 'getandroidapilevel') else '/bin/sh')
            args = [unix_shell, "-c"] + args
            if executable:
                args[0] = executable
    
        if executable is None:
            executable = args[0]
    
        sys.audit("subprocess.Popen", executable, args, cwd, env)
    
        if (_USE_POSIX_SPAWN
                and os.path.dirname(executable)
                and preexec_fn is None
                and not close_fds
                and not pass_fds
                and cwd is None
                and (p2cread == -1 or p2cread > 2)
                and (c2pwrite == -1 or c2pwrite > 2)
                and (errwrite == -1 or errwrite > 2)
                and not start_new_session
                and process_group == -1
                and gid is None
                and gids is None
                and uid is None
                and umask < 0):
            self._posix_spawn(args, executable, env, restore_signals,
                              p2cread, p2cwrite,
                              c2pread, c2pwrite,
                              errread, errwrite)
            return
    
        orig_executable = executable
    
        # For transferring possible exec failure from child to parent.
        # Data format: "exception name:hex errno:description"
        # Pickle is not used; it is complex and involves memory allocation.
        errpipe_read, errpipe_write = os.pipe()
        # errpipe_write must not be in the standard io 0, 1, or 2 fd range.
        low_fds_to_close = []
        while errpipe_write < 3:
            low_fds_to_close.append(errpipe_write)
            errpipe_write = os.dup(errpipe_write)
        for low_fd in low_fds_to_close:
            os.close(low_fd)
        try:
            try:
                # We must avoid complex work that could involve
                # malloc or free in the child process to avoid
                # potential deadlocks, thus we do all this here.
                # and pass it to fork_exec()
    
                if env is not None:
                    env_list = []
                    for k, v in env.items():
                        k = os.fsencode(k)
                        if b'=' in k:
                            raise ValueError("illegal environment variable name")
                        env_list.append(k + b'=' + os.fsencode(v))
                else:
                    env_list = None  # Use execv instead of execve.
                executable = os.fsencode(executable)
                if os.path.dirname(executable):
                    executable_list = (executable,)
                else:
                    # This matches the behavior of os._execvpe().
                    executable_list = tuple(
                        os.path.join(os.fsencode(dir), executable)
                        for dir in os.get_exec_path(env))
                fds_to_keep = set(pass_fds)
                fds_to_keep.add(errpipe_write)
                self.pid = _fork_exec(
                        args, executable_list,
                        close_fds, tuple(sorted(map(int, fds_to_keep))),
                        cwd, env_list,
                        p2cread, p2cwrite, c2pread, c2pwrite,
                        errread, errwrite,
                        errpipe_read, errpipe_write,
                        restore_signals, start_new_session,
                        process_group, gid, gids, uid, umask,
                        preexec_fn, _USE_VFORK)
                self._child_created = True
            finally:
                # be sure the FD is closed no matter what
                os.close(errpipe_write)
    
            self._close_pipe_fds(p2cread, p2cwrite,
                                 c2pread, c2pwrite,
                                 errread, errwrite)
    
            # Wait for exec to fail or succeed; possibly raising an
            # exception (limited in size)
            errpipe_data = bytearray()
            while True:
                part = os.read(errpipe_read, 50000)
                errpipe_data += part
                if not part or len(errpipe_data) > 50000:
                    break
        finally:
            # be sure the FD is closed no matter what
            os.close(errpipe_read)
    
        if errpipe_data:
            try:
                pid, sts = os.waitpid(self.pid, 0)
                if pid == self.pid:
                    self._handle_exitstatus(sts)
                else:
                    self.returncode = sys.maxsize
            except ChildProcessError:
                pass
    
            try:
                exception_name, hex_errno, err_msg = (
                        errpipe_data.split(b':', 2))
                # The encoding here should match the encoding
                # written in by the subprocess implementations
                # like _posixsubprocess
                err_msg = err_msg.decode()
            except ValueError:
                exception_name = b'SubprocessError'
                hex_errno = b'0'
                err_msg = 'Bad exception data from child: {!r}'.format(
                              bytes(errpipe_data))
            child_exception_type = getattr(
                    builtins, exception_name.decode('ascii'),
                    SubprocessError)
            if issubclass(child_exception_type, OSError) and hex_errno:
                errno_num = int(hex_errno, 16)
                if err_msg == "noexec:chdir":
                    err_msg = ""
                    # The error must be from chdir(cwd).
                    err_filename = cwd
                elif err_msg == "noexec":
                    err_msg = ""
                    err_filename = None
                else:
                    err_filename = orig_executable
                if errno_num != 0:
                    err_msg = os.strerror(errno_num)
                if err_filename is not None:
>                   raise child_exception_type(errno_num, err_msg, err_filename)
E                   FileNotFoundError: [Errno 2] No such file or directory: PosixPath('nested/checkout')

[UV_PYTHON]/lib/python3.12/subprocess.py:1955: FileNotFoundError

The above exception was the direct cause of the following exception:

tmp_path = PosixPath('[PYTEST_TMP]/pytest-49/test_bootstrap_clones_nested_r0')
monkeypatch = <_pytest.monkeypatch.MonkeyPatch object at 0x105733290>

    def test_bootstrap_clones_nested_relative_destination_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _make_fake_upstream(tmp_path)
        monkeypatch.chdir(tmp_path)
        destination = Path("nested/checkout")
    
>       report = bootstrap_upstream(load_manifest(fake.manifest_path), destination)
                 ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

[PROJECT_ROOT]/tests/test_upstream.py:227:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 
[PROJECT_ROOT]/src/kepler_newton_repro/upstream.py:242: in bootstrap_upstream
    _ensure_commit_available(manifest, destination)
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ 

manifest = UpstreamManifest(repository_url='file://[PYTEST_TMP]/pyte...ackedFile(path='source.py', size_bytes=16, sha256='f7e4bd11f0e4cb37247277c1ac87b3bd20aff2e4c8801640ece654579a2d1ebd')))
destination = PosixPath('nested/checkout')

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
>           raise CheckoutError(f"cannot execute git in {destination}: {exc}") from exc
E           kepler_newton_repro.upstream.CheckoutError: cannot execute git in nested/checkout: [Errno 2] No such file or directory: PosixPath('nested/checkout')

[PROJECT_ROOT]/src/kepler_newton_repro/upstream.py:373: CheckoutError
=========================== short test summary info ============================
FAILED tests/test_upstream.py::test_bootstrap_clones_nested_relative_destination_once
1 failed in 0.39s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_15922cb7eccb", "created_at": "2026-07-18T10:09:16+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_clones_nested_relative_destination_once", "-q"], "exit_code": 0, "duration_s": 0.582}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_clones_nested_relative_destination_once -q
````

exit 0 · 0.6s


````output
.                                                                        [100%]
1 passed in 0.40s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_0c79e18249f9", "created_at": "2026-07-18T10:09:29+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "tests/test_upstream.py::test_bootstrap_clones_nested_relative_destination_once", "tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository", "tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand", "tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout", "tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout", "tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error", "-q"], "exit_code": 0, "duration_s": 1.599}
-->
````bash
$ uv run pytest tests/test_upstream.py::test_bootstrap_clones_nested_relative_destination_once tests/test_upstream.py::test_bootstrap_refuses_nested_directory_inside_enclosing_repository tests/test_upstream.py::test_bootstrap_treats_dash_prefixed_repository_url_as_operand tests/test_upstream.py::test_bootstrap_does_not_overwrite_ignored_file_during_checkout tests/test_upstream.py::test_bootstrap_rejects_tracked_symlink_outside_checkout tests/test_upstream.py::test_verify_wraps_symbolic_ref_execution_error -q
````

exit 0 · 1.6s


````output
......                                                                   [100%]
6 passed in 1.42s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_635b6db1ed3a", "created_at": "2026-07-18T10:09:33+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "pytest", "-q"], "exit_code": 0, "duration_s": 4.303}
-->
````bash
$ uv run pytest -q
````

exit 0 · 4.3s


````output
............................                                             [100%]
28 passed in 4.18s

````


---
<!-- trackio-cell
{"type": "code", "id": "cell_250feb848228", "created_at": "2026-07-18T10:09:53+00:00", "title": "Run: uv (exit 0)", "command": ["uv", "run", "--with", "pytest-cov", "pytest", "-q", "--cov=kepler_newton_repro.upstream", "--cov-report=term-missing"], "exit_code": 0, "duration_s": 5.613}
-->
````bash
$ uv run --with pytest-cov pytest -q --cov=kepler_newton_repro.upstream --cov-report=term-missing
````

exit 0 · 5.6s


````output
............................                                             [100%]
================================ tests coverage ================================
______________ coverage: platform darwin, python 3.12.13-final-0 _______________

Name                                  Stmts   Miss  Cover   Missing
-------------------------------------------------------------------
src/kepler_newton_repro/upstream.py     198     28    86%   67-68, 71, 74, 94, 98, 108, 147, 169-170, 181-182, 188, 208, 212-215, 294, 328-329, 372-373, 376, 402-403, 418-419
-------------------------------------------------------------------
TOTAL                                   198     28    86%
28 passed in 4.34s

````
