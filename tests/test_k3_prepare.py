from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import kepler_newton_repro.k3_prepare as k3_prepare_module
from kepler_newton_repro.k3_contract import CANONICAL_CONFIG_SHA256
from kepler_newton_repro.k3_dataset import (
    K3DatasetError,
    K3DatasetExpectations,
    load_k3_dataset,
)
from kepler_newton_repro.k3_prepare import K3PreparationError, prepare_k3_dataset
from kepler_newton_repro.k3_source import (
    CANONICAL_UPSTREAM_MANIFEST_SHA256,
    PINNED_GENERATOR_SHA256,
    PINNED_UPSTREAM_COMMIT,
)

PROJECT_ROOT = Path(__file__).parents[1]
MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"


def test_real_tiny_preparation_publishes_verified_transaction(
    tmp_path: Path,
) -> None:
    output_root = tmp_path / "prepared-k3"

    result = prepare_k3_dataset(
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
        output_root=output_root,
        num_trajectories=2,
        chunk_size=1,
    )

    assert result.output_root == output_root
    assert result.dataset_dir == output_root / "data_cv"
    assert result.manifest_path == output_root / "dataset_manifest.json"
    assert result.preparation_path == output_root / "preparation.json"
    assert output_root.is_dir()
    assert not list(tmp_path.glob(".prepared-k3.partial-*"))

    manifest_data = json.loads(result.manifest_path.read_bytes())
    preparation = json.loads(result.preparation_path.read_bytes())
    assert manifest_data["aggregate_sha256"] == result.dataset_aggregate_sha256
    assert preparation == {
        "dataset": {
            "aggregate_sha256": result.dataset_aggregate_sha256,
            "file_count": 7,
            "relative_path": "data_cv",
            "total_size_bytes": result.total_size_bytes,
        },
        "generator": {
            "chunk_size": 1,
            "dt": 0.2,
            "num_chunks": 2,
            "num_points_per_trajectory": 100,
            "num_trajectories": 2,
            "seed": 1,
        },
        "mode": "smoke",
        "schema_version": 1,
        "source": {
            "entrypoint": "generate_kepler_cv.py",
            "generator_sha256": PINNED_GENERATOR_SHA256,
            "k3_config_sha256": CANONICAL_CONFIG_SHA256,
            "manifest_sha256": CANONICAL_UPSTREAM_MANIFEST_SHA256,
            "upstream_commit": PINNED_UPSTREAM_COMMIT,
        },
    }
    loaded = load_k3_dataset(
        result.dataset_dir,
        expectations=K3DatasetExpectations(
            num_trajectories=2,
            chunk_size=1,
            num_points_per_trajectory=100,
            dt=0.2,
            seed=1,
        ),
        expected_aggregate_sha256=result.dataset_aggregate_sha256,
    )
    assert loaded.trajectories.shape == (2, 100, 2)


def test_refuses_existing_output_before_source_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "existing"
    output_root.mkdir()
    authenticated = False

    def forbidden_authentication(*args: object, **kwargs: object) -> object:
        nonlocal authenticated
        authenticated = True
        raise AssertionError("existing output reached source authentication")

    monkeypatch.setattr(
        k3_prepare_module,
        "load_verified_k3_generator",
        forbidden_authentication,
    )
    with pytest.raises(K3PreparationError, match="already exists"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )
    assert authenticated is False


def test_requires_preexisting_output_parent_before_source_authentication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "missing" / "nested" / "prepared"
    authenticated = False

    def forbidden_authentication(*args: object, **kwargs: object) -> object:
        nonlocal authenticated
        authenticated = True
        raise AssertionError("missing parent reached source authentication")

    monkeypatch.setattr(
        k3_prepare_module,
        "load_verified_k3_generator",
        forbidden_authentication,
    )
    with pytest.raises(K3PreparationError, match="parent must already exist"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )

    assert authenticated is False
    assert (tmp_path / "missing").exists() is False


@pytest.mark.parametrize(
    ("platform", "symbol"),
    (("darwin", "renameatx_np"), ("linux", "renameat2")),
)
def test_missing_atomic_rename_capability_fails_before_source_authentication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    symbol: str,
) -> None:
    authenticated = False

    def forbidden_authentication(*args: object, **kwargs: object) -> object:
        nonlocal authenticated
        authenticated = True
        raise AssertionError("missing rename capability reached source authentication")

    monkeypatch.setattr(k3_prepare_module.sys, "platform", platform)
    monkeypatch.setattr(
        k3_prepare_module.ctypes, "CDLL", lambda *args, **kwargs: object()
    )
    monkeypatch.setattr(
        k3_prepare_module,
        "load_verified_k3_generator",
        forbidden_authentication,
    )
    with pytest.raises(K3PreparationError, match=rf"{symbol}.*unavailable"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=tmp_path / "prepared",
            num_trajectories=2,
            chunk_size=1,
        )
    assert authenticated is False


def test_late_empty_destination_wins_publish_race_without_being_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "late-winner"
    original_rename = k3_prepare_module._rename_exclusive

    def create_destination_then_rename(*args: object) -> None:
        if len(args) == 2:
            destination = Path(args[1])  # type: ignore[arg-type]
            destination.mkdir()
        else:
            parent_fd, _, destination_name = args
            assert isinstance(parent_fd, int)
            os.mkdir(str(destination_name), dir_fd=parent_fd)
        original_rename(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(
        k3_prepare_module,
        "_rename_exclusive",
        create_destination_then_rename,
    )

    with pytest.raises(K3PreparationError, match="partial preserved"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )

    assert output_root.is_dir()
    assert list(output_root.iterdir()) == []
    partials = list(tmp_path.glob(".late-winner.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / "data_cv" / "metadata.pt").is_file()


def test_parent_symlink_retarget_cannot_redirect_verified_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_a = tmp_path / "parent-a"
    parent_b = tmp_path / "parent-b"
    parent_a.mkdir()
    parent_b.mkdir()
    mutable_parent = tmp_path / "mutable-parent"
    mutable_parent.symlink_to(parent_a, target_is_directory=True)
    output_root = mutable_parent / "prepared"
    original_rename = k3_prepare_module._rename_exclusive
    attacker_partial: Path | None = None

    def retarget_parent_then_rename(*args: object) -> None:
        nonlocal attacker_partial
        source_name = Path(str(args[-2])).name
        mutable_parent.unlink()
        mutable_parent.symlink_to(parent_b, target_is_directory=True)
        attacker_partial = parent_b / source_name
        attacker_partial.mkdir()
        (attacker_partial / "attacker-marker.txt").write_text(
            "forged", encoding="utf-8"
        )
        original_rename(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(
        k3_prepare_module,
        "_rename_exclusive",
        retarget_parent_then_rename,
    )
    result = prepare_k3_dataset(
        upstream_root=UPSTREAM,
        manifest_path=MANIFEST,
        output_root=output_root,
        num_trajectories=2,
        chunk_size=1,
    )

    assert result.output_root == parent_a / "prepared"
    assert result.manifest_path.is_file()
    assert not (result.output_root / "attacker-marker.txt").exists()
    assert attacker_partial is not None
    assert (attacker_partial / "attacker-marker.txt").read_text() == "forged"


def test_canonical_parent_replacement_cannot_split_verification_from_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    canonical_parent = tmp_path / "canonical-parent"
    displaced_parent = tmp_path / "displaced-parent"
    canonical_parent.mkdir()
    output_root = canonical_parent / "prepared"
    original_new_partial = k3_prepare_module._new_partial_root
    partial_name: str | None = None

    def replace_parent_after_partial_creation(*args: object) -> object:
        nonlocal partial_name
        result = original_new_partial(*args)  # type: ignore[arg-type]
        assert isinstance(result, tuple)
        partial_name = str(result[0])
        canonical_parent.rename(displaced_parent)
        canonical_parent.mkdir()
        attacker_partial = canonical_parent / partial_name
        attacker_partial.mkdir()
        (attacker_partial / "attacker-marker.txt").write_text(
            "forged", encoding="utf-8"
        )
        return result

    monkeypatch.setattr(
        k3_prepare_module,
        "_new_partial_root",
        replace_parent_after_partial_creation,
    )
    with pytest.raises(K3PreparationError, match="output parent identity changed"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )

    assert partial_name is not None
    authentic_partial = displaced_parent / partial_name
    attacker_partial = canonical_parent / partial_name
    assert (authentic_partial / "data_cv" / "metadata.pt").is_file()
    assert not (authentic_partial / "attacker-marker.txt").exists()
    assert (attacker_partial / "attacker-marker.txt").read_text() == "forged"
    assert not (canonical_parent / "prepared").exists()
    assert not (displaced_parent / "prepared").exists()


def test_post_publish_parent_fsync_failure_rolls_back_to_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "fsync-rollback"
    original_fsync = k3_prepare_module._fsync_output_parent
    parent_fsync_calls = 0

    def fail_second_parent_fsync(parent_fd: int) -> None:
        nonlocal parent_fsync_calls
        parent_fsync_calls += 1
        if parent_fsync_calls == 2:
            raise K3PreparationError("injected post-publish fsync failure")
        original_fsync(parent_fd)

    monkeypatch.setattr(
        k3_prepare_module,
        "_fsync_output_parent",
        fail_second_parent_fsync,
    )

    with pytest.raises(K3PreparationError, match="rolled back"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )

    assert parent_fsync_calls == 3
    assert output_root.exists() is False
    partials = list(tmp_path.glob(".fsync-rollback.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / "data_cv" / "metadata.pt").is_file()


def test_rollback_parent_fsync_failure_reports_durability_uncertainty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "rollback-fsync-failure"
    original_fsync = k3_prepare_module._fsync_output_parent
    parent_fsync_calls = 0

    def fail_post_publish_and_rollback_fsync(parent_fd: int) -> None:
        nonlocal parent_fsync_calls
        parent_fsync_calls += 1
        if parent_fsync_calls >= 2:
            raise K3PreparationError(f"injected fsync failure {parent_fsync_calls}")
        original_fsync(parent_fd)

    monkeypatch.setattr(
        k3_prepare_module,
        "_fsync_output_parent",
        fail_post_publish_and_rollback_fsync,
    )
    with pytest.raises(K3PreparationError, match="rollback fsync also failed"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )

    assert parent_fsync_calls == 3
    assert output_root.exists() is False
    partials = list(tmp_path.glob(".rollback-fsync-failure.partial-*"))
    assert len(partials) == 1
    assert (partials[0] / "data_cv" / "metadata.pt").is_file()


def test_generation_failure_preserves_partial_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "failed-k3"

    class FailingGenerator:
        @staticmethod
        def generate_and_save_dataset(
            *, num_trajectories: int, output_dir: str, chunk_size: int
        ) -> None:
            data_dir = Path(output_dir)
            data_dir.mkdir()
            (data_dir / "failure-marker.txt").write_text(
                f"{num_trajectories}:{chunk_size}", encoding="utf-8"
            )
            raise RuntimeError("generator exploded")

    monkeypatch.setattr(
        k3_prepare_module,
        "load_verified_k3_generator",
        lambda *args, **kwargs: SimpleNamespace(
            module=FailingGenerator(),
            commit=PINNED_UPSTREAM_COMMIT,
            manifest_sha256=CANONICAL_UPSTREAM_MANIFEST_SHA256,
            generator_sha256=PINNED_GENERATOR_SHA256,
        ),
    )

    with pytest.raises(K3PreparationError, match="partial preserved"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )

    partials = list(tmp_path.glob(".failed-k3.partial-*"))
    assert output_root.exists() is False
    assert len(partials) == 1
    assert (partials[0] / "data_cv" / "failure-marker.txt").read_text() == "2:1"


def test_semantic_failure_never_publishes_and_preserves_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output_root = tmp_path / "semantic-failure"

    def reject_semantics(*args: object, **kwargs: object) -> object:
        raise K3DatasetError("semantic rejection")

    monkeypatch.setattr(k3_prepare_module, "load_k3_dataset", reject_semantics)
    with pytest.raises(K3PreparationError, match="partial preserved"):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=output_root,
            num_trajectories=2,
            chunk_size=1,
        )

    partials = list(tmp_path.glob(".semantic-failure.partial-*"))
    assert output_root.exists() is False
    assert len(partials) == 1
    assert (partials[0] / "data_cv" / "metadata.pt").is_file()
    assert not (partials[0] / "dataset_manifest.json").exists()


def test_prepare_cli_preserves_manifest_symlink_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location(
        "_kepler_newton_prepare_k3_data_script",
        PROJECT_ROOT / "scripts" / "prepare_k3_data.py",
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.DEFAULT_OUTPUT_ROOT.parent.is_dir()
    manifest_symlink = tmp_path / "upstream.json"
    manifest_symlink.symlink_to(MANIFEST)
    output_root = tmp_path / "prepared"
    observed: dict[str, object] = {}

    def capture(**kwargs: object) -> object:
        observed.update(kwargs)
        return SimpleNamespace(
            output_root=output_root,
            dataset_dir=output_root / "data_cv",
            manifest_path=output_root / "dataset_manifest.json",
            preparation_path=output_root / "preparation.json",
            dataset_aggregate_sha256="a" * 64,
            total_size_bytes=123,
        )

    monkeypatch.setattr(script, "prepare_k3_dataset", capture)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_k3_data.py",
            "--manifest",
            str(manifest_symlink),
            "--output-root",
            str(output_root),
            "--num-trajectories",
            "2",
            "--chunk-size",
            "1",
        ],
    )

    assert script.main() == 0
    supplied_manifest = observed["manifest_path"]
    assert isinstance(supplied_manifest, Path)
    assert supplied_manifest == manifest_symlink.absolute()
    assert supplied_manifest.is_symlink()
    assert observed["num_trajectories"] == 2
    assert observed["chunk_size"] == 1
    assert json.loads(capsys.readouterr().out)["dataset_aggregate_sha256"] == "a" * 64


@pytest.mark.parametrize(
    ("num_trajectories", "chunk_size"),
    ((True, 1), (2, 1.0), (0, 1), (2, 0)),
)
def test_preparation_rejects_nonexact_or_nonpositive_counts(
    tmp_path: Path,
    num_trajectories: object,
    chunk_size: object,
) -> None:
    with pytest.raises(K3PreparationError):
        prepare_k3_dataset(
            upstream_root=UPSTREAM,
            manifest_path=MANIFEST,
            output_root=tmp_path / "invalid",
            num_trajectories=num_trajectories,
            chunk_size=chunk_size,
        )
