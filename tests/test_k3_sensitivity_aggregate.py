from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import kepler_newton_repro.k3_sensitivity_aggregate as sensitivity_aggregate
from kepler_newton_repro.k3_aggregate import CANONICAL_TARGETS, K3SourceSnapshot
from kepler_newton_repro.k3_sensitivity_aggregate import (
    build_k3_sensitivity_final_report,
    build_k3_sensitivity_stage1_report,
)


def _scores(newtonian: float, keplerian: float) -> tuple[float, ...]:
    values = {target: 0.25 for target in CANONICAL_TARGETS}
    for target in ("F_magnitude", "Fx", "Fy"):
        values[target] = newtonian
    for target in ("a", "b", "LRL_x", "LRL_y"):
        values[target] = keplerian
    return tuple(values[target] for target in CANONICAL_TARGETS)


def _snapshot(
    *,
    source_id: str,
    block_size: int,
    seed: int,
    newtonian: float,
    keplerian: float,
    held_newtonian: float | None = None,
    held_keplerian: float | None = None,
    checkpoint: str,
) -> K3SourceSnapshot:
    paper = _scores(newtonian, keplerian)
    held = _scores(
        newtonian if held_newtonian is None else held_newtonian,
        keplerian if held_keplerian is None else held_keplerian,
    )
    return K3SourceSnapshot(
        output_dir=Path(f"/authenticated/{source_id}"),
        source_id=source_id,
        block_size=block_size,
        summary={"run_kind": "confirmatory" if seed == 1 and source_id.startswith("original") else "sensitivity", "seed": seed},
        artifact_manifest_sha256="a" * 64,
        artifact_sha256={
            "checkpoint.pt": checkpoint,
            "config.json": "b" * 64,
            "diagnostic.png": "c" * 64,
            "evidence.npz": "d" * 64,
            "summary.json": "e" * 64,
        },
        paper_r2_last=paper,
        held_out_r2_last=held,
    )


def _pair(
    prefix: str,
    seed: int,
    *,
    n2: float,
    k2: float,
    n100: float,
    k100: float,
    checkpoint: str,
) -> dict[int, K3SourceSnapshot]:
    return {
        2: _snapshot(
            source_id=f"{prefix}-b2",
            block_size=2,
            seed=seed,
            newtonian=n2,
            keplerian=k2,
            held_newtonian=n2 - 0.1,
            held_keplerian=k2 - 0.1,
            checkpoint=checkpoint,
        ),
        100: _snapshot(
            source_id=f"{prefix}-b100",
            block_size=100,
            seed=seed,
            newtonian=n100,
            keplerian=k100,
            held_newtonian=n100 - 0.1,
            held_keplerian=k100 - 0.1,
            checkpoint=checkpoint,
        ),
    }


def test_parent_snapshot_runs_under_parent_checkout_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extension = tmp_path / "extension"
    parent = tmp_path / "parent"
    output = tmp_path / "k3-b2"
    prepared = tmp_path / "prepared"
    upstream = tmp_path / "upstream"
    python = extension / ".venv" / "bin" / "python"
    script = extension / "scripts" / "snapshot_k3_parent_source.py"
    python.parent.mkdir(parents=True)
    script.parent.mkdir(parents=True)
    python.write_bytes(b"")
    script.write_bytes(b"")
    parent.mkdir()
    output.mkdir()
    prepared.mkdir()
    upstream.mkdir()
    artifact_sha256 = {
        "checkpoint.pt": "1" * 64,
        "config.json": "2" * 64,
        "diagnostic.png": "3" * 64,
        "evidence.npz": "4" * 64,
        "summary.json": "5" * 64,
    }
    report = {
        "mode": "authenticated-parent-snapshot",
        "passed": True,
        "project_commit": "a" * 40,
        "supports_claim_verdict": False,
        "snapshot": {
            "output_dir": str(output.resolve()),
            "source_id": "k3-b2",
            "block_size": 2,
            "summary": {"run_kind": "confirmatory"},
            "artifact_manifest_sha256": "6" * 64,
            "artifact_sha256": artifact_sha256,
            "paper_r2_last": [0.1] * len(CANONICAL_TARGETS),
            "held_out_r2_last": [0.2] * len(CANONICAL_TARGETS),
        },
    }
    observed: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        observed.update(argv=argv, kwargs=kwargs)
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="K3_PARENT_SNAPSHOT=" + json.dumps(report) + "\n",
            stderr="",
        )

    monkeypatch.setattr(sensitivity_aggregate.subprocess, "run", fake_run)

    snapshot = sensitivity_aggregate._load_parent_snapshot_subprocess(
        output,
        block_size=2,
        parent_project_root=parent,
        parent_project_commit="a" * 40,
        extension_project_root=extension,
        prepared_dataset_root=prepared,
        expected_dataset_aggregate_sha256="b" * 64,
        upstream_root=upstream,
    )

    assert snapshot.output_dir == output.resolve()
    assert snapshot.artifact_sha256 == artifact_sha256
    assert snapshot.paper_r2_last == (0.1,) * len(CANONICAL_TARGETS)
    kwargs = observed["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["cwd"] == parent.resolve()
    environment = kwargs["env"]
    assert isinstance(environment, dict)
    assert environment["PYTHONPATH"] == str(parent.resolve() / "src")


def test_authenticated_sensitivity_sources_accept_summary_without_redundant_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _pair(
        "original",
        1,
        n2=0.91,
        k2=0.60,
        n100=0.60,
        k100=0.91,
        checkpoint="1" * 64,
    )
    repeated = _pair(
        "repeat",
        1,
        n2=0.91,
        k2=0.60,
        n100=0.60,
        k100=0.91,
        checkpoint="2" * 64,
    )
    for block_size, snapshot in repeated.items():
        snapshot.summary.pop("seed")
        snapshot.summary["block_size"] = block_size

    contract = SimpleNamespace(
        parent_endpoint_artifact_sha256=tuple(
            (
                block_size,
                tuple(sensitivity_aggregate._artifact_map(snapshot).items()),
            )
            for block_size, snapshot in original.items()
        ),
        parent_project_commit="a" * 40,
        sensitivity_run=lambda *, block_size, seed, device: SimpleNamespace(
            block_size=block_size, seed=seed, device=device
        ),
    )

    def fake_source_loader(output_dir: Path, **kwargs: object) -> K3SourceSnapshot:
        run_config = kwargs["run_config"]
        assert isinstance(run_config, SimpleNamespace)
        assert run_config.seed == 1
        return repeated[run_config.block_size]

    monkeypatch.setattr(
        sensitivity_aggregate, "load_k3_sensitivity_contract", lambda _: contract
    )
    monkeypatch.setattr(
        sensitivity_aggregate,
        "_load_parent_snapshot_subprocess",
        lambda *args, block_size, **kwargs: original[block_size],
    )
    monkeypatch.setattr(
        sensitivity_aggregate, "load_verified_k3_source_snapshot", fake_source_loader
    )
    monkeypatch.setattr(
        sensitivity_aggregate, "_SOURCE_LOADER_AUTHORITY", fake_source_loader
    )
    monkeypatch.setattr(
        sensitivity_aggregate, "_SOURCE_LOADER_CODE", fake_source_loader.__code__
    )

    sources = sensitivity_aggregate.load_authenticated_k3_sensitivity_sources(
        mode="stage1",
        parent_run_root=tmp_path / "parent-runs",
        sensitivity_run_root=tmp_path / "sensitivity-runs",
        parent_project_root=tmp_path / "parent-project",
        extension_project_root=tmp_path / "extension-project",
        prepared_dataset_root=tmp_path / "dataset",
        expected_dataset_aggregate_sha256="d" * 64,
        upstream_root=tmp_path / "upstream",
    )

    assert sources.repeated_seed_one == repeated


def test_stage1_report_contains_frozen_gate_and_non_gate_diagnostics() -> None:
    original = _pair(
        "original", 1, n2=0.91, k2=0.60, n100=0.60, k100=0.91, checkpoint="1" * 64
    )
    repeated = _pair(
        "repeat", 1, n2=0.909, k2=0.601, n100=0.601, k100=0.909, checkpoint="2" * 64
    )

    report = build_k3_sensitivity_stage1_report(original, repeated)

    assert report["stage1_outcome"] == "pass"
    assert report["repeatability"]["passed"] is True
    assert report["additional_seeds_authorized"] is True
    assert report["checkpoint_byte_identity"] == {"2": False, "100": False}
    assert report["held_out_repeatability"]["affects_gate"] is False
    assert report["source_artifact_sha256"]["original"]["2"]["checkpoint.pt"] == "1" * 64


def test_final_report_uses_original_seed_one_not_repeat() -> None:
    original = _pair(
        "original", 1, n2=0.90, k2=0.60, n100=0.60, k100=0.90, checkpoint="1" * 64
    )
    repeated = _pair(
        "repeat", 1, n2=0.899, k2=0.601, n100=0.601, k100=0.899, checkpoint="2" * 64
    )
    supporting = {
        seed: _pair(
            f"seed-{seed}",
            seed,
            n2=0.91,
            k2=0.60,
            n100=0.60,
            k100=0.91,
            checkpoint=f"{seed}" * 64,
        )
        for seed in (2, 3, 4, 5)
    }

    report = build_k3_sensitivity_final_report(original, repeated, supporting)

    assert report["classification"] == "consistent_support"
    assert report["support_count"] == 5
    seed_one = report["seeds"][0]
    assert seed_one["seed"] == 1
    assert seed_one["N2"] == 0.90
    assert seed_one["K100"] == 0.90
    assert report["aggregate_members"] == "original seed 1 plus new seeds 2, 3, 4, 5"
