from __future__ import annotations

import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import sys
from collections.abc import Sequence

from kepler_newton_repro.k3_contract import CANONICAL_BLOCK_SIZES
from kepler_newton_repro.k3_aggregate_verify import K3AggregateVerificationReport

PROJECT_ROOT = Path(__file__).parents[1]
AGGREGATE_SCRIPT = PROJECT_ROOT / "scripts" / "aggregate_k3.py"
VERIFY_SCRIPT = PROJECT_ROOT / "scripts" / "verify_k3_aggregate.py"


def test_aggregate_cli_maps_canonical_run_order_and_emits_receipt(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    namespace = runpy.run_path(str(AGGREGATE_SCRIPT))
    run_dirs = tuple(
        tmp_path / f"run-{block_size}" for block_size in CANONICAL_BLOCK_SIZES
    )
    output_dir = tmp_path / "aggregate"
    prepared = tmp_path / "prepared"
    captured: dict[str, object] = {}

    def fake_execute(**kwargs: object) -> SimpleNamespace:
        captured.update(kwargs)
        summary_path = tmp_path / "summary.json"
        summary_path.write_text(json.dumps({"primary_verdict": "verified"}))
        return SimpleNamespace(
            output_dir=output_dir,
            config_path=tmp_path / "config.json",
            summary_path=summary_path,
            manifest_path=tmp_path / "artifacts.json",
        )

    namespace["main"].__globals__["execute_k3_aggregate"] = fake_execute
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(AGGREGATE_SCRIPT),
            *(str(path) for path in run_dirs),
            "--output-dir",
            str(output_dir),
            "--prepared-dataset-root",
            str(prepared),
            "--dataset-sha256",
            "a" * 64,
        ],
    )

    assert namespace["main"]() == 0
    receipt = json.loads(capsys.readouterr().out)
    assert captured["run_dirs_by_block_size"] == dict(
        zip(CANONICAL_BLOCK_SIZES, run_dirs, strict=True)
    )
    assert captured["output_dir"] == output_dir
    assert captured["prepared_dataset_root"] == prepared
    assert captured["expected_dataset_aggregate_sha256"] == "a" * 64
    assert captured["probe_sample_size"] == 1000
    assert receipt == {
        "manifest": str(tmp_path / "artifacts.json"),
        "output_dir": str(output_dir),
        "summary": str(tmp_path / "summary.json"),
        "verdict": "verified",
    }


def test_verify_cli_authenticates_seven_sources_and_emits_report(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    namespace = runpy.run_path(str(VERIFY_SCRIPT))
    run_dirs = tuple(
        tmp_path / f"run-{block_size}" for block_size in CANONICAL_BLOCK_SIZES
    )
    aggregate_dir = tmp_path / "aggregate"
    prepared = tmp_path / "prepared"
    loaded: list[tuple[Path, int]] = []

    class FakeContract:
        def confirmatory_run(self, *, block_size: int, device: str) -> SimpleNamespace:
            assert device == "cuda"
            return SimpleNamespace(block_size=block_size, device=device)

    def fake_load_snapshot(
        output_dir: Path, *, run_config: SimpleNamespace, **kwargs: object
    ) -> SimpleNamespace:
        assert kwargs["prepared_dataset_root"] == prepared
        assert kwargs["expected_dataset_aggregate_sha256"] == "b" * 64
        assert kwargs["probe_sample_size"] == 1000
        loaded.append((output_dir, run_config.block_size))
        return SimpleNamespace(block_size=run_config.block_size)

    expected_snapshots = tuple(
        SimpleNamespace(block_size=size) for size in CANONICAL_BLOCK_SIZES
    )

    def fake_validate(
        supplied: Sequence[SimpleNamespace], *, project_root: Path
    ) -> tuple[tuple[SimpleNamespace, ...], dict[str, object]]:
        assert (
            tuple(snapshot.block_size for snapshot in supplied) == CANONICAL_BLOCK_SIZES
        )
        assert project_root == PROJECT_ROOT
        return expected_snapshots, {
            "git": {"commit": "c" * 40, "dirty": False, "status": []}
        }

    def fake_verify(
        output_dir: Path, *, snapshots: Sequence[object], expected_git: object
    ) -> K3AggregateVerificationReport:
        assert output_dir == aggregate_dir
        assert snapshots == expected_snapshots
        assert expected_git == {"commit": "c" * 40, "dirty": False, "status": []}
        return K3AggregateVerificationReport(True, 12, 0, ())

    globals_ = namespace["main"].__globals__
    globals_["load_k3_contract"] = lambda path: FakeContract()
    globals_["load_verified_k3_source_snapshot"] = fake_load_snapshot
    globals_["validate_k3_source_snapshots"] = fake_validate
    globals_["_verify_k3_aggregate_payload"] = fake_verify
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(VERIFY_SCRIPT),
            str(aggregate_dir),
            *(str(path) for path in run_dirs),
            "--prepared-dataset-root",
            str(prepared),
            "--dataset-sha256",
            "b" * 64,
        ],
    )

    assert namespace["main"]() == 0
    assert loaded == list(zip(run_dirs, CANONICAL_BLOCK_SIZES, strict=True))
    assert json.loads(capsys.readouterr().out) == {
        "checks_failed": 0,
        "checks_passed": 12,
        "failures": [],
        "passed": True,
    }
