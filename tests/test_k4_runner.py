from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from kepler_newton_repro.k4 import coordinate_labels
from kepler_newton_repro.k4_runner import execute_k4_run


PROJECT_ROOT = Path(__file__).parents[1]


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def test_execute_k4_run_writes_hashed_deterministic_artifacts(tmp_path: Path) -> None:
    labels = coordinate_labels(7000)
    x_rows = np.column_stack(
        [labels, 2.0 * labels + 3.0, np.sin(labels), np.ones_like(labels)]
    ).astype(np.float32)
    y_rows = np.column_stack(
        [-labels, 0.5 * labels - 1.0, np.cos(labels), np.ones_like(labels)]
    ).astype(np.float32)
    special_rows = np.zeros((3, 4), dtype=np.float32)
    checkpoint_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model": {
                "_orig_mod.embeddings.0.weight": torch.from_numpy(
                    np.vstack([x_rows, special_rows])
                ),
                "_orig_mod.embeddings.1.weight": torch.from_numpy(
                    np.vstack([y_rows, special_rows])
                ),
            },
            "model_args": {"n_embd": 4, "input_vocab_size": 7003},
            "iter_num": 12,
            "epoch": 1,
            "best_val_loss": np.float32(0.25),
        },
        checkpoint_path,
    )
    archive_path = tmp_path / "next_token.zip"
    archive_path.write_bytes(b"synthetic archive provenance fixture")
    config_path = tmp_path / "k4.json"
    config_path.write_text(
        json.dumps(
            {
                "claim_id": "K4",
                "target": {
                    "x_probe_r2": 1.0,
                    "y_probe_r2": 1.0,
                    "metric_tolerance_is_descriptive_not_pass_fail": True,
                },
                "paper_style_probe": {"embedding_rows": 7000},
                "checkpoint_source": {
                    "archive_sha256": _sha256(archive_path),
                    "checkpoint_sha256": _sha256(checkpoint_path),
                },
            }
        ),
        encoding="utf-8",
    )

    result = execute_k4_run(
        project_root=PROJECT_ROOT,
        config_path=config_path,
        archive_path=archive_path,
        checkpoint_path=checkpoint_path,
        output_root=tmp_path / "outputs",
        process_argv=("python", "scripts/run_k4.py"),
        enable_trackio=False,
        determinism_repeats=2,
    )

    summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
    assert summary["claim_id"] == "K4"
    assert summary["checkpoint"]["archive_sha256"] == _sha256(archive_path)
    assert summary["checkpoint"]["checkpoint_sha256"] == _sha256(checkpoint_path)
    assert summary["checkpoint"]["safe_weights_only_load"] is True
    assert summary["probe"]["x"]["paper_style_in_sample_r2"] > 0.999999
    assert summary["probe"]["y"]["paper_style_in_sample_r2"] > 0.999999
    assert summary["probe"]["x"]["heldout_token_index_generalization_r2"] > 0.999999
    assert summary["probe"]["y"]["heldout_token_index_generalization_r2"] > 0.999999
    assert summary["determinism"] == {"exact_match": True, "repeats": 2}
    assert set(summary["provenance"]["files_sha256"]) == {
        "config",
        "src/kepler_newton_repro/k4.py",
        "src/kepler_newton_repro/k4_runner.py",
        "scripts/run_k4.py",
        "pyproject.toml",
        "uv.lock",
    }

    predictions = np.load(result.predictions_path, allow_pickle=False)
    assert predictions["labels"].shape == (7000,)
    assert predictions["heldout_indices"].shape == (1400,)
    assert predictions["x_paper_predictions"].shape == (7000,)
    assert predictions["y_heldout_predictions"].shape == (1400,)
    assert result.figure_path.stat().st_size > 0

    manifest = json.loads(result.artifacts_path.read_text(encoding="utf-8"))
    assert {entry["path"] for entry in manifest["files"]} == {
        "probe_predictions.npz",
        "spatial_probe.png",
        "summary.json",
    }
    for entry in manifest["files"]:
        artifact = result.output_dir / entry["path"]
        assert artifact.stat().st_size == entry["size_bytes"]
        assert _sha256(artifact) == entry["sha256"]
