from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).parents[1]
K4_MODULE = PROJECT_ROOT / "src" / "kepler_newton_repro" / "k4.py"


def _load_k4_module():
    assert K4_MODULE.exists(), "K4 module has not been implemented"
    spec = importlib.util.spec_from_file_location("_k4_under_test", K4_MODULE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coordinate_labels_match_released_notebook_formula() -> None:
    k4 = _load_k4_module()

    labels = k4.coordinate_labels(7000)

    assert labels.shape == (7000,)
    assert labels.dtype == np.float64
    assert labels[0] == -1.0
    assert labels[3500] == 0.0
    assert labels[-1] == (6999 - 3500) / 3500


def test_heldout_split_is_deterministic_disjoint_and_complete() -> None:
    k4 = _load_k4_module()

    train_indices, test_indices = k4.heldout_indices(7000)

    assert train_indices.shape == (5600,)
    assert test_indices.shape == (1400,)
    assert np.array_equal(test_indices, np.arange(0, 7000, 5))
    assert np.intersect1d(train_indices, test_indices).size == 0
    assert np.array_equal(
        np.sort(np.concatenate([train_indices, test_indices])), np.arange(7000)
    )


def test_linear_probe_recovers_known_coordinate_in_sample_and_held_out() -> None:
    k4 = _load_k4_module()
    labels = k4.coordinate_labels(7000)
    embeddings = np.column_stack(
        [labels, 2.0 * labels + 3.0, np.sin(labels), np.ones_like(labels)]
    ).astype(np.float32)

    result = k4.fit_coordinate_probe(embeddings)

    assert result["paper_style_in_sample_r2"] > 0.999999
    assert result["heldout_token_index_generalization_r2"] > 0.999999
    assert result["paper_predictions"].shape == (7000,)
    assert result["heldout_predictions"].shape == (1400,)


def test_embedding_extraction_handles_compiled_prefix_without_mutation() -> None:
    k4 = _load_k4_module()
    x_weight = torch.arange(7003 * 4, dtype=torch.float32).reshape(7003, 4)
    y_weight = -x_weight
    state_dict = {
        "_orig_mod.embeddings.0.weight": x_weight,
        "_orig_mod.embeddings.1.weight": y_weight,
        "_orig_mod.output_head.weight": torch.zeros(1),
    }
    original_keys = tuple(state_dict)

    x_embedding, y_embedding, keys = k4.extract_coordinate_embeddings(state_dict)

    assert x_embedding.shape == (7000, 4)
    assert y_embedding.shape == (7000, 4)
    assert np.array_equal(x_embedding[0], np.array([0, 1, 2, 3]))
    assert np.array_equal(y_embedding[0], np.array([0, -1, -2, -3]))
    assert keys == (
        "_orig_mod.embeddings.0.weight",
        "_orig_mod.embeddings.1.weight",
    )
    assert tuple(state_dict) == original_keys


def test_safe_checkpoint_loader_accepts_tensor_only_mapping(tmp_path: Path) -> None:
    k4 = _load_k4_module()
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model": {"embeddings.0.weight": torch.zeros(7003, 2)},
            "model_args": {"n_embd": 2},
            "iter_num": 12,
        },
        checkpoint_path,
    )

    checkpoint = k4.load_checkpoint_safely(checkpoint_path)

    assert checkpoint["iter_num"] == 12
    assert checkpoint["model_args"]["n_embd"] == 2
    assert checkpoint["model"]["embeddings.0.weight"].shape == (7003, 2)


def test_safe_checkpoint_loader_allows_only_standard_path_metadata(
    tmp_path: Path,
) -> None:
    k4 = _load_k4_module()
    checkpoint_path = tmp_path / "checkpoint-with-path.pt"
    torch.save(
        {
            "model": {"embeddings.0.weight": torch.zeros(7003, 2)},
            "model_args": {"n_embd": 2},
            "config": {"train_file": tmp_path / "train.npy"},
            "best_val_loss": np.float64(0.25),
            "best_train_loss": np.float32(0.5),
        },
        checkpoint_path,
    )

    checkpoint = k4.load_checkpoint_safely(checkpoint_path)

    assert checkpoint["config"]["train_file"] == tmp_path / "train.npy"
    assert checkpoint["best_val_loss"] == np.float64(0.25)
    assert checkpoint["best_train_loss"] == np.float32(0.5)
