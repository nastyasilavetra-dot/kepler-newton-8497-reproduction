from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PosixPath

import numpy as np
import torch
from numpy._core.multiarray import scalar as numpy_scalar
from sklearn.linear_model import LinearRegression


def coordinate_labels(row_count: int) -> np.ndarray:
    """Return the coordinate labels used by the released K4 notebook."""
    if row_count != 7000:
        raise ValueError("the released K4 coordinate map requires exactly 7000 rows")
    return (np.arange(row_count, dtype=np.float64) - 3500.0) / 3500.0


def load_checkpoint_safely(path: Path) -> Mapping[str, object]:
    """Load a tensor-only checkpoint, allowlisting only standard path metadata."""
    safe_metadata_types = [
        PosixPath,
        numpy_scalar,
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
    ]
    with torch.serialization.safe_globals(safe_metadata_types):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def heldout_indices(row_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the preregistered train/test token-index split."""
    indices = np.arange(row_count)
    test_mask = indices % 5 == 0
    return indices[~test_mask], indices[test_mask]


def extract_coordinate_embeddings(
    state_dict: Mapping[str, object],
) -> tuple[np.ndarray, np.ndarray, tuple[str, str]]:
    """Extract x/y embedding rows without mutating checkpoint state."""
    resolved: list[str] = []
    arrays: list[np.ndarray] = []
    for base_key in ("embeddings.0.weight", "embeddings.1.weight"):
        candidates = [
            key for key in (base_key, f"_orig_mod.{base_key}") if key in state_dict
        ]
        if len(candidates) != 1:
            raise KeyError(f"expected exactly one checkpoint tensor for {base_key}")
        key = candidates[0]
        tensor = state_dict[key]
        array = tensor[:7000].detach().cpu().numpy().copy()  # type: ignore[index,union-attr]
        resolved.append(key)
        arrays.append(array)
    return arrays[0], arrays[1], (resolved[0], resolved[1])


def fit_coordinate_probe(embeddings: np.ndarray) -> dict[str, object]:
    """Compute the released in-sample probe and preregistered held-out probe."""
    x = np.asarray(embeddings[:7000], dtype=np.float64)
    labels = coordinate_labels(7000)

    paper_model = LinearRegression().fit(x, labels)
    paper_predictions = paper_model.predict(x)

    train_indices, test_indices = heldout_indices(7000)
    heldout_model = LinearRegression().fit(x[train_indices], labels[train_indices])
    heldout_predictions = heldout_model.predict(x[test_indices])

    return {
        "paper_style_in_sample_r2": float(paper_model.score(x, labels)),
        "heldout_token_index_generalization_r2": float(
            heldout_model.score(x[test_indices], labels[test_indices])
        ),
        "paper_predictions": paper_predictions,
        "heldout_predictions": heldout_predictions,
    }
