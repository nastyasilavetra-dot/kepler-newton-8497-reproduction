from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from sklearn.linear_model import LinearRegression

FAMILY_TARGETS: tuple[tuple[str, ...], ...] = (
    ("F_magnitude", "Fx", "Fy"),
    ("a", "b", "LRL_x", "LRL_y"),
)
CLAIM_TARGETS: tuple[str, ...] = tuple(
    target for family in FAMILY_TARGETS for target in family
)
K3_REPEATABILITY_MAXIMUM_FAMILY_DIFFERENCE = 0.01
K3_REPEATABILITY_MAXIMUM_GAP_DIFFERENCE = 0.02


def _k3_endpoint_metrics(
    pair: Mapping[int, tuple[float, float]], *, label: str
) -> dict[str, float]:
    if type(pair) is not dict or set(pair) != {2, 100}:
        raise ValueError(f"{label} must contain exactly endpoints 2 and 100")
    values: dict[int, tuple[float, float]] = {}
    for block_size in (2, 100):
        family = pair[block_size]
        if (
            type(family) is not tuple
            or len(family) != 2
            or any(type(value) is not float or not np.isfinite(value) for value in family)
        ):
            raise ValueError(f"{label} endpoint {block_size} must be two finite floats")
        values[block_size] = family
    n2, k2 = values[2]
    n100, k100 = values[100]
    return {
        "N2": n2,
        "K2": k2,
        "N100": n100,
        "K100": k100,
        "newtonian_gap": n2 - n100,
        "keplerian_gap": k100 - k2,
    }


def assess_k3_seed_one_repeatability(
    original_seed_one: Mapping[int, tuple[float, float]],
    repeated_seed_one: Mapping[int, tuple[float, float]],
) -> dict[str, object]:
    original = _k3_endpoint_metrics(original_seed_one, label="original seed one")
    repeated = _k3_endpoint_metrics(repeated_seed_one, label="repeated seed one")
    family_names = ("N2", "K2", "N100", "K100")
    gap_names = ("newtonian_gap", "keplerian_gap")
    family_differences = {
        name: abs(original[name] - repeated[name]) for name in family_names
    }
    gap_differences = {
        name: abs(original[name] - repeated[name]) for name in gap_names
    }
    return {
        "passed": bool(
            all(
                value <= K3_REPEATABILITY_MAXIMUM_FAMILY_DIFFERENCE
                for value in family_differences.values()
            )
            and all(
                value <= K3_REPEATABILITY_MAXIMUM_GAP_DIFFERENCE
                for value in gap_differences.values()
            )
        ),
        "maximum_family_difference": K3_REPEATABILITY_MAXIMUM_FAMILY_DIFFERENCE,
        "maximum_gap_difference": K3_REPEATABILITY_MAXIMUM_GAP_DIFFERENCE,
        "family_absolute_differences": family_differences,
        "gap_absolute_differences": gap_differences,
    }


def build_k3_seed_sensitivity_report(
    *,
    original_seed_one: Mapping[int, tuple[float, float]],
    repeated_seed_one: Mapping[int, tuple[float, float]],
    additional_seeds: Mapping[int, Mapping[int, tuple[float, float]]],
) -> dict[str, object]:
    """Apply the prospectively frozen K3-S repeatability and seed rules."""
    original = _k3_endpoint_metrics(original_seed_one, label="original seed one")
    family_names = ("N2", "K2", "N100", "K100")
    gap_names = ("newtonian_gap", "keplerian_gap")
    repeatability = assess_k3_seed_one_repeatability(
        original_seed_one, repeated_seed_one
    )
    repeatability_passed = repeatability["passed"]
    if type(repeatability_passed) is not bool:
        raise AssertionError("internal K3 repeatability result is malformed")
    if not repeatability_passed:
        return {
            "classification": "execution_unstable",
            "repeatability": repeatability,
            "support_count": None,
            "refutation_count": None,
            "inconclusive_count": None,
            "seeds": [],
            "statistics": {},
        }

    if type(additional_seeds) is not dict or set(additional_seeds) != {2, 3, 4, 5}:
        raise ValueError("passing repeatability requires exactly seeds 2, 3, 4, and 5")

    def seed_row(seed: int, metrics: dict[str, float]) -> dict[str, object]:
        if (
            metrics["N2"] >= 0.90
            and metrics["K100"] >= 0.90
            and metrics["newtonian_gap"] >= 0.20
            and metrics["keplerian_gap"] >= 0.20
        ):
            verdict = "verified"
        elif (
            metrics["N2"] < 0.50
            or metrics["K100"] < 0.50
            or metrics["newtonian_gap"] <= -0.20
            or metrics["keplerian_gap"] <= -0.20
        ):
            verdict = "refuted"
        else:
            verdict = "inconclusive"
        return {"seed": seed, **metrics, "verdict": verdict}

    rows = [seed_row(1, original)]
    rows.extend(
        seed_row(
            seed,
            _k3_endpoint_metrics(additional_seeds[seed], label=f"seed {seed}"),
        )
        for seed in (2, 3, 4, 5)
    )
    support_count = sum(row["verdict"] == "verified" for row in rows)
    refutation_count = sum(row["verdict"] == "refuted" for row in rows)
    inconclusive_count = len(rows) - support_count - refutation_count
    if support_count == 5:
        classification = "consistent_support"
    elif support_count == 0:
        classification = "consistent_non_support"
    else:
        classification = "seed_sensitive"

    statistic_names = (*family_names, *gap_names)
    statistics: dict[str, dict[str, float]] = {}
    for name in statistic_names:
        samples = np.asarray([row[name] for row in rows], dtype=np.float64)
        statistics[name] = {
            "median": float(np.median(samples)),
            "minimum": float(np.min(samples)),
            "maximum": float(np.max(samples)),
        }
    return {
        "classification": classification,
        "repeatability": repeatability,
        "support_count": support_count,
        "refutation_count": refutation_count,
        "inconclusive_count": inconclusive_count,
        "seeds": rows,
        "statistics": statistics,
    }


def _r2_columns(true: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    residual = np.sum((true - predicted) ** 2, axis=0, dtype=np.float64)
    centered = true - np.mean(true, axis=0, dtype=np.float64)
    total = np.sum(centered**2, axis=0, dtype=np.float64)
    return np.where(total == 0.0, np.where(residual == 0.0, 1.0, 0.0), 1.0 - residual / total)


def _family_means(target_scores: np.ndarray) -> np.ndarray:
    if target_scores.shape != (len(CLAIM_TARGETS),):
        raise ValueError("claim target score vector has noncanonical shape")
    split = len(FAMILY_TARGETS[0])
    return np.asarray(
        [np.mean(target_scores[:split]), np.mean(target_scores[split:])],
        dtype=np.float64,
    )


def bootstrap_held_out_family_scores(
    true: np.ndarray,
    predicted: np.ndarray,
    orbital_identities: np.ndarray,
    *,
    resamples: int,
    seed: int,
    confidence_level: float,
) -> dict[str, object]:
    """Cluster-bootstrap held-out claim-family scores by orbital identity."""
    if (
        type(true) is not np.ndarray
        or type(predicted) is not np.ndarray
        or true.shape != predicted.shape
        or true.ndim != 2
        or true.shape[1] != len(CLAIM_TARGETS)
        or true.shape[0] < 2
        or not bool(np.isfinite(true).all())
        or not bool(np.isfinite(predicted).all())
    ):
        raise ValueError("true and predicted must be finite N-by-7 numpy arrays")
    if (
        type(orbital_identities) is not np.ndarray
        or orbital_identities.shape != (true.shape[0],)
        or orbital_identities.dtype.kind not in "iu"
    ):
        raise ValueError("orbital_identities must be one integer per row")
    if type(resamples) is not int or resamples < 1:
        raise ValueError("resamples must be a positive exact integer")
    if type(seed) is not int:
        raise ValueError("seed must be an exact integer")
    if (
        type(confidence_level) is not float
        or not 0.0 < confidence_level < 1.0
    ):
        raise ValueError("confidence_level must be a float strictly between zero and one")

    unique_identities = np.unique(orbital_identities)
    if len(unique_identities) < 2:
        raise ValueError("at least two unique orbital identities are required")
    groups = tuple(
        np.flatnonzero(orbital_identities == identity) for identity in unique_identities
    )
    rng = np.random.default_rng(seed)
    samples = np.empty((resamples, len(FAMILY_TARGETS)), dtype=np.float64)
    for index in range(resamples):
        draws = rng.integers(0, len(groups), size=len(groups))
        rows = np.concatenate(tuple(groups[int(draw)] for draw in draws))
        samples[index] = _family_means(_r2_columns(true[rows], predicted[rows]))

    alpha = (1.0 - confidence_level) / 2.0
    observed = _family_means(_r2_columns(true, predicted))
    lower = np.quantile(samples, alpha, axis=0)
    upper = np.quantile(samples, 1.0 - alpha, axis=0)
    return {
        "resamples": resamples,
        "seed": seed,
        "confidence_level": confidence_level,
        "unique_orbital_identities": len(unique_identities),
        "observed_family_mean_r2_last": observed.tolist(),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "samples": samples.tolist(),
    }


def _exact_text_vector(value: object, *, name: str) -> tuple[str, ...]:
    if not isinstance(value, np.ndarray) or value.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional numpy array")
    labels = tuple(str(item) for item in value.tolist())
    if len(labels) != len(set(labels)):
        raise ValueError(f"{name} contains duplicate labels")
    return labels


def _last_state_matrix(value: object, *, name: str) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 3
        or value.shape[0] < 2
        or value.shape[1] < 1
        or value.shape[2] < 1
        or not np.issubdtype(value.dtype, np.number)
        or not bool(np.isfinite(value).all())
    ):
        raise ValueError(f"{name} is not a finite activation tensor")
    return np.asarray(value)[:, -1, :]


def _last_state_target(value: object, *, name: str, expected_rows: int) -> np.ndarray:
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != 2
        or value.shape[0] != expected_rows
        or value.shape[1] < 1
        or not np.issubdtype(value.dtype, np.number)
        or not bool(np.isfinite(value).all())
    ):
        raise ValueError(f"{name} is not a finite target matrix")
    target = np.asarray(value[:, -1], dtype=np.float64)
    if float(np.ptp(target)) == 0.0:
        raise ValueError(f"{name} is constant")
    return target


def compute_fixed_layer_diagnostics(
    arrays: Mapping[str, np.ndarray], *, layer_label: str
) -> dict[str, object]:
    """Recompute K3 claim-target probe scores at one fixed activation site."""
    if type(layer_label) is not str or not layer_label:
        raise ValueError("layer_label must be a nonempty exact string")
    layer_labels = _exact_text_vector(arrays.get("layer_labels"), name="layer_labels")
    target_labels = _exact_text_vector(arrays.get("target_labels"), name="target_labels")
    if layer_labels.count(layer_label) != 1:
        raise ValueError(f"layer_label {layer_label!r} must appear exactly once")
    if any(target not in target_labels for target in CLAIM_TARGETS):
        raise ValueError("claim target labels are incomplete")

    layer_index = layer_labels.index(layer_label)
    train_x = _last_state_matrix(
        arrays.get(f"final_train_activation_{layer_index:02d}"),
        name="fixed-layer train activation",
    )
    test_x = _last_state_matrix(
        arrays.get(f"final_test_activation_{layer_index:02d}"),
        name="fixed-layer test activation",
    )
    if train_x.shape[1] != test_x.shape[1]:
        raise ValueError("fixed-layer train/test activation widths differ")

    paper_scores: list[float] = []
    held_out_scores: list[float] = []
    for target in CLAIM_TARGETS:
        target_index = target_labels.index(target)
        train_y = _last_state_target(
            arrays.get(f"final_train_target_{target_index:02d}"),
            name=f"train target {target}",
            expected_rows=train_x.shape[0],
        )
        test_y = _last_state_target(
            arrays.get(f"final_test_target_{target_index:02d}"),
            name=f"test target {target}",
            expected_rows=test_x.shape[0],
        )
        probe = LinearRegression().fit(train_x, train_y)
        paper_scores.append(float(probe.score(train_x, train_y)))
        held_out_scores.append(float(probe.score(test_x, test_y)))

    family_lengths = tuple(len(family) for family in FAMILY_TARGETS)
    split = family_lengths[0]
    paper_family = (
        float(np.mean(paper_scores[:split])),
        float(np.mean(paper_scores[split:])),
    )
    held_out_family = (
        float(np.mean(held_out_scores[:split])),
        float(np.mean(held_out_scores[split:])),
    )
    return {
        "layer_label": layer_label,
        "layer_index": layer_index,
        "target_labels": list(CLAIM_TARGETS),
        "paper_style_r2_last": paper_scores,
        "held_out_r2_last": held_out_scores,
        "paper_style_family_mean_r2_last": list(paper_family),
        "held_out_family_mean_r2_last": list(held_out_family),
    }
