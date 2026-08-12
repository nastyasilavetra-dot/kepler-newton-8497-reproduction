from __future__ import annotations

import numpy as np

import kepler_newton_repro.k3_sensitivity_analysis as sensitivity_module
from kepler_newton_repro.k3_sensitivity_analysis import (
    assess_k3_seed_one_repeatability,
    bootstrap_held_out_family_scores,
    build_k3_seed_sensitivity_report,
    compute_fixed_layer_diagnostics,
)


def test_fixed_layer_probe_preserves_persisted_activation_precision() -> None:
    activations = np.ones((4, 2, 3), dtype=np.float32)

    observed = sensitivity_module._last_state_matrix(
        activations, name="persisted activation"
    )

    assert observed.dtype == np.float32


def test_fixed_layer_diagnostics_recover_exact_linear_claim_targets() -> None:
    target_labels = np.asarray(
        ["F_magnitude", "Fx", "Fy", "a", "b", "LRL_x", "LRL_y"]
    )
    layer_labels = np.asarray(["irrelevant", "after_ln_f"])
    train_x = np.arange(24, dtype=np.float64).reshape(8, 3)
    test_x = np.arange(24, 48, dtype=np.float64).reshape(8, 3)
    weights = np.asarray(
        [
            [1.0, -2.0, 0.5, 3.0, -1.0, 0.25, 2.5],
            [0.5, 1.0, -1.5, 0.75, 2.0, -2.0, 1.25],
            [-1.0, 0.25, 2.0, -0.5, 1.0, 1.5, -0.75],
        ]
    )
    intercept = np.arange(7, dtype=np.float64)
    train_y = train_x @ weights + intercept
    test_y = test_x @ weights + intercept
    arrays: dict[str, np.ndarray] = {
        "layer_labels": layer_labels,
        "target_labels": target_labels,
        "final_train_activation_00": np.zeros((8, 1, 3), dtype=np.float64),
        "final_test_activation_00": np.zeros((8, 1, 3), dtype=np.float64),
        "final_train_activation_01": train_x[:, None, :],
        "final_test_activation_01": test_x[:, None, :],
    }
    for index in range(7):
        arrays[f"final_train_target_{index:02d}"] = train_y[:, index, None]
        arrays[f"final_test_target_{index:02d}"] = test_y[:, index, None]

    result = compute_fixed_layer_diagnostics(arrays, layer_label="after_ln_f")

    assert result["layer_index"] == 1
    assert result["target_labels"] == target_labels.tolist()
    np.testing.assert_allclose(result["paper_style_r2_last"], np.ones(7), atol=1e-12)
    np.testing.assert_allclose(result["held_out_r2_last"], np.ones(7), atol=1e-12)
    np.testing.assert_allclose(
        result["paper_style_family_mean_r2_last"], np.ones(2), atol=1e-12
    )
    np.testing.assert_allclose(
        result["held_out_family_mean_r2_last"], np.ones(2), atol=1e-12
    )


def test_orbital_cluster_bootstrap_is_deterministic_and_exact_when_predictions_are() -> None:
    identities = np.asarray([10, 10, 20, 30, 30, 30, 40, 50], dtype=np.int64)
    true = np.arange(56, dtype=np.float64).reshape(8, 7)
    predicted = true.copy()

    first = bootstrap_held_out_family_scores(
        true,
        predicted,
        identities,
        resamples=200,
        seed=8497,
        confidence_level=0.95,
    )
    second = bootstrap_held_out_family_scores(
        true,
        predicted,
        identities,
        resamples=200,
        seed=8497,
        confidence_level=0.95,
    )

    assert first == second
    assert first["unique_orbital_identities"] == 5
    assert first["observed_family_mean_r2_last"] == [1.0, 1.0]
    assert first["lower"] == [1.0, 1.0]
    assert first["upper"] == [1.0, 1.0]


def test_seed_sensitivity_report_classifies_five_supporting_seeds() -> None:
    supporting = {2: (0.95, 0.60), 100: (0.60, 0.95)}

    report = build_k3_seed_sensitivity_report(
        original_seed_one=supporting,
        repeated_seed_one=supporting,
        additional_seeds={seed: supporting for seed in (2, 3, 4, 5)},
    )

    assert report["repeatability"]["passed"] is True
    assert report["support_count"] == 5
    assert report["refutation_count"] == 0
    assert report["classification"] == "consistent_support"
    assert [row["seed"] for row in report["seeds"]] == [1, 2, 3, 4, 5]


def test_seed_sensitivity_report_stops_on_execution_instability() -> None:
    original = {2: (0.80, 0.70), 100: (0.70, 0.80)}
    changed = {2: (0.82, 0.70), 100: (0.70, 0.80)}

    report = build_k3_seed_sensitivity_report(
        original_seed_one=original,
        repeated_seed_one=changed,
        additional_seeds={},
    )

    repeatability = report["repeatability"]
    assert isinstance(repeatability, dict)
    assert repeatability["passed"] is False
    assert report["classification"] == "execution_unstable"
    assert report["support_count"] is None
    assert report["seeds"] == []


def test_repeatability_assessment_uses_only_frozen_thresholds() -> None:
    original = {2: (0.80, 0.70), 100: (0.70, 0.80)}
    just_inside = {2: (0.809, 0.70), 100: (0.70, 0.809)}

    result = assess_k3_seed_one_repeatability(original, just_inside)

    assert result["maximum_family_difference"] == 0.01
    assert result["maximum_gap_difference"] == 0.02
    assert result["passed"] is True


def test_seed_sensitivity_report_distinguishes_zero_from_partial_support() -> None:
    supporting = {2: (0.95, 0.60), 100: (0.60, 0.95)}
    inconclusive = {2: (0.80, 0.70), 100: (0.70, 0.80)}
    refuted = {2: (0.40, 0.60), 100: (0.70, 0.95)}

    zero = build_k3_seed_sensitivity_report(
        original_seed_one=inconclusive,
        repeated_seed_one=inconclusive,
        additional_seeds={2: refuted, 3: inconclusive, 4: refuted, 5: inconclusive},
    )
    partial = build_k3_seed_sensitivity_report(
        original_seed_one=inconclusive,
        repeated_seed_one=inconclusive,
        additional_seeds={2: supporting, 3: inconclusive, 4: refuted, 5: supporting},
    )

    assert zero["classification"] == "consistent_non_support"
    assert zero["support_count"] == 0
    assert zero["refutation_count"] == 2
    assert partial["classification"] == "seed_sensitive"
    assert partial["support_count"] == 2
