from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import kepler_newton_repro.k3_runner as k3_runner_module
from kepler_newton_repro.k3_contract import CANONICAL_HOOK_INVENTORY, load_k3_contract
from kepler_newton_repro.k3_runner import (
    GEOMETRY_PROBE_TARGETS,
    NEWTONIAN_PROBE_TARGETS,
    build_k3_probe_callback,
    build_k3_training_settings,
    compute_k3_geometry_targets,
    compute_k3_newtonian_targets,
    create_k3_model,
    fit_k3_probe_evidence,
    k3_crossover_direction_supported,
    load_verified_k3_sources,
    prepare_k3_sequence_data,
    summarize_k3_probe_evidence,
    train_k3_updates,
)

PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k3_context.json"
MANIFEST = PROJECT_ROOT / "references" / "upstream.json"
UPSTREAM = PROJECT_ROOT / ".cache" / "upstream" / "newton-kepler"


def test_newtonian_targets_match_exact_released_formulas() -> None:
    positions = np.array([[[3.0, 4.0], [0.0, 2.0]]], dtype=np.float64)

    targets = compute_k3_newtonian_targets(positions)

    assert tuple(targets) == (
        "F_magnitude",
        "F_direction_x",
        "F_direction_y",
        "Fx",
        "Fy",
        "r",
        "inv_r",
        "r_squared",
        "inv_r_squared",
        "inv_r_cubed",
        "x",
        "y",
    )
    np.testing.assert_allclose(targets["Fx"], [[-3.0 / 125.0, 0.0]])
    np.testing.assert_allclose(targets["Fy"], [[-4.0 / 125.0, -0.25]])
    np.testing.assert_allclose(targets["F_magnitude"], [[0.04, 0.25]])
    np.testing.assert_allclose(targets["F_direction_x"], [[-0.6, 0.0]])
    np.testing.assert_allclose(targets["F_direction_y"], [[-0.8, -1.0]])
    np.testing.assert_allclose(targets["r"], [[5.0, 2.0]])
    np.testing.assert_allclose(targets["inv_r"], [[0.2, 0.5]])
    np.testing.assert_allclose(targets["r_squared"], [[25.0, 4.0]])
    np.testing.assert_allclose(targets["inv_r_squared"], [[0.04, 0.25]])
    np.testing.assert_allclose(targets["inv_r_cubed"], [[0.008, 0.125]])
    np.testing.assert_array_equal(targets["x"], positions[:, :, 0])
    np.testing.assert_array_equal(targets["y"], positions[:, :, 1])


def test_geometry_targets_match_exact_released_labels_and_identity_mapping() -> None:
    params = [
        {
            "e": 0.1,
            "a": 2.0,
            "b": 4.0,
            "c": 0.2,
            "average_radius": 3.0,
            "LRL_x": 0.4,
            "LRL_y": 0.5,
            "LRL_magnitude": 0.6,
            "LRL_angle": 0.7,
            "n_x": 0.8,
            "n_y": 0.9,
        },
        {
            "e": 1.1,
            "a": 5.0,
            "b": 10.0,
            "c": 1.2,
            "average_radius": 6.0,
            "LRL_x": 1.4,
            "LRL_y": 1.5,
            "LRL_magnitude": 1.6,
            "LRL_angle": 1.7,
            "n_x": 1.8,
            "n_y": 1.9,
        },
    ]

    targets = compute_k3_geometry_targets(
        params, np.array([1, 0, 1], dtype=np.int64), time_steps=2
    )

    assert tuple(targets) == (
        "e",
        "a",
        "b",
        "c",
        "average_radius",
        "LRL_x",
        "LRL_y",
        "LRL_magnitude",
        "LRL_angle",
        "n_x",
        "n_y",
        "1/a",
        "1/a^2",
        "1/b",
        "1/b^2",
    )
    np.testing.assert_array_equal(targets["a"], [[5.0, 5.0], [2.0, 2.0], [5.0, 5.0]])
    np.testing.assert_array_equal(targets["1/a"], [[0.2, 0.2], [0.5, 0.5], [0.2, 0.2]])
    np.testing.assert_array_equal(
        targets["1/b^2"], [[0.01, 0.01], [0.0625, 0.0625], [0.01, 0.01]]
    )


def _probe_fixture() -> dict[str, object]:
    train_base = np.arange(1.0, 13.0).reshape(6, 2)
    test_base = np.arange(13.0, 21.0).reshape(4, 2)
    train_activations = {}
    test_activations = {}
    for label in CANONICAL_HOOK_INVENTORY:
        train_value = np.stack((train_base, train_base**2), axis=-1)
        test_value = np.stack((test_base, test_base**2), axis=-1)
        if label.endswith("_mlp_hidden"):
            train_value = np.concatenate((train_value,) * 4, axis=-1)
            test_value = np.concatenate((test_value,) * 4, axis=-1)
        train_activations[label] = train_value
        test_activations[label] = test_value
    all_targets = NEWTONIAN_PROBE_TARGETS + GEOMETRY_PROBE_TARGETS
    return {
        "step": 100,
        "n_embd": 2,
        "layer_labels": CANONICAL_HOOK_INVENTORY,
        "train_sample_indices": np.arange(6, dtype=np.int64),
        "train_orbital_identities": np.arange(100, 106, dtype=np.int64),
        "train_start_positions": np.arange(6, dtype=np.int64),
        "train_activations": train_activations,
        "train_targets": {name: train_base.copy() for name in all_targets},
        "test_sample_indices": np.arange(4, dtype=np.int64),
        "test_orbital_identities": np.arange(200, 204, dtype=np.int64),
        "test_start_positions": np.arange(4, dtype=np.int64),
        "test_activations": test_activations,
        "test_targets": {name: test_base.copy() for name in all_targets},
    }


def test_probe_evidence_is_complete_replayable_and_uses_resubstitution_and_holdout() -> (
    None
):
    evidence = fit_k3_probe_evidence(**_probe_fixture())

    assert evidence.scheme_labels == {
        "paper_style": "in_sample_r2_resubstitution",
        "held_out": "held_out_r2_disjoint_orbital_identities",
    }
    assert evidence.layer_labels == CANONICAL_HOOK_INVENTORY
    assert evidence.target_labels == NEWTONIAN_PROBE_TARGETS + GEOMETRY_PROBE_TARGETS
    assert evidence.estimator_settings["estimator"] == (
        "sklearn.linear_model.LinearRegression"
    )
    assert evidence.estimator_settings["fit_intercept"] is True
    assert evidence.estimator_settings["sklearn_version"]
    assert set(evidence.paper_style) == set(CANONICAL_HOOK_INVENTORY)
    assert set(evidence.held_out) == set(CANONICAL_HOOK_INVENTORY)
    for layer in CANONICAL_HOOK_INVENTORY:
        assert set(evidence.paper_style[layer]) == set(evidence.target_labels)
        assert set(evidence.held_out[layer]) == set(evidence.target_labels)
        assert evidence.paper_style[layer]["Fx"] == {"r2": 1.0, "r2_last": 1.0}
        assert evidence.held_out[layer]["Fx"]["training_r2_last"] == 1.0
        assert evidence.held_out[layer]["Fx"]["held_out_r2_last"] == pytest.approx(1.0)
    np.testing.assert_array_equal(evidence.train.sample_indices, np.arange(6))
    np.testing.assert_array_equal(
        evidence.train.orbital_identities, np.arange(100, 106)
    )
    np.testing.assert_array_equal(
        evidence.train.activations["input_embed"],
        _probe_fixture()["train_activations"]["input_embed"],  # type: ignore[index]
    )
    np.testing.assert_array_equal(
        evidence.train.targets["a"], np.arange(1.0, 13.0).reshape(6, 2)
    )


def test_historical_batched_scores_match_reference_within_declared_tolerance() -> None:
    fixture: Any = _probe_fixture()
    rng = np.random.default_rng(8497)
    train_count = 64
    test_count = 48
    time_steps = 5
    fixture["train_sample_indices"] = np.arange(train_count, dtype=np.int64)
    fixture["train_orbital_identities"] = np.arange(
        100, 100 + train_count, dtype=np.int64
    )
    fixture["train_start_positions"] = np.arange(train_count, dtype=np.int64)
    fixture["test_sample_indices"] = np.arange(test_count, dtype=np.int64)
    fixture["test_orbital_identities"] = np.arange(
        1000, 1000 + test_count, dtype=np.int64
    )
    fixture["test_start_positions"] = np.arange(test_count, dtype=np.int64)
    train_activations = fixture["train_activations"]
    test_activations = fixture["test_activations"]
    train_targets = fixture["train_targets"]
    test_targets = fixture["test_targets"]
    assert isinstance(train_activations, dict)
    assert isinstance(test_activations, dict)
    assert isinstance(train_targets, dict)
    assert isinstance(test_targets, dict)
    for layer in CANONICAL_HOOK_INVENTORY:
        feature_count = 8 if layer.endswith("_mlp_hidden") else 2
        train_activations[layer] = rng.normal(
            size=(train_count, time_steps, feature_count)
        ).astype(np.float32)
        test_activations[layer] = rng.normal(
            size=(test_count, time_steps, feature_count)
        ).astype(np.float32)
    for target in NEWTONIAN_PROBE_TARGETS + GEOMETRY_PROBE_TARGETS:
        train_targets[target] = rng.normal(size=(train_count, time_steps))
        test_targets[target] = rng.normal(size=(test_count, time_steps))

    reference = fit_k3_probe_evidence(**fixture)
    historical = k3_runner_module._fit_k3_historical_probe_evidence(**fixture)

    for layer in CANONICAL_HOOK_INVENTORY:
        for target in reference.target_labels:
            for score_name, expected in reference.paper_style[layer][target].items():
                assert historical.paper_style[layer][target][
                    score_name
                ] == pytest.approx(expected, rel=1e-10, abs=1e-6)
            for score_name, expected in reference.held_out[layer][target].items():
                assert historical.held_out[layer][target][score_name] == pytest.approx(
                    expected, rel=1e-10, abs=1e-6
                )


def test_probe_evidence_rejects_held_out_orbital_identity_leak() -> None:
    fixture = _probe_fixture()
    fixture["test_orbital_identities"] = np.array([105, 200, 201, 202], dtype=np.int64)

    with pytest.raises(ValueError, match="overlap"):
        fit_k3_probe_evidence(**fixture)


def test_probe_evidence_rejects_duplicate_layer_labels() -> None:
    fixture = _probe_fixture()
    fixture["layer_labels"] = CANONICAL_HOOK_INVENTORY[:-1] + ("input_embed",)

    with pytest.raises(ValueError, match="duplicate layer"):
        fit_k3_probe_evidence(**fixture)


def test_probe_evidence_rejects_nonfinite_target_and_dimension_mismatch() -> None:
    nonfinite = _probe_fixture()
    nonfinite["train_targets"]["Fx"][0, 0] = np.nan  # type: ignore[index]
    with pytest.raises(ValueError, match="finite"):
        fit_k3_probe_evidence(**nonfinite)

    mismatched = _probe_fixture()
    mismatched["test_activations"]["input_embed"] = np.ones((4, 1, 2))  # type: ignore[index]
    with pytest.raises(ValueError, match="dimension"):
        fit_k3_probe_evidence(**mismatched)

    constant = _probe_fixture()
    constant["train_targets"]["Fx"][:] = 1.0  # type: ignore[index]
    with pytest.raises(ValueError, match="constant"):
        fit_k3_probe_evidence(**constant)

    wrong_width = _probe_fixture()
    wrong_width["train_activations"]["input_embed"] = np.ones((6, 2, 3))  # type: ignore[index]
    wrong_width["test_activations"]["input_embed"] = np.ones((4, 2, 3))  # type: ignore[index]
    with pytest.raises(ValueError, match="feature dimension"):
        fit_k3_probe_evidence(**wrong_width)


def test_summary_uses_paper_best_layer_and_train_selected_held_out_layer() -> None:
    evidence = fit_k3_probe_evidence(**_probe_fixture())
    first, second = CANONICAL_HOOK_INVENTORY[:2]
    for layer in evidence.layer_labels:
        evidence.paper_style[layer]["Fx"]["r2_last"] = 0.1
        evidence.held_out[layer]["Fx"]["training_r2_last"] = 0.1
        evidence.held_out[layer]["Fx"]["held_out_r2_last"] = 0.99
    evidence.paper_style[first]["Fx"]["r2_last"] = 0.8
    evidence.paper_style[second]["Fx"]["r2_last"] = 0.9
    evidence.held_out[first]["Fx"]["training_r2_last"] = 0.95
    evidence.held_out[first]["Fx"]["held_out_r2_last"] = 0.25
    evidence.held_out[second]["Fx"]["training_r2_last"] = 0.90
    evidence.held_out[second]["Fx"]["held_out_r2_last"] = 0.99

    summary = summarize_k3_probe_evidence(evidence)

    assert summary["paper_style"]["targets"]["Fx"] == {
        "selected_layer": second,
        "tied_layers": (second,),
        "r2_last": 0.9,
    }
    assert summary["held_out"]["targets"]["Fx"] == {
        "selected_layer": first,
        "tied_layers": (first,),
        "training_r2_last": 0.95,
        "held_out_r2_last": 0.25,
    }
    assert summary["paper_style"]["families"]["newtonian"] == {
        "mean_r2_last": pytest.approx((1.0 + 0.9 + 1.0) / 3.0),
        "minimum_r2_last": 0.9,
    }
    assert summary["held_out"]["families"]["newtonian"] == {
        "mean_r2_last": pytest.approx((1.0 + 0.25 + 1.0) / 3.0),
        "minimum_r2_last": 0.25,
    }


def test_both_ends_high_without_material_directional_gaps_is_not_crossover() -> None:
    assert not k3_crossover_direction_supported(
        newton_short=0.95,
        newton_long=0.95,
        kepler_short=0.95,
        kepler_long=0.95,
    )
    assert k3_crossover_direction_supported(
        newton_short=0.95,
        newton_long=0.70,
        kepler_short=0.65,
        kepler_long=0.95,
    )


def _orbital_params(count: int) -> list[dict[str, float]]:
    return [
        {
            "e": 0.1 + identity / 100.0,
            "a": 2.0 + identity,
            "b": 3.0 + identity,
            "c": 0.2 + identity,
            "average_radius": 2.5 + identity,
            "LRL_x": 0.3 + identity,
            "LRL_y": 0.4 + identity,
            "LRL_magnitude": 0.5 + identity,
            "LRL_angle": 0.6 + identity,
            "n_x": 0.7 + identity,
            "n_y": 0.8 + identity,
        }
        for identity in range(count)
    ]


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_probe_callback_runs_at_training_boundary_and_retains_chopped_mapping() -> None:
    trajectories = np.empty((20, 100, 2), dtype=np.float32)
    for identity in range(20):
        trajectories[identity, :, 0] = identity + 1.0
        trajectories[identity, :, 1] = np.arange(100) + 1.0
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=2,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    data = prepare_k3_sequence_data(trajectories, block_size=20, seed=1)
    orbital_params = _orbital_params(20)
    callback = build_k3_probe_callback(
        sources=sources,
        settings=settings,
        source_config_path=CONFIG,
        data=data,
        trajectories=trajectories,
        orbital_params=orbital_params,
        sample_size=20,
    )
    try:
        for row in orbital_params:
            row["LRL_x"] += 1000.0
        data.train_inputs.add_(1000.0)
        torch.manual_seed(9)
        callback(0, model)
    finally:
        callback.close()

    assert len(callback.evaluations) == 1
    evidence = callback.final_evidence
    assert evidence is not None
    assert evidence.step == 0
    assert evidence.step_index == 0
    assert evidence.update_count == 1
    assert evidence.train.sample_indices.shape == (20,)
    np.testing.assert_array_equal(
        evidence.test.sample_indices,
        evidence.train.sample_indices,
    )
    np.testing.assert_array_equal(
        evidence.train.orbital_identities,
        data.train_orbital_identities[evidence.train.sample_indices],
    )
    np.testing.assert_array_equal(
        evidence.test.start_positions,
        data.test_start_positions[evidence.test.sample_indices],
    )
    assert set(evidence.train.activations) == set(CANONICAL_HOOK_INVENTORY)
    assert model.training is False

    torch.manual_seed(9)
    expected_probe = torch.randint(0, len(data.train_inputs), (20,)).numpy()
    expected_diagnostic_train = torch.randint(0, 10, (10,)).numpy()
    expected_diagnostic_test = torch.randint(0, 10, (10,)).numpy()
    np.testing.assert_array_equal(evidence.train.sample_indices, expected_probe)
    np.testing.assert_array_equal(
        evidence.diagnostic_train_indices,
        expected_diagnostic_train,
    )
    np.testing.assert_array_equal(
        evidence.diagnostic_test_indices,
        expected_diagnostic_test,
    )
    assert float(evidence.train.targets["x"].max()) < 1000.0
    assert float(evidence.train.targets["LRL_x"].max()) < 1000.0


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_probe_callback_rejects_sequence_mapping_not_backed_by_trajectory_bytes() -> (
    None
):
    trajectories = np.arange(20 * 100 * 2, dtype=np.float32).reshape(20, 100, 2)
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=1,
        effective_batch_size_override=2,
    )
    data = prepare_k3_sequence_data(trajectories, block_size=20, seed=1)
    data.train_inputs[0, 0, 0] += 1.0

    with pytest.raises(ValueError, match="sequence data authentication"):
        build_k3_probe_callback(
            sources=load_verified_k3_sources(UPSTREAM, MANIFEST),
            settings=settings,
            source_config_path=CONFIG,
            data=data,
            trajectories=trajectories,
            orbital_params=_orbital_params(20),
            sample_size=20,
        )


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_confirmatory_probe_rejects_loose_unauthenticated_dataset_arrays() -> None:
    trajectories = np.ones((20, 100, 2), dtype=np.float32)
    settings = build_k3_training_settings(
        load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda"),
        source_config_path=CONFIG,
    )
    data = prepare_k3_sequence_data(trajectories, block_size=20, seed=1)

    with pytest.raises(ValueError, match="authenticated K3Dataset"):
        build_k3_probe_callback(
            sources=load_verified_k3_sources(UPSTREAM, MANIFEST),
            settings=settings,
            source_config_path=CONFIG,
            data=data,
            trajectories=trajectories,
            orbital_params=_orbital_params(20),
        )


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_probe_callback_preserves_exact_rng_order_between_training_updates() -> None:
    trajectories = np.empty((20, 100, 2), dtype=np.float32)
    for identity in range(20):
        trajectories[identity, :, 0] = identity + 1.0
        trajectories[identity, :, 1] = np.arange(100) + 1.0
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=2,
        effective_batch_size_override=2,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    data = prepare_k3_sequence_data(trajectories, block_size=20, seed=1)
    callback = build_k3_probe_callback(
        sources=sources,
        settings=settings,
        source_config_path=CONFIG,
        data=data,
        trajectories=trajectories,
        orbital_params=_orbital_params(20),
        sample_size=20,
    )
    try:
        result = train_k3_updates(
            model,
            data,
            sources=sources,
            settings=settings,
            source_config_path=CONFIG,
            post_test_callback=callback,
        )
    finally:
        callback.close()

    torch.manual_seed(settings.seed)
    torch.randint(0, len(data.train_inputs), (2,))
    torch.randn((2, 20, 2))
    torch.randint(0, len(data.test_inputs), (2,))
    torch.randint(0, len(data.train_inputs), (20,))
    torch.randint(0, 10, (10,))
    torch.randint(0, 10, (10,))
    expected_train = torch.randint(0, len(data.train_inputs), (2,)).numpy()
    torch.randn((2, 20, 2))
    expected_test = torch.randint(0, len(data.test_inputs), (2,)).numpy()

    np.testing.assert_array_equal(result.final_train_batch_indices, expected_train)
    np.testing.assert_array_equal(result.final_test_batch_indices, expected_test)
    assert [item.step_index for item in callback.evaluations] == [0, 1]
    assert callback.final_evidence is not None


@pytest.mark.skipif(not UPSTREAM.exists(), reason="gitignored upstream cache is absent")
def test_historical_probe_batches_targets_but_final_probe_keeps_replay_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trajectories = np.empty((20, 100, 2), dtype=np.float32)
    for identity in range(20):
        trajectories[identity, :, 0] = identity + 1.0
        trajectories[identity, :, 1] = np.arange(100) + 1.0
    run = load_k3_contract(CONFIG).confirmatory_run(block_size=20, device="cuda")
    settings = build_k3_training_settings(
        run,
        source_config_path=CONFIG,
        device_override="cpu",
        n_steps_override=2,
        effective_batch_size_override=2,
    )
    sources = load_verified_k3_sources(UPSTREAM, MANIFEST)
    model = create_k3_model(sources, settings, source_config_path=CONFIG)
    data = prepare_k3_sequence_data(trajectories, block_size=20, seed=1)
    callback = build_k3_probe_callback(
        sources=sources,
        settings=settings,
        source_config_path=CONFIG,
        data=data,
        trajectories=trajectories,
        orbital_params=_orbital_params(20),
        sample_size=20,
    )
    fit_target_shapes: list[tuple[int, ...]] = []
    original_fit = k3_runner_module.LinearRegression.fit

    def recording_fit(
        estimator: object, design: np.ndarray, targets: np.ndarray
    ) -> object:
        fit_target_shapes.append(np.asarray(targets).shape)
        return original_fit(estimator, design, targets)

    monkeypatch.setattr(k3_runner_module.LinearRegression, "fit", recording_fit)
    try:
        callback(0, model)
        callback(1, model)
    finally:
        callback.close()

    target_count = len(NEWTONIAN_PROBE_TARGETS + GEOMETRY_PROBE_TARGETS)
    batched_fit_count = sum(len(shape) == 2 for shape in fit_target_shapes)
    replay_fit_count = sum(len(shape) == 1 for shape in fit_target_shapes)
    assert batched_fit_count == len(CANONICAL_HOOK_INVENTORY) * 2
    assert replay_fit_count == len(CANONICAL_HOOK_INVENTORY) * target_count * 2
    assert len(callback.evaluations) == 2
    assert callback.final_evidence is not None
    assert callback.final_evidence.step == 1
