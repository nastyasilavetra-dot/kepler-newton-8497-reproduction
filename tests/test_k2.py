from __future__ import annotations

from pathlib import Path

import pytest

from kepler_newton_repro.k2 import (
    K2ConfigError,
    evaluate_generated_trajectories,
    generate_position_trajectories,
    learning_rate_for_step,
    load_k2_experiment_config,
    sample_orbital_parameters,
)

PROJECT_ROOT = Path(__file__).parents[1]
CONFIG = PROJECT_ROOT / "configs" / "k2_noise.json"


def test_k2_config_expands_exact_smoke_and_confirmatory_runs() -> None:
    experiment = load_k2_experiment_config(CONFIG)

    assert experiment.is_canonical_protocol is True
    assert experiment.source_config_sha256 == (
        "eeeb930b1a03396bb7512dcda32f57d763b01d2fd11de6f63f5da6501dc00e26"
    )
    assert experiment.confirmatory_noise_scales == (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)

    smoke = experiment.smoke_run()
    assert smoke.run_kind == "smoke"
    assert smoke.supports_claim_verdict is False
    assert smoke.eligible_for_confirmatory_aggregate is False
    assert smoke.training_trajectories == 64
    assert smoke.held_out_trajectories == 64
    assert smoke.noise_scale == 0.1
    assert smoke.n_steps == 51
    assert smoke.batch_size == 16
    assert smoke.lr_drop_step == 25
    assert (smoke.optimizer_beta1, smoke.optimizer_beta2) == (0.9, 0.999)
    assert smoke.optimizer_epsilon == 1e-8
    assert smoke.weight_decay == 0.0
    assert smoke.device == "cpu"

    confirmatory = experiment.confirmatory_run(noise_scale=0.1, device="cuda")
    assert confirmatory.run_kind == "confirmatory"
    assert confirmatory.supports_claim_verdict is False
    assert confirmatory.eligible_for_confirmatory_aggregate is True
    assert confirmatory.training_trajectories == 1000
    assert confirmatory.held_out_trajectories == 1000
    assert confirmatory.n_steps == 20001
    assert confirmatory.batch_size == 128
    assert confirmatory.initial_lr == 0.001
    assert confirmatory.lr_multiplier == 0.1
    assert confirmatory.lr_drop_step == 10000
    assert (confirmatory.optimizer_beta1, confirmatory.optimizer_beta2) == (0.9, 0.999)
    assert confirmatory.optimizer_epsilon == 1e-8
    assert confirmatory.weight_decay == 0.0
    assert confirmatory.evaluation_frequency_steps == 100
    assert confirmatory.conditioning_points == 50
    assert confirmatory.generated_points == 50
    assert confirmatory.device == "cuda"


def test_k2_config_rejects_noise_outside_preregistered_grid() -> None:
    experiment = load_k2_experiment_config(CONFIG)

    with pytest.raises(K2ConfigError, match="outside the preregistered grid"):
        experiment.confirmatory_run(noise_scale=0.2, device="cuda")
    with pytest.raises(K2ConfigError, match="must be 'cuda'"):
        experiment.confirmatory_run(noise_scale=0.1, device="cpu")
    with pytest.raises(K2ConfigError, match="real numeric grid value"):
        experiment.confirmatory_run(noise_scale=True, device="cuda")

    normalized_zero = experiment.confirmatory_run(noise_scale=-0.0, device="cuda")
    assert repr(normalized_zero.noise_scale) == "0.0"


def test_orbital_parameter_sampling_is_deterministic_shared_and_disjoint() -> None:
    first = sample_orbital_parameters(128, seed=1)
    second = sample_orbital_parameters(128, seed=1)

    assert first.shape == (128, 3)
    assert first.dtype.name == "float64"
    assert (first == second).all()
    assert ((0.0 <= first[:, 0]) & (first[:, 0] < 0.8)).all()
    assert ((0.5 <= first[:, 1]) & (first[:, 1] < 2.0)).all()
    assert ((0.0 <= first[:, 2]) & (first[:, 2] < 2 * 3.141592653589793)).all()

    training = first[:64]
    held_out = first[64:]
    assert not {tuple(row) for row in training}.intersection(
        tuple(row) for row in held_out
    )


def test_position_generation_uses_every_identity_in_order() -> None:
    parameters = sample_orbital_parameters(4, seed=1)
    calls: list[tuple[float, float, float, float, float, int]] = []

    def fake_integrator(
        *,
        eccentricity: float,
        semi_major_axis: float,
        angle: float,
        GM: float,
        dt: float,
        num_points: int,
    ) -> tuple[object, object]:
        calls.append((eccentricity, semi_major_axis, angle, GM, dt, num_points))
        value = eccentricity + semi_major_axis + angle
        positions = [[value, -value] for _ in range(num_points)]
        velocities = [[0.0, 0.0] for _ in range(num_points)]
        return positions, velocities

    trajectories = generate_position_trajectories(
        parameters,
        trajectory_fn=fake_integrator,
        gravitational_parameter=1.0,
        dt=0.2,
        num_points=5,
    )

    assert trajectories.shape == (4, 5, 2)
    assert trajectories.dtype.name == "float64"
    assert len(calls) == 4
    assert calls[0] == (*parameters[0], 1.0, 0.2, 5)
    assert (trajectories[0, :, 0] == parameters[0].sum()).all()


def test_position_generation_rejects_nonfinite_integrator_output() -> None:
    import numpy as np

    parameters = sample_orbital_parameters(1, seed=1)

    def bad_integrator(**kwargs: object) -> tuple[object, object]:
        return np.full((5, 2), np.nan), np.zeros((5, 2))

    with pytest.raises(ValueError, match="finite"):
        generate_position_trajectories(
            parameters,
            trajectory_fn=bad_integrator,
            gravitational_parameter=1.0,
            dt=0.2,
            num_points=5,
        )


def test_generation_metric_scores_only_generated_suffix_per_trajectory() -> None:
    import numpy as np

    true = np.array(
        [
            [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]],
            [[0, 0], [1, 2], [2, 4], [3, 6], [4, 8]],
        ],
        dtype=np.float64,
    )
    generated = true.copy()
    generated[:, :3] += 1000.0
    generated[1, 3:, 0] += 3.0
    generated[1, 3:, 1] += 4.0

    result = evaluate_generated_trajectories(generated, true, conditioning_points=3)

    assert np.array_equal(
        result["per_trajectory_mean_position_error"], np.array([0.0, 5.0])
    )
    assert np.array_equal(
        result["per_step_position_error"], np.array([[0.0, 0.0], [5.0, 5.0]])
    )
    assert np.array_equal(result["per_trajectory_r2_x"], np.array([1.0, -35.0]))
    assert np.array_equal(result["per_trajectory_r2_y"], np.array([1.0, -15.0]))
    assert result["per_trajectory_r2_x_finite_count"] == 2
    assert result["per_trajectory_r2_y_finite_count"] == 2
    assert result["mean_per_trajectory_r2_x_finite"] == -17.0
    assert result["mean_per_trajectory_r2_y_finite"] == -7.0
    assert result["mean_position_error"] == 2.5
    assert result["median_position_error"] == 2.5
    assert result["generated_points"] == 2
    assert result["position_error_quantiles"] == {
        "q05": 0.25,
        "q25": 1.25,
        "q75": 3.75,
        "q95": 4.75,
    }
    assert isinstance(result["r2_x"], float)
    assert isinstance(result["r2_y"], float)


def test_k2_learning_rate_matches_released_halfway_drop() -> None:
    run = load_k2_experiment_config(CONFIG).confirmatory_run(
        noise_scale=0.1, device="cuda"
    )

    assert learning_rate_for_step(run, 0) == 0.001
    assert learning_rate_for_step(run, 9999) == 0.001
    assert learning_rate_for_step(run, 10000) == 0.0001
    assert learning_rate_for_step(run, 20000) == 0.0001
    with pytest.raises(ValueError, match="step must be"):
        learning_rate_for_step(run, 20001)
