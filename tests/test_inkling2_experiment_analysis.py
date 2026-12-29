from __future__ import annotations

import numpy as np
import pytest

from neural_geometry.inkling2_experiment_analysis import (
    compute_flat_features,
    coupled_family_block_permutation_null,
    fit_normalizer,
    fit_ridge_matrix,
    normalized_prediction,
    select_and_evaluate,
)


def _synthetic_split(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weight = np.array(
        [
            [0.8, -0.2, 0.1, 0.3],
            [0.1, 0.7, -0.3, 0.2],
            [-0.2, 0.3, 0.9, -0.1],
            [0.3, -0.1, 0.2, 0.6],
        ]
    )
    bias = np.array([0.5, 1.0, 1.5, 0.25])

    def split(count: int) -> tuple[np.ndarray, np.ndarray]:
        x = rng.normal(size=(count, 4))
        y = x @ weight + bias + rng.normal(scale=0.05, size=(count, 4))
        return x, y

    return (*split(14), *split(6), *split(6))


def test_coupled_family_block_permutation_null_breaks_target_coupling() -> None:
    train_x, train_y, cal_x, cal_y, primary_x, primary_y = _synthetic_split(20261226)
    observed = select_and_evaluate(
        train_x, train_y, cal_x, cal_y, primary_x, primary_y
    )["evaluation"]["macro_error"]
    train_families = [
        "a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f", "f", "f"
    ]
    cal_families = ["g", "g", "h", "h", "i", "i"]
    report = coupled_family_block_permutation_null(
        train_x,
        train_y,
        cal_x,
        cal_y,
        primary_x,
        primary_y,
        train_family_ids=train_families,
        cal_family_ids=cal_families,
        observed_macro_error=observed,
        n_draws=200,
        seed=73021,
    )
    assert report["train_family_block_count"] == 6
    assert report["calibration_family_block_count"] == 3
    assert report["n_draws"] == 200
    assert report["mean_macro_error"] > observed
    assert report["mean_macro_error"] != pytest.approx(observed)
    assert 0.0 < report["empirical_p_value"] <= 1.0


def test_fit_normalizer_and_ridge_prediction_round_trip() -> None:
    rng = np.random.default_rng(11)
    x = rng.normal(size=(20, 4))
    y = x * 0.5 + 1.0
    location, scale = fit_normalizer(x)
    assert np.all(scale > 0.0)
    coefficients = fit_ridge_matrix(x, y, 0.0)
    prediction = normalized_prediction(x, coefficients=coefficients)
    assert prediction.shape == y.shape
    assert np.max(np.abs(prediction - y)) < 1e-8


def test_compute_flat_features_reports_mean_std_rank_and_centroid_cosine() -> None:
    states = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ]
    )
    features = compute_flat_features(states)
    assert len(features) == 4
    mean_norm, std_norm, eff_rank, centroid_cos = features
    assert mean_norm == pytest.approx(np.mean(np.linalg.norm(states, axis=1)))
    assert std_norm == pytest.approx(np.std(np.linalg.norm(states, axis=1)))
    assert 1.0 <= eff_rank <= 3.0
    assert 0.0 <= centroid_cos <= 1.0
