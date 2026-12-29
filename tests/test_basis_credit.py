from __future__ import annotations

import numpy as np

from neural_geometry.bspline_mfkan import (
    BASIS_CREDIT_SCHEMA_VERSION,
    MFKAN_BASIS_CREDIT_SCHEMA_VERSION,
    BSplineKAN,
    BSplineKANConfig,
    MultiFidelityKAN,
    MultiFidelityKANConfig,
)


def _trained_spline(
    seed: int = 31,
    hidden_sparsity_l1: float = 0.0,
    firing_rate_cap: float = 0.0,
    firing_rate_cap_weight: float = 0.0,
) -> BSplineKAN:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(96, 3))
    y = np.sin(1.6 * x[:, 0]) + 0.5 * x[:, 1] - 0.25 * x[:, 2]
    model = BSplineKAN(
        BSplineKANConfig(
            width=(3, 8, 1),
            grid=5,
            k=3,
            seed=seed,
            hidden_sparsity_l1=hidden_sparsity_l1,
            firing_rate_cap=firing_rate_cap,
            firing_rate_cap_weight=firing_rate_cap_weight,
        )
    )
    model.fit(x, y, epochs=30, lr=2e-2, val_fraction=0.2)
    return model


def test_basis_credit_report_quantifies_sparse_local_support() -> None:
    rng = np.random.default_rng(101)
    model = _trained_spline()
    points = rng.uniform(-1.0, 1.0, size=(40, 3))
    before = model.predict(points)

    report = model.basis_credit_report(points)

    assert report["schema_version"] == BASIS_CREDIT_SCHEMA_VERSION
    assert report["sample_count"] == 40
    assert len(report["layers"]) == 2
    for layer in report["layers"]:
        assert layer["spline"]["neuron_count"] == layer["output_dim"] * layer["input_dim"] * layer["n_basis"]
        assert 0.0 <= layer["spline"]["median_firing_rate"] <= 1.0
        assert 0.0 <= layer["spline"]["credit_weighted_firing_rate"] <= 1.0
        assert 0.0 <= layer["spline"]["credit_from_dense_neurons"] <= 1.0
        assert 0.0 <= layer["spline"]["top_10_credit_share"] <= 1.0 + 1e-9
        assert layer["spline"]["neurons_for_80pct_credit"] >= 1
        assert layer["spline_pair_cancellation_median"] >= 1.0 - 1e-9
        # Cubic B-splines have local support: at most k+1 = 4 bases per input.
        assert 1.0 <= layer["mean_active_basis_per_input"] <= 4.0 + 1e-9
    summary = report["summary"]
    assert summary["mean_active_basis_per_input"] <= 4.0 + 1e-9
    assert summary["spline_pair_cancellation_median"] >= 1.0 - 1e-9
    assert summary["spline"]["neurons_for_80pct_credit"] >= 1
    assert np.allclose(before, model.predict(points), atol=1e-12)


def test_sparse_hidden_l1_reduces_hidden_activation_magnitude() -> None:
    rng = np.random.default_rng(202)
    x = rng.uniform(-1.0, 1.0, size=(80, 3))
    dense = _trained_spline(seed=37, hidden_sparsity_l1=0.0)
    sparse = _trained_spline(seed=37, hidden_sparsity_l1=0.05)

    def hidden_mean_abs(model: BSplineKAN) -> float:
        x_norm = model._normalize_x(x)
        _, caches = model._forward_with_cache(x_norm)
        return float(np.mean([np.mean(np.abs(cache["z_in"])) for cache in caches[1:]]))

    assert np.isfinite(dense.last_val_rmse)
    assert np.isfinite(sparse.last_val_rmse)
    assert hidden_mean_abs(sparse) <= hidden_mean_abs(dense) + 1e-9
    dense_report = dense.basis_credit_report(x)
    sparse_report = sparse.basis_credit_report(x)
    assert sparse_report["summary"]["spline"]["neuron_count"] == dense_report["summary"]["spline"]["neuron_count"]


def test_firing_rate_cap_penalty_is_applied_and_fails_closed_on_bad_config() -> None:
    x = np.random.default_rng(404).uniform(-1.0, 1.0, size=(40, 3))
    baseline = _trained_spline(seed=37)
    capped = _trained_spline(
        seed=37,
        firing_rate_cap=0.3,
        firing_rate_cap_weight=1.0,
    )
    assert capped.last_firing_rate_cap_penalty > 0.0
    assert not np.allclose(baseline.predict(x), capped.predict(x), atol=1e-12)
    assert np.all(np.isfinite(capped.predict(x)))

    with np.testing.assert_raises(ValueError):
        BSplineKAN(BSplineKANConfig(width=(3, 4, 1), firing_rate_cap=1.5))
    with np.testing.assert_raises(ValueError):
        BSplineKAN(BSplineKANConfig(width=(3, 4, 1), firing_rate_cap_weight=-1.0))


def test_activation_band_ablation_reports_drop_band_and_keep_thresholds() -> None:
    rng = np.random.default_rng(505)
    x = rng.uniform(-1.0, 1.0, size=(60, 3))
    model = _trained_spline(seed=41)
    y = model.predict(x) + rng.normal(0.0, 0.05, size=x.shape[0])
    report = model.activation_band_ablation(x, y, quantiles=(0.5, 0.9))

    assert report["schema_version"] == "sno.bspline_activation_band_ablation.v1"
    assert len(report["bands"]) == 3
    assert len(report["keep_above_threshold"]) == 2
    baseline_mse = float(np.mean((model.predict(x) - y) ** 2))
    assert abs(report["baseline_mse"] - baseline_mse) < 1e-12
    assert abs(sum(band["activation_fraction"] for band in report["bands"]) - 1.0) < 1e-9
    assert (
        report["keep_above_threshold"][1]["kept_activation_fraction"]
        <= report["keep_above_threshold"][0]["kept_activation_fraction"]
    )
    for band in report["bands"]:
        assert band["activation_fraction"] > 0.0
        assert band["prediction_mse"] >= 0.0
        assert band["mean_abs_prediction_change"] >= 0.0


def test_multifidelity_activation_band_ablation_covers_all_components() -> None:
    rng = np.random.default_rng(606)
    x_low = rng.uniform(-1.0, 1.0, size=(70, 2))
    y_low = np.sin(1.5 * x_low[:, 0]) * np.cos(1.2 * x_low[:, 1])
    x_high = rng.uniform(-1.0, 1.0, size=(40, 2))
    y_high = 1.2 * np.sin(1.5 * x_high[:, 0]) * np.cos(1.2 * x_high[:, 1]) + 0.2 * x_high[:, 0]
    model = MultiFidelityKAN(
        MultiFidelityKANConfig(
            in_dim=2,
            low_width_hidden=4,
            corr_width_hidden=6,
            delta_width_hidden=4,
            low_grid=4,
            high_grid=5,
            seed=606,
        )
    )
    model.fit_multifidelity(x_low, y_low, x_high, y_high, epochs_low=15, epochs_high=15)
    report = model.activation_band_ablation(x_high, y_high, quantiles=(0.5, 0.9))
    assert report["schema_version"] == "sno.mfkan_activation_band_ablation.v1"
    assert report["hidden_layer_count"] == 3
    assert len(report["bands"]) == 3
    assert abs(sum(band["activation_fraction"] for band in report["bands"]) - 1.0) < 1e-9
    assert report["baseline_mse"] >= 0.0
    assert all(band["prediction_mse"] >= 0.0 for band in report["bands"])


def test_bspline_kan_binary_cross_entropy_objective() -> None:
    rng = np.random.default_rng(707)
    x = rng.uniform(-1.0, 1.0, size=(80, 3))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0.0).astype(float)
    model = BSplineKAN(
        BSplineKANConfig(
            width=(3, 8, 1),
            grid=5,
            k=3,
            seed=707,
            objective="binary_cross_entropy",
        )
    )
    loss = model.fit(x, y, epochs=40, lr=2e-2, val_fraction=0.2)
    assert np.isfinite(loss)
    assert np.isfinite(model.last_val_rmse)
    probabilities = model.predict_probability(x)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert float(np.mean((probabilities >= 0.5) == y.astype(bool))) > 0.85

    with np.testing.assert_raises(ValueError):
        BSplineKAN(
            BSplineKANConfig(width=(3, 4, 1), objective="not_an_objective")
        )
    with np.testing.assert_raises(ValueError):
        model.fit(x, y + 1.0, epochs=1, val_fraction=0.0)
    with np.testing.assert_raises(ValueError):
        model.fit(x, y, epochs=1, val_fraction=0.0, offset=np.zeros((4, 1)))


def test_multifidelity_kan_binary_cross_entropy_objective_and_probability() -> None:
    rng = np.random.default_rng(808)
    x_low = rng.uniform(-1.0, 1.0, size=(90, 2))
    y_low = (x_low[:, 0] + 0.4 * x_low[:, 1] > 0.0).astype(float)
    x_high = rng.uniform(-1.0, 1.0, size=(60, 2))
    y_high = (x_high[:, 0] + 0.4 * x_high[:, 1] > 0.0).astype(float)
    model = MultiFidelityKAN(
        MultiFidelityKANConfig(
            in_dim=2,
            low_width_hidden=4,
            corr_width_hidden=6,
            delta_width_hidden=4,
            low_grid=4,
            high_grid=5,
            seed=808,
            objective="binary_cross_entropy",
        )
    )
    summary = model.fit_multifidelity(
        x_low, y_low, x_high, y_high, epochs_low=20, epochs_high=25, lr=2e-2
    )
    assert np.isfinite(summary["high_val_rmse"])
    probabilities = model.predict_probability(x_high)
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))
    assert float(np.mean((probabilities >= 0.5) == y_high.astype(bool))) > 0.8


def test_multifidelity_basis_credit_report_aggregates_components() -> None:
    rng = np.random.default_rng(303)
    x_low = rng.uniform(-1.0, 1.0, size=(90, 2))
    y_low = np.sin(1.5 * x_low[:, 0]) * np.cos(1.2 * x_low[:, 1])
    x_high = rng.uniform(-1.0, 1.0, size=(50, 2))
    y_high = 1.2 * np.sin(1.5 * x_high[:, 0]) * np.cos(1.2 * x_high[:, 1]) + 0.2 * x_high[:, 0]

    model = MultiFidelityKAN(
        MultiFidelityKANConfig(
            in_dim=2,
            low_width_hidden=4,
            corr_width_hidden=6,
            delta_width_hidden=6,
            low_grid=4,
            high_grid=5,
            seed=303,
        )
    )
    model.fit_multifidelity(x_low, y_low, x_high, y_high, epochs_low=20, epochs_high=20)

    report = model.basis_credit_report(x_high)

    assert report["schema_version"] == MFKAN_BASIS_CREDIT_SCHEMA_VERSION
    assert set(report["components"]) == {"low_fidelity", "correlation", "delta"}
    for component in report["components"].values():
        assert component["schema_version"] == BASIS_CREDIT_SCHEMA_VERSION
        assert component["sample_count"] == 50
    assert report["summary"]["spline"]["neuron_count"] > 0
    assert report["summary"]["mean_active_basis_per_input"] <= 4.0 + 1e-9
    assert all(np.isfinite(value) for value in report["summary"]["spline"].values())
