from __future__ import annotations

import math

import numpy as np

from neural_geometry.bspline_mfkan import (
    BSplineKAN,
    BSplineKANConfig,
    MultiFidelityKAN,
    MultiFidelityKANConfig,
    bspline_basis_and_derivatives,
    make_uniform_knots,
)
from neural_geometry.tomographic_mfkan_training_runner import (
    MFKAN_BACKEND_ID,
    BsplineMFKANClassifier,
)


def test_bspline_basis_analytical_derivatives_match_finite_difference() -> None:
    knots = make_uniform_knots(grid=6, k=3, grid_range=(-1.0, 1.0))
    x = np.linspace(-0.92, 0.92, 37) + 0.007
    basis, d1, d2 = bspline_basis_and_derivatives(x, knots, k=3)

    assert np.allclose(np.sum(basis, axis=-1), 1.0, atol=1e-10)
    eps = 1e-5
    basis_p, d1_p, _ = bspline_basis_and_derivatives(x + eps, knots, k=3)
    basis_m, d1_m, _ = bspline_basis_and_derivatives(x - eps, knots, k=3)
    assert np.max(np.abs(d1 - (basis_p - basis_m) / (2.0 * eps))) < 1e-6
    assert np.max(np.abs(d2 - (d1_p - d1_m) / (2.0 * eps))) < 1e-5


def test_bspline_kan_gradient_and_hessian_are_exact() -> None:
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, size=(110, 2))
    y = np.sin(1.8 * x[:, 0]) + 0.4 * np.cos(1.3 * x[:, 1])
    model = BSplineKAN(BSplineKANConfig(width=(2, 10, 1), grid=5, k=3, seed=5))
    model.fit(x, y, epochs=60, lr=2e-2, val_fraction=0.2)

    pts = rng.uniform(-0.85, 0.85, size=(10, 2))
    value, grad, hess = model.derivatives(pts)
    assert value.shape == (10,)
    assert grad.shape == (10, 2)
    assert hess.shape == (10, 2, 2)
    assert np.allclose(hess, np.swapaxes(hess, -1, -2), atol=1e-10)

    eps = 1e-5
    for axis in range(2):
        delta = np.zeros_like(pts)
        delta[:, axis] = eps
        fd_grad = (model.predict(pts + delta) - model.predict(pts - delta)) / (2.0 * eps)
        assert np.max(np.abs(grad[:, axis] - fd_grad)) < 1e-5
        fd_hess = (model.gradient(pts + delta) - model.gradient(pts - delta)) / (2.0 * eps)
        assert np.max(np.abs(hess[:, :, axis] - fd_hess)) < 1e-4


def test_multifidelity_kan_couples_low_and_high_fidelity_residuals() -> None:
    rng = np.random.default_rng(23)
    x_low = rng.uniform(-1.0, 1.0, size=(160, 2))
    def f_low(p: np.ndarray) -> np.ndarray:
        return np.sin(1.7 * p[:, 0]) * np.cos(1.1 * p[:, 1])

    y_low = f_low(x_low)
    x_high = rng.uniform(-1.0, 1.0, size=(90, 2))
    y_high = (1.3 + 0.2 * x_high[:, 0]) * f_low(x_high) + 0.5 * np.exp(
        -((x_high[:, 0] - 0.2) ** 2 + (x_high[:, 1] + 0.1) ** 2) / 0.12
    )

    model = MultiFidelityKAN(
        MultiFidelityKANConfig(
            in_dim=2,
            low_width_hidden=6,
            corr_width_hidden=10,
            delta_width_hidden=10,
            low_grid=4,
            high_grid=5,
            seed=23,
        )
    )
    summary = model.fit_multifidelity(
        x_low, y_low, x_high, y_high, epochs_low=50, epochs_high=70, lr=2e-2
    )
    assert math.isfinite(summary["high_val_rmse"])
    assert summary["high_val_rmse"] < 0.35
    assert summary["empirical_1sigma_coverage"] >= 0.0

    pts = rng.uniform(-0.8, 0.8, size=(8, 2))
    pred, unc = model.predict_with_uncertainty(pts)
    assert pred.shape == (8,)
    assert np.all(unc > 0.0)
    assert np.allclose(model.gradient_norm(pts), np.linalg.norm(model.gradient(pts), axis=1))


def test_runner_uses_true_bspline_mfkan_and_not_additive_mlp() -> None:
    import neural_geometry.tomographic_mfkan_training_runner as runner

    assert not hasattr(runner, "AdditiveBasisClassifier")
    assert runner.MFKAN_BACKEND_ID == MFKAN_BACKEND_ID
    classifier = BsplineMFKANClassifier(input_dimension=4, hidden_units=6, seed=1)
    assert isinstance(classifier.model, MultiFidelityKAN)

    rng = np.random.default_rng(1)
    x_low = rng.uniform(-1.0, 1.0, size=(30, 4))
    y_low = (x_low[:, 0] > 0.0).astype(float)
    x_high = rng.uniform(-1.0, 1.0, size=(20, 4))
    y_high = (x_high[:, 0] > 0.0).astype(float)
    summary = classifier.fit(
        x_low.tolist(),
        y_low.tolist(),
        x_high.tolist(),
        y_high.tolist(),
        epochs=5,
        learning_rate=0.01,
        seed=2,
    )
    assert summary["low_fidelity_resolution"] == "Z1_COARSE_MORPHOLOGY"
    assert summary["high_fidelity_resolution"] == "Z2_REGIONAL_TOMOLOGY"
    probs = classifier.predict_proba(x_high.tolist())
    assert len(probs) == len(x_high)
    assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in probs)


def test_bspline_kan_masks_constant_training_columns_without_out_of_sample_blowup() -> None:
    rng = np.random.default_rng(77)
    x_train = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, size=(36, 2)),
            np.zeros((36, 1)),  # unseen one-hot category during training
            1e-4 * rng.uniform(-1.0, 1.0, size=(36, 1)),  # near-zero jitter column
        ]
    )
    y_train = (x_train[:, 0] > 0.0).astype(float)
    model = BSplineKAN(BSplineKANConfig(width=(4, 16, 1), grid=5, k=3, seed=77))
    model.fit(x_train, y_train, epochs=50, lr=2e-2, val_fraction=0.2)

    x_eval = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, size=(20, 2)),
            np.ones((20, 1)),  # unseen category activates at eval time
            np.ones((20, 1)),  # step jump on near-constant column
        ]
    )
    preds = model.predict(x_eval)
    assert np.all(np.isfinite(preds))
    assert float(np.max(np.abs(preds))) < 5.0

    # Analytical derivatives must remain exact with active_x_mask applied
    value, grad, hess = model.derivatives(x_eval[:6])
    assert grad.shape == (6, 4)
    assert np.allclose(grad[:, 2], 0.0, atol=1e-12)
    eps = 1e-5
    for axis in (0, 1, 3):
        delta = np.zeros_like(x_eval[:6])
        delta[:, axis] = eps
        fd_grad = (model.predict(x_eval[:6] + delta) - model.predict(x_eval[:6] - delta)) / (2.0 * eps)
        assert np.max(np.abs(grad[:, axis] - fd_grad)) < 1e-5
        fd_hess = (model.gradient(x_eval[:6] + delta) - model.gradient(x_eval[:6] - delta)) / (2.0 * eps)
        assert np.max(np.abs(hess[:, :, axis] - fd_hess)) < 1e-4
