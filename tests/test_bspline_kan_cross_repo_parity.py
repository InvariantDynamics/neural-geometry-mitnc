"""Cross-repository parity contract for the shared B-spline KAN / MFKAN core.

The neural-geometry, DKM, and Orion Cartography Suite repositories carry copies of
the same pure-NumPy B-spline KAN implementation.  This module pins:

* the exact byte hash shared by the three copies,
* the canonical public interface and basis-credit schema identifiers,
* numerical parity of basis evaluation, fitting, multi-fidelity calibration,
  sparse basis-credit diagnostics, straight-through firing-rate capping, and
  state-dict round-trips.

Repo-local assertions always run.  Cross-repo assertions compare against each
sibling worktree that is present on disk and skip only the missing sibling.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "8f802681c395a16307547c9d3b326cb4e48fd07158f109012790abd0e193ac9b"

CANONICAL_EXPORTS = (
    "make_uniform_knots",
    "bspline_basis_and_derivatives",
    "BSplineKANConfig",
    "BSplineKAN",
    "MultiFidelityKANConfig",
    "MultiFidelityKAN",
)
BASIS_CREDIT_SCHEMA_VERSION = "sno.bspline_basis_credit.v1"
MFKAN_BASIS_CREDIT_SCHEMA_VERSION = "sno.mfkan_basis_credit.v1"

# NG-2d names the binary objective "bernoulli"; the locked B-spline core validates
# {"mse", "binary_cross_entropy"} and neural-geometry's NG-2d variant table maps
# "bernoulli" to "binary_cross_entropy".  Preserve the request-side alias here.
OBJECTIVE_ALIASES = {"bernoulli": "binary_cross_entropy"}

_LOCAL_CANDIDATES = (
    REPO_ROOT / "src/neural_geometry/bspline_mfkan.py",
)
LOCAL_PATH = next(path for path in _LOCAL_CANDIDATES if path.exists())
SIBLING_ROOT = REPO_ROOT.parent
MODULE_PATHS = {
    "orion-cartography-suite": (
        SIBLING_ROOT / "orion-cartography-suite/src/orion_suite/surrogate/models/bspline_kan.py"
    ),
    "distributed-knowledge-mesh": (
        SIBLING_ROOT / "distributed-knowledge-mesh/surrogate/models/bspline_kan.py"
    ),
    "neural-geometry": LOCAL_PATH,
}
LOCAL_REPO_KEY = next(
    key for key, path in MODULE_PATHS.items() if path.resolve() == LOCAL_PATH.resolve()
)
SIBLING_KEYS = tuple(key for key in MODULE_PATHS if key != LOCAL_REPO_KEY)


def _path_for(repo_key: str) -> Path:
    return LOCAL_PATH if repo_key == LOCAL_REPO_KEY else MODULE_PATHS[repo_key]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _load_module(repo_key: str) -> Any:
    path = _path_for(repo_key)
    unique_name = f"_ic_kan_parity_{repo_key.replace('-', '_')}_{_sha256(path)[:12]}"
    spec = importlib.util.spec_from_file_location(unique_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before exec so @dataclass can resolve annotations via sys.modules.
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module


def _basis_points() -> np.ndarray:
    return np.array(
        [
            [-0.93, 0.11],
            [-0.77, -0.41],
            [-0.41, 0.63],
            [-0.05, -0.83],
            [0.33, 0.27],
            [0.71, -0.19],
            [0.91, 0.55],
        ],
        dtype=np.float64,
    )


def _dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261225)
    x = rng.uniform(-1.0, 1.0, size=(80, 2))
    y = np.sin(1.4 * x[:, 0]) * np.cos(1.1 * x[:, 1]) + 0.2 * x[:, 0]
    y_binary = np.clip(0.5 + 0.4 * np.sin(1.3 * x[:, 0]) * np.cos(x[:, 1]), 0.0, 1.0)
    points = rng.uniform(-0.8, 0.8, size=(10, 2))
    return x, y, y_binary, points


def _reference_bspline_basis(x: np.ndarray, knots: np.ndarray, k: int) -> np.ndarray:
    """Independent Cox-de Boor recursion per basis function (no vectorized helper)."""
    t = np.asarray(knots, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    n_basis = int(t.size - k - 1)

    def basis(index: int, degree: int, samples: np.ndarray) -> np.ndarray:
        if degree == 0:
            return ((samples >= t[index]) & (samples < t[index + 1])).astype(np.float64)
        out = np.zeros_like(samples, dtype=np.float64)
        d1 = t[index + degree] - t[index]
        if d1 != 0.0:
            out = out + ((samples - t[index]) / d1) * basis(index, degree - 1, samples)
        d2 = t[index + degree + 1] - t[index + 1]
        if d2 != 0.0:
            out = out + ((t[index + degree + 1] - samples) / d2) * basis(
                index + 1, degree - 1, samples
            )
        return out

    result = np.zeros(x_arr.shape + (n_basis,), dtype=np.float64)
    for i in range(n_basis):
        result[..., i] = basis(i, k, x_arr)
    return result


def _credit_summary(report: dict[str, Any]) -> dict[str, float]:
    spline = report["summary"]["spline"]
    return {
        "top_10_credit_share": float(spline["top_10_credit_share"]),
        "neurons_for_80pct_credit": float(spline["neurons_for_80pct_credit"]),
        "dense_neuron_fraction": float(spline["dense_neuron_fraction"]),
    }


def _capped_config(module: Any, objective: str) -> Any:
    return module.BSplineKANConfig(
        width=(2, 8, 1),
        grid=5,
        k=3,
        seed=7,
        firing_rate_cap=0.5,
        firing_rate_cap_weight=5.0,
        objective=objective,
    )


def _construct_capped_model(module: Any) -> tuple[Any, str]:
    requested = "bernoulli"
    try:
        return module.BSplineKAN(_capped_config(module, requested)), requested
    except ValueError as exc:
        if "objective must be" not in str(exc):
            raise
        resolved = OBJECTIVE_ALIASES[requested]
        return module.BSplineKAN(_capped_config(module, resolved)), resolved


@lru_cache(maxsize=None)
def _compute_results(repo_key: str) -> dict[str, Any]:
    module = _load_module(repo_key)
    x, y, y_binary, points = _dataset()

    knots = module.make_uniform_knots(5, 3, (-1.0, 1.0))
    basis, d1, d2 = module.bspline_basis_and_derivatives(_basis_points(), knots, 3)

    kan_config = module.BSplineKANConfig(width=(2, 8, 1), grid=5, k=3, seed=7)
    kan = module.BSplineKAN(kan_config)
    kan.fit(x, y, epochs=30, lr=2e-2, val_fraction=0.2)
    kan_pred = kan.predict(points)
    kan_state = kan.state_dict()
    kan_credit = _credit_summary(kan.basis_credit_report(points))

    mf_config = module.MultiFidelityKANConfig(
        in_dim=2,
        low_width_hidden=4,
        corr_width_hidden=8,
        delta_width_hidden=8,
        low_grid=4,
        high_grid=5,
        k=3,
        seed=7,
    )
    mf = module.MultiFidelityKAN(mf_config)
    mf_summary = mf.fit_multifidelity(
        x[:50], y[:50], x[50:], y[50:], epochs_low=20, epochs_high=25, lr=2e-2
    )
    mf_pred, mf_unc = mf.predict_with_uncertainty(points)
    mf_credit = _credit_summary(mf.basis_credit_report(points))

    capped, resolved_objective = _construct_capped_model(module)
    capped.fit(x, y_binary, epochs=30, lr=2e-2, val_fraction=0.2)
    capped_pred = capped.predict(points)

    restored_kan = module.BSplineKAN(kan_config)
    restored_kan.load_state_dict(kan_state)
    restored_kan_pred = restored_kan.predict(points)

    restored_mf = module.MultiFidelityKAN(mf_config)
    restored_mf.load_state_dict(mf.state_dict())
    restored_mf_pred = restored_mf.predict(points)

    return {
        "basis": basis,
        "d1": d1,
        "d2": d2,
        "kan_pred": kan_pred,
        "kan_state": kan_state,
        "kan_credit": kan_credit,
        "mf_pred": mf_pred,
        "mf_unc": mf_unc,
        "mf_coverage": float(mf.empirical_1sigma_coverage),
        "mf_val_rmse": float(mf.val_rmse),
        "mf_summary": mf_summary,
        "mf_credit": mf_credit,
        "capped_pred": capped_pred,
        "capped_penalty": float(capped.last_firing_rate_cap_penalty),
        "capped_objective": resolved_objective,
        "capped_config_objective": str(capped.config.objective),
        "restored_kan_pred": restored_kan_pred,
        "restored_mf_pred": restored_mf_pred,
    }


# ---------------------------------------------------------------------------
# Repo-local assertions (never skipped)
# ---------------------------------------------------------------------------


def test_local_module_sha256_matches_contract() -> None:
    assert _sha256(LOCAL_PATH) == EXPECTED_SHA256


def test_local_module_exports_canonical_interface() -> None:
    module = _load_module(LOCAL_REPO_KEY)
    for name in CANONICAL_EXPORTS:
        assert hasattr(module, name), f"missing export: {name}"
    assert module.BASIS_CREDIT_SCHEMA_VERSION == BASIS_CREDIT_SCHEMA_VERSION
    assert module.MFKAN_BASIS_CREDIT_SCHEMA_VERSION == MFKAN_BASIS_CREDIT_SCHEMA_VERSION


def test_local_basis_matches_independent_reimplementation_and_derivatives() -> None:
    module = _load_module(LOCAL_REPO_KEY)
    points = _basis_points()
    knots = module.make_uniform_knots(5, 3, (-1.0, 1.0))
    basis, d1, d2 = module.bspline_basis_and_derivatives(points, knots, 3)

    reference = _reference_bspline_basis(points, knots, 3)
    np.testing.assert_allclose(basis, reference, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(np.sum(basis, axis=-1), 1.0, rtol=0.0, atol=1e-12)

    eps = 1e-5
    b_plus, d1_plus, _ = module.bspline_basis_and_derivatives(points + eps, knots, 3)
    b_minus, d1_minus, _ = module.bspline_basis_and_derivatives(points - eps, knots, 3)
    np.testing.assert_allclose(d1, (b_plus - b_minus) / (2.0 * eps), rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(d2, (d1_plus - d1_minus) / (2.0 * eps), rtol=0.0, atol=1e-5)


def test_local_bspline_kan_fit_predict_and_state_dict_roundtrip() -> None:
    results = _compute_results(LOCAL_REPO_KEY)
    assert np.all(np.isfinite(results["kan_pred"]))
    np.testing.assert_allclose(
        results["kan_pred"], results["restored_kan_pred"], rtol=0.0, atol=1e-12
    )
    assert set(results["kan_state"].keys()) == {
        "layers.0.base_weight",
        "layers.0.spline_weight",
        "layers.0.bias",
        "layers.1.base_weight",
        "layers.1.spline_weight",
        "layers.1.bias",
        "knots",
        "x_mean",
        "x_scale",
        "active_x_mask",
        "y_mean",
        "y_scale",
    }
    assert math.isfinite(results["mf_val_rmse"])
    assert 0.0 <= results["mf_coverage"] <= 1.0
    assert np.all(np.isfinite(results["mf_unc"]))
    np.testing.assert_allclose(
        results["mf_pred"], results["restored_mf_pred"], rtol=0.0, atol=1e-12
    )


def test_local_basis_credit_report_is_sparse_and_bounded() -> None:
    results = _compute_results(LOCAL_REPO_KEY)
    for credit in (results["kan_credit"], results["mf_credit"]):
        assert 0.0 <= credit["top_10_credit_share"] <= 1.0 + 1e-12
        assert 0.0 <= credit["dense_neuron_fraction"] <= 1.0
        assert credit["neurons_for_80pct_credit"] >= 0.0


def test_local_straight_through_firing_cap_and_bernoulli_objective() -> None:
    module = _load_module(LOCAL_REPO_KEY)
    config = _capped_config(module, "bernoulli")
    assert config.firing_rate_cap == 0.5
    assert config.firing_rate_cap_weight == 5.0
    assert config.objective == "bernoulli"

    results = _compute_results(LOCAL_REPO_KEY)
    assert results["capped_objective"] in {"bernoulli", "binary_cross_entropy"}
    if results["capped_objective"] != "bernoulli":
        assert results["capped_objective"] == OBJECTIVE_ALIASES["bernoulli"]
        with pytest.raises(ValueError, match="objective must be 'mse' or 'binary_cross_entropy'"):
            module.BSplineKAN(config)
    assert results["capped_config_objective"] == results["capped_objective"]
    assert math.isfinite(results["capped_penalty"])
    assert results["capped_penalty"] >= 0.0
    assert np.all(np.isfinite(results["capped_pred"]))


# ---------------------------------------------------------------------------
# Cross-repo assertions (skipped only when a sibling tree is absent)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("repo_key", SIBLING_KEYS)
def test_cross_repo_module_sha256(repo_key: str) -> None:
    path = MODULE_PATHS[repo_key]
    if not path.exists():
        pytest.skip(f"sibling module not present: {path}")
    assert _sha256(path) == EXPECTED_SHA256


@pytest.mark.parametrize("repo_key", SIBLING_KEYS)
def test_cross_repo_canonical_interface_parity(repo_key: str) -> None:
    path = MODULE_PATHS[repo_key]
    if not path.exists():
        pytest.skip(f"sibling module not present: {path}")
    local_module = _load_module(LOCAL_REPO_KEY)
    sibling_module = _load_module(repo_key)
    for name in CANONICAL_EXPORTS:
        assert hasattr(local_module, name)
        assert hasattr(sibling_module, name)
    assert (
        sibling_module.BASIS_CREDIT_SCHEMA_VERSION
        == local_module.BASIS_CREDIT_SCHEMA_VERSION
        == BASIS_CREDIT_SCHEMA_VERSION
    )
    assert (
        sibling_module.MFKAN_BASIS_CREDIT_SCHEMA_VERSION
        == local_module.MFKAN_BASIS_CREDIT_SCHEMA_VERSION
        == MFKAN_BASIS_CREDIT_SCHEMA_VERSION
    )


@pytest.mark.parametrize("repo_key", SIBLING_KEYS)
def test_cross_repo_basis_evaluation_parity(repo_key: str) -> None:
    path = MODULE_PATHS[repo_key]
    if not path.exists():
        pytest.skip(f"sibling module not present: {path}")
    local = _compute_results(LOCAL_REPO_KEY)
    sibling = _compute_results(repo_key)
    for key in ("basis", "d1", "d2"):
        np.testing.assert_allclose(
            sibling[key], local[key], rtol=0.0, atol=1e-12, err_msg=key
        )


@pytest.mark.parametrize("repo_key", SIBLING_KEYS)
def test_cross_repo_bspline_kan_fit_and_state_dict_parity(repo_key: str) -> None:
    path = MODULE_PATHS[repo_key]
    if not path.exists():
        pytest.skip(f"sibling module not present: {path}")
    local = _compute_results(LOCAL_REPO_KEY)
    sibling = _compute_results(repo_key)
    np.testing.assert_allclose(
        sibling["kan_pred"], local["kan_pred"], rtol=0.0, atol=1e-12
    )
    assert list(sibling["kan_state"].keys()) == list(local["kan_state"].keys())
    for key in local["kan_state"]:
        left = np.asarray(local["kan_state"][key], dtype=np.float64)
        right = np.asarray(sibling["kan_state"][key], dtype=np.float64)
        assert left.shape == right.shape, key
        np.testing.assert_allclose(right, left, rtol=0.0, atol=1e-12, err_msg=key)
    np.testing.assert_allclose(
        sibling["restored_kan_pred"],
        sibling["kan_pred"],
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("repo_key", SIBLING_KEYS)
def test_cross_repo_multifidelity_fit_and_coverage_parity(repo_key: str) -> None:
    path = MODULE_PATHS[repo_key]
    if not path.exists():
        pytest.skip(f"sibling module not present: {path}")
    local = _compute_results(LOCAL_REPO_KEY)
    sibling = _compute_results(repo_key)
    np.testing.assert_allclose(
        sibling["mf_pred"], local["mf_pred"], rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        sibling["mf_unc"], local["mf_unc"], rtol=0.0, atol=1e-12
    )
    assert abs(sibling["mf_val_rmse"] - local["mf_val_rmse"]) <= 1e-12
    assert abs(sibling["mf_coverage"] - local["mf_coverage"]) <= 1e-12
    np.testing.assert_allclose(
        sibling["restored_mf_pred"],
        sibling["mf_pred"],
        rtol=0.0,
        atol=1e-12,
    )


@pytest.mark.parametrize("repo_key", SIBLING_KEYS)
def test_cross_repo_basis_credit_report_parity(repo_key: str) -> None:
    path = MODULE_PATHS[repo_key]
    if not path.exists():
        pytest.skip(f"sibling module not present: {path}")
    local = _compute_results(LOCAL_REPO_KEY)
    sibling = _compute_results(repo_key)
    for group in ("kan_credit", "mf_credit"):
        assert set(sibling[group].keys()) == set(local[group].keys())
        for metric in (
            "top_10_credit_share",
            "neurons_for_80pct_credit",
            "dense_neuron_fraction",
        ):
            assert abs(sibling[group][metric] - local[group][metric]) <= 1e-12, (
                f"{group}.{metric}: {sibling[group][metric]} != {local[group][metric]}"
            )


@pytest.mark.parametrize("repo_key", SIBLING_KEYS)
def test_cross_repo_straight_through_firing_cap_parity(repo_key: str) -> None:
    path = MODULE_PATHS[repo_key]
    if not path.exists():
        pytest.skip(f"sibling module not present: {path}")
    local = _compute_results(LOCAL_REPO_KEY)
    sibling = _compute_results(repo_key)
    assert sibling["capped_objective"] == local["capped_objective"]
    assert math.isfinite(sibling["capped_penalty"])
    assert sibling["capped_penalty"] >= 0.0
    assert abs(sibling["capped_penalty"] - local["capped_penalty"]) <= 1e-12
    np.testing.assert_allclose(
        sibling["capped_pred"], local["capped_pred"], rtol=0.0, atol=1e-12
    )
