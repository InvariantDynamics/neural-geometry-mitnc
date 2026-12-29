from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _silu_and_derivatives(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return SiLU(x), SiLU'(x), and SiLU''(x) analytically."""
    s = _sigmoid(x)
    s1 = s * (1.0 - s)
    val = x * s
    d1 = s + x * s1
    d2 = s1 * (2.0 + x * (1.0 - 2.0 * s))
    return val, d1, d2


def make_uniform_knots(grid: int, k: int, grid_range: tuple[float, float] = (-1.0, 1.0)) -> np.ndarray:
    """Create uniform extended B-spline knot vector of length ``grid + 2*k + 1``."""
    if grid < 1:
        raise ValueError("grid must be >= 1")
    if k < 1:
        raise ValueError("spline order k must be >= 1")
    lo, hi = float(grid_range[0]), float(grid_range[1])
    if hi <= lo:
        raise ValueError("grid_range must satisfy lo < hi")
    h = (hi - lo) / float(grid)
    indices = np.arange(-k, grid + k + 1, dtype=np.float64)
    return lo + indices * h


def bspline_basis_and_derivatives(
    x: np.ndarray,
    knots: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate B-spline basis B_{i,k}(x) and exact analytical 1st & 2nd derivatives.

    Uses vectorized Cox-de Boor recursion over arbitrary leading batch shape ``...``.

    Parameters
    ----------
    x:
        Input array of shape ``(..., d)`` (or any shape).
    knots:
        1D knot vector of shape ``(G + 2*k + 1,)``.
    k:
        Spline degree (``k=3`` for cubic B-splines).

    Returns
    -------
    basis, d1_basis, d2_basis:
        Each of shape ``(*x.shape, G + k)``.
    """
    t = np.asarray(knots, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError("knots must be 1D")
    n_knots = t.shape[0]
    n_basis = n_knots - k - 1
    if n_basis < 1:
        raise ValueError("knot vector too short for spline degree k")

    x_arr = np.asarray(x, dtype=np.float64)
    domain_lo = float(t[k])
    domain_hi = float(t[n_knots - k - 1])
    # Clamp strictly inside the active domain so spline values remain well-defined;
    # keep indicator of points inside the domain so exterior derivatives vanish cleanly.
    inside = (x_arr >= domain_lo) & (x_arr <= domain_hi)
    x_clamped = np.clip(x_arr, domain_lo, domain_hi)
    xv = x_clamped[..., None]  # (..., 1)

    # Degree 0 basis: shape (*x.shape, n_knots - 1)
    left = t[:-1]
    right = t[1:]
    B = ((xv >= left) & (xv < right)).astype(np.float64)
    # Include the right boundary x == domain_hi in the final active interval (index n_basis - 1)
    at_right = x_clamped == domain_hi
    if np.any(at_right):
        B[..., n_basis - 1] = np.where(at_right, 1.0, B[..., n_basis - 1])

    B_km2: np.ndarray | None = None
    B_km1: np.ndarray | None = None

    for p in range(1, k + 1):
        if p == k - 1:
            B_km2 = B
        if p == k:
            B_km1 = B
        n_curr = n_knots - p - 1
        t_i = t[:n_curr]
        t_ip = t[p : p + n_curr]
        t_i1 = t[1 : 1 + n_curr]
        t_ip1 = t[p + 1 : p + 1 + n_curr]

        denom1 = t_ip - t_i
        denom2 = t_ip1 - t_i1

        term1 = np.where(denom1 > 0.0, (xv - t_i) / np.where(denom1 > 0.0, denom1, 1.0), 0.0) * B[..., :n_curr]
        term2 = np.where(denom2 > 0.0, (t_ip1 - xv) / np.where(denom2 > 0.0, denom2, 1.0), 0.0) * B[..., 1 : n_curr + 1]
        B = term1 + term2

    # Exact 1st derivative from degree k-1 basis:
    # B'_{i,k}(x) = k / (t_{i+k} - t_i) * B_{i,k-1}(x) - k / (t_{i+k+1} - t_{i+1}) * B_{i+1,k-1}(x)
    assert B_km1 is not None
    t_i = t[:n_basis]
    t_ik = t[k : k + n_basis]
    t_i1 = t[1 : 1 + n_basis]
    t_ik1 = t[k + 1 : k + 1 + n_basis]

    d1_denom1 = t_ik - t_i
    d1_denom2 = t_ik1 - t_i1
    c1_left = np.where(d1_denom1 > 0.0, float(k) / np.where(d1_denom1 > 0.0, d1_denom1, 1.0), 0.0)
    c1_right = np.where(d1_denom2 > 0.0, float(k) / np.where(d1_denom2 > 0.0, d1_denom2, 1.0), 0.0)
    d1 = c1_left * B_km1[..., :n_basis] - c1_right * B_km1[..., 1 : n_basis + 1]

    # Exact 2nd derivative from degree k-2 basis (when k >= 2):
    if k >= 2:
        assert B_km2 is not None
        n_km1 = n_basis + 1
        t2_i = t[:n_km1]
        t2_ikm1 = t[k - 1 : k - 1 + n_km1]
        t2_i1 = t[1 : 1 + n_km1]
        t2_ik = t[k : k + n_km1]

        d2_denom1 = t2_ikm1 - t2_i
        d2_denom2 = t2_ik - t2_i1
        c2_left = np.where(d2_denom1 > 0.0, float(k - 1) / np.where(d2_denom1 > 0.0, d2_denom1, 1.0), 0.0)
        c2_right = np.where(d2_denom2 > 0.0, float(k - 1) / np.where(d2_denom2 > 0.0, d2_denom2, 1.0), 0.0)
        d1_km1 = c2_left * B_km2[..., :n_km1] - c2_right * B_km2[..., 1 : n_km1 + 1]
        d2 = c1_left * d1_km1[..., :n_basis] - c1_right * d1_km1[..., 1 : n_basis + 1]
    else:
        d2 = np.zeros_like(d1)

    if not np.all(inside):
        mask = inside[..., None]
        d1 = np.where(mask, d1, 0.0)
        d2 = np.where(mask, d2, 0.0)

    return B, d1, d2


BASIS_CREDIT_SCHEMA_VERSION = "sno.bspline_basis_credit.v1"
MFKAN_BASIS_CREDIT_SCHEMA_VERSION = "sno.mfkan_basis_credit.v1"
DEFAULT_BASIS_FIRING_EPSILON = 1e-12
DEFAULT_DENSE_FIRING_RATE_THRESHOLD = 0.20


def _neurons_for_credit(credit_shares: np.ndarray, target: float = 0.8) -> int:
    if credit_shares.size == 0:
        return 0
    ordered = np.sort(np.asarray(credit_shares, dtype=np.float64))[::-1]
    cumulative = np.cumsum(ordered)
    return int(np.searchsorted(cumulative, float(target) - 1e-12) + 1)


def _summarize_credit(
    firing_rates: np.ndarray,
    credit_shares: np.ndarray,
    *,
    dense_rate_threshold: float,
) -> dict[str, Any]:
    firing = np.asarray(firing_rates, dtype=np.float64).reshape(-1)
    credit = np.asarray(credit_shares, dtype=np.float64).reshape(-1)
    count = int(firing.size)
    if count == 0:
        return {
            "neuron_count": 0,
            "median_firing_rate": 0.0,
            "max_firing_rate": 0.0,
            "credit_weighted_firing_rate": 0.0,
            "dense_neuron_fraction": 0.0,
            "credit_from_dense_neurons": 0.0,
            "top_10_credit_share": 0.0,
            "neurons_for_80pct_credit": 0,
        }
    total_credit = float(np.sum(credit))
    normalized_credit = credit / total_credit if total_credit > 0.0 else np.zeros_like(credit)
    dense_mask = firing >= float(dense_rate_threshold)
    return {
        "neuron_count": count,
        "median_firing_rate": float(np.median(firing)),
        "max_firing_rate": float(np.max(firing)),
        "credit_weighted_firing_rate": float(np.sum(normalized_credit * firing)),
        "dense_neuron_fraction": float(np.mean(dense_mask)),
        "credit_from_dense_neurons": float(np.sum(normalized_credit[dense_mask])),
        "top_10_credit_share": float(np.sum(np.sort(normalized_credit)[::-1][:10])),
        "neurons_for_80pct_credit": _neurons_for_credit(normalized_credit, 0.8),
    }


@dataclass(frozen=True)
class BSplineKANConfig:
    width: tuple[int, ...] = (2, 16, 1)
    grid: int = 5
    k: int = 3
    seed: int = 42
    grid_range: tuple[float, float] = (-1.25, 1.25)
    l2_reg: float = 1e-4
    smoothness_reg: float = 1e-4
    hidden_sparsity_l1: float = 0.0
    firing_rate_cap: float = 0.0
    firing_rate_cap_weight: float = 0.0
    firing_rate_threshold: float = 1e-12
    objective: str = "mse"


class BSplineKAN:
    """Vectorized pure-NumPy B-Spline Kolmogorov-Arnold Network with exact analytical derivatives.

    Each layer maps ``z_in -> z_out`` via univariate edge activations:
        phi_{o,i}(u) = base_weight[o, i] * silu(u) + sum_m spline_weight[o, i, m] * B_{m,k}(u)
    """

    def __init__(self, config: BSplineKANConfig | None = None) -> None:
        self.config = config or BSplineKANConfig()
        if len(self.config.width) < 2:
            raise ValueError("width must have at least 2 entries (in_dim, out_dim)")
        if not 0.0 <= float(self.config.firing_rate_cap) <= 1.0:
            raise ValueError("firing_rate_cap must lie in [0, 1]")
        if float(self.config.firing_rate_cap_weight) < 0.0:
            raise ValueError("firing_rate_cap_weight must be nonnegative")
        if float(self.config.firing_rate_threshold) < 0.0:
            raise ValueError("firing_rate_threshold must be nonnegative")
        if str(self.config.objective).strip().lower() not in {"mse", "binary_cross_entropy"}:
            raise ValueError("objective must be 'mse' or 'binary_cross_entropy'")
        self.width = tuple(int(w) for w in self.config.width)
        self.grid = int(self.config.grid)
        self.k = int(self.config.k)
        self.n_basis = self.grid + self.k
        self.knots = make_uniform_knots(self.grid, self.k, self.config.grid_range)

        self._rng = np.random.default_rng(int(self.config.seed))
        self.layers: list[dict[str, np.ndarray]] = []
        for idx in range(len(self.width) - 1):
            d_in = self.width[idx]
            d_out = self.width[idx + 1]
            scale_base = math.sqrt(1.0 / max(d_in, 1))
            scale_spline = 0.1 / math.sqrt(max(d_in * self.n_basis, 1))
            self.layers.append(
                {
                    "base_weight": self._rng.normal(0.0, scale_base, size=(d_out, d_in)).astype(np.float64),
                    "spline_weight": self._rng.normal(0.0, scale_spline, size=(d_out, d_in, self.n_basis)).astype(np.float64),
                    "bias": np.zeros((d_out,), dtype=np.float64),
                }
            )

        self.x_mean = np.zeros((self.width[0],), dtype=np.float64)
        self.x_scale = np.ones((self.width[0],), dtype=np.float64)
        self.active_x_mask = np.ones((self.width[0],), dtype=np.float64)
        self.y_mean = np.zeros((self.width[-1],), dtype=np.float64)
        self.y_scale = np.ones((self.width[-1],), dtype=np.float64)

        self.last_train_mse: float = float("nan")
        self.last_val_rmse: float = float("nan")
        self.last_fit_latency_ms: float = 0.0
        self.last_firing_rate_cap_penalty: float = 0.0
        self.last_max_hidden_firing_rate: float = 0.0

    def _normalize_x(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        return ((x_arr - self.x_mean) / self.x_scale) * self.active_x_mask

    def _forward_with_cache(
        self,
        x_norm: np.ndarray,
        hidden_masks: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
        z = x_norm
        caches: list[dict[str, np.ndarray]] = []
        for layer_index, layer in enumerate(self.layers):
            silu_val, silu_d1, silu_d2 = _silu_and_derivatives(z)
            B, d1_B, d2_B = bspline_basis_and_derivatives(z, self.knots, self.k)
            w_base = layer["base_weight"]  # (d_out, d_in)
            w_spline = layer["spline_weight"]  # (d_out, d_in, M)
            bias = layer["bias"]  # (d_out,)

            base_out = silu_val @ w_base.T  # (N, d_out)
            spline_out = np.einsum("nim,oim->no", B, w_spline)
            z_next = base_out + spline_out + bias[None, :]
            if hidden_masks is not None and layer_index < len(self.layers) - 1:
                mask = np.asarray(hidden_masks[layer_index], dtype=np.float64)
                if mask.shape != z_next.shape:
                    raise ValueError(
                        f"hidden mask shape mismatch at layer {layer_index}: "
                        f"expected {z_next.shape}, got {mask.shape}"
                    )
                z_next = z_next * mask

            caches.append(
                {
                    "z_in": z,
                    "z_out": z_next,
                    "silu_val": silu_val,
                    "silu_d1": silu_d1,
                    "silu_d2": silu_d2,
                    "B": B,
                    "d1_B": d1_B,
                    "d2_B": d2_B,
                }
            )
            z = z_next
        return z, caches

    def _solve_output_layer_ridge(self, h_in: np.ndarray, y_norm: np.ndarray, ridge: float) -> None:
        """Closed-form ridge solve for final KAN layer given hidden activations."""
        last = self.layers[-1]
        d_in = h_in.shape[1]
        silu_val, _, _ = _silu_and_derivatives(h_in)
        B, _, _ = bspline_basis_and_derivatives(h_in, self.knots, self.k)
        # Feature matrix: [silu(h_in), B(h_in).reshape(N, d_in*M), 1]
        n = h_in.shape[0]
        feat = np.concatenate(
            [
                silu_val,
                B.reshape(n, d_in * self.n_basis),
                np.ones((n, 1), dtype=np.float64),
            ],
            axis=1,
        )
        p = feat.shape[1]
        base_ridge = float(ridge)
        spline_ridge = float(ridge)
        if p > n:
            # Small-sample regime (p > n): empty hidden B-spline knots have
            # near-zero support on h_in and otherwise oscillate wildly out-of-sample.
            ratio = float(p) / float(max(n, 1))
            base_ridge = max(base_ridge, 2e-2 * ratio)
            spline_ridge = max(spline_ridge, 0.25 * ratio)
        reg = np.full((p,), spline_ridge, dtype=np.float64)
        reg[:d_in] = base_ridge
        reg[-1] = 1e-6  # minimal penalty on bias
        a = feat.T @ feat + np.diag(reg)
        b = feat.T @ y_norm  # (p, d_out)
        try:
            sol = np.linalg.solve(a, b)
        except np.linalg.LinAlgError:
            sol = np.linalg.lstsq(a, b, rcond=None)[0]
        # sol shape: (p, d_out)
        last["base_weight"] = sol[:d_in, :].T.copy()
        last["spline_weight"] = sol[d_in : d_in + d_in * self.n_basis, :].T.reshape(
            self.width[-1], d_in, self.n_basis
        ).copy()
        last["bias"] = sol[-1, :].copy()

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 120,
        lr: float = 2e-2,
        val_fraction: float = 0.2,
        temporal_split: bool = False,
        offset: np.ndarray | None = None,
    ) -> float:
        """Fit B-Spline KAN with Adam + exact analytical backprop and held-out validation split.

        ``objective="binary_cross_entropy"`` trains the raw output as a logit against
        labels in ``[0, 1]``. The optional ``offset`` is added to the logit for every
        sample and is used for additive residual-logit MFKAN training.
        """
        t0 = time.perf_counter()
        objective = str(self.config.objective).strip().lower()
        x_arr = np.asarray(x_train, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(-1, self.width[0])
        y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1, self.width[-1])
        n = x_arr.shape[0]
        if n == 0:
            raise ValueError("x_train must be non-empty")
        if objective == "binary_cross_entropy":
            if np.any((y_arr < 0.0) | (y_arr > 1.0)):
                raise ValueError("binary_cross_entropy objective requires labels in [0, 1]")
            if offset is not None:
                offset_arr = np.asarray(offset, dtype=np.float64).reshape(-1, self.width[-1])
                if offset_arr.shape[0] != n:
                    raise ValueError("offset must have one row per training sample")
            else:
                offset_arr = None
        else:
            if offset is not None:
                raise ValueError("offset is only supported for binary_cross_entropy objective")
            offset_arr = None

        # Deterministic held-out split when sufficient samples exist
        use_val = (val_fraction > 0.0) and (n >= 5)
        if use_val:
            n_val = max(1, int(round(n * float(val_fraction))))
            n_val = min(n_val, n - 1)
            if temporal_split:
                tr_idx = np.arange(0, n - n_val, dtype=int)
                va_idx = np.arange(n - n_val, n, dtype=int)
            else:
                split_rng = np.random.default_rng(int(self.config.seed) + 7919)
                perm = split_rng.permutation(n)
                va_idx = perm[:n_val]
                tr_idx = perm[n_val:]
        else:
            tr_idx = np.arange(n, dtype=int)
            va_idx = np.arange(0, dtype=int)

        x_tr_raw, y_tr_raw = x_arr[tr_idx], y_arr[tr_idx]
        x_va_raw, y_va_raw = x_arr[va_idx], y_arr[va_idx]
        offset_tr = offset_arr[tr_idx] if offset_arr is not None else None
        offset_va = offset_arr[va_idx] if offset_arr is not None else None

        # Fit normalization strictly on training split (zero leakage!)
        self.x_mean = np.mean(x_tr_raw, axis=0)
        x_std = np.std(x_tr_raw, axis=0)
        x_max_abs = np.max(np.abs(x_tr_raw - self.x_mean), axis=0)
        # Mask constant training columns so unseen one-hot categories cannot activate
        # untrained random weights out-of-sample, and floor x_scale to prevent 1/eps blowup.
        self.active_x_mask = (x_max_abs >= 1e-8).astype(np.float64)
        min_scale = np.maximum(0.25 * np.maximum(np.abs(self.x_mean), 1.0), 0.25)
        x_scale = np.maximum(x_max_abs, np.maximum(2.0 * x_std, min_scale))
        self.x_scale = np.where(self.active_x_mask > 0.5, x_scale, 1.0)

        if objective == "binary_cross_entropy":
            self.y_mean = np.zeros((self.width[-1],), dtype=np.float64)
            self.y_scale = np.ones((self.width[-1],), dtype=np.float64)
        else:
            self.y_mean = np.mean(y_tr_raw, axis=0)
            y_std = np.std(y_tr_raw, axis=0)
            self.y_scale = np.where(y_std < 1e-6, 1.0, y_std)

        x_tr = self._normalize_x(x_tr_raw)
        y_tr = (
            y_tr_raw
            if objective == "binary_cross_entropy"
            else (y_tr_raw - self.y_mean) / self.y_scale
        )
        x_va = self._normalize_x(x_va_raw) if use_val else np.empty((0, self.width[0]))

        # Warm-start readout layer with exact ridge regression. For the additive
        # residual-logit model (offset provided) keep the small random init instead
        # so the residual model starts centered near zero.
        if objective == "mse" or offset_tr is None:
            _, init_caches = self._forward_with_cache(x_tr)
            h_last = init_caches[-1]["z_in"]
            self._solve_output_layer_ridge(h_last, y_tr, ridge=max(float(self.config.l2_reg) * 10.0, 1e-3))

        # Adam state
        m_state: list[dict[str, np.ndarray]] = []
        v_state: list[dict[str, np.ndarray]] = []
        for layer in self.layers:
            m_state.append({k: np.zeros_like(v) for k, v in layer.items()})
            v_state.append({k: np.zeros_like(v) for k, v in layer.items()})

        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        l2 = float(self.config.l2_reg)
        smooth = float(self.config.smoothness_reg)
        hidden_sparsity = float(self.config.hidden_sparsity_l1)
        firing_rate_cap = float(self.config.firing_rate_cap)
        firing_rate_cap_weight = float(self.config.firing_rate_cap_weight)
        firing_rate_threshold = float(self.config.firing_rate_threshold)
        n_tr = float(len(tr_idx))

        best_val = float("inf")
        best_layers: list[dict[str, np.ndarray]] | None = None
        steps = max(1, int(epochs))

        for step in range(1, steps + 1):
            pred_norm, caches = self._forward_with_cache(x_tr)
            if objective == "binary_cross_entropy":
                total_logits = pred_norm * self.y_scale + self.y_mean
                if offset_tr is not None:
                    total_logits = total_logits + offset_tr
                g = (_sigmoid(total_logits) - y_tr) / n_tr
            else:
                diff = pred_norm - y_tr  # (N_tr, d_out)
                g = (2.0 / n_tr) * diff
            step_max_hidden_firing_rate = 0.0

            # Backpropagate analytically through every layer
            grads: list[dict[str, np.ndarray]] = [{} for _ in self.layers]
            for ell in range(len(self.layers) - 1, -1, -1):
                layer = self.layers[ell]
                cache = caches[ell]
                w_base = layer["base_weight"]
                w_spline = layer["spline_weight"]

                g_bias = np.sum(g, axis=0)
                g_base = g.T @ cache["silu_val"] + 2.0 * l2 * w_base
                g_spline = np.einsum("no,nim->oim", g, cache["B"]) + 2.0 * l2 * w_spline

                # 2nd-order finite-difference spline coefficient smoothness penalty
                if smooth > 0.0 and self.n_basis >= 3:
                    d2_c = w_spline[:, :, 2:] - 2.0 * w_spline[:, :, 1:-1] + w_spline[:, :, :-2]
                    g_spline[:, :, 2:] += 2.0 * smooth * d2_c
                    g_spline[:, :, 1:-1] -= 4.0 * smooth * d2_c
                    g_spline[:, :, :-2] += 2.0 * smooth * d2_c

                grads[ell] = {
                    "base_weight": g_base,
                    "spline_weight": g_spline,
                    "bias": g_bias,
                }

                if ell > 0:
                    # Edge derivative phi'_{o,i}(z_i) = w_base[o,i]*silu'(z_i) + sum_m w_spline[o,i,m]*B'_{i,m}(z_i)
                    phi_d1 = (
                        w_base[None, :, :] * cache["silu_d1"][:, None, :]
                        + np.einsum("oim,nim->noi", w_spline, cache["d1_B"])
                    )
                    g = np.einsum("no,noi->ni", g, phi_d1)
                    if hidden_sparsity > 0.0:
                        # L1 penalty on hidden activations.
                        g = g + hidden_sparsity * np.sign(cache["z_in"]) / float(cache["z_in"].size)
                    hidden = cache["z_in"]
                    active = hidden > firing_rate_threshold
                    firing_rates = np.mean(active, axis=0)
                    step_max_hidden_firing_rate = max(
                        step_max_hidden_firing_rate, float(np.max(firing_rates))
                    )
                    if firing_rate_cap_weight > 0.0 and firing_rate_cap > 0.0:
                        # Straight-through firing-rate cap: penalize hidden units whose
                        # firing rate (z > threshold) exceeds the configured cap.
                        excess = np.maximum(firing_rates - firing_rate_cap, 0.0)
                        if np.any(excess > 0.0):
                            n_samples = max(hidden.shape[0], 1)
                            n_units = max(hidden.shape[1], 1)
                            straight_through = active.astype(np.float64)
                            g = g + (
                                firing_rate_cap_weight
                                * (2.0 / float(n_units))
                                * excess[None, :]
                                * straight_through
                                / float(n_samples)
                            )
                            self.last_firing_rate_cap_penalty = float(
                                firing_rate_cap_weight * np.mean(excess * excess)
                            )
                        else:
                            self.last_firing_rate_cap_penalty = 0.0
                    else:
                        self.last_firing_rate_cap_penalty = 0.0

            # Cosine-annealed Adam step
            lr_step = float(lr) * (0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1))))
            lr_step = max(lr_step, float(lr) * 0.1)
            bc1 = 1.0 - (beta1 ** step)
            bc2 = 1.0 - (beta2 ** step)

            for ell, layer in enumerate(self.layers):
                for key in ("base_weight", "spline_weight", "bias"):
                    grad_val = np.clip(grads[ell][key], -10.0, 10.0)
                    m_state[ell][key] = beta1 * m_state[ell][key] + (1.0 - beta1) * grad_val
                    v_state[ell][key] = beta2 * v_state[ell][key] + (1.0 - beta2) * (grad_val * grad_val)
                    m_hat = m_state[ell][key] / bc1
                    v_hat = v_state[ell][key] / bc2
                    layer[key] -= lr_step * m_hat / (np.sqrt(v_hat) + eps_adam)
            self.last_max_hidden_firing_rate = float(step_max_hidden_firing_rate)

            if use_val and (step % 10 == 0 or step == steps):
                va_pred_norm, _ = self._forward_with_cache(x_va)
                va_pred = va_pred_norm * self.y_scale + self.y_mean
                if objective == "binary_cross_entropy":
                    if offset_va is not None:
                        va_pred = va_pred + offset_va
                    va_prob = _sigmoid(va_pred)
                    va_loss = float(
                        -np.mean(
                            y_va_raw * np.log(np.clip(va_prob, 1e-12, 1.0))
                            + (1.0 - y_va_raw) * np.log(np.clip(1.0 - va_prob, 1e-12, 1.0))
                        )
                    )
                    if va_loss < best_val:
                        best_val = va_loss
                        best_layers = [
                            {k: v.copy() for k, v in layer.items()} for layer in self.layers
                        ]
                else:
                    va_rmse = float(np.sqrt(np.mean((va_pred - y_va_raw) ** 2)))
                    if va_rmse < best_val:
                        best_val = va_rmse
                        best_layers = [
                            {k: v.copy() for k, v in layer.items()} for layer in self.layers
                        ]

        if best_layers is not None:
            self.layers = best_layers

        if objective == "mse":
            # Final ridge polish on readout layer if it improves validation (or training when no val)
            _, post_caches = self._forward_with_cache(x_tr)
            saved_last = {k: v.copy() for k, v in self.layers[-1].items()}
            self._solve_output_layer_ridge(post_caches[-1]["z_in"], y_tr, ridge=max(l2, 1e-4))
            if use_val:
                va_pred_norm, _ = self._forward_with_cache(x_va)
                va_pred = va_pred_norm * self.y_scale + self.y_mean
                polished_val = float(np.sqrt(np.mean((va_pred - y_va_raw) ** 2)))
                if polished_val <= best_val:
                    best_val = polished_val
                else:
                    self.layers[-1] = saved_last

        tr_pred_norm, _ = self._forward_with_cache(x_tr)
        tr_pred = tr_pred_norm * self.y_scale + self.y_mean
        if objective == "binary_cross_entropy":
            train_mse = float(np.mean((_sigmoid(tr_pred) - y_tr_raw) ** 2))
            self.last_train_mse = train_mse
            if use_val:
                va_pred_norm, _ = self._forward_with_cache(x_va)
                va_pred = va_pred_norm * self.y_scale + self.y_mean
                if offset_va is not None:
                    va_pred = va_pred + offset_va
                va_prob = _sigmoid(va_pred)
                self.last_val_rmse = float(np.sqrt(np.mean((va_prob - y_va_raw) ** 2)))
            else:
                self.last_val_rmse = float(math.sqrt(max(train_mse, 0.0)))
        else:
            train_mse = float(np.mean((tr_pred - y_tr_raw) ** 2))
            self.last_train_mse = train_mse
            self.last_val_rmse = (
                float(best_val) if use_val else float(math.sqrt(max(train_mse, 0.0)))
            )
        self.last_fit_latency_ms = (time.perf_counter() - t0) * 1000.0
        return train_mse

    def _predict_with_hidden_masks(
        self,
        x: np.ndarray,
        hidden_masks: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        x_norm = self._normalize_x(x)
        out_norm, _ = self._forward_with_cache(x_norm, hidden_masks=hidden_masks)
        out = out_norm * self.y_scale + self.y_mean
        if self.width[-1] == 1:
            return out.reshape(-1)
        return out

    def _hidden_activations(self, x: np.ndarray) -> list[np.ndarray]:
        x_norm = self._normalize_x(x)
        _, caches = self._forward_with_cache(x_norm)
        return [caches[index]["z_out"] for index in range(len(self.layers) - 1)]

    def activation_band_ablation(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        *,
        quantiles: tuple[float, ...] = (0.5, 0.75, 0.9, 0.95, 0.99),
    ) -> dict[str, Any]:
        """Drop hidden activations by magnitude band and report prediction impact.

        Separates ``keep >= threshold`` from ``drop only this band`` analogous to
        the activation-band causal-credit table in Goodfire's attention-neuron
        work. Read-only: the model is not modified.
        """

        quantile_values = [float(q) for q in quantiles]
        if any(not 0.0 < q < 1.0 for q in quantile_values):
            raise ValueError("quantiles must all lie strictly inside (0, 1)")
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        y_arr = None if y is None else np.asarray(y, dtype=np.float64).reshape(-1)
        if y_arr is not None and y_arr.shape[0] != x_arr.shape[0]:
            raise ValueError("y must have the same number of samples as x")

        base_pred = self.predict(x_arr)
        hidden = self._hidden_activations(x_arr)
        if not hidden:
            return {
                "schema_version": "sno.bspline_activation_band_ablation.v1",
                "sample_count": int(x_arr.shape[0]),
                "hidden_layer_count": 0,
                "quantiles": quantile_values,
                "thresholds": [],
                "baseline_mse": None,
                "bands": [],
                "keep_above_threshold": [],
            }
        abs_values = np.concatenate([np.abs(item).reshape(-1) for item in hidden])
        thresholds = [float(np.quantile(abs_values, q)) for q in quantile_values]
        total_activations = int(abs_values.size)
        base_mse = (
            float(np.mean((base_pred - y_arr) ** 2)) if y_arr is not None else None
        )

        def _masks_for_band(low: float, high: float) -> list[np.ndarray]:
            masks: list[np.ndarray] = []
            for item in hidden:
                magnitudes = np.abs(item)
                in_band = (magnitudes > low) & (magnitudes <= high)
                masks.append((~in_band).astype(np.float64))
            return masks

        edges = [-math.inf, *thresholds, math.inf]
        bands: list[dict[str, Any]] = []
        for index in range(len(edges) - 1):
            low, high = edges[index], edges[index + 1]
            masks = _masks_for_band(low, high)
            ablated = self._predict_with_hidden_masks(x_arr, masks)
            in_band_count = int(
                sum(
                    int(np.sum((np.abs(item) > low) & (np.abs(item) <= high)))
                    for item in hidden
                )
            )
            bands.append(
                {
                    "band_index": index,
                    "lower_quantile": None if index == 0 else quantile_values[index - 1],
                    "upper_quantile": None if index == len(edges) - 2 else quantile_values[index],
                    "lower_threshold": None if index == 0 else float(low),
                    "upper_threshold": None if index == len(edges) - 2 else float(high),
                    "activation_count": in_band_count,
                    "activation_fraction": in_band_count / float(total_activations),
                    "prediction_mse": (
                        float(np.mean((ablated - y_arr) ** 2))
                        if y_arr is not None
                        else None
                    ),
                    "mean_abs_prediction_change": float(np.mean(np.abs(ablated - base_pred))),
                    "max_abs_prediction_change": float(np.max(np.abs(ablated - base_pred))),
                }
            )

        keep_above: list[dict[str, Any]] = []
        for q, threshold in zip(quantile_values, thresholds, strict=True):
            masks = [
                (np.abs(item) >= float(threshold)).astype(np.float64)
                for item in hidden
            ]
            ablated = self._predict_with_hidden_masks(x_arr, masks)
            kept_fraction = float(np.mean(abs_values >= float(threshold)))
            keep_above.append(
                {
                    "quantile": q,
                    "threshold": float(threshold),
                    "kept_activation_fraction": kept_fraction,
                    "prediction_mse": (
                        float(np.mean((ablated - y_arr) ** 2))
                        if y_arr is not None
                        else None
                    ),
                    "mean_abs_prediction_change": float(np.mean(np.abs(ablated - base_pred))),
                    "max_abs_prediction_change": float(np.max(np.abs(ablated - base_pred))),
                }
            )

        return {
            "schema_version": "sno.bspline_activation_band_ablation.v1",
            "sample_count": int(x_arr.shape[0]),
            "hidden_layer_count": len(hidden),
            "quantiles": quantile_values,
            "thresholds": thresholds,
            "baseline_mse": base_mse,
            "bands": bands,
            "keep_above_threshold": keep_above,
        }

    def basis_credit_report(
        self,
        x: np.ndarray,
        *,
        firing_epsilon: float = DEFAULT_BASIS_FIRING_EPSILON,
        dense_rate_threshold: float = DEFAULT_DENSE_FIRING_RATE_THRESHOLD,
    ) -> dict[str, Any]:
        """Measure sparsity, credit concentration, and cancellation of spline neurons.

        This is a diagnostic analogue of the neuron-basis accounting in
        Goodfire's "Neuron-Based Attention Might Just Work": each spline basis
        coefficient on each edge is treated as a neuron, its firing rate is the
        fraction of samples where its basis function is active, and its credit is
        its mean normalized absolute contribution. No weights are returned.
        """

        if not 0.0 <= float(dense_rate_threshold) <= 1.0:
            raise ValueError("dense_rate_threshold must lie in [0, 1]")
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        x_norm = self._normalize_x(x_arr)
        _, caches = self._forward_with_cache(x_norm)

        layer_reports: list[dict[str, Any]] = []
        all_spline_firing: list[np.ndarray] = []
        all_spline_credit: list[np.ndarray] = []
        all_base_firing: list[np.ndarray] = []
        all_base_credit: list[np.ndarray] = []
        all_cancellations: list[np.ndarray] = []
        all_active_basis: list[float] = []

        for layer_index, (layer, cache) in enumerate(zip(self.layers, caches, strict=True)):
            w_base = layer["base_weight"]  # (d_out, d_in)
            w_spline = layer["spline_weight"]  # (d_out, d_in, M)
            basis_values = cache["B"]  # (N, d_in, M)
            silu_values = cache["silu_val"]  # (N, d_in)
            n_samples, d_in, n_basis = basis_values.shape
            d_out = w_base.shape[0]

            spline_contrib = np.einsum("oim,nim->noim", w_spline, basis_values)
            base_contrib = w_base[None, :, :] * silu_values[:, None, :]

            # Per-basis firing is shared across output neurons; spline neurons are (o, i, m).
            basis_firing_by_input = np.mean(
                np.abs(basis_values) > float(firing_epsilon), axis=0
            )  # (d_in, M)
            spline_firing = np.broadcast_to(
                basis_firing_by_input[None, :, :], (d_out, d_in, n_basis)
            ).reshape(-1)
            base_firing_by_input = np.mean(
                np.abs(silu_values) > float(firing_epsilon), axis=0
            )  # (d_in,)
            base_firing = np.broadcast_to(
                base_firing_by_input[None, :], (d_out, d_in)
            ).reshape(-1)

            spline_abs = np.abs(spline_contrib)
            spline_total = np.sum(spline_abs, axis=(1, 2, 3), keepdims=True)
            spline_shares = np.divide(
                spline_abs,
                np.where(spline_total > 0.0, spline_total, 1.0),
            )  # (N, d_out, d_in, M)
            spline_credit = np.mean(spline_shares, axis=0).reshape(-1)

            base_abs = np.abs(base_contrib)
            base_total = np.sum(base_abs, axis=(1, 2), keepdims=True)
            base_shares = np.divide(
                base_abs,
                np.where(base_total > 0.0, base_total, 1.0),
            )
            base_credit = np.mean(base_shares, axis=0).reshape(-1)

            spline_sum_abs = np.sum(spline_abs, axis=(2, 3))  # (N, d_out)
            spline_abs_sum = np.abs(np.sum(spline_contrib, axis=(2, 3)))
            spline_cancellation = np.where(
                spline_abs_sum > float(firing_epsilon),
                spline_sum_abs / np.maximum(spline_abs_sum, float(firing_epsilon)),
                1.0,
            )
            base_sum_abs = np.sum(base_abs, axis=(2,))
            base_abs_sum = np.abs(np.sum(base_contrib, axis=(2,)))
            base_cancellation = np.where(
                base_abs_sum > float(firing_epsilon),
                base_sum_abs / np.maximum(base_abs_sum, float(firing_epsilon)),
                1.0,
            )

            active_basis_per_input = float(
                np.mean(np.sum(np.abs(basis_values) > float(firing_epsilon), axis=-1))
            )
            layer_reports.append(
                {
                    "layer_index": int(layer_index),
                    "input_dim": int(d_in),
                    "output_dim": int(d_out),
                    "n_basis": int(n_basis),
                    "spline": _summarize_credit(
                        spline_firing,
                        spline_credit,
                        dense_rate_threshold=float(dense_rate_threshold),
                    ),
                    "base": _summarize_credit(
                        base_firing,
                        base_credit,
                        dense_rate_threshold=float(dense_rate_threshold),
                    ),
                    "mean_active_basis_per_input": active_basis_per_input,
                    "spline_pair_cancellation_median": float(np.median(spline_cancellation)),
                    "spline_pair_cancellation_mean": float(np.mean(spline_cancellation)),
                    "base_pair_cancellation_median": float(np.median(base_cancellation)),
                }
            )
            all_spline_firing.append(spline_firing)
            all_spline_credit.append(spline_credit)
            all_base_firing.append(base_firing)
            all_base_credit.append(base_credit)
            all_cancellations.append(spline_cancellation.reshape(-1))
            all_active_basis.append(active_basis_per_input)

        if all_spline_firing:
            spline_firing_all = np.concatenate(all_spline_firing)
            spline_credit_all = np.concatenate(all_spline_credit)
            base_firing_all = np.concatenate(all_base_firing)
            base_credit_all = np.concatenate(all_base_credit)
            cancellation_all = np.concatenate(all_cancellations)
        else:  # pragma: no cover - width must have at least two entries
            spline_firing_all = np.zeros((0,))
            spline_credit_all = np.zeros((0,))
            base_firing_all = np.zeros((0,))
            base_credit_all = np.zeros((0,))
            cancellation_all = np.zeros((0,))

        return {
            "schema_version": BASIS_CREDIT_SCHEMA_VERSION,
            "sample_count": int(x_norm.shape[0]),
            "firing_epsilon": float(firing_epsilon),
            "dense_firing_rate_threshold": float(dense_rate_threshold),
            "layers": layer_reports,
            "summary": {
                "spline": _summarize_credit(
                    spline_firing_all,
                    spline_credit_all,
                    dense_rate_threshold=float(dense_rate_threshold),
                ),
                "base": _summarize_credit(
                    base_firing_all,
                    base_credit_all,
                    dense_rate_threshold=float(dense_rate_threshold),
                ),
                "mean_active_basis_per_input": float(np.mean(all_active_basis))
                if all_active_basis
                else 0.0,
                "spline_pair_cancellation_median": float(np.median(cancellation_all))
                if cancellation_all.size
                else 0.0,
                "spline_pair_cancellation_mean": float(np.mean(cancellation_all))
                if cancellation_all.size
                else 0.0,
            },
        }

    def predict(self, x: np.ndarray) -> np.ndarray:
        x_norm = self._normalize_x(x)
        out_norm, _ = self._forward_with_cache(x_norm)
        out = out_norm * self.y_scale + self.y_mean
        if self.width[-1] == 1:
            return out.reshape(-1)
        return out

    def predict_probability(self, x: np.ndarray) -> np.ndarray:
        """Return probabilities for a BCE model, or raw predictions for an MSE model."""
        raw = self.predict(x)
        if str(self.config.objective).strip().lower() == "binary_cross_entropy":
            return _sigmoid(raw)
        return raw

    def derivatives(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(value, gradient, hessian)`` with exact analytical 1st and 2nd derivatives.

        For scalar output (``width[-1] == 1``):
        - ``value``: shape ``(N,)``
        - ``gradient``: shape ``(N, d_in)``
        - ``hessian``: shape ``(N, d_in, d_in)``
        """
        x_norm = self._normalize_x(x)
        n, d0 = x_norm.shape
        out_norm, caches = self._forward_with_cache(x_norm)

        # Forward-mode analytical 1st and 2nd order derivative propagation
        # G: (N, d_curr, d0), H: (N, d_curr, d0, d0)
        G = np.broadcast_to(np.eye(d0, dtype=np.float64)[None, :, :], (n, d0, d0)).copy()
        H = np.zeros((n, d0, d0, d0), dtype=np.float64)

        for layer, cache in zip(self.layers, caches, strict=True):
            w_base = layer["base_weight"]  # (d_out, d_in)
            w_spline = layer["spline_weight"]  # (d_out, d_in, M)

            phi_d1 = (
                w_base[None, :, :] * cache["silu_d1"][:, None, :]
                + np.einsum("oim,nim->noi", w_spline, cache["d1_B"])
            )  # (N, d_out, d_in)
            phi_d2 = (
                w_base[None, :, :] * cache["silu_d2"][:, None, :]
                + np.einsum("oim,nim->noi", w_spline, cache["d2_B"])
            )  # (N, d_out, d_in)

            G_next = np.einsum("noi,nia->noa", phi_d1, G)
            # H_next[n, o, a, b] = sum_i (phi_d2[n, o, i] * G[n, i, a] * G[n, i, b] + phi_d1[n, o, i] * H[n, i, a, b])
            H_term1 = np.einsum("noi,nia,nib->noab", phi_d2, G, G)
            H_term2 = np.einsum("noi,niab->noab", phi_d1, H)
            G = G_next
            H = H_term1 + H_term2

        # Rescale from normalized coordinates to raw coordinates
        inv_x = self.active_x_mask / self.x_scale  # (d0,)
        val = out_norm * self.y_scale + self.y_mean
        grad = G * self.y_scale[None, :, None] * inv_x[None, None, :]
        hess = H * self.y_scale[None, :, None, None] * inv_x[None, None, :, None] * inv_x[None, None, None, :]

        if self.width[-1] == 1:
            return val.reshape(-1), grad[:, 0, :], hess[:, 0, :, :]
        return val, grad, hess

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Exact analytical gradient ``df/dx`` (shape ``(N, d_in)`` for scalar output)."""
        x_norm = self._normalize_x(x)
        n, d0 = x_norm.shape
        _, caches = self._forward_with_cache(x_norm)
        G = np.broadcast_to(np.eye(d0, dtype=np.float64)[None, :, :], (n, d0, d0)).copy()
        for layer, cache in zip(self.layers, caches, strict=True):
            w_base = layer["base_weight"]
            w_spline = layer["spline_weight"]
            phi_d1 = (
                w_base[None, :, :] * cache["silu_d1"][:, None, :]
                + np.einsum("oim,nim->noi", w_spline, cache["d1_B"])
            )
            G = np.einsum("noi,nia->noa", phi_d1, G)
        inv_x = self.active_x_mask / self.x_scale
        grad = G * self.y_scale[None, :, None] * inv_x[None, None, :]
        if self.width[-1] == 1:
            return grad[:, 0, :]
        return grad

    def gradient_norm(self, x: np.ndarray) -> np.ndarray:
        grad = self.gradient(x)
        return np.linalg.norm(grad, axis=-1).astype(np.float64)

    def hessian(self, x: np.ndarray) -> np.ndarray:
        _, _, hess = self.derivatives(x)
        return hess

    def curvature_frobenius(self, x: np.ndarray) -> np.ndarray:
        hess = self.hessian(x)
        return np.linalg.norm(hess, ord="fro", axis=(-2, -1)).astype(np.float64)

    def state_dict(self) -> dict[str, Any]:
        weights: dict[str, Any] = {}
        for idx, layer in enumerate(self.layers):
            weights[f"layers.{idx}.base_weight"] = layer["base_weight"].tolist()
            weights[f"layers.{idx}.spline_weight"] = layer["spline_weight"].tolist()
            weights[f"layers.{idx}.bias"] = layer["bias"].tolist()
        weights["knots"] = self.knots.tolist()
        weights["x_mean"] = self.x_mean.tolist()
        weights["x_scale"] = self.x_scale.tolist()
        weights["active_x_mask"] = self.active_x_mask.tolist()
        weights["y_mean"] = self.y_mean.tolist()
        weights["y_scale"] = self.y_scale.tolist()
        return weights

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        for idx, layer in enumerate(self.layers):
            layer["base_weight"] = np.asarray(state_dict[f"layers.{idx}.base_weight"], dtype=np.float64)
            layer["spline_weight"] = np.asarray(state_dict[f"layers.{idx}.spline_weight"], dtype=np.float64)
            layer["bias"] = np.asarray(state_dict[f"layers.{idx}.bias"], dtype=np.float64)
        if "knots" in state_dict:
            self.knots = np.asarray(state_dict["knots"], dtype=np.float64)
        if "x_mean" in state_dict:
            self.x_mean = np.asarray(state_dict["x_mean"], dtype=np.float64)
        if "x_scale" in state_dict:
            self.x_scale = np.asarray(state_dict["x_scale"], dtype=np.float64)
        if "active_x_mask" in state_dict:
            self.active_x_mask = np.asarray(state_dict["active_x_mask"], dtype=np.float64)
        if "y_mean" in state_dict:
            self.y_mean = np.asarray(state_dict["y_mean"], dtype=np.float64)
        if "y_scale" in state_dict:
            self.y_scale = np.asarray(state_dict["y_scale"], dtype=np.float64)


@dataclass(frozen=True)
class MultiFidelityKANConfig:
    in_dim: int = 2
    low_width_hidden: int = 8
    corr_width_hidden: int = 12
    delta_width_hidden: int = 12
    low_grid: int = 4
    high_grid: int = 6
    k: int = 3
    seed: int = 42
    l2_reg: float = 1e-4
    delta_l2_reg: float = 5e-4
    hidden_sparsity_l1: float = 0.0
    firing_rate_cap: float = 0.0
    firing_rate_cap_weight: float = 0.0
    firing_rate_threshold: float = 1e-12
    objective: str = "mse"


class MultiFidelityKAN:
    """Multi-Fidelity Kolmogorov-Arnold Network:

        f_H(x) = Phi_corr(x, f_L(x)) + Phi_delta(x)

    where:
    - ``low_fidelity_model`` estimates the coarse low-fidelity field ``f_L(x)``
    - ``corr_kan`` learns coordinate-dependent linear + nonlinear correlation ``Phi_corr(x, f_L(x))``
    - ``delta_kan`` learns the additive high-fidelity discrepancy ``Phi_delta(x)``

    Provides exact analytical gradients via chain rule and calibration-checked
    predictive uncertainty from held-out high-fidelity validation residuals.
    """

    def __init__(self, config: MultiFidelityKANConfig | None = None) -> None:
        self.config = config or MultiFidelityKANConfig()
        objective = str(self.config.objective).strip().lower()
        if objective not in {"mse", "binary_cross_entropy"}:
            raise ValueError("objective must be 'mse' or 'binary_cross_entropy'")
        d = int(self.config.in_dim)
        self.low_fidelity_model = BSplineKAN(
            BSplineKANConfig(
                width=(d, int(self.config.low_width_hidden), 1),
                grid=int(self.config.low_grid),
                k=int(self.config.k),
                seed=int(self.config.seed),
                l2_reg=float(self.config.l2_reg),
                hidden_sparsity_l1=float(self.config.hidden_sparsity_l1),
                firing_rate_cap=float(self.config.firing_rate_cap),
                firing_rate_cap_weight=float(self.config.firing_rate_cap_weight),
                firing_rate_threshold=float(self.config.firing_rate_threshold),
                objective=objective,
            )
        )
        self.corr_kan = BSplineKAN(
            BSplineKANConfig(
                width=(d + 1, int(self.config.corr_width_hidden), 1),
                grid=int(self.config.high_grid),
                k=int(self.config.k),
                seed=int(self.config.seed) + 101,
                l2_reg=float(self.config.l2_reg),
                hidden_sparsity_l1=float(self.config.hidden_sparsity_l1),
                firing_rate_cap=float(self.config.firing_rate_cap),
                firing_rate_cap_weight=float(self.config.firing_rate_cap_weight),
                firing_rate_threshold=float(self.config.firing_rate_threshold),
                objective=objective,
            )
        )
        self.delta_kan = BSplineKAN(
            BSplineKANConfig(
                width=(d, int(self.config.delta_width_hidden), 1),
                grid=int(self.config.high_grid),
                k=int(self.config.k),
                seed=int(self.config.seed) + 202,
                l2_reg=float(self.config.delta_l2_reg),
                smoothness_reg=float(self.config.delta_l2_reg),
                hidden_sparsity_l1=float(self.config.hidden_sparsity_l1),
                firing_rate_cap=float(self.config.firing_rate_cap),
                firing_rate_cap_weight=float(self.config.firing_rate_cap_weight),
                firing_rate_threshold=float(self.config.firing_rate_threshold),
                objective=objective,
            )
        )
        self.val_rmse: float = float("nan")
        self.val_residual_std: float = 0.05
        self.calibration_scale: float = 1.0
        self.empirical_1sigma_coverage: float = float("nan")
        self.last_train_mse: float = float("nan")
        self.last_fit_latency_ms: float = 0.0

    def fit_multifidelity(
        self,
        x_low: np.ndarray,
        y_low: np.ndarray,
        x_high: np.ndarray,
        y_high: np.ndarray,
        *,
        epochs_low: int = 80,
        epochs_high: int = 100,
        lr: float = 2e-2,
        val_fraction: float = 0.2,
    ) -> dict[str, float]:
        """Train low-fidelity, correlation, and residual KAN layers with held-out calibration."""
        t0 = time.perf_counter()
        xl = np.asarray(x_low, dtype=np.float64)
        yl = np.asarray(y_low, dtype=np.float64).reshape(-1)
        xh = np.asarray(x_high, dtype=np.float64)
        yh = np.asarray(y_high, dtype=np.float64).reshape(-1)

        objective = str(self.config.objective).strip().lower()

        # 1. Fit low-fidelity model
        low_mse = self.low_fidelity_model.fit(
            xl, yl, epochs=int(epochs_low), lr=float(lr), val_fraction=val_fraction
        )

        # 2. Split high-fidelity data into train / calibration-validation
        nh = xh.shape[0]
        use_val = (val_fraction > 0.0) and (nh >= 6)
        if use_val:
            n_val = max(2, int(round(nh * float(val_fraction))))
            n_val = min(n_val, nh - 2)
            rng = np.random.default_rng(int(self.config.seed) + 4099)
            perm = rng.permutation(nh)
            va_idx = perm[:n_val]
            tr_idx = perm[n_val:]
        else:
            tr_idx = np.arange(nh, dtype=int)
            va_idx = np.arange(nh, dtype=int)

        xh_tr, yh_tr = xh[tr_idx], yh[tr_idx]
        xh_va, yh_va = xh[va_idx], yh[va_idx]

        # 3. Fit Phi_corr(x, f_L(x)) on high-fidelity training split
        f_low_tr = self.low_fidelity_model.predict(xh_tr)
        corr_in_tr = np.column_stack([xh_tr, f_low_tr])
        self.corr_kan.fit(
            corr_in_tr, yh_tr, epochs=int(epochs_high), lr=float(lr), val_fraction=0.15
        )
        corr_pred_tr = self.corr_kan.predict(corr_in_tr)

        # 4. Fit Phi_delta(x).
        if objective == "binary_cross_entropy":
            # Additive residual logit: minimize BCE(sigmoid(Phi_corr + Phi_delta), y_H).
            self.delta_kan.fit(
                xh_tr,
                yh_tr,
                epochs=int(epochs_high),
                lr=float(lr) * 0.7,
                val_fraction=0.15,
                offset=corr_pred_tr,
            )
        else:
            residual_tr = yh_tr - corr_pred_tr
            self.delta_kan.fit(
                xh_tr, residual_tr, epochs=int(epochs_high), lr=float(lr) * 0.7, val_fraction=0.15
            )

        # 5. Calibration check on held-out high-fidelity validation split
        pred_va, raw_unc_va = self._predict_raw_uncertainty(xh_va)
        if objective == "binary_cross_entropy":
            pred_va_prob = _sigmoid(pred_va)
            errors_va = yh_va - pred_va_prob
        else:
            errors_va = yh_va - pred_va
        err_va = np.abs(errors_va)
        self.val_rmse = float(np.sqrt(np.mean(err_va * err_va)))
        self.val_residual_std = float(max(np.std(errors_va), self.val_rmse * 0.5, 1e-4))

        # Recompute uncalibrated std using updated val_residual_std, then calibrate scale
        # so empirical 1-sigma coverage hits >= 68% on held-out residuals
        _, base_unc_va = self._predict_raw_uncertainty(xh_va)
        ratios = err_va / np.maximum(base_unc_va, 1e-6)
        q68 = float(np.quantile(ratios, 0.6827)) if ratios.size > 0 else 1.0
        self.calibration_scale = float(np.clip(q68, 0.5, 3.0))
        cal_unc_va = base_unc_va * self.calibration_scale
        self.empirical_1sigma_coverage = float(np.mean(err_va <= cal_unc_va + 1e-9))

        pred_tr = self.predict(xh_tr)
        if objective == "binary_cross_entropy":
            self.last_train_mse = float(np.mean((_sigmoid(pred_tr) - yh_tr) ** 2))
        else:
            self.last_train_mse = float(np.mean((pred_tr - yh_tr) ** 2))
        self.last_fit_latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "low_train_mse": float(low_mse),
            "low_val_rmse": float(self.low_fidelity_model.last_val_rmse),
            "high_train_mse": float(self.last_train_mse),
            "high_val_rmse": float(self.val_rmse),
            "calibration_scale": float(self.calibration_scale),
            "empirical_1sigma_coverage": float(self.empirical_1sigma_coverage),
            "fit_latency_ms": float(self.last_fit_latency_ms),
        }

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 100,
        lr: float = 2e-2,
        val_fraction: float = 0.2,
    ) -> float:
        """Single-dataset convenience fit: derives a coarse low-fidelity basis and refines with MFKAN."""
        x_arr = np.asarray(x_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        n = x_arr.shape[0]
        # Construct coarse low-fidelity training subset (strided/subsampled)
        stride = max(2, n // max(min(n // 2, 128), 16))
        x_low = x_arr[::stride]
        y_low = y_arr[::stride]
        summary = self.fit_multifidelity(
            x_low=x_low,
            y_low=y_low,
            x_high=x_arr,
            y_high=y_arr,
            epochs_low=max(30, int(epochs // 2)),
            epochs_high=int(epochs),
            lr=lr,
            val_fraction=val_fraction,
        )
        return float(summary["high_train_mse"])

    def _predict_raw_uncertainty(
        self, x: np.ndarray, f_low_override: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        f_low = (
            np.asarray(f_low_override, dtype=np.float64).reshape(-1)
            if f_low_override is not None
            else self.low_fidelity_model.predict(x_arr)
        )
        corr_in = np.column_stack([x_arr, f_low])
        corr = self.corr_kan.predict(corr_in)
        delta = self.delta_kan.predict(x_arr)
        pred = corr + delta
        if str(self.config.objective).strip().lower() == "binary_cross_entropy":
            pred_prob = _sigmoid(pred)
            low_prob = _sigmoid(f_low)
            raw_unc = np.sqrt(
                (self.val_residual_std ** 2)
                + (0.15 * (pred_prob - low_prob)) ** 2
            )
        else:
            raw_unc = np.sqrt(
                (self.val_residual_std ** 2)
                + (0.35 * delta) ** 2
                + (0.15 * (pred - f_low)) ** 2
            )
        return pred, raw_unc

    def activation_band_ablation(
        self,
        x: np.ndarray,
        y: np.ndarray | None = None,
        *,
        quantiles: tuple[float, ...] = (0.5, 0.75, 0.9, 0.95, 0.99),
    ) -> dict[str, Any]:
        """Drop hidden activations by magnitude band across all MFKAN components."""

        quantile_values = [float(q) for q in quantiles]
        if any(not 0.0 < q < 1.0 for q in quantile_values):
            raise ValueError("quantiles must all lie strictly inside (0, 1)")
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        y_arr = None if y is None else np.asarray(y, dtype=np.float64).reshape(-1)
        if y_arr is not None and y_arr.shape[0] != x_arr.shape[0]:
            raise ValueError("y must have the same number of samples as x")

        base_pred = self.predict(x_arr)
        f_low_base = self.low_fidelity_model.predict(x_arr)
        corr_in_base = np.column_stack([x_arr, f_low_base])
        hidden_low = self.low_fidelity_model._hidden_activations(x_arr)
        hidden_corr = self.corr_kan._hidden_activations(corr_in_base)
        hidden_delta = self.delta_kan._hidden_activations(x_arr)
        all_hidden = hidden_low + hidden_corr + hidden_delta
        base_mse = float(np.mean((base_pred - y_arr) ** 2)) if y_arr is not None else None
        if not all_hidden:
            return {
                "schema_version": "sno.mfkan_activation_band_ablation.v1",
                "sample_count": int(x_arr.shape[0]),
                "hidden_layer_count": 0,
                "quantiles": quantile_values,
                "thresholds": [],
                "baseline_mse": base_mse,
                "bands": [],
                "keep_above_threshold": [],
            }
        abs_values = np.concatenate([np.abs(item).reshape(-1) for item in all_hidden])
        thresholds = [float(np.quantile(abs_values, q)) for q in quantile_values]
        total_activations = int(abs_values.size)

        def _masks_for_hidden(
            hidden_items: list[np.ndarray],
            predicate: Any,
        ) -> list[np.ndarray]:
            return [predicate(np.abs(item)).astype(np.float64) for item in hidden_items]

        def _predict_ablated(
            low_masks: list[np.ndarray],
            corr_masks: list[np.ndarray],
            delta_masks: list[np.ndarray],
        ) -> np.ndarray:
            low_pred = self.low_fidelity_model._predict_with_hidden_masks(x_arr, low_masks)
            corr_in = np.column_stack([x_arr, low_pred])
            corr_pred = self.corr_kan._predict_with_hidden_masks(corr_in, corr_masks)
            delta_pred = self.delta_kan._predict_with_hidden_masks(x_arr, delta_masks)
            return corr_pred + delta_pred

        def _band_result(low: float, high: float) -> dict[str, Any]:
            def predicate(magnitudes: np.ndarray) -> np.ndarray:
                return ~((magnitudes > low) & (magnitudes <= high))

            low_masks = _masks_for_hidden(hidden_low, predicate)
            corr_masks = _masks_for_hidden(hidden_corr, predicate)
            delta_masks = _masks_for_hidden(hidden_delta, predicate)
            ablated = _predict_ablated(low_masks, corr_masks, delta_masks)
            in_band_count = int(
                sum(
                    int(np.sum((np.abs(item) > low) & (np.abs(item) <= high)))
                    for item in all_hidden
                )
            )
            return {
                "activation_count": in_band_count,
                "activation_fraction": in_band_count / float(total_activations),
                "prediction_mse": float(np.mean((ablated - y_arr) ** 2)) if y_arr is not None else None,
                "mean_abs_prediction_change": float(np.mean(np.abs(ablated - base_pred))),
                "max_abs_prediction_change": float(np.max(np.abs(ablated - base_pred))),
            }

        edges = [-math.inf, *thresholds, math.inf]
        bands: list[dict[str, Any]] = []
        for index in range(len(edges) - 1):
            low, high = edges[index], edges[index + 1]
            result = _band_result(low, high)
            bands.append(
                {
                    "band_index": index,
                    "lower_quantile": None if index == 0 else quantile_values[index - 1],
                    "upper_quantile": None if index == len(edges) - 2 else quantile_values[index],
                    "lower_threshold": None if index == 0 else float(low),
                    "upper_threshold": None if index == len(edges) - 2 else float(high),
                    **result,
                }
            )

        keep_above: list[dict[str, Any]] = []
        for q, threshold in zip(quantile_values, thresholds, strict=True):
            def predicate(magnitudes: np.ndarray, threshold: float = threshold) -> np.ndarray:
                return magnitudes >= float(threshold)

            low_masks = _masks_for_hidden(hidden_low, predicate)
            corr_masks = _masks_for_hidden(hidden_corr, predicate)
            delta_masks = _masks_for_hidden(hidden_delta, predicate)
            ablated = _predict_ablated(low_masks, corr_masks, delta_masks)
            keep_above.append(
                {
                    "quantile": q,
                    "threshold": float(threshold),
                    "kept_activation_fraction": float(np.mean(abs_values >= float(threshold))),
                    "prediction_mse": float(np.mean((ablated - y_arr) ** 2)) if y_arr is not None else None,
                    "mean_abs_prediction_change": float(np.mean(np.abs(ablated - base_pred))),
                    "max_abs_prediction_change": float(np.max(np.abs(ablated - base_pred))),
                }
            )

        return {
            "schema_version": "sno.mfkan_activation_band_ablation.v1",
            "sample_count": int(x_arr.shape[0]),
            "hidden_layer_count": len(all_hidden),
            "quantiles": quantile_values,
            "thresholds": thresholds,
            "baseline_mse": base_mse,
            "bands": bands,
            "keep_above_threshold": keep_above,
        }

    def basis_credit_report(
        self,
        x: np.ndarray,
        *,
        firing_epsilon: float = DEFAULT_BASIS_FIRING_EPSILON,
        dense_rate_threshold: float = DEFAULT_DENSE_FIRING_RATE_THRESHOLD,
    ) -> dict[str, Any]:
        """Return sparse-basis diagnostics for each MFKAN component and an aggregate."""

        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        low_report = self.low_fidelity_model.basis_credit_report(
            x_arr,
            firing_epsilon=float(firing_epsilon),
            dense_rate_threshold=float(dense_rate_threshold),
        )
        f_low = self.low_fidelity_model.predict(x_arr)
        corr_in = np.column_stack([x_arr, f_low])
        corr_report = self.corr_kan.basis_credit_report(
            corr_in,
            firing_epsilon=float(firing_epsilon),
            dense_rate_threshold=float(dense_rate_threshold),
        )
        delta_report = self.delta_kan.basis_credit_report(
            x_arr,
            firing_epsilon=float(firing_epsilon),
            dense_rate_threshold=float(dense_rate_threshold),
        )
        component_reports = {
            "low_fidelity": low_report,
            "correlation": corr_report,
            "delta": delta_report,
        }
        spline_keys = list(low_report["summary"]["spline"].keys())
        aggregate_spline = {
            key: float(np.mean([low_report["summary"]["spline"][key], corr_report["summary"]["spline"][key], delta_report["summary"]["spline"][key]]))
            for key in spline_keys
        }
        base_keys = list(low_report["summary"]["base"].keys())
        aggregate_base = {
            key: float(np.mean([low_report["summary"]["base"][key], corr_report["summary"]["base"][key], delta_report["summary"]["base"][key]]))
            for key in base_keys
        }
        return {
            "schema_version": MFKAN_BASIS_CREDIT_SCHEMA_VERSION,
            "sample_count": int(x_arr.shape[0]),
            "firing_epsilon": float(firing_epsilon),
            "dense_firing_rate_threshold": float(dense_rate_threshold),
            "components": component_reports,
            "summary": {
                "spline": aggregate_spline,
                "base": aggregate_base,
                "mean_active_basis_per_input": float(
                    np.mean([low_report["summary"]["mean_active_basis_per_input"], corr_report["summary"]["mean_active_basis_per_input"], delta_report["summary"]["mean_active_basis_per_input"]])
                ),
                "spline_pair_cancellation_median": float(
                    np.mean([low_report["summary"]["spline_pair_cancellation_median"], corr_report["summary"]["spline_pair_cancellation_median"], delta_report["summary"]["spline_pair_cancellation_median"]])
                ),
                "spline_pair_cancellation_mean": float(
                    np.mean([low_report["summary"]["spline_pair_cancellation_mean"], corr_report["summary"]["spline_pair_cancellation_mean"], delta_report["summary"]["spline_pair_cancellation_mean"]])
                ),
            },
        }

    def predict_low(self, x: np.ndarray) -> np.ndarray:
        return self.low_fidelity_model.predict(x)

    def predict_with_uncertainty(
        self, x: np.ndarray, f_low_override: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        pred, raw_unc = self._predict_raw_uncertainty(x, f_low_override=f_low_override)
        return pred, raw_unc * float(self.calibration_scale)

    def predict(self, x: np.ndarray) -> np.ndarray:
        pred, _ = self.predict_with_uncertainty(x)
        return pred

    def predict_probability(self, x: np.ndarray) -> np.ndarray:
        """Return probabilities for a BCE model, or raw predictions for an MSE model."""
        pred = self.predict(x)
        if str(self.config.objective).strip().lower() == "binary_cross_entropy":
            return _sigmoid(pred)
        return pred

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Exact analytical gradient via chain rule:
            grad_x f_H(x) = dPhi_corr/dx + (dPhi_corr/df_L) * grad_x f_L(x) + grad_x Phi_delta(x)
        """
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        f_low = self.low_fidelity_model.predict(x_arr)
        grad_low = self.low_fidelity_model.gradient(x_arr)  # (N, d)
        corr_in = np.column_stack([x_arr, f_low])
        grad_corr = self.corr_kan.gradient(corr_in)  # (N, d + 1)
        grad_delta = self.delta_kan.gradient(x_arr)  # (N, d)

        d_corr_dx = grad_corr[:, :-1]
        d_corr_dfl = grad_corr[:, -1:]  # (N, 1)
        return d_corr_dx + d_corr_dfl * grad_low + grad_delta

    def gradient_norm(self, x: np.ndarray) -> np.ndarray:
        grad = self.gradient(x)
        return np.linalg.norm(grad, axis=-1).astype(np.float64)

    def state_dict(self) -> dict[str, Any]:
        return {
            "low_fidelity_model": self.low_fidelity_model.state_dict(),
            "corr_kan": self.corr_kan.state_dict(),
            "delta_kan": self.delta_kan.state_dict(),
            "val_rmse": float(self.val_rmse),
            "val_residual_std": float(self.val_residual_std),
            "calibration_scale": float(self.calibration_scale),
            "empirical_1sigma_coverage": float(self.empirical_1sigma_coverage),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.low_fidelity_model.load_state_dict(state_dict["low_fidelity_model"])
        self.corr_kan.load_state_dict(state_dict["corr_kan"])
        self.delta_kan.load_state_dict(state_dict["delta_kan"])
        self.val_rmse = float(state_dict.get("val_rmse", float("nan")))
        self.val_residual_std = float(state_dict.get("val_residual_std", 0.05))
        self.calibration_scale = float(state_dict.get("calibration_scale", 1.0))
        self.empirical_1sigma_coverage = float(state_dict.get("empirical_1sigma_coverage", float("nan")))
