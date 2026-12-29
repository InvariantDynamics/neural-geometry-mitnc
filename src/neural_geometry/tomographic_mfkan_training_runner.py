from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from neural_geometry.bspline_mfkan import (
    MultiFidelityKAN,
    MultiFidelityKANConfig,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_mfkan_training_contract import CONTRACT_SCHEMA_VERSION, validate_training_contract
from neural_geometry.tomographic_scan import write_json
from neural_geometry.tomographic_surrogate_dataset import validate_surrogate_dataset


RUN_SCHEMA_VERSION = "sno.tomographic_mfkan_training_run.v0"
RUN_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_MFKAN_TRAINING_RUN"
RUN_CLAIM_CLASSIFICATION = "tomographic_mfkan_training_run_not_model_evidence"
MFKAN_BACKEND_ID = "numpy_analytical_bspline_mfkan_v1"
LOW_FIDELITY_RESOLUTION = "Z1_COARSE_MORPHOLOGY"
HIGH_FIDELITY_RESOLUTION = "Z2_REGIONAL_TOMOLOGY"


def _fit_isotonic_calibration(
    raw: np.ndarray, y: np.ndarray
) -> tuple[list[float], list[float]]:
    """Fit a deterministic monotone isotonic (PAV) calibrator without sklearn."""

    r = np.asarray(raw, dtype=np.float64).reshape(-1)
    targets = np.clip(np.asarray(y, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if r.size == 0:
        return [], []
    order = np.argsort(r, kind="mergesort")
    sorted_r = r[order]
    sorted_y = targets[order]

    unique_x: list[float] = []
    running_mean: list[float] = []
    counts: list[int] = []
    for value, target in zip(sorted_r, sorted_y, strict=True):
        value_f = float(value)
        if unique_x and value_f == unique_x[-1]:
            counts[-1] += 1
            running_mean[-1] += (float(target) - running_mean[-1]) / float(counts[-1])
        else:
            unique_x.append(value_f)
            running_mean.append(float(target))
            counts.append(1)

    blocks: list[list[float | int]] = []
    for index, (mean_value, count) in enumerate(zip(running_mean, counts, strict=True)):
        blocks.append([float(mean_value) * count, count, index, index])
        while (
            len(blocks) >= 2
            and float(blocks[-2][0]) / float(blocks[-2][1])
            > float(blocks[-1][0]) / float(blocks[-1][1])
        ):
            right = blocks.pop()
            left = blocks.pop()
            blocks.append(
                [
                    float(left[0]) + float(right[0]),
                    int(left[1]) + int(right[1]),
                    left[2],
                    right[3],
                ]
            )
    fitted = np.empty(len(unique_x), dtype=np.float64)
    for block in blocks:
        value = float(block[0]) / float(block[1])
        start, end = int(block[2]), int(block[3])
        fitted[start : end + 1] = value
    return unique_x, [float(v) for v in fitted]


def _apply_isotonic_calibration(
    raw: np.ndarray, thresholds: list[float], values: list[float]
) -> np.ndarray:
    r = np.asarray(raw, dtype=np.float64).reshape(-1)
    if not thresholds or not values:
        clipped = np.clip(r, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    prob = np.interp(
        r,
        np.asarray(thresholds, dtype=np.float64),
        np.asarray(values, dtype=np.float64),
    )
    return np.clip(prob, 0.0, 1.0)


class BsplineMFKANClassifier:
    """True coupled low-fidelity -> high-fidelity B-spline KAN classifier.

    Implements ``f_H(x) = Phi_corr(x, f_L(x)) + Phi_delta(x)`` using exact
    analytical cubic B-spline derivatives.  Low-fidelity training rows come
    from ``Z1_COARSE_MORPHOLOGY`` when both resolutions are present in the
    training split; high-fidelity rows come from ``Z2_REGIONAL_TOMOLOGY``.
    """

    def __init__(
        self,
        input_dimension: int,
        hidden_units: int,
        *,
        grid: int = 5,
        k: int = 3,
        l2_reg: float = 1e-2,
        seed: int = 0,
        hidden_sparsity_l1: float = 0.0,
        firing_rate_cap: float = 0.0,
        firing_rate_cap_weight: float = 0.0,
        firing_rate_threshold: float = 1e-12,
        objective: str = "mse",
        calibration_method: str = "platt",
        calibration_fraction: float = 0.25,
    ) -> None:
        self.input_dimension = int(input_dimension)
        self.hidden_units = int(hidden_units)
        self.objective = str(objective).strip().lower()
        self.calibration_method = str(calibration_method).strip().lower()
        if self.calibration_method not in {
            "platt",
            "nested_platt",
            "isotonic",
            "nested_isotonic",
            "none",
        }:
            raise ValueError(
                "calibration_method must be one of platt, nested_platt, isotonic, nested_isotonic, none"
            )
        if not 0.0 <= float(calibration_fraction) <= 0.5:
            raise ValueError("calibration_fraction must lie in [0, 0.5]")
        self.calibration_fraction = float(calibration_fraction)
        self.calibration_source = "in_sample_fallback"
        self.calibration_sample_count = 0
        self.calibration_kind = "platt"
        self.isotonic_thresholds: list[float] = []
        self.isotonic_values: list[float] = []
        effective_l2 = max(float(l2_reg), 1e-4)
        self.model = MultiFidelityKAN(
            MultiFidelityKANConfig(
                in_dim=self.input_dimension,
                low_width_hidden=max(4, self.hidden_units // 2),
                corr_width_hidden=self.hidden_units,
                delta_width_hidden=max(4, self.hidden_units // 2),
                low_grid=max(3, int(grid) - 1),
                high_grid=int(grid),
                k=int(k),
                seed=int(seed),
                l2_reg=effective_l2,
                delta_l2_reg=effective_l2 * 2.0,
                hidden_sparsity_l1=float(hidden_sparsity_l1),
                firing_rate_cap=float(firing_rate_cap),
                firing_rate_cap_weight=float(firing_rate_cap_weight),
                firing_rate_threshold=float(firing_rate_threshold),
                objective=self.objective,
            )
        )
        self.training_summary: dict[str, Any] = {}
        self.platt_scale = 4.0
        self.platt_bias = -2.0

    def fit(
        self,
        low_vectors: list[list[float]],
        low_labels: list[float],
        high_vectors: list[list[float]],
        high_labels: list[float],
        *,
        epochs: int,
        learning_rate: float,
        seed: int,
    ) -> dict[str, Any]:
        if not high_vectors:
            raise ValueError("cannot train BsplineMFKANClassifier with zero high-fidelity rows")
        x_high = np.asarray(high_vectors, dtype=np.float64)
        y_high = np.asarray(high_labels, dtype=np.float64)
        if low_vectors:
            x_low = np.asarray(low_vectors, dtype=np.float64)
            y_low = np.asarray(low_labels, dtype=np.float64)
        else:
            x_low = x_high
            y_low = y_high

        x_high_fit, y_high_fit = x_high, y_high
        x_low_fit, y_low_fit = x_low, y_low
        x_cal, y_cal = x_high, y_high
        calibration_source = "in_sample_fallback"
        if self.calibration_method.startswith("nested_"):
            if x_high.shape[0] >= 5:
                n_cal = max(1, int(round(x_high.shape[0] * self.calibration_fraction)))
                n_cal = min(n_cal, x_high.shape[0] - 2)
                perm = np.random.default_rng(int(seed) + 104729).permutation(x_high.shape[0])
                cal_idx = perm[:n_cal]
                fit_idx = perm[n_cal:]
                x_high_fit, y_high_fit = x_high[fit_idx], y_high[fit_idx]
                x_cal, y_cal = x_high[cal_idx], y_high[cal_idx]
                if x_low.shape == x_high.shape and np.allclose(x_low, x_high):
                    x_low_fit, y_low_fit = x_low[fit_idx], y_low[fit_idx]
                calibration_source = "nested_holdout"
            else:
                calibration_source = "in_sample_fallback_small_sample"

        initial_pred = self.model.predict(x_high_fit)
        if self.objective == "binary_cross_entropy":
            initial_prob = np.clip(
                1.0 / (1.0 + np.exp(-np.clip(initial_pred, -40.0, 40.0))),
                1e-12,
                1.0 - 1e-12,
            )
            first_loss = float(
                -np.mean(
                    y_high_fit * np.log(initial_prob)
                    + (1.0 - y_high_fit) * np.log(1.0 - initial_prob)
                )
            )
        else:
            first_loss = float(np.mean((initial_pred - y_high_fit) ** 2))
        summary = self.model.fit_multifidelity(
            x_low=x_low_fit,
            y_low=y_low_fit,
            x_high=x_high_fit,
            y_high=y_high_fit,
            epochs_low=max(10, int(epochs) // 2),
            epochs_high=max(1, int(epochs)),
            lr=max(float(learning_rate), 2e-2),
            val_fraction=0.2,
        )
        final_pred_fit = self.model.predict(x_high_fit)
        if self.objective == "binary_cross_entropy":
            final_prob = np.clip(
                1.0 / (1.0 + np.exp(-np.clip(final_pred_fit, -40.0, 40.0))),
                1e-12,
                1.0 - 1e-12,
            )
            last_loss = float(
                -np.mean(
                    y_high_fit * np.log(final_prob)
                    + (1.0 - y_high_fit) * np.log(1.0 - final_prob)
                )
            )
        else:
            last_loss = float(np.mean((final_pred_fit - y_high_fit) ** 2))

        if calibration_source == "nested_holdout":
            raw_calibration = self.model.predict(x_cal)
        else:
            raw_calibration = final_pred_fit
            y_cal = y_high_fit
        self._fit_calibration(raw_calibration, y_cal, method=self.calibration_method)
        self.calibration_source = calibration_source
        self.calibration_sample_count = int(y_cal.shape[0])
        self.training_summary = {
            "objective": self.objective,
            "calibration_method": self.calibration_method,
            "calibration_source": self.calibration_source,
            "calibration_sample_count": self.calibration_sample_count,
            "first_loss": first_loss,
            "last_loss": last_loss,
            "loss_decreased": bool(last_loss <= first_loss),
            "low_fidelity_row_count": int(x_low_fit.shape[0]),
            "high_fidelity_row_count": int(x_high_fit.shape[0]),
            "low_fidelity_resolution": LOW_FIDELITY_RESOLUTION,
            "high_fidelity_resolution": HIGH_FIDELITY_RESOLUTION,
            "low_validation_rmse": float(summary["low_val_rmse"]),
            "high_validation_rmse": float(summary["high_val_rmse"]),
            "calibration_scale": float(summary["calibration_scale"]),
            "empirical_1sigma_coverage": float(summary["empirical_1sigma_coverage"]),
            "max_hidden_firing_rate": float(
                max(
                    self.model.low_fidelity_model.last_max_hidden_firing_rate,
                    self.model.corr_kan.last_max_hidden_firing_rate,
                    self.model.delta_kan.last_max_hidden_firing_rate,
                )
            ),
            "firing_rate_cap_penalty": float(
                max(
                    self.model.low_fidelity_model.last_firing_rate_cap_penalty,
                    self.model.corr_kan.last_firing_rate_cap_penalty,
                    self.model.delta_kan.last_firing_rate_cap_penalty,
                )
            ),
            "fit_latency_ms": float(summary["fit_latency_ms"]),
            "seed": int(seed),
        }
        return self.training_summary

    def _fit_calibration(self, raw_train: np.ndarray, y_train: np.ndarray, *, method: str) -> None:
        if method in {"platt", "nested_platt"}:
            self._fit_train_only_platt(raw_train, y_train)
            self.calibration_kind = "platt"
        elif method in {"isotonic", "nested_isotonic"}:
            thresholds, values = _fit_isotonic_calibration(raw_train, y_train)
            self.isotonic_thresholds = thresholds
            self.isotonic_values = values
            self.calibration_kind = "isotonic"
        else:
            self.calibration_kind = "none"

    def _fit_train_only_platt(self, raw_train: np.ndarray, y_train: np.ndarray) -> None:
        """Fit 2-parameter Platt scaling strictly on training predictions (zero eval leakage)."""
        r = np.clip(np.asarray(raw_train, dtype=np.float64).reshape(-1), -5.0, 5.0)
        y = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if r.size == 0:
            self.platt_scale = 1.0
            self.platt_bias = 0.0
            return
        scale = 4.0
        bias = -2.0
        for _ in range(60):
            z = np.clip(scale * r + bias, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            g_scale = float(np.mean(err * r)) + 1e-2 * (scale - 4.0)
            g_bias = float(np.mean(err)) + 1e-2 * (bias + 2.0)
            w = np.maximum(p * (1.0 - p), 1e-4)
            h_ss = float(np.mean(w * r * r)) + 1e-2
            h_bb = float(np.mean(w)) + 1e-2
            scale = float(np.clip(scale - 0.5 * g_scale / h_ss, 0.5, 16.0))
            bias = float(np.clip(bias - 0.5 * g_bias / h_bb, -12.0, 12.0))
        self.platt_scale = scale
        self.platt_bias = bias

    def predict_proba(self, vectors: list[list[float]]) -> list[float]:
        if not vectors:
            return []
        raw = np.clip(self.model.predict(np.asarray(vectors, dtype=np.float64)), -5.0, 5.0)
        if getattr(self, "calibration_kind", "platt") == "isotonic":
            return _apply_isotonic_calibration(
                raw, self.isotonic_thresholds, self.isotonic_values
            ).astype(float).tolist()
        if getattr(self, "calibration_kind", "platt") == "none":
            return (1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))).astype(float).tolist()
        logits = np.clip(self.platt_scale * raw + self.platt_bias, -30.0, 30.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(float).tolist()

    def predict_with_uncertainty(
        self, vectors: list[list[float]]
    ) -> tuple[list[float], list[float]]:
        if not vectors:
            return [], []
        x = np.asarray(vectors, dtype=np.float64)
        pred, unc = self.model.predict_with_uncertainty(x)
        return pred.astype(float).tolist(), unc.astype(float).tolist()

    def gradient_norm(self, vectors: list[list[float]]) -> list[float]:
        if not vectors:
            return []
        x = np.asarray(vectors, dtype=np.float64)
        return self.model.gradient_norm(x).astype(float).tolist()

    def basis_credit_report(
        self,
        vectors: list[list[float]],
        *,
        firing_epsilon: float = 1e-12,
        dense_rate_threshold: float = 0.20,
    ) -> dict[str, Any]:
        if not vectors:
            raise ValueError("basis_credit_report requires at least one vector")
        return self.model.basis_credit_report(
            np.asarray(vectors, dtype=np.float64),
            firing_epsilon=float(firing_epsilon),
            dense_rate_threshold=float(dense_rate_threshold),
        )


def _seed(seed: str) -> int:
    return int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)


def _basis_lift(value: float) -> list[float]:
    return [value, value * value, math.sin(math.pi * value), math.cos(math.pi * value)]


def feature_schema(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    categorical = ["model_key", "panel_family", "role", "metric", "resolution_level", "zoom_priority"]
    categories = {field: sorted({str(row.get(field)) for row in rows}) for field in categorical}
    numeric = ["model_scale_rank", "hidden_state_tensor_count", "best_layer_index", "normalized_layer_depth", "permutation_percentile"]
    return {"categorical": categorical, "numeric": numeric, "categories": categories}  # type: ignore[return-value]


def vectorize(row: dict[str, Any], schema: dict[str, Any]) -> list[float]:
    vector: list[float] = []
    for field in schema["numeric"]:
        raw = row.get(field)
        value = float(raw) if isinstance(raw, int | float) else 0.0
        if field == "hidden_state_tensor_count":
            value = value / 40.0
        elif field == "best_layer_index":
            value = value / max(float(row.get("hidden_state_tensor_count") or 1.0), 1.0)
        vector.extend(_basis_lift(value))
    vector.append(1.0 if row.get("paired_control_passed") is True else 0.0)
    vector.append(1.0 if row.get("paired_control_passed") is False else 0.0)
    for field in schema["categorical"]:
        value = str(row.get(field))
        vector.extend(1.0 if value == category else 0.0 for category in schema["categories"][field])
    return vector


def vectorize_kan(row: dict[str, Any], schema: dict[str, Any]) -> list[float]:
    """Direct coordinate encoding for B-spline MFKAN (avoids redundant 4x Fourier-poly lift)."""
    vector: list[float] = []
    for field in schema["numeric"]:
        raw = row.get(field)
        value = float(raw) if isinstance(raw, int | float) else 0.0
        if field == "hidden_state_tensor_count":
            value = value / 40.0
        elif field == "best_layer_index":
            value = value / max(float(row.get("hidden_state_tensor_count") or 1.0), 1.0)
        elif field == "model_scale_rank":
            value = value / 8.0
        vector.append(value)
    vector.append(1.0 if row.get("paired_control_passed") is True else 0.0)
    vector.append(1.0 if row.get("paired_control_passed") is False else 0.0)
    for field in schema["categorical"]:
        value = str(row.get(field))
        vector.extend(1.0 if value == category else 0.0 for category in schema["categories"][field])
    return vector


def _labels(rows: list[dict[str, Any]]) -> list[float]:
    return [1.0 if row["passed_exploratory_gate"] else 0.0 for row in rows]


def _train(
    train_vectors: list[list[float]],
    train_labels: list[float],
    *,
    hidden_units: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: str,
    resolutions: list[str] | None = None,
    hidden_sparsity_l1: float = 0.0,
    firing_rate_cap: float = 0.0,
    firing_rate_cap_weight: float = 0.0,
    firing_rate_threshold: float = 1e-12,
    objective: str = "mse",
    calibration_method: str = "platt",
    calibration_fraction: float = 0.25,
) -> tuple[BsplineMFKANClassifier, dict[str, Any]]:
    if not train_vectors:
        raise ValueError("cannot train tomographic MFKAN runner with zero rows")
    model = BsplineMFKANClassifier(
        input_dimension=len(train_vectors[0]),
        hidden_units=int(hidden_units),
        grid=5,
        k=3,
        l2_reg=max(float(weight_decay), 1e-2),
        seed=_seed(seed),
        hidden_sparsity_l1=float(hidden_sparsity_l1),
        firing_rate_cap=float(firing_rate_cap),
        firing_rate_cap_weight=float(firing_rate_cap_weight),
        firing_rate_threshold=float(firing_rate_threshold),
        objective=objective,
        calibration_method=calibration_method,
        calibration_fraction=calibration_fraction,
    )

    # Separate coarse Z1 (low-fidelity) and regional Z2 (high-fidelity) rows when
    # both are present; otherwise fit a self-fidelity MFKAN on the available rows.
    low_vectors: list[list[float]] = []
    low_labels: list[float] = []
    high_vectors: list[list[float]] = []
    high_labels: list[float] = []
    for index, (vector, label) in enumerate(zip(train_vectors, train_labels, strict=True)):
        resolution = resolutions[index] if resolutions is not None and index < len(resolutions) else ""
        if resolution == LOW_FIDELITY_RESOLUTION:
            low_vectors.append(vector)
            low_labels.append(label)
        elif resolution == HIGH_FIDELITY_RESOLUTION:
            high_vectors.append(vector)
            high_labels.append(label)

    if not high_vectors:
        # No Z2 rows in this split (e.g., primary train-Z1/test-Z2): use the
        # available rows as both low- and high-fidelity observations.
        high_vectors = train_vectors
        high_labels = train_labels
        low_vectors = train_vectors
        low_labels = train_labels
    elif not low_vectors:
        low_vectors = high_vectors
        low_labels = high_labels

    summary = model.fit(
        low_vectors,
        low_labels,
        high_vectors,
        high_labels,
        epochs=max(1, int(epochs)),
        learning_rate=float(learning_rate),
        seed=_seed(seed),
    )
    training = {
        "epochs_completed": max(1, int(epochs)),
        "backend": MFKAN_BACKEND_ID,
        "objective": str(objective).strip().lower(),
        "calibration_method": summary["calibration_method"],
        "calibration_source": summary["calibration_source"],
        "calibration_sample_count": int(summary["calibration_sample_count"]),
        "regularization_weight_decay": float(weight_decay),
        "hidden_sparsity_l1": float(hidden_sparsity_l1),
        "firing_rate_cap": float(firing_rate_cap),
        "firing_rate_cap_weight": float(firing_rate_cap_weight),
        "firing_rate_threshold": float(firing_rate_threshold),
        "loss_decreased": bool(summary["loss_decreased"]),
        "first_loss": float(summary["first_loss"]),
        "last_loss": float(summary["last_loss"]),
        "low_fidelity_row_count": int(summary["low_fidelity_row_count"]),
        "high_fidelity_row_count": int(summary["high_fidelity_row_count"]),
        "low_fidelity_resolution": summary["low_fidelity_resolution"],
        "high_fidelity_resolution": summary["high_fidelity_resolution"],
        "low_validation_rmse": float(summary["low_validation_rmse"]),
        "high_validation_rmse": float(summary["high_validation_rmse"]),
        "calibration_scale": float(summary["calibration_scale"]),
        "empirical_1sigma_coverage": float(summary["empirical_1sigma_coverage"]),
        "max_hidden_firing_rate": float(summary["max_hidden_firing_rate"]),
        "firing_rate_cap_penalty": float(summary["firing_rate_cap_penalty"]),
        "fit_latency_ms": float(summary["fit_latency_ms"]),
    }
    return model, training


def _predict(model: BsplineMFKANClassifier, vectors: list[list[float]]) -> list[float]:
    return model.predict_proba(vectors)


def _accuracy(labels: list[float], probabilities: list[float]) -> float | None:
    if not labels:
        return None
    return sum((p >= 0.5) == bool(y) for y, p in zip(labels, probabilities, strict=True)) / len(labels)


def _brier(labels: list[float], probabilities: list[float]) -> float | None:
    if not labels:
        return None
    return sum((p - y) ** 2 for y, p in zip(labels, probabilities, strict=True)) / len(labels)


def evaluate(rows: list[dict[str, Any]], probabilities: list[float]) -> dict[str, Any]:
    labels = _labels(rows)
    high_conf = [abs(probability - 0.5) for probability in probabilities]
    return {
        "row_count": len(rows),
        "accuracy": round(_accuracy(labels, probabilities) or 0.0, 6) if labels else None,
        "brier_score": round(_brier(labels, probabilities) or 0.0, 6) if labels else None,
        "mean_prediction": round(sum(probabilities) / len(probabilities), 6) if probabilities else None,
        "mean_confidence_margin": round(sum(high_conf) / len(high_conf), 6) if high_conf else None,
    }


def _split_train_z1_test_z2(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train = [row for row in rows if row.get("resolution_level") == "Z1_COARSE_MORPHOLOGY"]
    test = [row for row in rows if row.get("resolution_level") == "Z2_REGIONAL_TOMOLOGY"]
    if not train or not test:
        midpoint = max(1, len(rows) // 2)
        return rows[:midpoint], rows[midpoint:]
    return train, test


def _run_split(
    split_id: str,
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    schema: dict[str, Any],
    *,
    hidden_units: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: str,
    hidden_sparsity_l1: float = 0.0,
    firing_rate_cap: float = 0.0,
    firing_rate_cap_weight: float = 0.0,
    firing_rate_threshold: float = 1e-12,
    objective: str = "mse",
    calibration_method: str = "platt",
    calibration_fraction: float = 0.25,
) -> dict[str, Any]:
    train_vectors = [vectorize_kan(row, schema) for row in train_rows]
    eval_vectors = [vectorize_kan(row, schema) for row in eval_rows]
    train_resolutions = [str(row.get("resolution_level") or "") for row in train_rows]
    model, training = _train(
        train_vectors,
        _labels(train_rows),
        hidden_units=hidden_units,
        epochs=epochs,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        seed=f"{seed}::{split_id}",
        resolutions=train_resolutions,
        hidden_sparsity_l1=hidden_sparsity_l1,
        firing_rate_cap=firing_rate_cap,
        firing_rate_cap_weight=firing_rate_cap_weight,
        firing_rate_threshold=firing_rate_threshold,
        objective=objective,
        calibration_method=calibration_method,
        calibration_fraction=calibration_fraction,
    )
    eval_pred, eval_unc = model.predict_with_uncertainty(eval_vectors)
    basis_credit = (
        model.basis_credit_report(eval_vectors)["summary"] if eval_vectors else None
    )
    return {
        "split_id": split_id,
        "train_row_count": len(train_rows),
        "evaluation_row_count": len(eval_rows),
        "training": training,
        "train_evaluation": evaluate(train_rows, _predict(model, train_vectors)),
        "evaluation": evaluate(eval_rows, _predict(model, eval_vectors)),
        "basis_credit_summary": basis_credit,
        "abstention": {
            "mean_predictive_uncertainty": round(float(np.mean(eval_unc)), 6) if eval_unc else None,
            "policy": "diagnostic_uncertainty_only_no_hard_abstention_until_z3",
        },
    }


def _grouped_splits(
    rows: list[dict[str, Any]],
    field: str,
    schema: dict[str, Any],
    *,
    hidden_units: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: str,
    limit: int = 6,
    hidden_sparsity_l1: float = 0.0,
    firing_rate_cap: float = 0.0,
    firing_rate_cap_weight: float = 0.0,
    firing_rate_threshold: float = 1e-12,
    objective: str = "mse",
    calibration_method: str = "platt",
    calibration_fraction: float = 0.25,
) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for value in sorted({str(row.get(field)) for row in rows})[:limit]:
        train = [row for row in rows if str(row.get(field)) != value]
        test = [row for row in rows if str(row.get(field)) == value]
        if train and test:
            reports.append(
                _run_split(
                    f"holdout_{field}_{value}",
                    train,
                    test,
                    schema,
                    hidden_units=hidden_units,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    seed=seed,
                    hidden_sparsity_l1=hidden_sparsity_l1,
                    firing_rate_cap=firing_rate_cap,
                    firing_rate_cap_weight=firing_rate_cap_weight,
                    firing_rate_threshold=firing_rate_threshold,
                    objective=objective,
                    calibration_method=calibration_method,
                    calibration_fraction=calibration_fraction,
                )
            )
    return reports


def build_training_run(
    *,
    dataset: dict[str, Any],
    contract: dict[str, Any],
    hidden_units: int = 16,
    epochs: int = 80,
    learning_rate: float = 0.01,
    weight_decay: float = 0.001,
    seed: str = "tomographic_mfkan_training_run_v0",
    hidden_sparsity_l1: float = 0.0,
    firing_rate_cap: float = 0.0,
    firing_rate_cap_weight: float = 0.0,
    firing_rate_threshold: float = 1e-12,
    objective: str = "mse",
    calibration_method: str = "platt",
    calibration_fraction: float = 0.25,
) -> dict[str, Any]:
    validate_surrogate_dataset(dataset)
    validate_training_contract(contract)
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        raise ValueError("unsupported MFKAN training contract schema")
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    schema = feature_schema(rows)
    train_rows, eval_rows = _split_train_z1_test_z2(rows)
    split_kwargs = {
        "hidden_sparsity_l1": float(hidden_sparsity_l1),
        "firing_rate_cap": float(firing_rate_cap),
        "firing_rate_cap_weight": float(firing_rate_cap_weight),
        "firing_rate_threshold": float(firing_rate_threshold),
        "objective": str(objective).strip().lower(),
        "calibration_method": str(calibration_method).strip().lower(),
        "calibration_fraction": float(calibration_fraction),
    }
    primary = _run_split("train_z1_test_z2", train_rows, eval_rows, schema, hidden_units=hidden_units, epochs=epochs, learning_rate=learning_rate, weight_decay=weight_decay, seed=seed, **split_kwargs)
    model_splits = _grouped_splits(rows, "model_key", schema, hidden_units=hidden_units, epochs=max(1, epochs // 2), learning_rate=learning_rate, weight_decay=weight_decay, seed=seed, **split_kwargs)
    panel_splits = _grouped_splits(rows, "prompt_set_id", schema, hidden_units=hidden_units, epochs=max(1, epochs // 2), learning_rate=learning_rate, weight_decay=weight_decay, seed=seed, **split_kwargs)
    family_splits = _grouped_splits(rows, "panel_family", schema, hidden_units=hidden_units, epochs=max(1, epochs // 2), learning_rate=learning_rate, weight_decay=weight_decay, seed=seed, **split_kwargs)
    return {
        "schema_version": RUN_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": RUN_EVIDENCE_CLASS,
        "claim_classification": RUN_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_contract_schema_version": contract.get("schema_version"),
        "source_row_count": dataset.get("row_count"),
        "runner": {
            "runner_id": "tomographic_bspline_mfkan_v1",
            "implementation_status": "diagnostic_training_runner",
            "backend": MFKAN_BACKEND_ID,
            "architecture": {
                "formula": "f_H(x) = Phi_corr(x, f_L(x)) + Phi_delta(x)",
                "basis": "analytical_cubic_bspline_kan",
                "low_fidelity_source": LOW_FIDELITY_RESOLUTION,
                "high_fidelity_source": HIGH_FIDELITY_RESOLUTION,
                "adaptive_resolution_split": True,
                "analytical_first_and_second_derivatives": True,
                "hidden_sparsity_l1": float(hidden_sparsity_l1),
                "firing_rate_cap": float(firing_rate_cap),
                "firing_rate_cap_weight": float(firing_rate_cap_weight),
                "firing_rate_threshold": float(firing_rate_threshold),
                "objective": str(objective).strip().lower(),
                "calibration_method": str(calibration_method).strip().lower(),
                "calibration_fraction": float(calibration_fraction),
            },
            "hidden_units": hidden_units,
            "input_dimension": len(vectorize_kan(rows[0], schema)) if rows else 0,
            "feature_schema": schema,
            "weights_rendered": False,
            "raw_feature_vectors_rendered": False,
            "raw_rows_rendered": False,
        },
        "training_parameters": {
            "epochs": epochs,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": seed,
            "hidden_sparsity_l1": float(hidden_sparsity_l1),
            "firing_rate_cap": float(firing_rate_cap),
            "firing_rate_cap_weight": float(firing_rate_cap_weight),
            "firing_rate_threshold": float(firing_rate_threshold),
            "objective": str(objective).strip().lower(),
            "calibration_method": str(calibration_method).strip().lower(),
            "calibration_fraction": float(calibration_fraction),
        },
        "primary_split": primary,
        "grouped_split_reports": {
            "leave_one_model_out": model_splits,
            "leave_one_family_out": family_splits,
            "leave_one_prompt_panel_out_limited": panel_splits,
        },
        "baseline_reference": contract.get("baseline_summary"),
        "decision_boundary": {
            "status": "diagnostic_only",
            "minimum_acceptance_rule": "future MFKAN claims require grouped-split improvement over role_rate and panel_family_rate baselines plus negative-control degradation.",
        },
        "limitations": [
            "diagnostic neural runner over metadata-only tomographic surrogate rows",
            "does not render model weights, raw rows, or raw feature vectors",
            "small row counts and role leakage make in-sample metrics insufficient",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_training_run(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != RUN_SCHEMA_VERSION:
        errors.append("unsupported_schema")
    if report.get("evidence_class") != RUN_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != RUN_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    runner = report.get("runner", {})
    if runner.get("weights_rendered") is not False or runner.get("raw_feature_vectors_rendered") is not False or runner.get("raw_rows_rendered") is not False:
        errors.append("raw_or_weight_payload_rendered")
    serialized = json.dumps(report, sort_keys=True).lower()
    for marker in ["prompt_text", ".safetensors", "validated sno", "production ready", "steering safe"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_mfkan_training_run_validation.v0",
        "valid": not errors,
        "errors": errors,
        "source_row_count": report.get("source_row_count"),
        "primary_split_id": report.get("primary_split", {}).get("split_id"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run diagnostic MFKAN-style training over tomographic surrogate rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--seed", default="tomographic_mfkan_training_run_v0")
    parser.add_argument("--hidden-sparsity-l1", type=float, default=0.0)
    parser.add_argument("--firing-rate-cap", type=float, default=0.0)
    parser.add_argument("--firing-rate-cap-weight", type=float, default=0.0)
    parser.add_argument("--firing-rate-threshold", type=float, default=1e-12)
    parser.add_argument("--objective", choices=["mse", "binary_cross_entropy"], default="mse")
    parser.add_argument(
        "--calibration-method",
        choices=["platt", "nested_platt", "isotonic", "nested_isotonic", "none"],
        default="platt",
    )
    parser.add_argument("--calibration-fraction", type=float, default=0.25)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    report = build_training_run(
        dataset=json.loads(args.dataset.read_text()),
        contract=json.loads(args.contract.read_text()),
        hidden_units=args.hidden_units,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        hidden_sparsity_l1=args.hidden_sparsity_l1,
        firing_rate_cap=args.firing_rate_cap,
        firing_rate_cap_weight=args.firing_rate_cap_weight,
        firing_rate_threshold=args.firing_rate_threshold,
        objective=args.objective,
        calibration_method=args.calibration_method,
        calibration_fraction=args.calibration_fraction,
    )
    validation = validate_training_run(report)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic MFKAN training run: {validation['errors']}")
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate diagnostic tomographic MFKAN training run.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_training_run(json.loads(args.report.read_text())))
