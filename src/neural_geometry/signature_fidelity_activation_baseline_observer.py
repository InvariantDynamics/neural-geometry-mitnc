from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    TARGET_LABELS,
    validate_activation_rows_dataset,
)
from neural_geometry.signature_fidelity_activation_rows_contract import ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_dataset import ALLOWED_SPLIT_ROLES
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_BASELINE_OBSERVER_SCHEMA_VERSION = "sno.signature_fidelity_activation_baseline_observer.v0"
ACTIVATION_BASELINE_OBSERVER_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_BASELINE_OBSERVER_DIAGNOSTIC"
ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION = "activation_baseline_observer_not_benchmark_claim"
ACTIVATION_BASELINE_OBSERVER_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_baseline_observer_validation.v0"
ACTIVATION_BASELINE_OBSERVER_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_BASELINE_OBSERVER_VALIDATION"
ACTIVATION_BASELINE_OBSERVER_VALIDATION_CLAIM_CLASSIFICATION = "activation_baseline_observer_validation_not_benchmark_claim"

TRAIN_ROLE = "METRIC_TRAINING"
EVAL_ROLES = {"CALIBRATION", "PRIMARY_EVALUATION", "REPLICATION"}
CONTROL_SEED = "signature_fidelity_activation_baseline_controls_v0"
METRIC_CONTEXT_FEATURE_FAMILIES = {"neighborhood_preservation_summary", "declared_edge_distance_summary"}
REQUIRED_BASELINE_IDS = {
    "majority_class",
    "scalar_threshold",
    "linear_ridge_ovr",
    "nearest_centroid_activation",
    "abstention_policy",
}
REQUIRED_CONTROL_STATUSES = {
    "shuffled_labels": "run",
    "randomized_features": "run",
    "feature_family_ablation": "run",
    "split_role_permutation_rejection": "rejected",
    "metadata_only_baseline_comparison": "deferred_to_A5",
}


def stable_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def label_for_row(row: dict[str, Any]) -> str:
    raw_target = row.get("target")
    target = raw_target if isinstance(raw_target, dict) else {}
    label = str(target.get("label", ""))
    if label not in TARGET_LABELS:
        return "insufficient_evidence"
    return label


def row_id(row: dict[str, Any]) -> str:
    return str(row.get("row_id") or row.get("row_provenance_hash") or "")


def stable_order_key(row: dict[str, Any], *, seed: str, namespace: str) -> str:
    return hashlib.sha256(f"{seed}::{namespace}::{row_id(row)}".encode("utf-8")).hexdigest()


def with_target_label(row: dict[str, Any], label: str) -> dict[str, Any]:
    copied = copy.deepcopy(row)
    raw_target = copied.get("target")
    target = raw_target if isinstance(raw_target, dict) else {}
    target["label"] = label
    copied["target"] = target
    return copied


def split_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_role = {role: [] for role in sorted(ALLOWED_SPLIT_ROLES)}
    for row in rows:
        role = str(row.get("split_role", "UNASSIGNED"))
        by_role.setdefault(role, []).append(row)
    return by_role


def label_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(label_for_row(row) for row in rows)
    return {label: counts.get(label, 0) for label in TARGET_LABELS}


def majority_label(rows: list[dict[str, Any]]) -> str:
    counts = label_distribution(rows)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def feature_family_values(row: dict[str, Any]) -> dict[str, Any]:
    raw_values = row.get("feature_family_values")
    return raw_values if isinstance(raw_values, dict) else {}


def finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float) and math.isfinite(float(value)):
        return float(value)
    return None


def flatten_numeric_features(value: Any, *, prefix: str) -> dict[str, float]:
    features: dict[str, float] = {}
    if isinstance(value, dict):
        for key, child in sorted(value.items(), key=lambda item: str(item[0])):
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            features.update(flatten_numeric_features(child, prefix=child_prefix))
    elif isinstance(value, list):
        if (prefix.endswith("shape") or prefix.endswith("state_shape")) and all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in value):
            element_count = 1
            for item in value:
                element_count *= int(item)
            features[f"{prefix}.rank"] = float(len(value))
            features[f"{prefix}.element_count"] = float(element_count)
    elif isinstance(value, bool):
        features[prefix] = 1.0 if value else 0.0
    else:
        number = finite_number(value)
        if number is not None:
            features[prefix] = number
    return features


def aggregate_feature_dict(row: dict[str, Any], *, excluded_families: set[str] | None = None) -> dict[str, float]:
    excluded = excluded_families or set()
    features: dict[str, float] = {}
    for family, value in sorted(feature_family_values(row).items(), key=lambda item: str(item[0])):
        family_name = str(family)
        if family_name in excluded:
            continue
        features.update(flatten_numeric_features(value, prefix=family_name))
    return features


def feature_names_for_rows(rows: list[dict[str, Any]], *, excluded_families: set[str] | None = None) -> list[str]:
    names: set[str] = set()
    for row in rows:
        names.update(aggregate_feature_dict(row, excluded_families=excluded_families))
    return sorted(names)


def feature_vector(row: dict[str, Any], feature_names: list[str], *, excluded_families: set[str] | None = None) -> list[float]:
    features = aggregate_feature_dict(row, excluded_families=excluded_families)
    return [features.get(name, 0.0) for name in feature_names]


def feature_scale(vectors: list[list[float]]) -> tuple[list[float], list[float]]:
    if not vectors:
        return [], []
    width = len(vectors[0])
    means = [sum(vector[index] for vector in vectors) / len(vectors) for index in range(width)]
    stds: list[float] = []
    for index in range(width):
        variance = sum((vector[index] - means[index]) ** 2 for vector in vectors) / len(vectors)
        std = math.sqrt(variance)
        stds.append(std if std > 1e-12 else 1.0)
    return means, stds


def standardize(vector: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [(value - means[index]) / stds[index] for index, value in enumerate(vector)]


def mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(len(vectors[0]))]


def squared_distance(left: list[float], right: list[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(left, right, strict=True))


def metric_context_present(row: dict[str, Any], *, excluded_families: set[str] | None = None) -> bool:
    excluded = excluded_families or set()
    values = feature_family_values(row)
    for family in METRIC_CONTEXT_FEATURE_FAMILIES - excluded:
        value = values.get(family)
        if isinstance(value, dict) and bool(value):
            return True
    return False


def scalar_threshold_prediction(row: dict[str, Any], *, excluded_families: set[str] | None = None) -> str:
    features = aggregate_feature_dict(row, excluded_families=excluded_families)
    if not features:
        return "insufficient_evidence"
    if metric_context_present(row, excluded_families=excluded_families):
        return "aggregate_summary_with_metric_context"
    return "aggregate_summary_without_metric_context"


def scalar_threshold_confidence(row: dict[str, Any], prediction: str, *, excluded_families: set[str] | None = None) -> float:
    values = feature_family_values(row)
    excluded = excluded_families or set()
    visible_family_count = sum(1 for family in REQUIRED_FEATURE_FAMILIES if family not in excluded and family in values)
    metric_context_count = sum(
        1
        for family in METRIC_CONTEXT_FEATURE_FAMILIES - excluded
        if isinstance(values.get(family), dict) and bool(values.get(family))
    )
    if prediction == "aggregate_summary_with_metric_context":
        base = 0.58 + min(metric_context_count * 0.12, 0.24)
    elif prediction == "aggregate_summary_without_metric_context":
        base = 0.56 + min(visible_family_count * 0.02, 0.16)
    else:
        base = 0.5
    return round(min(max(base, 0.25), 0.95), 6)


def probability_distribution(prediction: str, confidence: float) -> dict[str, float]:
    remaining = max(0.0, 1.0 - confidence)
    other_labels = [label for label in TARGET_LABELS if label != prediction]
    share = remaining / len(other_labels)
    distribution = {label: round(share, 6) for label in TARGET_LABELS}
    distribution[prediction] = round(confidence, 6)
    return distribution


def accuracy(rows: list[dict[str, Any]], predictions: list[str]) -> float | None:
    if not rows:
        return None
    correct = sum(1 for row, prediction in zip(rows, predictions, strict=True) if label_for_row(row) == prediction)
    return correct / len(rows)


def confusion_matrix(rows: list[dict[str, Any]], predictions: list[str]) -> dict[str, dict[str, int]]:
    matrix = {label: {predicted: 0 for predicted in TARGET_LABELS} for label in TARGET_LABELS}
    for row, prediction in zip(rows, predictions, strict=True):
        matrix[label_for_row(row)][prediction] += 1
    return matrix


def macro_f1(rows: list[dict[str, Any]], predictions: list[str]) -> float | None:
    if not rows:
        return None
    matrix = confusion_matrix(rows, predictions)
    f1_values: list[float] = []
    for label in TARGET_LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[other][label] for other in TARGET_LABELS if other != label)
        fn = sum(matrix[label][other] for other in TARGET_LABELS if other != label)
        precision = stable_ratio(tp, tp + fp)
        recall = stable_ratio(tp, tp + fn)
        if precision is None or recall is None or precision + recall == 0:
            f1_values.append(0.0)
        else:
            f1_values.append(2 * precision * recall / (precision + recall))
    return sum(f1_values) / len(f1_values)


def multiclass_brier_score(rows: list[dict[str, Any]], probabilities: list[dict[str, float]]) -> float | None:
    if not rows:
        return None
    total = 0.0
    for row, probs in zip(rows, probabilities, strict=True):
        label = label_for_row(row)
        total += sum((float(probs.get(candidate, 0.0)) - (1.0 if candidate == label else 0.0)) ** 2 for candidate in TARGET_LABELS)
    return total / len(rows)


def reliability_table(rows: list[dict[str, Any]], predictions: list[str], confidences: list[float]) -> list[dict[str, Any]]:
    bands = [(0.0, 0.5, "very_low"), (0.5, 0.7, "low"), (0.7, 0.85, "medium"), (0.85, 1.01, "high")]
    table = []
    for lower, upper, name in bands:
        indices = [index for index, confidence in enumerate(confidences) if lower <= confidence < upper]
        if not indices:
            table.append({"band": name, "row_count": 0, "mean_confidence": None, "accuracy": None})
            continue
        band_rows = [rows[index] for index in indices]
        band_predictions = [predictions[index] for index in indices]
        band_confidences = [confidences[index] for index in indices]
        table.append(
            {
                "band": name,
                "row_count": len(indices),
                "mean_confidence": sum(band_confidences) / len(band_confidences),
                "accuracy": accuracy(band_rows, band_predictions),
            }
        )
    return table


def binary_auc(scores: list[float], labels: list[int]) -> float | None:
    positive_scores = [score for score, label in zip(scores, labels, strict=True) if label == 1]
    negative_scores = [score for score, label in zip(scores, labels, strict=True) if label == 0]
    if not positive_scores or not negative_scores:
        return None
    wins = 0.0
    for positive in positive_scores:
        for negative in negative_scores:
            if positive > negative:
                wins += 1.0
            elif positive == negative:
                wins += 0.5
    return wins / (len(positive_scores) * len(negative_scores))


def binary_average_precision(scores: list[float], labels: list[int]) -> float | None:
    positive_count = sum(labels)
    if positive_count == 0:
        return None
    ranked = sorted(zip(scores, labels, strict=True), key=lambda item: -item[0])
    hits = 0
    precision_sum = 0.0
    for index, (_score, label) in enumerate(ranked, start=1):
        if label == 1:
            hits += 1
            precision_sum += hits / index
    return precision_sum / positive_count


def binary_reduction_metrics(rows: list[dict[str, Any]], probabilities: list[dict[str, float]]) -> dict[str, Any]:
    positive_label = "aggregate_summary_with_metric_context"
    scores = [float(probs.get(positive_label, 0.0)) for probs in probabilities]
    labels = [1 if label_for_row(row) == positive_label else 0 for row in rows]
    return {
        "positive_label": positive_label,
        "positive_count": sum(labels),
        "negative_count": len(labels) - sum(labels),
        "auroc": binary_auc(scores, labels),
        "auprc": binary_average_precision(scores, labels),
        "scope_warning": "binary reduction treats all non-metric-context labels as negative and is diagnostic only",
    }


def evaluate_predictions(
    rows: list[dict[str, Any]],
    predictions: list[str],
    probabilities: list[dict[str, float]],
    confidences: list[float],
) -> dict[str, Any]:
    return {
        "row_count": len(rows),
        "accuracy": accuracy(rows, predictions),
        "macro_f1": macro_f1(rows, predictions),
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "multiclass_brier_score": multiclass_brier_score(rows, probabilities),
        "binary_metric_context_reduction": binary_reduction_metrics(rows, probabilities),
        "reliability_table": reliability_table(rows, predictions, confidences),
        "confusion_matrix": confusion_matrix(rows, predictions),
    }


def evaluate_constant_baseline(reference_rows: list[dict[str, Any]], scoring_rows: list[dict[str, Any]], prediction: str) -> dict[str, Any]:
    reference_distribution = label_distribution(reference_rows)
    confidence = stable_ratio(reference_distribution.get(prediction, 0), len(reference_rows)) or (1.0 / len(TARGET_LABELS))
    predictions = [prediction for _ in scoring_rows]
    probabilities = [probability_distribution(prediction, confidence) for _ in scoring_rows]
    confidences = [confidence for _ in scoring_rows]
    result = evaluate_predictions(scoring_rows, predictions, probabilities, confidences)
    result.update(
        {
            "constant_prediction": prediction,
            "reference_row_count": len(reference_rows),
            "reference_label_distribution": reference_distribution,
        }
    )
    return result


def evaluate_scalar_threshold_baseline(rows: list[dict[str, Any]], *, excluded_families: set[str] | None = None) -> dict[str, Any]:
    predictions = [scalar_threshold_prediction(row, excluded_families=excluded_families) for row in rows]
    confidences = [
        scalar_threshold_confidence(row, prediction, excluded_families=excluded_families)
        for row, prediction in zip(rows, predictions, strict=True)
    ]
    probabilities = [probability_distribution(prediction, confidence) for prediction, confidence in zip(predictions, confidences, strict=True)]
    result = evaluate_predictions(rows, predictions, probabilities, confidences)
    result.update(
        {
            "rule": "metric-context coverage heuristic over activation aggregate summary families",
            "excluded_feature_families": sorted(excluded_families or []),
            "circularity_warning": "heuristic uses aggregate feature-family coverage related to the diagnostic readiness target; use only as a sanity baseline",
            "calibration_warning": "confidence values are deterministic heuristic proxies, not calibrated probabilities",
        }
    )
    return result


def fit_nearest_centroid(reference_rows: list[dict[str, Any]], *, excluded_families: set[str] | None = None) -> dict[str, Any]:
    feature_names = feature_names_for_rows(reference_rows, excluded_families=excluded_families)
    raw_vectors = [feature_vector(row, feature_names, excluded_families=excluded_families) for row in reference_rows]
    means, stds = feature_scale(raw_vectors)
    scaled_vectors = [standardize(vector, means, stds) for vector in raw_vectors]
    by_label: dict[str, list[list[float]]] = {label: [] for label in TARGET_LABELS}
    for row, vector in zip(reference_rows, scaled_vectors, strict=True):
        by_label[label_for_row(row)].append(vector)
    return {
        "feature_names": feature_names,
        "means": means,
        "stds": stds,
        "centroids": {label: mean_vector(vectors) for label, vectors in by_label.items() if vectors},
    }


def nearest_centroid_probabilities(vector: list[float], centroids: dict[str, list[float]]) -> dict[str, float]:
    if not centroids:
        return {label: round(1.0 / len(TARGET_LABELS), 6) for label in TARGET_LABELS}
    inverse_scores = {
        label: 1.0 / (1.0 + squared_distance(vector, centroid))
        for label, centroid in centroids.items()
    }
    total = sum(inverse_scores.values())
    probabilities = {label: 0.0 for label in TARGET_LABELS}
    for label, score in inverse_scores.items():
        probabilities[label] = round(score / total, 6) if total else 0.0
    return probabilities


def nearest_centroid_prediction(row: dict[str, Any], model: dict[str, Any], *, excluded_families: set[str] | None = None) -> tuple[str, dict[str, float], float]:
    feature_names = model.get("feature_names", []) if isinstance(model.get("feature_names"), list) else []
    vector = feature_vector(row, feature_names, excluded_families=excluded_families)
    scaled = standardize(vector, model.get("means", []), model.get("stds", [])) if feature_names else []
    centroids = model.get("centroids", {}) if isinstance(model.get("centroids"), dict) else {}
    probabilities = nearest_centroid_probabilities(scaled, centroids)
    prediction, confidence = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))[0]
    return prediction, probabilities, confidence


def evaluate_nearest_centroid_baseline(
    reference_rows: list[dict[str, Any]],
    scoring_rows: list[dict[str, Any]],
    *,
    excluded_families: set[str] | None = None,
) -> dict[str, Any]:
    model = fit_nearest_centroid(reference_rows, excluded_families=excluded_families)
    prediction_rows = [nearest_centroid_prediction(row, model, excluded_families=excluded_families) for row in scoring_rows]
    predictions = [prediction for prediction, _, _ in prediction_rows]
    probabilities = [probs for _, probs, _ in prediction_rows]
    confidences = [confidence for _, _, confidence in prediction_rows]
    result = evaluate_predictions(scoring_rows, predictions, probabilities, confidences)
    result.update(
        {
            "reference_row_count": len(reference_rows),
            "trained_label_count": len(model.get("centroids", {})),
            "feature_count": len(model.get("feature_names", [])),
            "feature_names": model.get("feature_names", []),
            "excluded_feature_families": sorted(excluded_families or []),
            "model": "nearest_centroid_over_activation_aggregate_summary_features",
            "calibration_warning": "inverse-distance confidence values are uncalibrated diagnostic scores",
            "scope_warning": "learned baseline uses reference rows only when declared split roles are available; descriptive mode uses all rows as reference",
        }
    )
    return result


def softmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {label: round(1.0 / len(TARGET_LABELS), 6) for label in TARGET_LABELS}
    max_score = max(scores.values())
    exp_scores = {label: math.exp(max(min(score - max_score, 50.0), -50.0)) for label, score in scores.items()}
    total = sum(exp_scores.values())
    return {label: round(exp_scores.get(label, 0.0) / total, 6) if total else 0.0 for label in TARGET_LABELS}


def fit_linear_ridge_ovr(
    reference_rows: list[dict[str, Any]],
    *,
    excluded_families: set[str] | None = None,
    ridge: float = 0.1,
    learning_rate: float = 0.05,
    iterations: int = 300,
) -> dict[str, Any]:
    feature_names = feature_names_for_rows(reference_rows, excluded_families=excluded_families)
    raw_vectors = [feature_vector(row, feature_names, excluded_families=excluded_families) for row in reference_rows]
    means, stds = feature_scale(raw_vectors)
    vectors = [standardize(vector, means, stds) for vector in raw_vectors]
    width = len(feature_names)
    weights = {label: [0.0 for _ in range(width)] for label in TARGET_LABELS}
    biases = {label: 0.0 for label in TARGET_LABELS}
    if not vectors:
        return {"feature_names": feature_names, "means": means, "stds": stds, "weights": weights, "biases": biases, "iterations": 0, "ridge": ridge}
    for _ in range(iterations):
        for label in TARGET_LABELS:
            weight = weights[label]
            bias = biases[label]
            grad_w = [0.0 for _ in range(width)]
            grad_b = 0.0
            for row, vector in zip(reference_rows, vectors, strict=True):
                target = 1.0 if label_for_row(row) == label else 0.0
                prediction = bias + sum(weight[index] * vector[index] for index in range(width))
                error = prediction - target
                grad_b += error
                for index in range(width):
                    grad_w[index] += error * vector[index]
            scale = 1.0 / len(vectors)
            biases[label] = bias - learning_rate * grad_b * scale
            weights[label] = [
                weight[index] - learning_rate * ((grad_w[index] * scale) + ridge * weight[index])
                for index in range(width)
            ]
    return {
        "feature_names": feature_names,
        "means": means,
        "stds": stds,
        "weights": weights,
        "biases": biases,
        "iterations": iterations,
        "ridge": ridge,
    }


def linear_ridge_prediction(row: dict[str, Any], model: dict[str, Any], *, excluded_families: set[str] | None = None) -> tuple[str, dict[str, float], float]:
    feature_names = model.get("feature_names", []) if isinstance(model.get("feature_names"), list) else []
    vector = feature_vector(row, feature_names, excluded_families=excluded_families)
    scaled = standardize(vector, model.get("means", []), model.get("stds", [])) if feature_names else []
    raw_weights = model.get("weights")
    weights = raw_weights if isinstance(raw_weights, dict) else {}
    raw_biases = model.get("biases")
    biases = raw_biases if isinstance(raw_biases, dict) else {}
    scores: dict[str, float] = {}
    for label in TARGET_LABELS:
        weight = weights.get(label)
        weight_vector = weight if isinstance(weight, list) else []
        scores[label] = float(biases.get(label, 0.0)) + sum(float(weight_vector[index]) * scaled[index] for index in range(min(len(weight_vector), len(scaled))))
    probabilities = softmax(scores)
    prediction, confidence = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))[0]
    return prediction, probabilities, confidence


def evaluate_linear_ridge_baseline(
    reference_rows: list[dict[str, Any]],
    scoring_rows: list[dict[str, Any]],
    *,
    excluded_families: set[str] | None = None,
) -> dict[str, Any]:
    model = fit_linear_ridge_ovr(reference_rows, excluded_families=excluded_families)
    prediction_rows = [linear_ridge_prediction(row, model, excluded_families=excluded_families) for row in scoring_rows]
    predictions = [prediction for prediction, _, _ in prediction_rows]
    probabilities = [probs for _, probs, _ in prediction_rows]
    confidences = [confidence for _, _, confidence in prediction_rows]
    result = evaluate_predictions(scoring_rows, predictions, probabilities, confidences)
    result.update(
        {
            "reference_row_count": len(reference_rows),
            "trained_label_count": len({label_for_row(row) for row in reference_rows}),
            "feature_count": len(model.get("feature_names", [])),
            "feature_names": model.get("feature_names", []),
            "excluded_feature_families": sorted(excluded_families or []),
            "model": "deterministic_one_vs_rest_linear_ridge_over_activation_aggregate_summary_features",
            "ridge": model.get("ridge"),
            "iterations": model.get("iterations"),
            "weights_rendered": False,
            "calibration_warning": "softmax over ridge scores is an uncalibrated diagnostic probability proxy",
        }
    )
    return result


def evaluate_abstention_baseline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    abstained = []
    non_abstained_rows: list[dict[str, Any]] = []
    non_abstained_predictions: list[str] = []
    for row in rows:
        raw_uncertainty = row.get("uncertainty")
        uncertainty = raw_uncertainty if isinstance(raw_uncertainty, dict) else {}
        should_abstain = uncertainty.get("abstain_from_authority") is True or uncertainty.get("confidence") in {"very_low", "low"}
        abstained.append(should_abstain)
        if not should_abstain:
            non_abstained_rows.append(row)
            non_abstained_predictions.append(scalar_threshold_prediction(row))
    forced_predictions = ["insufficient_evidence" if abstain else scalar_threshold_prediction(row) for row, abstain in zip(rows, abstained, strict=True)]
    return {
        "row_count": len(rows),
        "abstained_count": sum(1 for item in abstained if item),
        "coverage": stable_ratio(sum(1 for item in abstained if not item), len(rows)),
        "selective_accuracy_on_non_abstained": accuracy(non_abstained_rows, non_abstained_predictions),
        "forced_abstention_accuracy": accuracy(rows, forced_predictions),
        "macro_f1_if_abstention_is_insufficient_evidence": macro_f1(rows, forced_predictions),
        "confusion_matrix_if_abstention_is_insufficient_evidence": confusion_matrix(rows, forced_predictions),
        "rule": "abstain when row uncertainty requests abstention or exposes low/very-low confidence",
        "policy_warning": "activation rows currently carry very-low diagnostic readiness confidence; abstention is a safety boundary, not evidence of latent state uncertainty calibration",
    }


def shuffled_label_rows(rows: list[dict[str, Any]], *, seed: str = CONTROL_SEED) -> list[dict[str, Any]]:
    labels = [label_for_row(row) for row in rows]
    shuffled_labels = [label for _, label in sorted(zip([stable_order_key(row, seed=seed, namespace="labels") for row in rows], labels, strict=True))]
    if len(shuffled_labels) > 1 and shuffled_labels == labels:
        shuffled_labels = shuffled_labels[1:] + shuffled_labels[:1]
    return [with_target_label(row, label) for row, label in zip(rows, shuffled_labels, strict=True)]


def randomized_feature_rows(rows: list[dict[str, Any]], *, seed: str = CONTROL_SEED) -> list[dict[str, Any]]:
    feature_rows = [copy.deepcopy(feature_family_values(row)) for row in rows]
    ordered_features = [features for _, features in sorted(zip([stable_order_key(row, seed=seed, namespace="features") for row in rows], feature_rows, strict=True))]
    if len(ordered_features) > 1 and ordered_features == feature_rows:
        ordered_features = ordered_features[1:] + ordered_features[:1]
    randomized_rows: list[dict[str, Any]] = []
    for row, replacement in zip(rows, ordered_features, strict=True):
        copied = copy.deepcopy(row)
        copied["feature_family_values"] = replacement
        randomized_rows.append(copied)
    return randomized_rows


def feature_family_ablation_results(reference_rows: list[dict[str, Any]], scoring_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for family in sorted(REQUIRED_FEATURE_FAMILIES):
        excluded = {family}
        scalar_result = evaluate_scalar_threshold_baseline(scoring_rows, excluded_families=excluded)
        ridge_result = evaluate_linear_ridge_baseline(reference_rows, scoring_rows, excluded_families=excluded)
        centroid_result = evaluate_nearest_centroid_baseline(reference_rows, scoring_rows, excluded_families=excluded)
        results.append(
            {
                "removed_feature_family": family,
                "scalar_threshold_accuracy": scalar_result.get("accuracy"),
                "linear_ridge_accuracy": ridge_result.get("accuracy"),
                "nearest_centroid_accuracy": centroid_result.get("accuracy"),
                "linear_ridge_feature_count": ridge_result.get("feature_count"),
                "nearest_centroid_feature_count": centroid_result.get("feature_count"),
            }
        )
    return results


def negative_control_results(reference_rows: list[dict[str, Any]], scoring_rows: list[dict[str, Any]], majority: str) -> list[dict[str, Any]]:
    shuffled_rows = shuffled_label_rows(scoring_rows)
    randomized_rows = randomized_feature_rows(scoring_rows)
    scalar_predictions = [scalar_threshold_prediction(row) for row in scoring_rows]
    randomized_scalar_predictions = [scalar_threshold_prediction(row) for row in randomized_rows]
    ridge_model = fit_linear_ridge_ovr(reference_rows)
    ridge_predictions = [linear_ridge_prediction(row, ridge_model)[0] for row in scoring_rows]
    randomized_ridge_predictions = [linear_ridge_prediction(row, ridge_model)[0] for row in randomized_rows]
    centroid_model = fit_nearest_centroid(reference_rows)
    centroid_predictions = [nearest_centroid_prediction(row, centroid_model)[0] for row in scoring_rows]
    randomized_centroid_predictions = [nearest_centroid_prediction(row, centroid_model)[0] for row in randomized_rows]
    return [
        {
            "control_id": "shuffled_labels",
            "status": "run",
            "seed": CONTROL_SEED,
            "purpose": "preserve predictions and split structure while deterministically permuting diagnostic labels",
            "majority_class_accuracy": evaluate_constant_baseline(reference_rows, shuffled_rows, majority).get("accuracy"),
            "scalar_threshold_accuracy": accuracy(shuffled_rows, scalar_predictions),
            "linear_ridge_accuracy": accuracy(shuffled_rows, ridge_predictions),
            "nearest_centroid_accuracy": accuracy(shuffled_rows, centroid_predictions),
        },
        {
            "control_id": "randomized_features",
            "status": "run",
            "seed": CONTROL_SEED,
            "purpose": "preserve labels and split structure while deterministically scrambling activation aggregate feature-family values",
            "scalar_threshold_accuracy": accuracy(scoring_rows, randomized_scalar_predictions),
            "linear_ridge_accuracy": accuracy(scoring_rows, randomized_ridge_predictions),
            "nearest_centroid_accuracy": accuracy(scoring_rows, randomized_centroid_predictions),
            "confusion_matrix": confusion_matrix(scoring_rows, randomized_scalar_predictions),
        },
        {
            "control_id": "feature_family_ablation",
            "status": "run",
            "purpose": "remove one aggregate feature family at a time and rerun simple baselines without emitting raw feature vectors",
            "ablations": feature_family_ablation_results(reference_rows, scoring_rows),
        },
        {
            "control_id": "split_role_permutation_rejection",
            "status": "rejected",
            "purpose": "confirm activation baseline observer does not manufacture random or permuted row splits",
            "random_row_splits_used": False,
            "reason": "report builder consumes inherited grouped split roles only; split-role permutation is rejected as an invalid evidence-facing evaluation control",
        },
        {
            "control_id": "metadata_only_baseline_comparison",
            "status": "deferred_to_A5",
            "purpose": "compare activation-backed baselines against metadata-only OSTR baselines in the next staged comparison surface",
            "reason": "A4 establishes activation-backed baselines; A5 performs paired metadata-only versus activation-backed comparison",
        },
    ]


def leakage_overlap(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]]) -> list[str]:
    train_groups = {str(row.get("leakage_group_id")) for row in train_rows}
    eval_groups = {str(row.get("leakage_group_id")) for row in eval_rows}
    return sorted(train_groups & eval_groups)


def baseline_scope(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_role = split_rows(rows)
    train_rows = by_role.get(TRAIN_ROLE, [])
    eval_rows = [row for role in EVAL_ROLES for row in by_role.get(role, [])]
    split_ready = bool(train_rows and eval_rows)
    if split_ready:
        scoring_rows = eval_rows
        reference_rows = train_rows
        scope = "declared_train_eval_split"
    else:
        scoring_rows = rows
        reference_rows = rows
        scope = "descriptive_all_rows_only"
    return {
        "scope": scope,
        "split_ready": split_ready,
        "reference_rows": reference_rows,
        "scoring_rows": scoring_rows,
        "role_counts": {role: len(role_rows) for role, role_rows in by_role.items()},
        "leakage_group_overlap": leakage_overlap(train_rows, eval_rows) if split_ready else [],
    }


def build_activation_baseline_observer_report(dataset: dict[str, Any]) -> dict[str, Any]:
    dataset_validation = validate_activation_rows_dataset(dataset)
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    scope = baseline_scope(rows)
    reference_rows = scope["reference_rows"]
    scoring_rows = scope["scoring_rows"]
    majority = majority_label(reference_rows) if reference_rows else "insufficient_evidence"
    feature_names = feature_names_for_rows(reference_rows + scoring_rows)
    return {
        "schema_version": ACTIVATION_BASELINE_OBSERVER_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_BASELINE_OBSERVER_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_dataset_claim_classification": dataset.get("claim_classification"),
        "source_dataset_id": dataset.get("dataset_id"),
        "source_dataset_row_count": dataset.get("row_count"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "scope": {
            "mode": scope["scope"],
            "split_ready": scope["split_ready"],
            "random_row_splits_used": False,
            "role_counts": scope["role_counts"],
            "leakage_group_overlap": scope["leakage_group_overlap"],
        },
        "feature_space": {
            "feature_family_count": len(dataset.get("feature_families", [])) if isinstance(dataset.get("feature_families"), list) else 0,
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "feature_values_rendered": False,
            "raw_feature_vectors_rendered": False,
        },
        "label_distribution": {
            "reference": label_distribution(reference_rows),
            "scoring": label_distribution(scoring_rows),
        },
        "baselines": [
            {
                "baseline_id": "majority_class",
                "baseline_kind": "constant_prior_from_reference_rows",
                "result": evaluate_constant_baseline(reference_rows, scoring_rows, majority),
            },
            {
                "baseline_id": "scalar_threshold",
                "baseline_kind": "deterministic_activation_aggregate_heuristic",
                "result": evaluate_scalar_threshold_baseline(scoring_rows),
            },
            {
                "baseline_id": "linear_ridge_ovr",
                "baseline_kind": "simple_learned_linear_activation_baseline",
                "result": evaluate_linear_ridge_baseline(reference_rows, scoring_rows),
            },
            {
                "baseline_id": "nearest_centroid_activation",
                "baseline_kind": "simple_learned_activation_centroid_baseline",
                "result": evaluate_nearest_centroid_baseline(reference_rows, scoring_rows),
            },
            {
                "baseline_id": "abstention_policy",
                "baseline_kind": "uncertainty_declared_abstention_baseline",
                "result": evaluate_abstention_baseline(scoring_rows),
            },
        ],
        "negative_controls": negative_control_results(reference_rows, scoring_rows, majority),
        "decision_boundary": {
            "status": "activation_backed_simple_baselines_before_neural_observer",
            "claim_boundary": "runs deterministic baselines over activation aggregate summaries only; does not validate SNO, train a neural observer, or compare against metadata-only baselines until A5",
        },
        "limitations": [
            "activation-backed baseline observer report over aggregate activation rows; not benchmark evidence",
            "targets are diagnostic readiness labels from aggregate feature coverage, not true latent geometry labels",
            "scalar-threshold baseline is a circular sanity check over feature-family coverage related to the diagnostic target",
            "linear-ridge and nearest-centroid baselines are simple aggregate-feature baselines and do not render weights or raw feature vectors",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def baseline_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("baseline_id")): row for row in report.get("baselines", []) if isinstance(row, dict)}


def control_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("control_id")): row for row in report.get("negative_controls", []) if isinstance(row, dict)}


def validate_activation_baseline_observer_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ACTIVATION_BASELINE_OBSERVER_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ACTIVATION_BASELINE_OBSERVER_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_dataset_schema_version") != ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if report.get("source_dataset_claim_classification") != ACTIVATION_ROWS_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if report.get("dataset_validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    raw_scope = report.get("scope")
    scope = raw_scope if isinstance(raw_scope, dict) else {}
    if scope.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    if scope.get("leakage_group_overlap"):
        errors.append("train_eval_leakage_group_overlap")
    raw_feature_space = report.get("feature_space")
    feature_space = raw_feature_space if isinstance(raw_feature_space, dict) else {}
    if feature_space.get("feature_values_rendered") is not False or feature_space.get("raw_feature_vectors_rendered") is not False:
        errors.append("raw_feature_values_must_not_be_rendered")
    baseline_ids = {row.get("baseline_id") for row in report.get("baselines", []) if isinstance(row, dict)}
    if REQUIRED_BASELINE_IDS - baseline_ids:
        errors.append("missing_required_baseline")
    controls = control_by_id(report)
    for control_id, expected_status in REQUIRED_CONTROL_STATUSES.items():
        control = controls.get(control_id)
        if control is None:
            errors.append("missing_required_negative_control")
            continue
        if control.get("status") != expected_status:
            errors.append(f"invalid_control_status_{control_id}")
    limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    for required_text in ["not benchmark evidence", "does not train", "does not validate sno", "production readiness"]:
        if required_text not in limitations:
            errors.append("missing_required_claim_boundary_limitations")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_BASELINE_OBSERVER_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_BASELINE_OBSERVER_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_BASELINE_OBSERVER_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "baseline_count": len(report.get("baselines", [])) if isinstance(report.get("baselines"), list) else 0,
        "control_count": len(report.get("negative_controls", [])) if isinstance(report.get("negative_controls"), list) else 0,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates activation baseline observer report shape, source continuity, grouped split policy, required controls, and raw-payload exclusion only",
            "does not validate benchmark evidence, neural surrogate quality, calibration, SNO, topology recovery, or model behavior",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only activation-backed baseline observer report for activation rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    dataset = load_json(Path(args.dataset).resolve())
    report = build_activation_baseline_observer_report(dataset)
    write_json(output, report)
    validation = validate_activation_baseline_observer_report(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only activation-backed baseline observer report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_activation_baseline_observer_report(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
