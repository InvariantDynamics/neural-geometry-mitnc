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
from neural_geometry.signature_fidelity_dataset import (
    ALLOWED_SPLIT_ROLES,
    PROHIBITED_DATASET_KEYS,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


BASELINE_OBSERVER_SCHEMA_VERSION = "sno.signature_fidelity_baseline_observer.v0"
BASELINE_OBSERVER_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_BASELINE_OBSERVER_DIAGNOSTIC"
BASELINE_OBSERVER_CLAIM_CLASSIFICATION = "metadata_baseline_observer_not_benchmark_claim"
BASELINE_OBSERVER_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_baseline_observer_validation.v0"
BASELINE_OBSERVER_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_BASELINE_OBSERVER_VALIDATION"
BASELINE_OBSERVER_VALIDATION_CLAIM_CLASSIFICATION = "metadata_baseline_observer_validation_not_benchmark_claim"
BASELINE_OBSERVER_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_baseline_observer_package.v0"
BASELINE_OBSERVER_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_BASELINE_OBSERVER_PACKAGE"
BASELINE_OBSERVER_PACKAGE_CLAIM_CLASSIFICATION = "metadata_baseline_observer_package_not_benchmark_claim"
BASELINE_OBSERVER_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_baseline_observer_package_validation.v0"
BASELINE_OBSERVER_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_BASELINE_OBSERVER_PACKAGE_VALIDATION"
BASELINE_OBSERVER_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "metadata_baseline_observer_package_validation_not_benchmark_claim"

TRAIN_ROLE = "METRIC_TRAINING"
EVAL_ROLES = {"CALIBRATION", "PRIMARY_EVALUATION", "REPLICATION"}
TARGET_LABELS = [
    "current_frame_compatible",
    "ambiguous_frame_compatibility",
    "novel_or_unmodeled_signature",
    "insufficient_evidence",
]
CONTROL_SEED = "signature_fidelity_baseline_controls_v0"
NUMERIC_FEATURE_NAMES = [
    "top_compatibility",
    "compatible_frame_count",
    "compatibility_margin",
    "novelty_reason_count",
    "best_unexplained_residual_share",
    "low_margin_competition_present",
    "transition_volatility",
    "best_full_r2",
]


def stable_ratio(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_for_row(row: dict[str, Any]) -> str:
    raw_target = row.get("target")
    target = raw_target if isinstance(raw_target, dict) else {}
    label = str(target.get("label", ""))
    if label not in TARGET_LABELS:
        return "insufficient_evidence"
    return label


def row_id(row: dict[str, Any]) -> str:
    return str(row.get("row_id") or row.get("source_signature_id") or "")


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


def feature_dict(row: dict[str, Any]) -> dict[str, Any]:
    raw_features = row.get("feature_family_values")
    features = raw_features if isinstance(raw_features, dict) else {}
    raw_compatibility = features.get("compatibility")
    compatibility: dict[str, Any] = raw_compatibility if isinstance(raw_compatibility, dict) else {}
    raw_open_set = features.get("open_set")
    open_set: dict[str, Any] = raw_open_set if isinstance(raw_open_set, dict) else {}
    raw_residual = features.get("residual")
    residual: dict[str, Any] = raw_residual if isinstance(raw_residual, dict) else {}
    raw_signature = features.get("structural_signature")
    signature: dict[str, Any] = raw_signature if isinstance(raw_signature, dict) else {}
    raw_uncertainty = row.get("uncertainty")
    uncertainty: dict[str, Any] = raw_uncertainty if isinstance(raw_uncertainty, dict) else {}
    raw_novelty_reasons = open_set.get("novelty_reasons")
    novelty_reasons = raw_novelty_reasons if isinstance(raw_novelty_reasons, list) else []
    return {
        "top_compatibility": compatibility.get("top_compatibility"),
        "compatible_frame_count": compatibility.get("compatible_frame_count"),
        "compatibility_margin": uncertainty.get("compatibility_margin"),
        "novelty_reason_count": len(novelty_reasons),
        "best_unexplained_residual_share": residual.get("best_unexplained_residual_share"),
        "low_margin_competition_present": residual.get("low_margin_competition_present"),
        "transition_volatility": residual.get("transition_volatility"),
        "best_full_r2": signature.get("best_full_r2"),
    }


def numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float) and math.isfinite(float(value)):
        return float(value)
    return None


def scalar_threshold_prediction(row: dict[str, Any]) -> str:
    features = feature_dict(row)
    top = numeric(features.get("top_compatibility"))
    margin = numeric(features.get("compatibility_margin"))
    residual = numeric(features.get("best_unexplained_residual_share"))
    volatility = numeric(features.get("transition_volatility"))
    novelty_count = int(features.get("novelty_reason_count") or 0)
    low_margin = bool(features.get("low_margin_competition_present"))
    if top is None:
        return "insufficient_evidence"
    if top < 0.4 or novelty_count >= 2 or (volatility is not None and volatility >= 0.7):
        return "novel_or_unmodeled_signature"
    if low_margin or (margin is not None and margin <= 0.15):
        return "ambiguous_frame_compatibility"
    if residual is not None and residual >= 0.5 and top < 0.75:
        return "novel_or_unmodeled_signature"
    return "current_frame_compatible"


def scalar_threshold_confidence(row: dict[str, Any], prediction: str) -> float:
    features = feature_dict(row)
    top = numeric(features.get("top_compatibility")) or 0.0
    margin = numeric(features.get("compatibility_margin"))
    residual = numeric(features.get("best_unexplained_residual_share"))
    novelty_count = int(features.get("novelty_reason_count") or 0)
    if prediction == "current_frame_compatible":
        base = 0.55 + min(max(top - 0.4, 0.0), 0.5)
    elif prediction == "ambiguous_frame_compatibility":
        base = 0.55 if margin is None else 0.75 - min(max(margin, 0.0), 0.25)
    elif prediction == "novel_or_unmodeled_signature":
        residual_boost = 0.0 if residual is None else min(max(residual - 0.4, 0.0), 0.3)
        base = 0.55 + min(novelty_count * 0.08, 0.24) + residual_boost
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


def feature_vector(row: dict[str, Any]) -> list[float]:
    features = feature_dict(row)
    vector: list[float] = []
    for name in NUMERIC_FEATURE_NAMES:
        value = features.get(name)
        if isinstance(value, bool):
            vector.append(1.0 if value else 0.0)
            continue
        number = numeric(value)
        vector.append(0.0 if number is None else number)
    return vector


def mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return [0.0 for _ in NUMERIC_FEATURE_NAMES]
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(len(NUMERIC_FEATURE_NAMES))]


def squared_distance(left: list[float], right: list[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(left, right, strict=True))


def fit_nearest_centroid(reference_rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    by_label: dict[str, list[list[float]]] = {label: [] for label in TARGET_LABELS}
    for row in reference_rows:
        by_label[label_for_row(row)].append(feature_vector(row))
    return {label: mean_vector(vectors) for label, vectors in by_label.items() if vectors}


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


def nearest_centroid_prediction(row: dict[str, Any], centroids: dict[str, list[float]]) -> tuple[str, dict[str, float], float]:
    probabilities = nearest_centroid_probabilities(feature_vector(row), centroids)
    prediction, confidence = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))[0]
    return prediction, probabilities, confidence


def shuffled_label_rows(rows: list[dict[str, Any]], *, seed: str = CONTROL_SEED) -> list[dict[str, Any]]:
    labels = [label_for_row(row) for row in rows]
    shuffled_labels = [label for _, label in sorted(zip([stable_order_key(row, seed=seed, namespace="labels") for row in rows], labels, strict=True))]
    if len(shuffled_labels) > 1 and shuffled_labels == labels:
        shuffled_labels = shuffled_labels[1:] + shuffled_labels[:1]
    return [with_target_label(row, label) for row, label in zip(rows, shuffled_labels, strict=True)]


def randomized_feature_rows(rows: list[dict[str, Any]], *, seed: str = CONTROL_SEED) -> list[dict[str, Any]]:
    feature_rows = [feature_dict(row) for row in rows]
    ordered_features = [features for _, features in sorted(zip([stable_order_key(row, seed=seed, namespace="features") for row in rows], feature_rows, strict=True))]
    if len(ordered_features) > 1 and ordered_features == feature_rows:
        ordered_features = ordered_features[1:] + ordered_features[:1]
    randomized_rows: list[dict[str, Any]] = []
    for row, replacement in zip(rows, ordered_features, strict=True):
        copied = copy.deepcopy(row)
        raw_feature_families = copied.get("feature_family_values")
        feature_families = raw_feature_families if isinstance(raw_feature_families, dict) else {}
        raw_compatibility = feature_families.get("compatibility")
        compatibility = raw_compatibility if isinstance(raw_compatibility, dict) else {}
        raw_residual = feature_families.get("residual")
        residual = raw_residual if isinstance(raw_residual, dict) else {}
        raw_signature = feature_families.get("structural_signature")
        signature = raw_signature if isinstance(raw_signature, dict) else {}
        raw_open_set = feature_families.get("open_set")
        open_set = raw_open_set if isinstance(raw_open_set, dict) else {}
        raw_uncertainty = copied.get("uncertainty")
        uncertainty = raw_uncertainty if isinstance(raw_uncertainty, dict) else {}
        compatibility["top_compatibility"] = replacement.get("top_compatibility")
        compatibility["compatible_frame_count"] = replacement.get("compatible_frame_count")
        residual["best_unexplained_residual_share"] = replacement.get("best_unexplained_residual_share")
        residual["low_margin_competition_present"] = replacement.get("low_margin_competition_present")
        residual["transition_volatility"] = replacement.get("transition_volatility")
        signature["best_full_r2"] = replacement.get("best_full_r2")
        open_set["novelty_reasons"] = ["control_scrambled_reason"] * int(replacement.get("novelty_reason_count") or 0)
        uncertainty["compatibility_margin"] = replacement.get("compatibility_margin")
        feature_families["compatibility"] = compatibility
        feature_families["residual"] = residual
        feature_families["structural_signature"] = signature
        feature_families["open_set"] = open_set
        copied["feature_family_values"] = feature_families
        copied["uncertainty"] = uncertainty
        randomized_rows.append(copied)
    return randomized_rows


def accuracy(rows: list[dict[str, Any]], predictions: list[str]) -> float | None:
    if not rows:
        return None
    correct = sum(1 for row, prediction in zip(rows, predictions, strict=True) if label_for_row(row) == prediction)
    return correct / len(rows)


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


def confusion_matrix(rows: list[dict[str, Any]], predictions: list[str]) -> dict[str, dict[str, int]]:
    matrix = {label: {predicted: 0 for predicted in TARGET_LABELS} for label in TARGET_LABELS}
    for row, prediction in zip(rows, predictions, strict=True):
        matrix[label_for_row(row)][prediction] += 1
    return matrix


def evaluate_constant_baseline(rows: list[dict[str, Any]], prediction: str) -> dict[str, Any]:
    predictions = [prediction for _ in rows]
    return {
        "row_count": len(rows),
        "constant_prediction": prediction,
        "accuracy": accuracy(rows, predictions),
        "confusion_matrix": confusion_matrix(rows, predictions),
    }


def evaluate_scalar_threshold_baseline(rows: list[dict[str, Any]]) -> dict[str, Any]:
    predictions = [scalar_threshold_prediction(row) for row in rows]
    confidences = [scalar_threshold_confidence(row, prediction) for row, prediction in zip(rows, predictions, strict=True)]
    probabilities = [probability_distribution(prediction, confidence) for prediction, confidence in zip(predictions, confidences, strict=True)]
    return {
        "row_count": len(rows),
        "accuracy": accuracy(rows, predictions),
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "multiclass_brier_score": multiclass_brier_score(rows, probabilities),
        "reliability_table": reliability_table(rows, predictions, confidences),
        "confusion_matrix": confusion_matrix(rows, predictions),
        "rule": "top_compatibility/margin/residual/volatility heuristic over metadata-only OSTR-derived features",
        "circularity_warning": "heuristic uses features derived from the same diagnostic OSTR rules that produced labels; use only as a sanity baseline",
        "calibration_warning": "confidence values are deterministic heuristic proxies, not calibrated probabilities",
    }


def evaluate_nearest_centroid_baseline(reference_rows: list[dict[str, Any]], scoring_rows: list[dict[str, Any]]) -> dict[str, Any]:
    centroids = fit_nearest_centroid(reference_rows)
    prediction_rows = [nearest_centroid_prediction(row, centroids) for row in scoring_rows]
    predictions = [prediction for prediction, _, _ in prediction_rows]
    probabilities = [probs for _, probs, _ in prediction_rows]
    confidences = [confidence for _, _, confidence in prediction_rows]
    return {
        "row_count": len(scoring_rows),
        "reference_row_count": len(reference_rows),
        "trained_label_count": len(centroids),
        "feature_names": NUMERIC_FEATURE_NAMES,
        "accuracy": accuracy(scoring_rows, predictions),
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "multiclass_brier_score": multiclass_brier_score(scoring_rows, probabilities),
        "reliability_table": reliability_table(scoring_rows, predictions, confidences),
        "confusion_matrix": confusion_matrix(scoring_rows, predictions),
        "model": "nearest_centroid_over_metadata_feature_vector",
        "calibration_warning": "inverse-distance confidence values are uncalibrated diagnostic scores",
        "scope_warning": "learned baseline uses reference rows only when declared split roles are available; descriptive mode uses all rows as reference",
    }


def negative_control_results(reference_rows: list[dict[str, Any]], scoring_rows: list[dict[str, Any]], majority: str) -> list[dict[str, Any]]:
    shuffled_rows = shuffled_label_rows(scoring_rows)
    randomized_rows = randomized_feature_rows(scoring_rows)
    centroids = fit_nearest_centroid(reference_rows)
    scalar_predictions = [scalar_threshold_prediction(row) for row in scoring_rows]
    randomized_feature_predictions = [scalar_threshold_prediction(row) for row in randomized_rows]
    centroid_predictions = [nearest_centroid_prediction(row, centroids)[0] for row in scoring_rows]
    randomized_centroid_predictions = [nearest_centroid_prediction(row, centroids)[0] for row in randomized_rows]
    return [
        {
            "control_id": "shuffled_labels",
            "status": "run",
            "seed": CONTROL_SEED,
            "purpose": "preserve predictions and split structure while deterministically permuting diagnostic labels",
            "majority_class_accuracy": evaluate_constant_baseline(shuffled_rows, majority)["accuracy"],
            "scalar_threshold_accuracy": accuracy(shuffled_rows, scalar_predictions),
            "nearest_centroid_accuracy": accuracy(shuffled_rows, centroid_predictions),
        },
        {
            "control_id": "randomized_features",
            "status": "run",
            "seed": CONTROL_SEED,
            "purpose": "preserve labels and split structure while deterministically scrambling metadata features used by scalar threshold baseline",
            "scalar_threshold_accuracy": accuracy(scoring_rows, randomized_feature_predictions),
            "nearest_centroid_accuracy": accuracy(scoring_rows, randomized_centroid_predictions),
            "confusion_matrix": confusion_matrix(scoring_rows, randomized_feature_predictions),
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


def build_baseline_observer_report(dataset: dict[str, Any]) -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    scope = baseline_scope(rows)
    reference_rows = scope["reference_rows"]
    scoring_rows = scope["scoring_rows"]
    majority = majority_label(reference_rows) if reference_rows else "insufficient_evidence"
    return {
        "schema_version": BASELINE_OBSERVER_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": BASELINE_OBSERVER_EVIDENCE_CLASS,
        "claim_classification": BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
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
        "label_distribution": {
            "reference": label_distribution(reference_rows),
            "scoring": label_distribution(scoring_rows),
        },
        "baselines": [
            {
                "baseline_id": "majority_class",
                "baseline_kind": "constant_prior_from_reference_rows",
                "result": evaluate_constant_baseline(scoring_rows, majority),
            },
            {
                "baseline_id": "scalar_threshold",
                "baseline_kind": "deterministic_metadata_heuristic",
                "result": evaluate_scalar_threshold_baseline(scoring_rows),
            },
            {
                "baseline_id": "nearest_centroid_metadata",
                "baseline_kind": "simple_learned_metadata_baseline",
                "result": evaluate_nearest_centroid_baseline(reference_rows, scoring_rows),
            },
        ],
        "negative_controls": negative_control_results(reference_rows, scoring_rows, majority),
        "limitations": [
            "metadata-only baseline observer report over signature/fidelity rows; not benchmark evidence",
            "targets are diagnostic OSTR-derived labels, not true latent geometry labels",
            "scalar-threshold baseline is a circular sanity check over features derived from OSTR rules",
            "does not train, calibrate, or certify a neural surrogate observer; nearest-centroid is a simple metadata baseline only",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def walk_for_prohibited_keys(value: Any, path: str = "") -> list[str]:
    findings: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text.lower() in PROHIBITED_DATASET_KEYS:
                findings.append(child_path)
            findings.extend(walk_for_prohibited_keys(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            findings.extend(walk_for_prohibited_keys(child, f"{path}[{index}]"))
    return findings


def validate_baseline_observer_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != BASELINE_OBSERVER_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != BASELINE_OBSERVER_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != BASELINE_OBSERVER_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("source_dataset_schema_version") != SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION:
        errors.append("invalid_source_dataset_schema_version")
    if report.get("source_dataset_claim_classification") != SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_dataset_claim_classification")
    if report.get("dataset_validation_valid") is not True:
        errors.append("source_dataset_validation_not_valid")
    raw_scope = report.get("scope")
    scope = raw_scope if isinstance(raw_scope, dict) else {}
    if scope.get("random_row_splits_used") is not False:
        errors.append("random_row_splits_must_not_be_used")
    if scope.get("leakage_group_overlap"):
        errors.append("train_eval_leakage_group_overlap")
    baseline_ids = {row.get("baseline_id") for row in report.get("baselines", []) if isinstance(row, dict)}
    if {"majority_class", "scalar_threshold", "nearest_centroid_metadata"} - baseline_ids:
        errors.append("missing_required_baseline")
    controls = report.get("negative_controls")
    if not isinstance(controls, list):
        errors.append("missing_negative_controls")
        controls = []
    control_ids = {row.get("control_id") for row in controls if isinstance(row, dict)}
    if {"shuffled_labels", "randomized_features"} - control_ids:
        errors.append("missing_required_negative_control")
    if any(isinstance(row, dict) and row.get("status") != "run" for row in controls):
        errors.append("negative_control_not_run")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": BASELINE_OBSERVER_VALIDATION_SCHEMA_VERSION,
        "evidence_class": BASELINE_OBSERVER_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": BASELINE_OBSERVER_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "baseline_count": len(report.get("baselines", [])) if isinstance(report.get("baselines"), list) else 0,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates baseline observer report shape and raw-payload exclusion only",
            "does not validate surrogate observer quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def baseline_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("baseline_id")): row for row in report.get("baselines", []) if isinstance(row, dict)}


def control_by_id(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row.get("control_id")): row for row in report.get("negative_controls", []) if isinstance(row, dict)}


def render_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    baselines = baseline_by_id(report)
    controls = control_by_id(report)
    raw_scope = report.get("scope")
    scope: dict[str, Any] = raw_scope if isinstance(raw_scope, dict) else {}
    majority_result = baselines.get("majority_class", {}).get("result", {})
    scalar_result = baselines.get("scalar_threshold", {}).get("result", {})
    centroid_result = baselines.get("nearest_centroid_metadata", {}).get("result", {})
    lines = [
        "# Signature/Fidelity Baseline Observer Package",
        "",
        "## Claim Classification",
        "",
        f"`{report.get('claim_classification')}`",
        "",
        "## Evidence Class",
        "",
        f"`{report.get('evidence_class')}`",
        "",
        "## Validation",
        "",
        f"- Valid: `{str(validation.get('valid')).lower()}`",
        f"- Errors: `{json.dumps(validation.get('errors', []), sort_keys=True)}`",
        "",
        "## Scope",
        "",
        f"- Mode: `{scope.get('mode')}`",
        f"- Split ready: `{str(scope.get('split_ready')).lower()}`",
        f"- Random row splits used: `{str(scope.get('random_row_splits_used')).lower()}`",
        f"- Role counts: `{json.dumps(scope.get('role_counts', {}), sort_keys=True)}`",
        f"- Leakage group overlap: `{json.dumps(scope.get('leakage_group_overlap', []), sort_keys=True)}`",
        "",
        "## Baselines",
        "",
        "| Baseline | Accuracy | Rows |",
        "| --- | ---: | ---: |",
        f"| majority_class | {majority_result.get('accuracy')} | {majority_result.get('row_count')} |",
        f"| scalar_threshold | {scalar_result.get('accuracy')} | {scalar_result.get('row_count')} |",
        f"| nearest_centroid_metadata | {centroid_result.get('accuracy')} | {centroid_result.get('row_count')} |",
        "",
        "## Calibration Diagnostics",
        "",
        f"- Scalar-threshold mean confidence: `{scalar_result.get('mean_confidence')}`",
        f"- Scalar-threshold multiclass Brier score: `{scalar_result.get('multiclass_brier_score')}`",
        f"- Nearest-centroid mean confidence: `{centroid_result.get('mean_confidence')}`",
        f"- Nearest-centroid multiclass Brier score: `{centroid_result.get('multiclass_brier_score')}`",
        "- Confidence values are deterministic heuristic proxies, not calibrated probabilities.",
        f"- Reliability table: `{json.dumps(scalar_result.get('reliability_table', []), sort_keys=True)}`",
        "",
        "## Negative Controls",
        "",
        "| Control | Status | Scalar-threshold accuracy |",
        "| --- | --- | ---: |",
        f"| shuffled_labels | {controls.get('shuffled_labels', {}).get('status')} | {controls.get('shuffled_labels', {}).get('scalar_threshold_accuracy')} |",
        f"| randomized_features | {controls.get('randomized_features', {}).get('status')} | {controls.get('randomized_features', {}).get('scalar_threshold_accuracy')} |",
        "",
        "## Raw Payload Policy",
        "",
        "- Raw payload content rendered: `false`",
        "",
        "## Limitations",
        "",
    ]
    lines.extend([f"- {limitation}" for limitation in report.get("limitations", [])])
    lines.append("")
    return "\n".join(lines)


def package_manifest(report: dict[str, Any], validation: dict[str, Any], files: dict[str, Path]) -> dict[str, Any]:
    return {
        "schema_version": BASELINE_OBSERVER_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": BASELINE_OBSERVER_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": BASELINE_OBSERVER_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "files": {name: {"path": path.name, "sha256": file_sha256(path)} for name, path in sorted(files.items())},
        "limitations": [
            "metadata-only baseline observer package; not benchmark evidence",
            "does not validate surrogate observer quality, calibration, SNO, behavior alignment, steering, or production readiness",
        ],
    }


def write_baseline_observer_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_baseline_observer_report(report)
    report_path = output_dir / "baseline_observer_report.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_markdown(report, validation))
    manifest = package_manifest(report, validation, {"baseline_observer_report": report_path, "validation": validation_path, "summary": summary_path})
    write_json(manifest_path, manifest)
    return {
        "baseline_observer_report": str(report_path),
        "validation": str(validation_path),
        "summary": str(summary_path),
        "manifest": str(manifest_path),
    }


def load_baseline_observer_package(report_dir: Path) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    report_path = report_dir / "baseline_observer_report.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            raise ValueError(f"missing {path.name} in {report_dir}")
    return load_json(report_path), load_json(validation_path), summary_path.read_text(), load_json(manifest_path)


def validate_baseline_observer_package(report_dir: Path) -> dict[str, Any]:
    report, validation, summary, manifest = load_baseline_observer_package(report_dir)
    errors: list[str] = []
    report_validation = validate_baseline_observer_report(report)
    if not report_validation.get("valid"):
        errors.append("baseline_observer_report_invalid")
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if manifest.get("schema_version") != BASELINE_OBSERVER_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != BASELINE_OBSERVER_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != BASELINE_OBSERVER_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True:
        errors.append("manifest_validation_not_valid")
    expected_files = {
        "baseline_observer_report": report_dir / "baseline_observer_report.json",
        "validation": report_dir / "validation.json",
        "summary": report_dir / "summary.md",
    }
    raw_manifest_files = manifest.get("files")
    manifest_files = raw_manifest_files if isinstance(raw_manifest_files, dict) else {}
    for name, path in expected_files.items():
        raw_entry = manifest_files.get(name)
        entry = raw_entry if isinstance(raw_entry, dict) else {}
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    required_summary_sections = [
        "# Signature/Fidelity Baseline Observer Package",
        "## Claim Classification",
        "## Evidence Class",
        "## Validation",
        "## Scope",
        "## Baselines",
        "## Calibration Diagnostics",
        "## Negative Controls",
        "## Raw Payload Policy",
        "## Limitations",
    ]
    if any(section not in summary for section in required_summary_sections):
        errors.append("missing_required_summary_sections")
    required_limitations = ["does not train", "does not validate SNO", "production readiness"]
    combined_limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    if any(text.lower() not in combined_limitations for text in required_limitations):
        errors.append("missing_required_claim_boundary_limitations")
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": BASELINE_OBSERVER_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": BASELINE_OBSERVER_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": BASELINE_OBSERVER_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "baseline_count": report_validation.get("baseline_count"),
        "validation_valid": validation.get("valid"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only package completeness, manifest hashes, and raw-payload exclusion only",
            "does not validate surrogate observer quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only baseline observer report for a signature/fidelity dataset.")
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
    report = build_baseline_observer_report(dataset)
    write_json(output, report)
    validation = validate_baseline_observer_report(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only signature/fidelity baseline observer report.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_baseline_observer_report(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only signature/fidelity baseline observer package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    dataset = load_json(Path(args.dataset).resolve())
    report = build_baseline_observer_report(dataset)
    paths = write_baseline_observer_package(report, output_dir)
    validation = validate_baseline_observer_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only signature/fidelity baseline observer package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_baseline_observer_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
