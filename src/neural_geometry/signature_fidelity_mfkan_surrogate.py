from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.signature_fidelity_baseline_observer import (
    EVAL_ROLES,
    NUMERIC_FEATURE_NAMES,
    TARGET_LABELS,
    TRAIN_ROLE,
    accuracy,
    confusion_matrix,
    feature_vector,
    label_for_row,
    multiclass_brier_score,
    reliability_table,
    split_rows,
)
from neural_geometry.signature_fidelity_dataset import (
    PROHIBITED_DATASET_KEYS,
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
    validate_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_point_field_observer import (
    POINT_FIELD_SURROGATE_FEATURE_NAMES,
    fit_point_field_reference,
    point_field_surrogate_feature_vectors,
    transform_point_field_rows,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


MFKAN_SURROGATE_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_surrogate.v0"
MFKAN_SURROGATE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_SURROGATE_DIAGNOSTIC"
MFKAN_SURROGATE_CLAIM_CLASSIFICATION = "metadata_mfkan_surrogate_not_benchmark_claim"
MFKAN_SURROGATE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_mfkan_surrogate_validation.v0"
MFKAN_SURROGATE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_MFKAN_SURROGATE_VALIDATION"
MFKAN_SURROGATE_VALIDATION_CLAIM_CLASSIFICATION = "metadata_mfkan_surrogate_validation_not_benchmark_claim"

DEFAULT_KNOTS = [0.0, 0.25, 0.5, 0.75, 1.0]


def triangular_basis(value: float, center: float, width: float = 0.35) -> float:
    return max(0.0, 1.0 - abs(value - center) / width)


def fit_feature_bounds(vectors: list[list[float]]) -> list[tuple[float, float]]:
    if not vectors:
        return []
    width = len(vectors[0])
    bounds: list[tuple[float, float]] = []
    for col in range(width):
        col_values = [float(vec[col]) for vec in vectors]
        lo = min(col_values)
        hi = max(col_values)
        bounds.append((lo, hi))
    return bounds


def scale_vector_to_unit_interval(vector: list[float], bounds: list[tuple[float, float]]) -> list[float]:
    scaled: list[float] = []
    for value, (lo, hi) in zip(vector, bounds, strict=True):
        span = hi - lo
        if span <= 1e-12:
            scaled.append(min(max(float(value), 0.0), 1.0))
        else:
            scaled.append(min(max((float(value) - lo) / span, 0.0), 1.0))
    return scaled


def mfkan_feature_lift(
    vector: list[float],
    *,
    knots: list[float] | None = None,
    feature_bounds: list[tuple[float, float]] | None = None,
) -> list[float]:
    active_knots = knots or DEFAULT_KNOTS
    normalized = scale_vector_to_unit_interval(vector, feature_bounds) if feature_bounds is not None else [
        min(max(float(value), 0.0), 1.0) for value in vector
    ]
    lifted = [1.0]
    for clipped in normalized:
        lifted.append(clipped)
        lifted.extend(triangular_basis(clipped, knot) for knot in active_knots)
    return lifted


def dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def softmax(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {label: round(1.0 / len(TARGET_LABELS), 6) for label in TARGET_LABELS}
    max_score = max(scores.values())
    exponentials = {label: math.exp(score - max_score) for label, score in scores.items()}
    total = sum(exponentials.values())
    return {label: round(exponentials.get(label, 0.0) / total, 6) if total else 0.0 for label in TARGET_LABELS}


def solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    size = len(rhs)
    augmented = [row[:] + [rhs_value] for row, rhs_value in zip(matrix, rhs, strict=True)]
    for pivot_index in range(size):
        best_row = max(range(pivot_index, size), key=lambda row_index: abs(augmented[row_index][pivot_index]))
        augmented[pivot_index], augmented[best_row] = augmented[best_row], augmented[pivot_index]
        pivot = augmented[pivot_index][pivot_index]
        if abs(pivot) < 1e-12:
            augmented[pivot_index][pivot_index] = 1e-12
            pivot = 1e-12
        for column in range(pivot_index, size + 1):
            augmented[pivot_index][column] /= pivot
        for row_index in range(size):
            if row_index == pivot_index:
                continue
            factor = augmented[row_index][pivot_index]
            if factor == 0.0:
                continue
            for column in range(pivot_index, size + 1):
                augmented[row_index][column] -= factor * augmented[pivot_index][column]
    return [augmented[row_index][size] for row_index in range(size)]


def ridge_fit_one_vs_rest(features: list[list[float]], labels: list[str], *, ridge: float) -> dict[str, list[float]]:
    if not features:
        return {label: [] for label in TARGET_LABELS}
    width = len(features[0])
    xtx = [[0.0 for _ in range(width)] for _ in range(width)]
    for vector in features:
        for row_index in range(width):
            for column_index in range(width):
                xtx[row_index][column_index] += vector[row_index] * vector[column_index]
    for index in range(1, width):
        xtx[index][index] += ridge
    xtx[0][0] += 1e-12  # Keep intercept unpenalized while guarding singular zero-row systems
    weights: dict[str, list[float]] = {}
    for label in TARGET_LABELS:
        xty = [0.0 for _ in range(width)]
        for vector, row_label in zip(features, labels, strict=True):
            target = 1.0 if row_label == label else 0.0
            for index in range(width):
                xty[index] += vector[index] * target
        weights[label] = solve_linear_system(xtx, xty)
    return weights


def predict_with_weights(vector: list[float], weights: dict[str, list[float]]) -> tuple[str, dict[str, float], float]:
    scores = {label: dot(vector, label_weights) for label, label_weights in weights.items() if label_weights}
    probabilities = softmax(scores)
    prediction, confidence = sorted(probabilities.items(), key=lambda item: (-item[1], item[0]))[0]
    return prediction, probabilities, confidence


def split_reference_and_scoring_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    by_role = split_rows(rows)
    reference_rows = by_role.get(TRAIN_ROLE, [])
    scoring_rows = [row for role in EVAL_ROLES for row in by_role.get(role, [])]
    if reference_rows and scoring_rows:
        return reference_rows, scoring_rows, "declared_train_eval_split"
    return rows, rows, "descriptive_all_rows_only"


def rotate_rows(rows: list[list[float]]) -> list[list[float]]:
    if len(rows) <= 1:
        return [row[:] for row in rows]
    return [row[:] for row in rows[1:] + rows[:1]]


def augmented_feature_vectors(
    rows: list[dict[str, Any]],
    *,
    include_point_field: bool,
    point_field_k: int,
    rotate_point_field: bool = False,
    point_field_reference: dict[str, Any] | None = None,
) -> tuple[list[str], list[list[float]]]:
    base_vectors = [feature_vector(row) for row in rows]
    feature_names = list(NUMERIC_FEATURE_NAMES)
    if not include_point_field:
        return feature_names, base_vectors
    if point_field_reference is None:
        point_field_vectors = point_field_surrogate_feature_vectors(rows, k=point_field_k)
    else:
        point_field_vectors = transform_point_field_rows(rows, point_field_reference)
    if rotate_point_field:
        point_field_vectors = rotate_rows(point_field_vectors)
    feature_names.extend(POINT_FIELD_SURROGATE_FEATURE_NAMES)
    return feature_names, [base + field for base, field in zip(base_vectors, point_field_vectors, strict=True)]


def evaluate_surrogate(reference_vectors: list[list[float]], reference_rows: list[dict[str, Any]], scoring_vectors: list[list[float]], scoring_rows: list[dict[str, Any]], *, ridge: float) -> dict[str, Any]:
    bounds = fit_feature_bounds(reference_vectors)
    lifted_reference = [mfkan_feature_lift(vector, feature_bounds=bounds) for vector in reference_vectors]
    labels = [label_for_row(row) for row in reference_rows]
    weights = ridge_fit_one_vs_rest(lifted_reference, labels, ridge=ridge)
    lifted_scoring = [mfkan_feature_lift(vector, feature_bounds=bounds) for vector in scoring_vectors]
    prediction_rows = [predict_with_weights(vector, weights) for vector in lifted_scoring]
    predictions = [prediction for prediction, _, _ in prediction_rows]
    probabilities = [probs for _, probs, _ in prediction_rows]
    confidences = [confidence for _, _, confidence in prediction_rows]
    return {
        "row_count": len(scoring_rows),
        "accuracy": accuracy(scoring_rows, predictions),
        "mean_confidence": sum(confidences) / len(confidences) if confidences else None,
        "multiclass_brier_score": multiclass_brier_score(scoring_rows, probabilities),
        "reliability_table": reliability_table(scoring_rows, predictions, confidences),
        "confusion_matrix": confusion_matrix(scoring_rows, predictions),
        "lifted_dimension": len(lifted_reference[0]) if lifted_reference else 0,
        "trained_label_count": len(set(labels)),
    }


def evaluation_delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    candidate_accuracy = candidate.get("accuracy")
    baseline_accuracy = baseline.get("accuracy")
    candidate_brier = candidate.get("multiclass_brier_score")
    baseline_brier = baseline.get("multiclass_brier_score")
    return {
        "accuracy_delta_vs_metadata_only": None if candidate_accuracy is None or baseline_accuracy is None else candidate_accuracy - baseline_accuracy,
        "brier_delta_vs_metadata_only": None if candidate_brier is None or baseline_brier is None else candidate_brier - baseline_brier,
    }


def build_mfkan_surrogate_report(dataset: dict[str, Any], *, ridge: float = 1.0, include_point_field: bool = False, point_field_k: int = 3) -> dict[str, Any]:
    dataset_validation = validate_signature_fidelity_dataset(dataset)
    rows = [row for row in dataset.get("rows", []) if isinstance(row, dict)]
    reference_rows, scoring_rows, scope_mode = split_reference_and_scoring_rows(rows)
    point_field_ref = fit_point_field_reference(reference_rows, k=point_field_k) if include_point_field else None
    feature_names, reference_vectors = augmented_feature_vectors(
        reference_rows,
        include_point_field=include_point_field,
        point_field_k=point_field_k,
        point_field_reference=point_field_ref,
    )
    _, scoring_vectors = augmented_feature_vectors(
        scoring_rows,
        include_point_field=include_point_field,
        point_field_k=point_field_k,
        point_field_reference=point_field_ref,
    )
    evaluation = evaluate_surrogate(reference_vectors, reference_rows, scoring_vectors, scoring_rows, ridge=ridge)
    comparison: dict[str, Any] | None = None
    negative_controls: list[dict[str, Any]] = []
    if include_point_field:
        base_feature_names, base_reference_vectors = augmented_feature_vectors(reference_rows, include_point_field=False, point_field_k=point_field_k)
        _, base_scoring_vectors = augmented_feature_vectors(scoring_rows, include_point_field=False, point_field_k=point_field_k)
        metadata_only = evaluate_surrogate(base_reference_vectors, reference_rows, base_scoring_vectors, scoring_rows, ridge=ridge)
        comparison = {
            "baseline_surrogate_id": "mfkan_metadata_basis_ridge_v0",
            "candidate_surrogate_id": "mfkan_point_field_basis_ridge_v0",
            "metadata_only_feature_names": base_feature_names,
            "metadata_only_evaluation": {key: value for key, value in metadata_only.items() if key not in {"lifted_dimension", "trained_label_count"}},
            "delta": evaluation_delta(evaluation, metadata_only),
            "interpretation_boundary": "deltas are diagnostic associations over metadata-derived observer features, not evidence of activation-manifold mechanism",
        }
        _, control_reference_vectors = augmented_feature_vectors(
            reference_rows,
            include_point_field=True,
            point_field_k=point_field_k,
            rotate_point_field=True,
            point_field_reference=point_field_ref,
        )
        _, control_scoring_vectors = augmented_feature_vectors(
            scoring_rows,
            include_point_field=True,
            point_field_k=point_field_k,
            rotate_point_field=True,
            point_field_reference=point_field_ref,
        )
        control = evaluate_surrogate(control_reference_vectors, reference_rows, control_scoring_vectors, scoring_rows, ridge=ridge)
        negative_controls.append(
            {
                "control_id": "rotated_point_field_descriptors",
                "status": "run",
                "purpose": "preserve scalar metadata features while deterministically rotating point-field descriptors within reference and scoring rows",
                "accuracy": control["accuracy"],
                "multiclass_brier_score": control["multiclass_brier_score"],
            }
        )
    return {
        "schema_version": MFKAN_SURROGATE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": MFKAN_SURROGATE_EVIDENCE_CLASS,
        "claim_classification": MFKAN_SURROGATE_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_dataset_claim_classification": dataset.get("claim_classification"),
        "source_dataset_id": dataset.get("dataset_id"),
        "dataset_validation_valid": bool(dataset_validation.get("valid")),
        "scope": {
            "mode": scope_mode,
            "random_row_splits_used": False,
            "insample_fallback_used": scope_mode == "descriptive_all_rows_only",
            "point_field_fit_on_train_only": bool(include_point_field),
            "circular_target_warning": "metadata_input_features_deterministically_encode_open_set_status_target_use_activation_backed_observers_for_noncircular_eval",
            "reference_row_count": len(reference_rows),
            "scoring_row_count": len(scoring_rows),
        },
        "surrogate": {
            "surrogate_id": "mfkan_point_field_basis_ridge_v0" if include_point_field else "mfkan_metadata_basis_ridge_v0",
            "surrogate_kind": "mfkan_inspired_additive_basis_ridge_classifier",
            "feature_names": feature_names,
            "point_field_features_enabled": include_point_field,
            "point_field_k": point_field_k if include_point_field else None,
            "basis": {
                "family": "per_feature_triangular_spline_lift",
                "knots": DEFAULT_KNOTS,
                "lifted_dimension": evaluation["lifted_dimension"],
                "ridge": ridge,
            },
            "label_count": evaluation["trained_label_count"],
            "target_labels": TARGET_LABELS,
        },
        "evaluation": {key: value for key, value in evaluation.items() if key not in {"lifted_dimension", "trained_label_count"}},
        "comparison": comparison,
        "negative_controls": negative_controls,
        "limitations": [
            "metadata-only MFKAN-inspired surrogate diagnostic; not a neural MFKAN implementation",
            "targets are diagnostic OSTR-derived labels, not true latent geometry labels",
            "confidence values are uncalibrated softmax scores over ridge one-vs-rest outputs",
            "point-field descriptors are metadata-derived local field summaries when enabled, not activation manifold evidence",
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


def validate_mfkan_surrogate_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != MFKAN_SURROGATE_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != MFKAN_SURROGATE_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != MFKAN_SURROGATE_CLAIM_CLASSIFICATION:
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
    raw_surrogate = report.get("surrogate")
    surrogate = raw_surrogate if isinstance(raw_surrogate, dict) else {}
    if surrogate.get("surrogate_kind") != "mfkan_inspired_additive_basis_ridge_classifier":
        errors.append("invalid_surrogate_kind")
    if surrogate.get("point_field_features_enabled") is True and not report.get("negative_controls"):
        errors.append("missing_point_field_negative_control")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": MFKAN_SURROGATE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": MFKAN_SURROGATE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": MFKAN_SURROGATE_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates metadata-only MFKAN-inspired surrogate report shape and raw-payload exclusion only",
            "does not validate neural MFKAN quality, calibration, benchmark evidence, or scientific claims",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only MFKAN-inspired signature/fidelity surrogate diagnostic.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--include-point-field", action="store_true")
    parser.add_argument("--point-field-k", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_mfkan_surrogate_report(
        load_json(Path(args.dataset).resolve()),
        ridge=float(args.ridge),
        include_point_field=bool(args.include_point_field),
        point_field_k=int(args.point_field_k),
    )
    write_json(output, report)
    validation = validate_mfkan_surrogate_report(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only MFKAN-inspired signature/fidelity surrogate diagnostic.")
    parser.add_argument("--report", required=True, type=Path)
    report = load_json(Path(parser.parse_args(argv).report).resolve())
    validation = validate_mfkan_surrogate_report(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
