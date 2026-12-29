from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_feature_dataset import FEATURE_DATASET_SCHEMA_VERSION, validate_feature_dataset
from neural_geometry.tomographic_feature_split_contract import SPLIT_CONTRACT_SCHEMA_VERSION, validate_feature_split_contract
from neural_geometry.tomographic_scan import write_json


BASELINE_SCHEMA_VERSION = "sno.tomographic_feature_baseline_observer.v0"
BASELINE_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_FEATURE_BASELINE_OBSERVER"
BASELINE_CLAIM_CLASSIFICATION = "tomographic_feature_baseline_observer_not_model_evidence"


def _safe_rate(rows: list[dict[str, Any]]) -> float:
    return sum(1 for row in rows if row["passed_exploratory_gate"]) / len(rows) if rows else 0.0


def _brier(rows: list[dict[str, Any]], predictions: list[float]) -> float:
    return sum((prediction - float(row["passed_exploratory_gate"])) ** 2 for row, prediction in zip(rows, predictions, strict=True)) / len(rows) if rows else 0.0


def _accuracy(rows: list[dict[str, Any]], predictions: list[float]) -> float:
    return sum((prediction >= 0.5) == bool(row["passed_exploratory_gate"]) for row, prediction in zip(rows, predictions, strict=True)) / len(rows) if rows else 0.0


def _evaluate(observer_name: str, train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], predictions: list[float], *, notes: list[str] | None = None) -> dict[str, Any]:
    return {
        "observer_name": observer_name,
        "train_row_count": len(train_rows),
        "eval_row_count": len(eval_rows),
        "accuracy": round(_accuracy(eval_rows, predictions), 6),
        "brier_score": round(_brier(eval_rows, predictions), 6),
        "train_pass_rate": round(_safe_rate(train_rows), 6),
        "eval_pass_rate": round(_safe_rate(eval_rows), 6),
        "mean_prediction": round(sum(predictions) / len(predictions), 6) if predictions else None,
        "prediction_values_rendered": False,
        "notes": notes or [],
    }


def _rate_lookup(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field))].append(row)
    return {key: _safe_rate(items) for key, items in sorted(grouped.items())}


def _predict_rate(rows: list[dict[str, Any]], lookup: dict[str, float], field: str, fallback: float) -> list[float]:
    return [lookup.get(str(row.get(field)), fallback) for row in rows]


def _numeric(row: dict[str, Any], name: str) -> float:
    value = row.get(name)
    return float(value) if isinstance(value, int | float) else 0.0


def _feature_names(train_rows: list[dict[str, Any]], allowed: dict[str, list[str]]) -> list[str]:
    names = list(allowed.get("numeric", []))
    categorical = allowed.get("categorical", [])
    for field in categorical:
        values = sorted({str(row.get(field)) for row in train_rows})
        names.extend(f"{field}={value}" for value in values)
    return names


def _vector(row: dict[str, Any], feature_names: list[str], allowed: dict[str, list[str]]) -> list[float]:
    numeric = set(allowed.get("numeric", []))
    values: list[float] = []
    for name in feature_names:
        if name in numeric:
            values.append(_numeric(row, name))
        elif "=" in name:
            field, expected = name.split("=", 1)
            values.append(1.0 if str(row.get(field)) == expected else 0.0)
        else:
            values.append(0.0)
    return values


def _scale(vectors: list[list[float]]) -> tuple[list[float], list[float]]:
    if not vectors:
        return [], []
    width = len(vectors[0])
    means = [sum(vector[index] for vector in vectors) / len(vectors) for index in range(width)]
    stds = []
    for index, mean in enumerate(means):
        variance = sum((vector[index] - mean) ** 2 for vector in vectors) / len(vectors)
        stds.append(math.sqrt(variance) or 1.0)
    return means, stds


def _standardize(vector: list[float], means: list[float], stds: list[float]) -> list[float]:
    return [(value - means[index]) / stds[index] for index, value in enumerate(vector)]


def _mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return []
    return [sum(vector[index] for vector in vectors) / len(vectors) for index in range(len(vectors[0]))]


def _squared_distance(left: list[float], right: list[float]) -> float:
    return sum((left[index] - right[index]) ** 2 for index in range(min(len(left), len(right))))


def _nearest_centroid_predictions(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], allowed: dict[str, list[str]]) -> tuple[list[float], int]:
    feature_names = _feature_names(train_rows, allowed)
    train_vectors = [_vector(row, feature_names, allowed) for row in train_rows]
    means, stds = _scale(train_vectors)
    scaled_train = [_standardize(vector, means, stds) for vector in train_vectors]
    by_class: dict[bool, list[list[float]]] = defaultdict(list)
    for row, vector in zip(train_rows, scaled_train, strict=True):
        by_class[bool(row["passed_exploratory_gate"])].append(vector)
    if set(by_class) != {False, True}:
        return [_safe_rate(train_rows) for _ in eval_rows], len(feature_names)
    centroids = {klass: _mean_vector(vectors) for klass, vectors in by_class.items()}
    predictions: list[float] = []
    for row in eval_rows:
        vector = _standardize(_vector(row, feature_names, allowed), means, stds)
        d_true = _squared_distance(vector, centroids[True])
        d_false = _squared_distance(vector, centroids[False])
        predictions.append(d_false / (d_true + d_false) if d_true + d_false else _safe_rate(train_rows))
    return predictions, len(feature_names)


def _attach_splits(dataset: dict[str, Any], split_contract: dict[str, Any]) -> list[dict[str, Any]]:
    assignment_by_row = {item["row_id"]: item for item in split_contract["assignments"]}
    rows: list[dict[str, Any]] = []
    for row in dataset["rows"]:
        assignment = assignment_by_row.get(row["row_id"])
        if assignment is None:
            continue
        rows.append({**row, "split_role": assignment["split_role"], "leakage_group_id": assignment["leakage_group_id"]})
    return rows


def _split_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["split_role"])].append(row)
    return dict(grouped)


def _run_observers(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], allowed: dict[str, list[str]]) -> list[dict[str, Any]]:
    fallback = _safe_rate(train_rows)
    reports = [
        _evaluate("majority_pass_rate_on_train", train_rows, eval_rows, [fallback for _ in eval_rows]),
        _evaluate("panel_family_rate_on_train", train_rows, eval_rows, _predict_rate(eval_rows, _rate_lookup(train_rows, "panel_family"), "panel_family", fallback)),
        _evaluate("model_family_rate_on_train", train_rows, eval_rows, _predict_rate(eval_rows, _rate_lookup(train_rows, "model_family"), "model_family", fallback)),
    ]
    centroid_predictions, feature_count = _nearest_centroid_predictions(train_rows, eval_rows, allowed)
    centroid = _evaluate("nearest_centroid_aggregate_features_train_only", train_rows, eval_rows, centroid_predictions)
    centroid.update({"feature_count": feature_count, "raw_feature_vectors_rendered": False, "model_weights_rendered": False})
    reports.append(centroid)
    role_rate = _evaluate(
        "role_rate_leakage_diagnostic_excluded_by_default",
        train_rows,
        eval_rows,
        _predict_rate(eval_rows, _rate_lookup(train_rows, "role"), "role", fallback),
        notes=["diagnostic only; role is excluded by default in the split-contract feature policy"],
    )
    role_rate["excluded_from_primary_model_comparison"] = True
    reports.append(role_rate)
    return reports


def build_feature_baseline_observer(*, dataset: dict[str, Any], split_contract: dict[str, Any]) -> dict[str, Any]:
    dataset_validation = validate_feature_dataset(dataset)
    if not dataset_validation["valid"]:
        raise ValueError(f"invalid feature dataset: {dataset_validation['errors']}")
    split_validation = validate_feature_split_contract(split_contract)
    if not split_validation["valid"]:
        raise ValueError(f"invalid split contract: {split_validation['errors']}")
    if dataset.get("schema_version") != FEATURE_DATASET_SCHEMA_VERSION:
        raise ValueError("unsupported feature dataset schema")
    if split_contract.get("schema_version") != SPLIT_CONTRACT_SCHEMA_VERSION:
        raise ValueError("unsupported split contract schema")
    rows = _attach_splits(dataset, split_contract)
    by_split = _split_rows(rows)
    train_rows = by_split.get("TRAIN", [])
    dev_rows = by_split.get("DEV_HELDOUT_MODEL", [])
    test_rows = by_split.get("TEST_HELDOUT_MODEL", [])
    allowed = split_contract.get("feature_policy", {}).get("allowed_input_features", {})
    allowed_features = allowed if isinstance(allowed, dict) else {}
    eval_reports = {
        "dev_heldout_model": _run_observers(train_rows, dev_rows, allowed_features) if dev_rows else [],
        "test_heldout_model": _run_observers(train_rows, test_rows, allowed_features) if test_rows else [],
    }
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": BASELINE_EVIDENCE_CLASS,
        "claim_classification": BASELINE_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_split_contract_schema_version": split_contract.get("schema_version"),
        "source_row_count": dataset.get("row_count"),
        "split_row_counts": {split: len(items) for split, items in sorted(by_split.items())},
        "target": "passed_exploratory_gate",
        "evaluation_reports": eval_reports,
        "feature_policy": {
            "allowed_input_features": allowed_features,
            "forbidden_input_features": split_contract.get("feature_policy", {}).get("forbidden_input_features", []),
            "excluded_by_default_pending_ablation": split_contract.get("feature_policy", {}).get("excluded_by_default_pending_ablation", []),
            "raw_feature_vectors_rendered": False,
        },
        "readiness": {
            "baseline_ready_for_neural_comparison": bool(train_rows and test_rows),
            "neural_observer_allowed_without_beating_baselines": False,
        },
        "limitations": [
            "baseline observer predicts diagnostic scan outcomes only; it is not latent geometry recovery",
            "held-out TinyLlama evaluates public Llama-architecture plumbing generalization, not Meta Llama scientific validity",
            "simple baselines must be beaten under grouped splits before any MFKAN-style observer has interpretive value",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_feature_baseline_observer(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != BASELINE_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != BASELINE_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != BASELINE_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    eval_reports = report.get("evaluation_reports")
    if not isinstance(eval_reports, dict) or not eval_reports.get("test_heldout_model"):
        errors.append("missing_test_evaluation")
    else:
        names = {item.get("observer_name") for item in eval_reports.get("test_heldout_model", []) if isinstance(item, dict)}
        for required in {"majority_pass_rate_on_train", "panel_family_rate_on_train", "model_family_rate_on_train", "nearest_centroid_aggregate_features_train_only"}:
            if required not in names:
                errors.append(f"missing_observer:{required}")
    feature_policy = report.get("feature_policy") if isinstance(report.get("feature_policy"), dict) else {}
    if feature_policy.get("raw_feature_vectors_rendered") is not False:
        errors.append("raw_feature_vectors_rendered")
    serialized = json.dumps(report, sort_keys=True).lower()
    for marker in ["validated sno", "production ready", "steering safe", "raw activations"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_feature_baseline_observer_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "source_row_count": report.get("source_row_count"),
        "split_row_counts": report.get("split_row_counts", {}),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run split-aware baselines over aggregate tomographic feature rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split-contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    report = build_feature_baseline_observer(dataset=json.loads(args.dataset.read_text()), split_contract=json.loads(args.split_contract.read_text()))
    validation = validate_feature_baseline_observer(report)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic feature baseline observer: {validation['errors']}")
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate split-aware tomographic feature baseline observer report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_feature_baseline_observer(json.loads(args.report.read_text())))
