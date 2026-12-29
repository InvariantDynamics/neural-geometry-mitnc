from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_scan import write_json
from neural_geometry.tomographic_surrogate_dataset import DATASET_SCHEMA_VERSION, validate_surrogate_dataset


BASELINE_SCHEMA_VERSION = "sno.tomographic_surrogate_baseline_observer.v0"
BASELINE_EVIDENCE_CLASS = "DIAGNOSTIC_SURROGATE_BASELINE_OBSERVER"
BASELINE_CLAIM_CLASSIFICATION = "tomographic_surrogate_baseline_not_model_evidence"


def _brier(rows: list[dict[str, Any]], predictions: list[float]) -> float:
    if not rows:
        return 0.0
    return sum((pred - float(row["passed_exploratory_gate"])) ** 2 for row, pred in zip(rows, predictions, strict=True)) / len(rows)


def _accuracy(rows: list[dict[str, Any]], predictions: list[float]) -> float:
    if not rows:
        return 0.0
    return sum((pred >= 0.5) == row["passed_exploratory_gate"] for row, pred in zip(rows, predictions, strict=True)) / len(rows)


def _safe_rate(rows: list[dict[str, Any]]) -> float:
    return sum(1 for row in rows if row["passed_exploratory_gate"]) / len(rows) if rows else 0.0


def _rate_lookup(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(field))].append(row)
    return {key: _safe_rate(items) for key, items in grouped.items()}


def _predict_by_field(rows: list[dict[str, Any]], lookup: dict[str, float], field: str, fallback: float) -> list[float]:
    return [lookup.get(str(row.get(field)), fallback) for row in rows]


def _numeric_features(row: dict[str, Any]) -> list[float]:
    return [
        float(row.get("model_scale_rank") or 0.0),
        float(row.get("hidden_state_tensor_count") or 0.0) / 40.0,
        float(row.get("normalized_layer_depth") or 0.0),
        1.0 if row.get("paired_control_passed") is True else 0.0,
    ]


def _distance(left: list[float], right: list[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _nearest_centroid_predictions(train: list[dict[str, Any]], test: list[dict[str, Any]]) -> list[float]:
    by_class: dict[bool, list[list[float]]] = defaultdict(list)
    for row in train:
        by_class[bool(row["passed_exploratory_gate"])].append(_numeric_features(row))
    centroids: dict[bool, list[float]] = {}
    for klass, vectors in by_class.items():
        centroids[klass] = [sum(vector[index] for vector in vectors) / len(vectors) for index in range(len(vectors[0]))]
    if set(centroids) != {False, True}:
        fallback = _safe_rate(train)
        return [fallback for _ in test]
    predictions: list[float] = []
    for row in test:
        vector = _numeric_features(row)
        d_true = _distance(vector, centroids[True])
        d_false = _distance(vector, centroids[False])
        if d_true + d_false == 0:
            predictions.append(_safe_rate(train))
        else:
            predictions.append(d_false / (d_true + d_false))
    return predictions


def _evaluate(name: str, rows: list[dict[str, Any]], predictions: list[float]) -> dict[str, Any]:
    return {
        "observer_name": name,
        "row_count": len(rows),
        "accuracy": round(_accuracy(rows, predictions), 6),
        "brier_score": round(_brier(rows, predictions), 6),
        "mean_prediction": round(sum(predictions) / len(predictions), 6) if predictions else None,
    }


def _leave_one_model_out(rows: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    for model_key in sorted({row["model_key"] for row in rows}):
        train = [row for row in rows if row["model_key"] != model_key]
        test = [row for row in rows if row["model_key"] == model_key]
        fallback = _safe_rate(train)
        lookup = _rate_lookup(train, field)
        reports.append(
            {
                "held_out_model_key": model_key,
                **_evaluate(f"{field}_rate_leave_one_model_out", test, _predict_by_field(test, lookup, field, fallback)),
            }
        )
    return reports


def build_baseline_observer(*, dataset: dict[str, Any]) -> dict[str, Any]:
    validate_surrogate_dataset(dataset)
    rows = list(dataset["rows"])
    majority = _safe_rate(rows)
    role_lookup = _rate_lookup(rows, "role")
    family_lookup = _rate_lookup(rows, "panel_family")
    zoom_lookup = _rate_lookup(rows, "zoom_priority")
    observers = [
        _evaluate("majority_pass_rate", rows, [majority for _ in rows]),
        _evaluate("role_rate", rows, _predict_by_field(rows, role_lookup, "role", majority)),
        _evaluate("panel_family_rate", rows, _predict_by_field(rows, family_lookup, "panel_family", majority)),
        _evaluate("zoom_priority_rate", rows, _predict_by_field(rows, zoom_lookup, "zoom_priority", majority)),
        _evaluate("nearest_centroid_numeric", rows, _nearest_centroid_predictions(rows, rows)),
    ]
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": BASELINE_EVIDENCE_CLASS,
        "claim_classification": BASELINE_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_row_count": dataset.get("row_count"),
        "source_scan_ids": dataset.get("source_scan_ids", []),
        "target": "passed_exploratory_gate",
        "observer_reports": observers,
        "grouped_split_reports": {
            "leave_one_model_out_role_rate": _leave_one_model_out(rows, "role"),
            "leave_one_model_out_panel_family_rate": _leave_one_model_out(rows, "panel_family"),
        },
        "negative_controls": [
            "majority_pass_rate_baseline",
            "role_rate_baseline_to_expose_role_leakage",
            "leave_one_model_out_grouped_split",
        ],
        "limitations": [
            "baseline observer predicts diagnostic scan outcomes only; it is not latent geometry recovery",
            "role and zoom-priority features can leak target structure and must be compared against grouped splits before MFKAN escalation",
            "nearest-centroid numeric baseline is intentionally weak and metadata-only",
            "does not validate MFKAN quality, SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_baseline_observer(report: dict[str, Any]) -> dict[str, Any]:
    if report.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported tomographic surrogate baseline schema")
    if report.get("evidence_class") != BASELINE_EVIDENCE_CLASS:
        raise ValueError("invalid baseline evidence_class")
    if report.get("claim_classification") != BASELINE_CLAIM_CLASSIFICATION:
        raise ValueError("invalid baseline claim_classification")
    observers = report.get("observer_reports")
    if not isinstance(observers, list) or len(observers) < 3:
        raise ValueError("baseline report must include multiple observers")
    names = {observer.get("observer_name") for observer in observers}
    for required in {"majority_pass_rate", "role_rate", "panel_family_rate", "nearest_centroid_numeric"}:
        if required not in names:
            raise ValueError(f"baseline report missing observer {required}")
    return {
        "schema_version": "sno.tomographic_surrogate_baseline_observer_validation.v0",
        "valid": True,
        "observer_count": len(observers),
        "source_row_count": report.get("source_row_count"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run metadata-only baselines over tomographic surrogate rows.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    report = build_baseline_observer(dataset=json.loads(args.dataset.read_text()))
    validation = validate_baseline_observer(report)
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate tomographic surrogate baseline observer report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_baseline_observer(json.loads(args.report.read_text())))
