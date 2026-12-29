from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_mfkan_training_contract import validate_training_contract
from neural_geometry.tomographic_mfkan_training_runner import build_training_run, validate_training_run
from neural_geometry.tomographic_scan import write_json
from neural_geometry.tomographic_surrogate_dataset import validate_surrogate_dataset


ABLATION_SCHEMA_VERSION = "sno.tomographic_mfkan_ablation.v0"
ABLATION_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_MFKAN_ABLATION"
ABLATION_CLAIM_CLASSIFICATION = "tomographic_mfkan_ablation_not_model_evidence"


ABLATION_FEATURE_FIELDS = {
    "remove_role": {"role"},
    "remove_zoom_priority": {"zoom_priority"},
    "remove_paired_control": {"paired_control_passed"},
    "remove_panel_family": {"panel_family"},
    "numeric_only": {"model_key", "model_family", "prompt_set_id", "panel_family", "role", "metric", "resolution_level", "zoom_priority", "paired_control_passed"},
    "categorical_only": {"model_scale_rank", "hidden_state_tensor_count", "best_layer_index", "normalized_layer_depth", "permutation_percentile", "paired_control_passed"},
}


def _ablated_dataset(dataset: dict[str, Any], fields: set[str], ablation_id: str) -> dict[str, Any]:
    clone = json.loads(json.dumps(dataset))
    clone["rows"] = []
    for row in dataset.get("rows", []):
        if not isinstance(row, dict):
            continue
        copy = dict(row)
        for field in fields:
            if field in copy:
                if field == "paired_control_passed":
                    copy[field] = False
                elif field == "zoom_priority":
                    copy[field] = "none"
                else:
                    copy[field] = None
        copy["row_id"] = f"{row['row_id']}::{ablation_id}"
        clone["rows"].append(copy)
    clone["row_count"] = len(clone["rows"])
    return clone


def _score(run: dict[str, Any]) -> dict[str, Any]:
    primary = run.get("primary_split", {}).get("evaluation", {})
    model = run.get("grouped_split_reports", {}).get("leave_one_model_out", [])
    panel = run.get("grouped_split_reports", {}).get("leave_one_prompt_panel_out_limited", [])
    def mean_acc(items: list[dict[str, Any]]) -> float | None:
        vals = [x.get("evaluation", {}).get("accuracy") for x in items]
        nums = [float(v) for v in vals if isinstance(v, int | float)]
        return round(sum(nums) / len(nums), 6) if nums else None
    return {
        "primary_accuracy": primary.get("accuracy"),
        "primary_brier_score": primary.get("brier_score"),
        "leave_one_model_out_mean_accuracy": mean_acc(model),
        "leave_one_prompt_panel_out_limited_mean_accuracy": mean_acc(panel),
    }


def build_ablation_report(*, dataset: dict[str, Any], contract: dict[str, Any], hidden_units: int = 16, epochs: int = 60, seed: str = "tomographic_mfkan_ablation_v0") -> dict[str, Any]:
    validate_surrogate_dataset(dataset)
    validate_training_contract(contract)
    baseline_run = build_training_run(dataset=dataset, contract=contract, hidden_units=hidden_units, epochs=epochs, seed=f"{seed}::baseline")
    baseline_validation = validate_training_run(baseline_run)
    if not baseline_validation["valid"]:
        raise ValueError(f"invalid baseline run: {baseline_validation['errors']}")
    baseline_score = _score(baseline_run)
    rows: list[dict[str, Any]] = []
    for ablation_id, fields in ABLATION_FEATURE_FIELDS.items():
        ablated = _ablated_dataset(dataset, fields, ablation_id)
        run = build_training_run(dataset=ablated, contract=contract, hidden_units=hidden_units, epochs=epochs, seed=f"{seed}::{ablation_id}")
        validation = validate_training_run(run)
        score = _score(run)
        rows.append({
            "ablation_id": ablation_id,
            "removed_or_neutralized_fields": sorted(fields),
            "valid": validation["valid"],
            "score": score,
            "delta_vs_full": {
                key: round(float(score[key]) - float(baseline_score[key]), 6)
                if isinstance(score.get(key), int | float) and isinstance(baseline_score.get(key), int | float)
                else None
                for key in baseline_score
            },
        })
    role_row = next(row for row in rows if row["ablation_id"] == "remove_role")
    role_delta = role_row["delta_vs_full"].get("leave_one_model_out_mean_accuracy")
    leakage_dominated = isinstance(role_delta, int | float) and role_delta <= -0.2
    return {
        "schema_version": ABLATION_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ABLATION_EVIDENCE_CLASS,
        "claim_classification": ABLATION_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": dataset.get("schema_version"),
        "source_contract_schema_version": contract.get("schema_version"),
        "source_row_count": dataset.get("row_count"),
        "runner_parameters": {"hidden_units": hidden_units, "epochs": epochs, "seed": seed},
        "full_model_score": baseline_score,
        "ablation_rows": rows,
        "decision_gate": {
            "gate_id": "tomographic_mfkan_ablation_gate_v0",
            "leakage_dominated_by_role": leakage_dominated,
            "status": "requires_larger_z3_dataset" if leakage_dominated else "eligible_for_limited_runner_package",
            "rationale": "Role-removal collapse indicates leakage domination; preserved grouped accuracy after role removal supports a stronger surrogate-observer case.",
        },
        "limitations": [
            "ablation report is diagnostic and metadata-only",
            "ablation stability does not validate latent geometry recovery",
            "small row counts can make ablation deltas brittle",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def validate_ablation_report(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ABLATION_SCHEMA_VERSION:
        errors.append("unsupported_schema")
    if report.get("evidence_class") != ABLATION_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ABLATION_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    rows = report.get("ablation_rows")
    if not isinstance(rows, list) or len(rows) != len(ABLATION_FEATURE_FIELDS):
        errors.append("missing_ablation_rows")
    serialized = json.dumps(report, sort_keys=True).lower()
    for marker in ["prompt_text", ".safetensors", "validated sno", "production ready", "steering safe"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_mfkan_ablation_validation.v0",
        "valid": not errors,
        "errors": errors,
        "ablation_count": len(rows) if isinstance(rows, list) else 0,
        "gate_status": report.get("decision_gate", {}).get("status"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run diagnostic ablations for tomographic MFKAN surrogate observer.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hidden-units", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", default="tomographic_mfkan_ablation_v0")
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    report = build_ablation_report(dataset=json.loads(args.dataset.read_text()), contract=json.loads(args.contract.read_text()), hidden_units=args.hidden_units, epochs=args.epochs, seed=args.seed)
    validation = validate_ablation_report(report)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic MFKAN ablation: {validation['errors']}")
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate diagnostic tomographic MFKAN ablation report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_ablation_report(json.loads(args.report.read_text())))
