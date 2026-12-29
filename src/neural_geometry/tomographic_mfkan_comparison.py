from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_mfkan_training_runner import (
    RUN_SCHEMA_VERSION,
    build_training_run,
    validate_training_run,
)
from neural_geometry.tomographic_mlp_baseline import (
    build_mlp_baseline_run,
    validate_mlp_baseline_run,
)
from neural_geometry.tomographic_scan import write_json
from neural_geometry.tomographic_surrogate_baseline import BASELINE_SCHEMA_VERSION, validate_baseline_observer


COMPARISON_SCHEMA_VERSION = "sno.tomographic_mfkan_comparison.v0"
COMPARISON_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_MFKAN_COMPARISON"
COMPARISON_CLAIM_CLASSIFICATION = "tomographic_mfkan_comparison_not_model_evidence"


def _observer_by_name(baseline: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(item["observer_name"]): item for item in baseline.get("observer_reports", [])}


def _mean_metric(reports: list[dict[str, Any]], metric: str) -> float | None:
    values = [item.get("evaluation", {}).get(metric) for item in reports]
    numeric = [float(value) for value in values if isinstance(value, int | float)]
    return round(mean(numeric), 6) if numeric else None


def build_comparison(
    *,
    baseline_report: dict[str, Any],
    mfkan_run: dict[str, Any],
    mlp_baseline_run: dict[str, Any] | None = None,
) -> dict[str, Any]:
    validate_baseline_observer(baseline_report)
    runner_validation = validate_training_run(mfkan_run)
    if not runner_validation["valid"]:
        raise ValueError(f"invalid MFKAN run: {runner_validation['errors']}")
    if baseline_report.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError("unsupported baseline schema")
    if mfkan_run.get("schema_version") != RUN_SCHEMA_VERSION:
        raise ValueError("unsupported MFKAN run schema")

    observers = _observer_by_name(baseline_report)
    role = observers.get("role_rate", {})
    panel = observers.get("panel_family_rate", {})
    majority = observers.get("majority_pass_rate", {})
    nearest = observers.get("nearest_centroid_numeric", {})
    primary_eval = mfkan_run.get("primary_split", {}).get("evaluation", {})
    model_splits = mfkan_run.get("grouped_split_reports", {}).get("leave_one_model_out", [])
    family_splits = mfkan_run.get("grouped_split_reports", {}).get("leave_one_family_out", [])
    panel_splits = mfkan_run.get("grouped_split_reports", {}).get("leave_one_prompt_panel_out_limited", [])
    grouped_model_accuracy = _mean_metric(model_splits, "accuracy")
    grouped_family_accuracy = _mean_metric(family_splits, "accuracy")
    grouped_panel_accuracy = _mean_metric(panel_splits, "accuracy")
    role_accuracy = float(role.get("accuracy", 0.0))
    panel_accuracy = float(panel.get("accuracy", 0.0))
    primary_accuracy = float(primary_eval.get("accuracy", 0.0))

    mlp_comparison: dict[str, Any]
    mlp_model_accuracy: float | None = None
    mlp_family_accuracy: float | None = None
    if mlp_baseline_run is None:
        mlp_comparison = {
            "provided": False,
            "fail_closed": True,
            "status": "not_provided",
            "message": "Provide mlp_baseline_run to run fail-closed MLP baseline verification.",
        }
    else:
        mlp_validation = validate_mlp_baseline_run(mlp_baseline_run)
        if not mlp_validation["valid"]:
            raise ValueError(f"invalid MLP baseline: {mlp_validation['errors']}")
        mlp_primary_eval = mlp_baseline_run.get("primary_split", {}).get("evaluation", {})
        mlp_model_splits = mlp_baseline_run.get("grouped_split_reports", {}).get(
            "leave_one_model_out", []
        )
        mlp_family_splits = mlp_baseline_run.get("grouped_split_reports", {}).get(
            "leave_one_family_out", []
        )
        mlp_model_accuracy = _mean_metric(mlp_model_splits, "accuracy")
        mlp_family_accuracy = _mean_metric(mlp_family_splits, "accuracy")
        mlp_comparison = {
            "provided": True,
            "fail_closed": True,
            "validation": mlp_validation,
            "primary_accuracy": mlp_primary_eval.get("accuracy"),
            "primary_brier_score": mlp_primary_eval.get("brier_score"),
            "grouped_model_accuracy": mlp_model_accuracy,
            "grouped_family_accuracy": mlp_family_accuracy,
            "deltas_mfkan_minus_mlp": {
                "primary_accuracy": round(primary_accuracy - float(mlp_primary_eval.get("accuracy", 0.0)), 6),
                "primary_brier_score": round(float(primary_eval.get("brier_score", 0.0)) - float(mlp_primary_eval.get("brier_score", 0.0)), 6),
                "grouped_model_accuracy": round(grouped_model_accuracy - float(mlp_model_accuracy), 6) if grouped_model_accuracy is not None and mlp_model_accuracy is not None else None,
                "grouped_family_accuracy": round(grouped_family_accuracy - float(mlp_family_accuracy), 6) if grouped_family_accuracy is not None and mlp_family_accuracy is not None else None,
            },
        }

    gate_checks = {
        "primary_beats_role_rate": primary_accuracy > role_accuracy,
        "grouped_model_available": grouped_model_accuracy is not None,
        "grouped_family_available": grouped_family_accuracy is not None,
        "grouped_panel_available": grouped_panel_accuracy is not None,
        "grouped_model_beats_role_rate": grouped_model_accuracy is not None and grouped_model_accuracy > role_accuracy,
        "grouped_family_beats_panel_family_rate": grouped_family_accuracy is not None and grouped_family_accuracy > panel_accuracy,
        "grouped_panel_beats_panel_family_rate": grouped_panel_accuracy is not None and grouped_panel_accuracy > panel_accuracy,
        "mlp_baseline_provided": mlp_baseline_run is not None,
        "grouped_model_beats_mlp_baseline": (
            mlp_baseline_run is not None
            and grouped_model_accuracy is not None
            and mlp_model_accuracy is not None
            and grouped_model_accuracy > mlp_model_accuracy
        ),
        "grouped_family_beats_mlp_baseline": (
            mlp_baseline_run is not None
            and grouped_family_accuracy is not None
            and mlp_family_accuracy is not None
            and grouped_family_accuracy > mlp_family_accuracy
        ),
        "weights_and_raw_payloads_not_rendered": mfkan_run.get("runner", {}).get("weights_rendered") is False
        and mfkan_run.get("runner", {}).get("raw_feature_vectors_rendered") is False
        and mfkan_run.get("runner", {}).get("raw_rows_rendered") is False,
    }
    passed = all(gate_checks.values())
    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": COMPARISON_EVIDENCE_CLASS,
        "claim_classification": COMPARISON_CLAIM_CLASSIFICATION,
        "source_baseline_schema_version": baseline_report.get("schema_version"),
        "source_mfkan_run_schema_version": mfkan_run.get("schema_version"),
        "source_row_count": mfkan_run.get("source_row_count"),
        "baseline_observers": {
            "majority_pass_rate": majority,
            "role_rate": role,
            "panel_family_rate": panel,
            "zoom_priority_rate": observers.get("zoom_priority_rate", {}),
            "nearest_centroid_numeric": nearest,
        },
        "mfkan_primary_split": mfkan_run.get("primary_split"),
        "mfkan_grouped_split_summary": {
            "leave_one_model_out_count": len(model_splits),
            "leave_one_model_out_mean_accuracy": grouped_model_accuracy,
            "leave_one_model_out_mean_brier": _mean_metric(model_splits, "brier_score"),
            "leave_one_family_out_count": len(family_splits),
            "leave_one_family_out_mean_accuracy": grouped_family_accuracy,
            "leave_one_family_out_mean_brier": _mean_metric(family_splits, "brier_score"),
            "leave_one_prompt_panel_out_limited_count": len(panel_splits),
            "leave_one_prompt_panel_out_limited_mean_accuracy": grouped_panel_accuracy,
            "leave_one_prompt_panel_out_limited_mean_brier": _mean_metric(panel_splits, "brier_score"),
        },
        "deltas": {
            "primary_accuracy_minus_role_rate": round(primary_accuracy - role_accuracy, 6),
            "primary_brier_minus_role_rate": round(float(primary_eval.get("brier_score", 0.0)) - float(role.get("brier_score", 0.0)), 6),
            "grouped_model_accuracy_minus_role_rate": round(grouped_model_accuracy - role_accuracy, 6) if grouped_model_accuracy is not None else None,
            "grouped_family_accuracy_minus_panel_family_rate": round(grouped_family_accuracy - panel_accuracy, 6) if grouped_family_accuracy is not None else None,
            "grouped_panel_accuracy_minus_panel_family_rate": round(grouped_panel_accuracy - panel_accuracy, 6) if grouped_panel_accuracy is not None else None,
        },
        "mlp_baseline_comparison": mlp_comparison,
        "decision_gate": {
            "gate_id": "tomographic_mfkan_escalation_gate_v0",
            "passed": passed,
            "checks": gate_checks,
            "decision": "hold_mfkan_as_diagnostic_runner" if not passed else "eligible_for_next_surrogate_ablation",
            "rationale": "MFKAN must beat leakage-sensitive baselines under grouped splits and fail closed against the explicit MLP baseline before any claim escalation; primary Z1-to-Z2 performance alone is insufficient.",
        },
        "limitations": [
            "comparison is diagnostic and metadata-only; it is not model evidence",
            "MFKAN predicts tomographic scan outcomes, not latent geometry truth",
            "role-rate baseline is leakage-sensitive and intentionally hard to beat",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


DEFAULT_SPARSITY_VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "bernoulli_objective": {"objective": "binary_cross_entropy"},
    "bernoulli_nested_platt": {
        "objective": "binary_cross_entropy",
        "calibration_method": "nested_platt",
    },
    "bernoulli_nested_isotonic": {
        "objective": "binary_cross_entropy",
        "calibration_method": "nested_isotonic",
    },
    "firing_rate_cap_0.5_w5.0": {
        "firing_rate_cap": 0.5,
        "firing_rate_cap_weight": 5.0,
    },
    "bernoulli_firing_rate_cap_0.5_w5.0": {
        "objective": "binary_cross_entropy",
        "firing_rate_cap": 0.5,
        "firing_rate_cap_weight": 5.0,
    },
    "bernoulli_combined_l1_0.01_cap_0.5_w5.0": {
        "objective": "binary_cross_entropy",
        "hidden_sparsity_l1": 0.01,
        "firing_rate_cap": 0.5,
        "firing_rate_cap_weight": 5.0,
    },
}


def build_sparsity_comparison(
    *,
    dataset: dict[str, Any],
    contract: dict[str, Any],
    baseline_report: dict[str, Any],
    variants: dict[str, dict[str, Any]] | None = None,
    hidden_units: int = 16,
    epochs: int = 80,
    seed: str = "tomographic_mfkan_training_run_v0",
) -> dict[str, Any]:
    """Compare sparse-basis / firing-cap MFKAN variants under the existing gates."""

    validate_baseline_observer(baseline_report)
    mlp_run = build_mlp_baseline_run(
        dataset=dataset,
        contract=contract,
        hidden_units=hidden_units,
        epochs=epochs,
    )
    selected_variants = variants or DEFAULT_SPARSITY_VARIANTS
    variant_reports: dict[str, Any] = {}
    for name, variant_config in selected_variants.items():
        mfkan_run = build_training_run(
            dataset=dataset,
            contract=contract,
            hidden_units=hidden_units,
            epochs=epochs,
            seed=seed,
            **variant_config,
        )
        comparison = build_comparison(
            baseline_report=baseline_report,
            mfkan_run=mfkan_run,
            mlp_baseline_run=mlp_run,
        )
        validation = validate_comparison(comparison)
        primary_eval = mfkan_run.get("primary_split", {}).get("evaluation", {})
        primary_training = mfkan_run.get("primary_split", {}).get("training", {})
        model_splits = mfkan_run.get("grouped_split_reports", {}).get("leave_one_model_out", [])
        family_splits = mfkan_run.get("grouped_split_reports", {}).get("leave_one_family_out", [])
        panel_splits = mfkan_run.get(
            "grouped_split_reports", {}
        ).get("leave_one_prompt_panel_out_limited", [])
        variant_reports[name] = {
            "variant_config": dict(variant_config),
            "training_parameters": mfkan_run.get("training_parameters"),
            "primary_accuracy": primary_eval.get("accuracy"),
            "primary_brier_score": primary_eval.get("brier_score"),
            "leave_one_model_out_mean_accuracy": _mean_metric(model_splits, "accuracy"),
            "leave_one_model_out_mean_brier": _mean_metric(model_splits, "brier_score"),
            "leave_one_family_out_mean_accuracy": _mean_metric(family_splits, "accuracy"),
            "leave_one_family_out_mean_brier": _mean_metric(family_splits, "brier_score"),
            "leave_one_prompt_panel_out_limited_mean_accuracy": _mean_metric(
                panel_splits, "accuracy"
            ),
            "max_hidden_firing_rate": primary_training.get("max_hidden_firing_rate"),
            "firing_rate_cap_penalty": primary_training.get("firing_rate_cap_penalty"),
            "basis_credit_summary": mfkan_run.get("primary_split", {}).get(
                "basis_credit_summary"
            ),
            "decision_gate": comparison.get("decision_gate"),
            "mlp_baseline_comparison": comparison.get("mlp_baseline_comparison"),
            "validation": validation,
        }
    return {
        "schema_version": "sno.tomographic_mfkan_sparsity_comparison.v0",
        "created_at": utc_timestamp(),
        "evidence_class": "DIAGNOSTIC_TOMOGRAPHIC_MFKAN_SPARSITY_COMPARISON",
        "claim_classification": "tomographic_mfkan_sparsity_comparison_not_model_evidence",
        "source_row_count": dataset.get("row_count"),
        "hidden_units": int(hidden_units),
        "epochs": int(epochs),
        "seed": seed,
        "variant_order": list(selected_variants),
        "variants": variant_reports,
        "limitations": [
            "diagnostic comparison only; not model or latent-geometry evidence",
            "does not render model weights, raw rows, or raw feature vectors",
            "grouped LOMO/LOFO and explicit MLP baseline gates remain fail-closed",
            "sparse-basis diagnostics describe the surrogate, not the underlying model's attention",
        ],
    }


def validate_comparison(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != COMPARISON_SCHEMA_VERSION:
        errors.append("unsupported_schema")
    if report.get("evidence_class") != COMPARISON_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if not isinstance(report.get("decision_gate", {}).get("checks"), dict):
        errors.append("missing_gate_checks")
    serialized = json.dumps(report, sort_keys=True).lower()
    for marker in ["prompt_text", ".safetensors", "validated sno", "production ready", "steering safe"]:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_mfkan_comparison_validation.v0",
        "valid": not errors,
        "errors": errors,
        "gate_passed": report.get("decision_gate", {}).get("passed"),
        "decision": report.get("decision_gate", {}).get("decision"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare diagnostic tomographic MFKAN runner against simple baselines.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--mfkan-run", required=True, type=Path)
    parser.add_argument("--mlp-baseline-run", default=None, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    mlp_payload = (
        json.loads(args.mlp_baseline_run.read_text())
        if args.mlp_baseline_run is not None
        else None
    )
    report = build_comparison(
        baseline_report=json.loads(args.baseline_report.read_text()),
        mfkan_run=json.loads(args.mfkan_run.read_text()),
        mlp_baseline_run=mlp_payload,
    )
    validation = validate_comparison(report)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic MFKAN comparison: {validation['errors']}")
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate diagnostic tomographic MFKAN comparison report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_comparison(json.loads(args.report.read_text())))
