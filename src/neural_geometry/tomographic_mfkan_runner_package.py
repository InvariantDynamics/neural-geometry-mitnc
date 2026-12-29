from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_mfkan_ablation import validate_ablation_report
from neural_geometry.tomographic_mfkan_comparison import validate_comparison
from neural_geometry.tomographic_mfkan_training_contract import validate_training_contract
from neural_geometry.tomographic_mfkan_training_runner import validate_training_run
from neural_geometry.tomographic_surrogate_baseline import validate_baseline_observer
from neural_geometry.tomographic_surrogate_dataset import validate_surrogate_dataset


PACKAGE_SCHEMA_VERSION = "sno.tomographic_mfkan_runner_package.v0"
PACKAGE_EVIDENCE_CLASS = "DIAGNOSTIC_TOMOGRAPHIC_MFKAN_RUNNER_PACKAGE"
PACKAGE_CLAIM_CLASSIFICATION = "tomographic_mfkan_runner_package_not_model_evidence"


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _relative_artifact(path: Path, report_dir: Path) -> str:
    try:
        return str(path.resolve().relative_to(report_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def build_runner_package(
    *,
    dataset: dict[str, Any],
    baseline: dict[str, Any],
    contract: dict[str, Any],
    training_run: dict[str, Any],
    comparison: dict[str, Any],
    ablation: dict[str, Any],
) -> dict[str, Any]:
    dataset_validation = validate_surrogate_dataset(dataset)
    baseline_validation = validate_baseline_observer(baseline)
    contract_validation = validate_training_contract(contract)
    run_validation = validate_training_run(training_run)
    comparison_validation = validate_comparison(comparison)
    ablation_validation = validate_ablation_report(ablation)
    all_valid = all(
        validation.get("valid") is True
        for validation in [dataset_validation, baseline_validation, contract_validation, run_validation, comparison_validation, ablation_validation]
    )
    comparison_gate = comparison.get("decision_gate", {})
    ablation_gate = ablation.get("decision_gate", {})
    package_decision = (
        "ready_for_limited_z3_planning"
        if all_valid and comparison_gate.get("passed") is True and ablation_gate.get("status") == "eligible_for_limited_runner_package"
        else "hold_for_remediation"
    )
    return {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": PACKAGE_EVIDENCE_CLASS,
        "claim_classification": PACKAGE_CLAIM_CLASSIFICATION,
        "source_validations": {
            "surrogate_dataset": dataset_validation,
            "baseline_observer": baseline_validation,
            "training_contract": contract_validation,
            "training_run": run_validation,
            "comparison": comparison_validation,
            "ablation": ablation_validation,
        },
        "source_summary": {
            "row_count": dataset.get("row_count"),
            "source_scan_ids": dataset.get("source_scan_ids", []),
            "baseline_observer_count": baseline_validation.get("observer_count"),
            "mfkan_runner_input_dimension": training_run.get("runner", {}).get("input_dimension"),
            "mfkan_runner_hidden_units": training_run.get("runner", {}).get("hidden_units"),
        },
        "decision_summary": {
            "package_decision": package_decision,
            "comparison_gate_passed": comparison_gate.get("passed"),
            "comparison_decision": comparison_gate.get("decision"),
            "ablation_gate_status": ablation_gate.get("status"),
            "role_leakage_dominated": ablation_gate.get("leakage_dominated_by_role"),
            "claim_boundary": "limited runner package only; not SNO, topology, arithmetic mechanism, or production evidence",
        },
        "next_required_z3_conditions": [
            "expand row count beyond current Z1/Z2 metadata surface",
            "add operation-null and answer-choice panels with paired controls",
            "preserve train-Z1/test-Z2 and grouped model/panel splits",
            "add negative controls for role, zoom-priority, and paired-control leakage",
            "compare MFKAN against simple baselines before any claim escalation",
        ],
        "limitations": [
            "runner package is metadata-only diagnostic evidence",
            "MFKAN remains a surrogate observer over tomographic atlas rows, not a source of latent geometry truth",
            "strong metrics may reflect structured diagnostic labels and must not be treated as model-internal mechanism evidence",
            "does not validate SNO, topology recovery, arithmetic mechanisms, behavior alignment, steering, or production readiness",
        ],
    }


def render_markdown(package: dict[str, Any]) -> str:
    decision = package.get("decision_summary", {})
    summary = package.get("source_summary", {})
    lines = [
        "# Tomographic MFKAN Runner Package",
        "",
        "## Claim Classification",
        "",
        f"`{package.get('claim_classification')}`",
        "",
        "## Decision",
        "",
        f"- Package decision: `{decision.get('package_decision')}`",
        f"- Comparison gate passed: `{str(decision.get('comparison_gate_passed')).lower()}`",
        f"- Comparison decision: `{decision.get('comparison_decision')}`",
        f"- Ablation gate status: `{decision.get('ablation_gate_status')}`",
        f"- Role leakage dominated: `{str(decision.get('role_leakage_dominated')).lower()}`",
        "",
        "## Source Summary",
        "",
        f"- Row count: `{summary.get('row_count')}`",
        f"- Source scans: `{json.dumps(summary.get('source_scan_ids', []), sort_keys=True)}`",
        f"- Runner input dimension: `{summary.get('mfkan_runner_input_dimension')}`",
        f"- Runner hidden units: `{summary.get('mfkan_runner_hidden_units')}`",
        "",
        "## Z3 Preconditions",
        "",
    ]
    lines.extend([f"- {item}" for item in package.get("next_required_z3_conditions", [])])
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {item}" for item in package.get("limitations", [])])
    lines.append("")
    return "\n".join(lines)


def write_package(package: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    package_path = output_dir / "runner_package.json"
    markdown_path = output_dir / "runner_package.md"
    manifest_path = output_dir / "manifest.json"
    package_path.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    markdown_path.write_text(render_markdown(package))
    manifest = {
        "schema_version": "sno.tomographic_mfkan_runner_package_manifest.v0",
        "created_at": utc_timestamp(),
        "artifacts": {
            "runner_package": _relative_artifact(package_path, output_dir),
            "markdown": _relative_artifact(markdown_path, output_dir),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def validate_runner_package(report_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    package_path = report_dir / "runner_package.json"
    markdown_path = report_dir / "runner_package.md"
    manifest_path = report_dir / "manifest.json"
    if not package_path.exists():
        errors.append("missing_runner_package_json")
        package: dict[str, Any] = {}
    else:
        package = _load(package_path)
    if not markdown_path.exists():
        errors.append("missing_runner_package_md")
    if not manifest_path.exists():
        errors.append("missing_manifest_json")
    if package.get("schema_version") != PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if package.get("evidence_class") != PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if package.get("claim_classification") != PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    validations = package.get("source_validations", {}) if isinstance(package.get("source_validations"), dict) else {}
    if any(validation.get("valid") is not True for validation in validations.values() if isinstance(validation, dict)):
        errors.append("source_validation_failed")
    combined = json.dumps(package, sort_keys=True).lower()
    if markdown_path.exists():
        combined += "\n" + markdown_path.read_text().lower()
    for marker in ["prompt_text", ".safetensors", "validated sno", "production ready", "steering safe"]:
        if marker in combined:
            errors.append(f"prohibited_marker:{marker}")
    return {
        "schema_version": "sno.tomographic_mfkan_runner_package_validation.v0",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "package_decision": package.get("decision_summary", {}).get("package_decision"),
    }


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Write a metadata-only tomographic MFKAN runner package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--baseline-report", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--training-run", required=True, type=Path)
    parser.add_argument("--comparison", required=True, type=Path)
    parser.add_argument("--ablation", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    output_dir = args.output_dir.expanduser().resolve()
    assert_path_outside_repo(output_dir, args.repo_root.resolve())
    package = build_runner_package(
        dataset=_load(args.dataset),
        baseline=_load(args.baseline_report),
        contract=_load(args.contract),
        training_run=_load(args.training_run),
        comparison=_load(args.comparison),
        ablation=_load(args.ablation),
    )
    write_package(package, output_dir)
    validation = validate_runner_package(output_dir)
    if not validation["valid"]:
        raise ValueError(f"invalid tomographic MFKAN runner package: {validation['errors']}")
    print(json.dumps({"output_dir": str(output_dir), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a tomographic MFKAN runner package directory.")
    parser.add_argument("--report-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_runner_package(args.report_dir))
