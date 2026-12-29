from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.model_ladder import MODEL_LADDER_PLAN_CLAIM_CLASSIFICATION, MODEL_LADDER_PLAN_SCHEMA_VERSION, validate_model_ladder_plan
from neural_geometry.signature_fidelity_activation_observer_gate import (
    ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION,
    ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION,
    validate_activation_observer_gate_report,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


ACTIVATION_OBSERVER_FAMILY_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_family_scale_up.v0"
ACTIVATION_OBSERVER_FAMILY_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_FAMILY_SCALE_UP_DIAGNOSTIC"
ACTIVATION_OBSERVER_FAMILY_CLAIM_CLASSIFICATION = "activation_observer_family_scale_up_not_benchmark_claim"
ACTIVATION_OBSERVER_FAMILY_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_family_scale_up_validation.v0"
ACTIVATION_OBSERVER_FAMILY_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_FAMILY_SCALE_UP_VALIDATION"
ACTIVATION_OBSERVER_FAMILY_VALIDATION_CLAIM_CLASSIFICATION = "activation_observer_family_scale_up_validation_not_benchmark_claim"
ACTIVATION_OBSERVER_FAMILY_PACKAGE_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_family_scale_up_package.v0"
ACTIVATION_OBSERVER_FAMILY_PACKAGE_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_FAMILY_SCALE_UP_PACKAGE"
ACTIVATION_OBSERVER_FAMILY_PACKAGE_CLAIM_CLASSIFICATION = "activation_observer_family_scale_up_package_not_benchmark_claim"
ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.signature_fidelity_activation_observer_family_scale_up_package_validation.v0"
ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_EVIDENCE_CLASS = "SIGNATURE_FIDELITY_ACTIVATION_OBSERVER_FAMILY_SCALE_UP_PACKAGE_VALIDATION"
ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION = "activation_observer_family_scale_up_package_validation_not_benchmark_claim"

ALLOWED_SCALE_UP_STATUSES = {
    "ready_for_family_scale_up_execution",
    "blocked_cache_snapshot_missing",
    "blocked_missing_activation_observer_gate",
    "blocked_failed_activation_observer_gate",
    "blocked_model_not_runner_ready",
}


def as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_gate_report_arg(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError("gate report argument must use model_key=path")
    model_key, path = value.split("=", 1)
    model_key = model_key.strip()
    if not model_key:
        raise ValueError("gate report argument has empty model_key")
    return model_key, Path(path).expanduser().resolve()


def load_gate_reports(values: list[str]) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for value in values:
        model_key, path = parse_gate_report_arg(value)
        reports[model_key] = load_json(path)
    return reports


def model_entries(plan: dict[str, Any], model_keys: list[str] | None = None) -> list[dict[str, Any]]:
    entries = [entry for entry in as_list(plan.get("models")) if isinstance(entry, dict)]
    if not model_keys:
        return entries
    selected = set(model_keys)
    return [entry for entry in entries if str(entry.get("model_key")) in selected]


def gate_summary(gate_report: dict[str, Any] | None) -> dict[str, Any]:
    if gate_report is None:
        return {
            "present": False,
            "valid": False,
            "overall_status": None,
            "overall_passed": None,
            "passed_gate_count": None,
            "failed_gate_count": None,
            "failed_gate_ids": [],
        }
    validation = validate_activation_observer_gate_report(gate_report)
    gate_set = as_dict(gate_report.get("gate_set"))
    gates = [as_dict(row) for row in as_list(gate_set.get("gates"))]
    return {
        "present": True,
        "valid": bool(validation.get("valid")),
        "schema_version": gate_report.get("schema_version"),
        "claim_classification": gate_report.get("claim_classification"),
        "overall_status": gate_set.get("overall_status"),
        "overall_passed": gate_set.get("overall_passed"),
        "passed_gate_count": gate_set.get("passed_gate_count"),
        "failed_gate_count": gate_set.get("failed_gate_count"),
        "failed_gate_ids": [str(row.get("gate_id")) for row in gates if row.get("passed") is not True],
        "validation_errors": validation.get("errors", []),
    }


def scale_up_status(*, model: dict[str, Any], gate: dict[str, Any]) -> str:
    if model.get("readiness") not in {"ready_for_local_payload", "ready_after_cache_download"}:
        return "blocked_model_not_runner_ready"
    if model.get("readiness") == "ready_after_cache_download" or as_dict(model.get("local_cache")).get("snapshot_present") is not True:
        return "blocked_cache_snapshot_missing"
    if gate.get("present") is not True:
        return "blocked_missing_activation_observer_gate"
    if gate.get("valid") is not True or gate.get("overall_passed") is not True:
        return "blocked_failed_activation_observer_gate"
    return "ready_for_family_scale_up_execution"


def build_activation_observer_family_scale_up(
    *,
    model_ladder_plan: dict[str, Any],
    gate_reports_by_model: dict[str, dict[str, Any]],
    model_keys: list[str] | None = None,
) -> dict[str, Any]:
    ladder_validation = validate_model_ladder_plan(model_ladder_plan)
    rows: list[dict[str, Any]] = []
    for model in model_entries(model_ladder_plan, model_keys=model_keys):
        key = str(model.get("model_key"))
        gate = gate_summary(gate_reports_by_model.get(key))
        status = scale_up_status(model=model, gate=gate)
        rows.append(
            {
                "model_key": key,
                "model_id": model.get("model_id"),
                "revision": model.get("revision"),
                "family": model.get("family"),
                "readiness": model.get("readiness"),
                "current_cyclic_runner_compatible": model.get("current_cyclic_runner_compatible"),
                "snapshot_present": as_dict(model.get("local_cache")).get("snapshot_present"),
                "default_layer_indices": model.get("default_layer_indices"),
                "activation_observer_gate": gate,
                "scale_up_status": status,
                "blocking_reasons": [
                    reason
                    for reason, blocked in [
                        ("model_not_runner_ready", status == "blocked_model_not_runner_ready"),
                        ("cache_snapshot_missing", status == "blocked_cache_snapshot_missing"),
                        ("missing_activation_observer_gate", status == "blocked_missing_activation_observer_gate"),
                        ("activation_observer_gate_failed_or_invalid", status == "blocked_failed_activation_observer_gate"),
                    ]
                    if blocked
                ],
            }
        )
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("scale_up_status"))
        status_counts[status] = status_counts.get(status, 0) + 1
    return {
        "schema_version": ACTIVATION_OBSERVER_FAMILY_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_OBSERVER_FAMILY_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_FAMILY_CLAIM_CLASSIFICATION,
        "source_model_ladder": {
            "schema_version": model_ladder_plan.get("schema_version"),
            "claim_classification": model_ladder_plan.get("claim_classification"),
            "validation_valid": bool(ladder_validation.get("valid")),
        },
        "source_gate_schema_version": ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION,
        "source_gate_claim_classification": ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION,
        "model_count": len(rows),
        "models_ready_for_scale_up_count": status_counts.get("ready_for_family_scale_up_execution", 0),
        "blocked_model_count": len(rows) - status_counts.get("ready_for_family_scale_up_execution", 0),
        "scale_up_status_counts": status_counts,
        "model_rows": rows,
        "decision_boundary": {
            "status": "activation_observer_family_scale_up_metadata_only",
            "claim_boundary": "model-family scale-up readiness over activation observer gate metadata only; missing cache snapshots, missing gates, or failed gates block scale-up and do not validate SNO or latent-state recovery",
        },
        "limitations": [
            "activation observer family scale-up report; not benchmark evidence",
            "reads model ladder metadata and activation observer gate reports only; does not run model inference or train observers",
            "missing payloads, missing cache snapshots, missing gates, and failed gates are valid blocking outputs and must remain visible",
            "does not render raw rows, raw feature vectors, tensors, activations, logits, prompts, model outputs, behavior rows, metric arrays, model weights, or raw payloads",
            "does not validate SNO, topology recovery, DSSM behavior, latent-state recovery, behavior alignment, steering, or production readiness",
        ],
    }


def validate_activation_observer_family_scale_up(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != ACTIVATION_OBSERVER_FAMILY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != ACTIVATION_OBSERVER_FAMILY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != ACTIVATION_OBSERVER_FAMILY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    source_ladder = as_dict(report.get("source_model_ladder"))
    if source_ladder.get("schema_version") != MODEL_LADDER_PLAN_SCHEMA_VERSION:
        errors.append("invalid_source_model_ladder_schema_version")
    if source_ladder.get("claim_classification") != MODEL_LADDER_PLAN_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_model_ladder_claim_classification")
    if source_ladder.get("validation_valid") is not True:
        errors.append("source_model_ladder_validation_not_valid")
    if report.get("source_gate_schema_version") != ACTIVATION_OBSERVER_GATE_SCHEMA_VERSION or report.get("source_gate_claim_classification") != ACTIVATION_OBSERVER_GATE_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_gate_reference")
    rows = [as_dict(row) for row in as_list(report.get("model_rows"))]
    if not rows:
        errors.append("missing_model_rows")
    if report.get("model_count") != len(rows):
        errors.append("model_count_mismatch")
    status_counts: dict[str, int] = {}
    for row in rows:
        status = row.get("scale_up_status")
        if status not in ALLOWED_SCALE_UP_STATUSES:
            errors.append("invalid_scale_up_status")
            continue
        status_counts[str(status)] = status_counts.get(str(status), 0) + 1
        gate = as_dict(row.get("activation_observer_gate"))
        if status == "ready_for_family_scale_up_execution" and (gate.get("present") is not True or gate.get("valid") is not True or gate.get("overall_passed") is not True):
            errors.append("ready_model_without_passing_gate")
        if status == "ready_for_family_scale_up_execution" and row.get("snapshot_present") is not True:
            errors.append("ready_model_without_cache_snapshot")
        if status == "blocked_cache_snapshot_missing" and row.get("snapshot_present") is True:
            errors.append("cache_blocker_with_present_snapshot")
        if status != "ready_for_family_scale_up_execution" and not as_list(row.get("blocking_reasons")):
            errors.append("blocked_model_missing_reasons")
    if as_dict(report.get("scale_up_status_counts")) != status_counts:
        errors.append("scale_up_status_counts_mismatch")
    if report.get("models_ready_for_scale_up_count") != status_counts.get("ready_for_family_scale_up_execution", 0):
        errors.append("models_ready_count_mismatch")
    limitations = "\n".join(str(item) for item in as_list(report.get("limitations"))).lower()
    for required in ["not benchmark evidence", "missing payloads", "failed gates", "does not render raw", "does not validate sno"]:
        if required not in limitations:
            errors.append("missing_required_limitations")
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_OBSERVER_FAMILY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_OBSERVER_FAMILY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_FAMILY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "model_count": len(rows),
        "scale_up_status_counts": status_counts,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates activation observer family scale-up report structure, gate visibility, blocker visibility, and raw-payload exclusion only",
            "does not validate benchmark evidence, SNO, DSSM behavior, latent-state recovery, steering, or production readiness",
        ],
    }


def render_family_markdown(report: dict[str, Any], validation: dict[str, Any]) -> str:
    lines = [
        "# Signature/Fidelity Activation Observer Family Scale-Up Package",
        "",
        "## Claim Classification",
        "",
        f"- Evidence class: `{report.get('evidence_class')}`",
        f"- Claim classification: `{report.get('claim_classification')}`",
        "- Boundary: metadata-only family scale-up readiness; not benchmark evidence, SNO validation, DSSM behavior, steering, or production readiness.",
        "",
        "## Family Summary",
        "",
        f"- Model count: `{report.get('model_count')}`",
        f"- Ready for scale-up: `{report.get('models_ready_for_scale_up_count')}`",
        f"- Blocked models: `{report.get('blocked_model_count')}`",
        f"- Status counts: `{report.get('scale_up_status_counts')}`",
        "",
        "| Model | Readiness | Gate Present | Gate Passed | Scale-Up Status | Blocking Reasons |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in as_list(report.get("model_rows")):
        model = as_dict(row)
        gate = as_dict(model.get("activation_observer_gate"))
        lines.append(
            "| "
            f"`{model.get('model_key')}` | "
            f"`{model.get('readiness')}` | "
            f"`{gate.get('present')}` | "
            f"`{gate.get('overall_passed')}` | "
            f"`{model.get('scale_up_status')}` | "
            f"`{model.get('blocking_reasons')}` |"
        )
    lines.extend(
        [
            "",
            "## Validation",
            "",
            f"- Valid: `{validation.get('valid')}`",
            f"- Errors: `{validation.get('errors')}`",
            "",
            "## Raw Payload Policy",
            "",
            "This package must not render prompt text, logits, activations, hidden states, tensors, behavior rows, metric arrays, raw feature vectors, model outputs, model weights, or raw payloads.",
            "",
            "## Limitations",
            "",
        ]
    )
    lines.extend([f"- {limitation}" for limitation in as_list(report.get("limitations"))])
    lines.append("")
    return "\n".join(lines)


def write_activation_observer_family_package(report: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    validation = validate_activation_observer_family_scale_up(report)
    report_path = output_dir / "activation_observer_family_scale_up.json"
    validation_path = output_dir / "validation.json"
    summary_path = output_dir / "summary.md"
    manifest_path = output_dir / "manifest.json"
    write_json(report_path, report)
    write_json(validation_path, validation)
    summary_path.write_text(render_family_markdown(report, validation))
    manifest = {
        "schema_version": ACTIVATION_OBSERVER_FAMILY_PACKAGE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": ACTIVATION_OBSERVER_FAMILY_PACKAGE_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_FAMILY_PACKAGE_CLAIM_CLASSIFICATION,
        "source_report_schema_version": report.get("schema_version"),
        "source_report_claim_classification": report.get("claim_classification"),
        "validation_valid": bool(validation.get("valid")),
        "raw_payload_content_packaged": False,
        "files": {
            "activation_observer_family_scale_up": {"path": report_path.name, "sha256": file_sha256(report_path)},
            "validation": {"path": validation_path.name, "sha256": file_sha256(validation_path)},
            "summary": {"path": summary_path.name, "sha256": file_sha256(summary_path)},
        },
        "limitations": [
            "metadata-only activation observer family scale-up package; not benchmark evidence",
            "does not validate SNO, DSSM behavior, latent-state recovery, steering, or production readiness",
        ],
    }
    write_json(manifest_path, manifest)
    return {"activation_observer_family_scale_up": str(report_path), "validation": str(validation_path), "summary": str(summary_path), "manifest": str(manifest_path)}


def validate_activation_observer_family_package(report_dir: Path) -> dict[str, Any]:
    report_path = report_dir / "activation_observer_family_scale_up.json"
    validation_path = report_dir / "validation.json"
    summary_path = report_dir / "summary.md"
    manifest_path = report_dir / "manifest.json"
    errors: list[str] = []
    for path in [report_path, validation_path, summary_path, manifest_path]:
        if not path.exists():
            errors.append(f"missing_{path.name}")
    if errors:
        return {
            "schema_version": ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_SCHEMA_VERSION,
            "evidence_class": ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_EVIDENCE_CLASS,
            "claim_classification": ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
            "report_dir": str(report_dir),
            "valid": False,
            "errors": sorted(set(errors)),
        }
    report = load_json(report_path)
    validation = load_json(validation_path)
    manifest = load_json(manifest_path)
    summary = summary_path.read_text()
    report_validation = validate_activation_observer_family_scale_up(report)
    if validation != report_validation:
        errors.append("validation_file_mismatch")
    if not report_validation.get("valid"):
        errors.append("family_scale_up_report_invalid")
    if manifest.get("schema_version") != ACTIVATION_OBSERVER_FAMILY_PACKAGE_SCHEMA_VERSION:
        errors.append("invalid_manifest_schema_version")
    if manifest.get("evidence_class") != ACTIVATION_OBSERVER_FAMILY_PACKAGE_EVIDENCE_CLASS:
        errors.append("invalid_manifest_evidence_class")
    if manifest.get("claim_classification") != ACTIVATION_OBSERVER_FAMILY_PACKAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_manifest_claim_classification")
    if manifest.get("validation_valid") is not True or manifest.get("raw_payload_content_packaged") is not False:
        errors.append("invalid_manifest_validation_or_payload_policy")
    expected_files = {"activation_observer_family_scale_up": report_path, "validation": validation_path, "summary": summary_path}
    files = as_dict(manifest.get("files"))
    for name, path in expected_files.items():
        entry = as_dict(files.get(name))
        if entry.get("path") != path.name:
            errors.append(f"invalid_manifest_path_{name}")
        if entry.get("sha256") != file_sha256(path):
            errors.append(f"invalid_manifest_sha256_{name}")
    for section in ["# Signature/Fidelity Activation Observer Family Scale-Up Package", "## Claim Classification", "## Family Summary", "## Validation", "## Raw Payload Policy", "## Limitations"]:
        if section not in summary:
            errors.append("missing_required_summary_sections")
    combined = f"{json.dumps(report, sort_keys=True).lower()}\n{json.dumps(validation, sort_keys=True).lower()}\n{json.dumps(manifest, sort_keys=True).lower()}\n{summary.lower()}"
    prohibited_keys = walk_for_prohibited_keys({"report": report, "validation": validation, "manifest": manifest})
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_OBSERVER_FAMILY_PACKAGE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "scale_up_status_counts": report_validation.get("scale_up_status_counts"),
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
        "limitations": [
            "validates activation observer family scale-up package completeness, manifest hashes, claim boundary, and raw-payload exclusion only",
            "does not validate benchmark evidence, SNO, DSSM behavior, steering, or production readiness",
        ],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build an activation observer family scale-up report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-ladder-plan", type=Path, required=True)
    parser.add_argument("--gate-report", action="append", default=[], help="Activation observer gate report as model_key=path. Repeat per model.")
    parser.add_argument("--model-key", action="append", default=[], help="Model key to include from the ladder plan; defaults to all.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output, args.repo_root)
    report = build_activation_observer_family_scale_up(
        model_ladder_plan=load_json(args.model_ladder_plan),
        gate_reports_by_model=load_gate_reports(args.gate_report),
        model_keys=args.model_key or None,
    )
    write_json(args.output, report)
    print(json.dumps(validate_activation_observer_family_scale_up(report), indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an activation observer family scale-up report.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_activation_observer_family_scale_up(load_json(args.report)))


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build an activation observer family scale-up package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--family-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output_dir, args.repo_root)
    paths = write_activation_observer_family_package(load_json(args.family_report), args.output_dir)
    print(json.dumps(paths, indent=2, sort_keys=True))


def validate_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an activation observer family scale-up package.")
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_activation_observer_family_package(args.report_dir))


if __name__ == "__main__":
    main()
