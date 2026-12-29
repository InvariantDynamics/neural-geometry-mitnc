from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.artifact_lineage import validate_lineage_audit
from neural_geometry.cli_validation import emit_validation_result


LINEAGE_DISPOSITION_SCHEMA_VERSION = "sno.local_lab_lineage_disposition.v1"
LINEAGE_DISPOSITION_VALIDATION_SCHEMA_VERSION = "sno.local_lab_lineage_disposition_validation.v1"
LINEAGE_DISPOSITION_EVIDENCE_CLASS = "LOCAL_LAB_LINEAGE_GOVERNANCE_DISPOSITION"
LINEAGE_DISPOSITION_CLAIM_CLASSIFICATION = "legacy_payload_disposition_not_benchmark_evidence"
DISPOSITION_STATUSES = {"admitted_for_retrospective_gating", "quarantined_exploratory_only"}
RETROSPECTIVE_FAMILY_MATRIX_SCHEMA_VERSION = "sno.retrospective_family_disposition_matrix.v1"
RETROSPECTIVE_FAMILY_MATRIX_VALIDATION_SCHEMA_VERSION = (
    "sno.retrospective_family_disposition_matrix_validation.v1"
)
RETROSPECTIVE_FAMILY_MATRIX_EVIDENCE_CLASS = "STAGE1_RETROSPECTIVE_FAMILY_DISPOSITION_METADATA"
RETROSPECTIVE_FAMILY_MATRIX_CLAIM_CLASSIFICATION = "family_disposition_not_benchmark_evidence"
STAGE1_FAMILY_MATRIX_CANONICAL_SHA256 = "6e5dc8bcb5f4b723221cdfa6ca60b3798aed3bee25ac7d3b40b65dda713da4c4"
HISTORICAL_GATE_REPORT_EVIDENCE_CLASS = "BENCHMARK_GATE_REPORT_COMPUTED"
HISTORICAL_GATE_REPORT_CLAIM_CLASSIFICATION = "computed_gate_report_not_benchmark_claim"
HISTORICAL_GATE_REPORT_BINDING = "registry_historical_reference_only_not_confirmatory_provenance"
GATE_IDS = (
    "G1_CONTRACT_INTEGRITY",
    "G2_SPLIT_ISOLATION",
    "G3_CONTROL_EXPECTATIONS",
    "G4_STATISTICAL_VALIDITY",
    "G5_TOPOLOGY_VALIDITY",
    "G6_REPORT_COMPLETENESS",
    "G7_CLAIM_BOUNDARY",
)
EXPECTED_HISTORICAL_FAILED_GATE_IDS = ("G3_CONTROL_EXPECTATIONS", "G5_TOPOLOGY_VALIDITY")
EXPECTED_HISTORICAL_GATE_STATUSES = {
    gate_id: "FAIL" if gate_id in EXPECTED_HISTORICAL_FAILED_GATE_IDS else "PASS"
    for gate_id in GATE_IDS
}
NOT_EVALUATED_QUARANTINED = "NOT_EVALUATED_QUARANTINED"
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
PROHIBITED_MATRIX_KEYS = {
    "activation_values",
    "behavior_rows",
    "hidden_states",
    "logits",
    "model_output",
    "prompt_text",
    "raw_activations",
    "raw_logits",
    "top_tokens",
}
FAMILY_MATRIX_KEYS = {
    "schema_version",
    "matrix_id",
    "evidence_class",
    "claim_classification",
    "raw_payloads_inspected",
    "gate_results_recomputed",
    "source",
    "policy",
    "historical_gate_report_attestation",
    "rows",
    "summary",
    "limitations",
}
FAMILY_MATRIX_SOURCE_KEYS = {
    "audit_sha256",
    "audit_subject_set_sha256",
    "disposition_registry_id",
    "disposition_sha256",
}
FAMILY_MATRIX_ATTESTATION_KEYS = {
    "attestation_id",
    "artifact_uri",
    "sha256",
    "schema_version",
    "gate_report_id",
    "benchmark_id",
    "evidence_class",
    "claim_classification",
    "overall_status",
    "human_review_required",
    "lineage_id",
    "model_key",
    "model_revision",
    "run_id",
    "run_manifest_id",
    "source_report_has_typed_lineage_binding",
    "binding_basis",
    "failed_gate_ids",
    "gate_results",
}
FAMILY_MATRIX_ROW_KEYS = {
    "disposition_subject_sha256",
    "lineage_id",
    "benchmark_id",
    "model_key",
    "model_revision",
    "run_id",
    "run_manifest_id",
    "identity_sha256",
    "artifact_set_sha256",
    "observer_frame",
    "manifest_id_collision",
    "missing_or_invalid_confirmatory_provenance",
    "disposition_status",
    "reason_codes",
    "payload_preserved_in_place",
    "retrospective_gating_authorized",
    "family_aggregation_authorized",
    "scientific_claim_authorized",
    "aggregate_conclusion_included",
    "dimension_coverage",
    "gate_report",
}
FAMILY_MATRIX_OBSERVER_FRAME_KEYS = {
    "aggregation",
    "distance_metrics",
    "layer_indices",
    "token_position",
}
FAMILY_MATRIX_DIMENSION_COVERAGE_KEYS = {
    "control_role_outcomes",
    "layer_outcomes",
    "prompt_family_outcomes",
}
FAMILY_MATRIX_GATE_REPORT_KEYS = {
    "availability",
    "attestation_id",
    "overall_status",
    "failed_gate_ids",
    "gate_results",
}
FAMILY_MATRIX_GATE_RESULT_KEYS = {"blocks_claims", "gate_id", "status"}
FAMILY_MATRIX_SUMMARY_KEYS = {
    "payload_count",
    "quarantined_exploratory_only_count",
    "admitted_for_retrospective_gating_count",
    "manifest_collision_payload_count",
    "available_gate_report_count",
    "historical_failed_gate_report_count",
    "excluded_from_aggregate_count",
    "unresolved_count",
    "ready_for_bulk_gating",
    "family_conclusion_authorized",
    "stage1_retrospective_closure_satisfied",
}
FAMILY_MATRIX_LIMITATIONS = [
    "metadata-only Stage 1 disposition matrix; raw payload bytes were not read, moved, rehashed, or rewritten",
    "closure is by exact exclusion of eight legacy payloads, not by scientific validation",
    "the historical report lacks a typed lineage field; its hash is bound through a governed exploratory attestation",
    "layer, prompt-family, and control-role outcomes are not inferred where structured gate evidence is unavailable",
]


def audit_subject_set_sha256(audit: dict[str, Any]) -> str:
    rows = audit.get("payloads") if isinstance(audit.get("payloads"), list) else []
    subjects = sorted(
        str(row.get("disposition_subject_sha256"))
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("disposition_subject_sha256"), str)
    )
    return canonical_json_sha256({"disposition_subject_sha256s": subjects})


def _reason_codes(row: dict[str, Any]) -> list[str]:
    classification = row.get("classification")
    if classification == "eligible_for_retrospective_gating":
        return ["confirmatory_provenance_complete"]
    reasons = [
        f"missing_or_invalid_confirmatory_provenance_{field}"
        for field in row.get("invalid_confirmatory_provenance", [])
        if isinstance(field, str)
    ]
    if row.get("manifest_id_collision") is True:
        reasons.append("run_manifest_id_collision")
    if row.get("missing_artifact_hashes"):
        reasons.append("missing_required_artifact_hash")
    if row.get("invalid_artifact_hashes"):
        reasons.append("invalid_required_artifact_hash")
    if row.get("identity_contract_valid") is not True:
        reasons.append("invalid_identity_contract")
    return sorted(set(reasons))


def build_lineage_disposition(
    audit: dict[str, Any],
    *,
    registry_id: str,
    historical_regression_lineage_ids: Iterable[str] = (),
) -> dict[str, Any]:
    audit_validation = validate_lineage_audit(audit)
    if not audit_validation["valid"]:
        raise ValueError("cannot build a disposition registry from an invalid lineage audit")
    historical_ids = sorted(set(historical_regression_lineage_ids))
    entries: list[dict[str, Any]] = []
    for row in sorted(audit["payloads"], key=lambda item: (str(item["model_key"]), str(item["run_id"]))):
        admitted = row["classification"] == "eligible_for_retrospective_gating"
        entries.append(
            {
                "lineage_id": row["lineage_id"],
                "disposition_subject_sha256": row["disposition_subject_sha256"],
                "identity_sha256": row["identity_sha256"],
                "artifact_set_sha256": row["artifact_set_sha256"],
                "benchmark_id": row["benchmark_id"],
                "model_key": row["model_key"],
                "model_revision": row["model_revision"],
                "run_id": row["run_id"],
                "run_manifest_id": row["run_manifest_id"],
                "source_classification": row["classification"],
                "disposition_status": (
                    "admitted_for_retrospective_gating" if admitted else "quarantined_exploratory_only"
                ),
                "reason_codes": _reason_codes(row),
                "retrospective_gating_authorized": admitted,
                "family_aggregation_authorized": False,
                "scientific_claim_authorized": False,
                "payload_preserved_in_place": True,
                "historical_regression_reference": row["lineage_id"] in historical_ids,
            }
        )
    admitted_count = sum(entry["retrospective_gating_authorized"] is True for entry in entries)
    quarantined_count = len(entries) - admitted_count
    return {
        "schema_version": LINEAGE_DISPOSITION_SCHEMA_VERSION,
        "registry_id": registry_id,
        "evidence_class": LINEAGE_DISPOSITION_EVIDENCE_CLASS,
        "claim_classification": LINEAGE_DISPOSITION_CLAIM_CLASSIFICATION,
        "raw_payloads_inspected": False,
        "source_audit_subject_set_sha256": audit_subject_set_sha256(audit),
        "historical_regression_reference_lineage_ids": historical_ids,
        "policy": {
            "quarantine_is_metadata_only": True,
            "payload_files_moved_or_rewritten": False,
            "reentry_requires_superseding_disposition": True,
            "reentry_requires_complete_confirmatory_provenance": True,
            "quarantined_payloads_are_excluded_from_gating_aggregation_and_claims": True,
        },
        "entries": entries,
        "summary": {
            "payload_count": len(entries),
            "admitted_for_retrospective_gating_count": admitted_count,
            "quarantined_exploratory_only_count": quarantined_count,
            "unresolved_count": 0,
            "extraneous_count": 0,
            "stage1_lineage_entry_condition_satisfied": bool(entries),
            "ready_for_bulk_gating": bool(audit["summary"]["ready_for_bulk_gating"]),
        },
        "limitations": [
            "metadata-only governance disposition; raw payload bytes were not read, moved, rehashed, or rewritten",
            "quarantine resolves Stage 1 entry identity but does not make a payload scientifically admissible",
            "the historical failed-gate reference remains claim-blocked and is not authorized for family aggregation",
        ],
    }


def validate_lineage_disposition(audit: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    audit_validation = validate_lineage_audit(audit)
    if not audit_validation["valid"]:
        errors.append("invalid_source_lineage_audit")
    if registry.get("schema_version") != LINEAGE_DISPOSITION_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if registry.get("evidence_class") != LINEAGE_DISPOSITION_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if registry.get("claim_classification") != LINEAGE_DISPOSITION_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if not isinstance(registry.get("registry_id"), str) or not registry["registry_id"]:
        errors.append("invalid_registry_id")
    if registry.get("raw_payloads_inspected") is not False:
        errors.append("raw_payloads_inspected_must_be_false")
    expected_subject_set = audit_subject_set_sha256(audit)
    if registry.get("source_audit_subject_set_sha256") != expected_subject_set:
        errors.append("source_audit_subject_set_sha256_mismatch")
    expected_policy = {
        "quarantine_is_metadata_only": True,
        "payload_files_moved_or_rewritten": False,
        "reentry_requires_superseding_disposition": True,
        "reentry_requires_complete_confirmatory_provenance": True,
        "quarantined_payloads_are_excluded_from_gating_aggregation_and_claims": True,
    }
    if registry.get("policy") != expected_policy:
        errors.append("invalid_disposition_policy")

    audit_rows = {
        str(row.get("disposition_subject_sha256")): row
        for row in audit.get("payloads", [])
        if isinstance(row, dict) and isinstance(row.get("disposition_subject_sha256"), str)
    }
    raw_entries = registry.get("entries")
    if not isinstance(raw_entries, list):
        raw_entries = []
        errors.append("invalid_entries")
    entries: list[dict[str, Any]] = []
    subject_ids: list[str] = []
    for index, entry in enumerate(raw_entries):
        if not isinstance(entry, dict):
            errors.append(f"entry_{index}_not_object")
            continue
        entries.append(entry)
        subject = entry.get("disposition_subject_sha256")
        if not isinstance(subject, str):
            errors.append(f"entry_{index}_invalid_subject")
            continue
        subject_ids.append(subject)
        source = audit_rows.get(subject)
        if source is None:
            errors.append(f"entry_{index}_extraneous_subject")
            continue
        prefix = str(source.get("lineage_id") or f"entry_{index}")
        for field in (
            "lineage_id",
            "identity_sha256",
            "artifact_set_sha256",
            "benchmark_id",
            "model_key",
            "model_revision",
            "run_id",
            "run_manifest_id",
        ):
            if entry.get(field) != source.get(field):
                errors.append(f"{prefix}_{field}_mismatch")
        if entry.get("source_classification") != source.get("classification"):
            errors.append(f"{prefix}_source_classification_mismatch")
        admitted = source.get("classification") == "eligible_for_retrospective_gating"
        expected_status = "admitted_for_retrospective_gating" if admitted else "quarantined_exploratory_only"
        if entry.get("disposition_status") != expected_status:
            errors.append(f"{prefix}_disposition_status_mismatch")
        if entry.get("disposition_status") not in DISPOSITION_STATUSES:
            errors.append(f"{prefix}_invalid_disposition_status")
        if entry.get("reason_codes") != _reason_codes(source):
            errors.append(f"{prefix}_reason_codes_mismatch")
        if entry.get("retrospective_gating_authorized") is not admitted:
            errors.append(f"{prefix}_retrospective_gating_authorization_mismatch")
        for field in ("family_aggregation_authorized", "scientific_claim_authorized"):
            if entry.get(field) is not False:
                errors.append(f"{prefix}_{field}_must_be_false")
        if entry.get("payload_preserved_in_place") is not True:
            errors.append(f"{prefix}_payload_preserved_in_place_must_be_true")

    if len(subject_ids) != len(set(subject_ids)):
        errors.append("duplicate_disposition_subjects")
    missing_subjects = sorted(set(audit_rows) - set(subject_ids))
    extraneous_subjects = sorted(set(subject_ids) - set(audit_rows))
    if missing_subjects:
        errors.append("missing_disposition_subjects")
    if extraneous_subjects:
        errors.append("extraneous_disposition_subjects")

    historical_ids = registry.get("historical_regression_reference_lineage_ids")
    if (
        not isinstance(historical_ids, list)
        or any(not isinstance(lineage_id, str) or not lineage_id for lineage_id in historical_ids)
        or len(historical_ids) != len(set(historical_ids))
    ):
        historical_ids = []
        errors.append("invalid_historical_regression_reference_lineage_ids")
    lineage_ids = {str(entry.get("lineage_id")) for entry in entries}
    if not set(historical_ids) <= lineage_ids:
        errors.append("historical_regression_reference_missing_entry")
    for entry in entries:
        expected_reference = entry.get("lineage_id") in set(historical_ids)
        if entry.get("historical_regression_reference") is not expected_reference:
            errors.append(f"{entry.get('lineage_id')}_historical_reference_mismatch")
        if expected_reference and entry.get("disposition_status") != "quarantined_exploratory_only":
            errors.append(f"{entry.get('lineage_id')}_historical_reference_must_be_quarantined")

    admitted_count = sum(entry.get("disposition_status") == "admitted_for_retrospective_gating" for entry in entries)
    quarantined_count = sum(entry.get("disposition_status") == "quarantined_exploratory_only" for entry in entries)
    unresolved_count = len(missing_subjects)
    expected_summary = {
        "payload_count": len(audit_rows),
        "admitted_for_retrospective_gating_count": admitted_count,
        "quarantined_exploratory_only_count": quarantined_count,
        "unresolved_count": unresolved_count,
        "extraneous_count": len(extraneous_subjects),
        "stage1_lineage_entry_condition_satisfied": bool(audit_rows) and unresolved_count == 0 and not extraneous_subjects,
        "ready_for_bulk_gating": bool(audit.get("summary", {}).get("ready_for_bulk_gating")),
    }
    if registry.get("summary") != expected_summary:
        errors.append("disposition_summary_mismatch")
    stage1_condition = expected_summary["stage1_lineage_entry_condition_satisfied"] and not errors
    return {
        "schema_version": LINEAGE_DISPOSITION_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "LOCAL_LAB_LINEAGE_DISPOSITION_VALIDATION",
        "claim_classification": "lineage_disposition_validation_not_benchmark_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "payload_count": len(audit_rows),
        "admitted_for_retrospective_gating_count": admitted_count,
        "quarantined_exploratory_only_count": quarantined_count,
        "unresolved_count": unresolved_count,
        "extraneous_count": len(extraneous_subjects),
        "stage1_lineage_entry_condition_satisfied": stage1_condition,
        "ready_for_bulk_gating": expected_summary["ready_for_bulk_gating"],
        "raw_payloads_inspected": False,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gate_statuses(report: dict[str, Any]) -> dict[str, str]:
    from neural_geometry.benchmark_contracts import validate_gate_report

    validate_gate_report(report)
    statuses = {
        str(row["gate_id"]): str(row["status"])
        for row in report["gate_results"]
        if isinstance(row, dict)
    }
    if set(statuses) != set(GATE_IDS):
        raise ValueError("historical gate report must contain exactly G1-G7")
    failed_gate_ids = sorted(gate_id for gate_id, status in statuses.items() if status != "PASS")
    if report.get("overall_status") != ("FAIL" if failed_gate_ids else "PASS"):
        raise ValueError("historical gate report overall status is inconsistent with gate results")
    if tuple(failed_gate_ids) != EXPECTED_HISTORICAL_FAILED_GATE_IDS:
        raise ValueError("historical gate report must preserve the reviewed G3/G5 failure")
    return statuses


def _provenance_gaps(reason_codes: Iterable[object]) -> list[str]:
    prefix = "missing_or_invalid_confirmatory_provenance_"
    return sorted(
        str(reason)[len(prefix) :]
        for reason in reason_codes
        if isinstance(reason, str) and reason.startswith(prefix)
    )


def _observer_frame(audit_row: dict[str, Any]) -> dict[str, Any]:
    identity = audit_row.get("identity")
    frame = identity.get("frame_policy") if isinstance(identity, dict) else None
    if not isinstance(frame, dict):
        raise ValueError(f"missing observer frame for {audit_row.get('lineage_id')}")
    layer_indices = frame.get("layer_indices")
    distance_metrics = frame.get("distance_metrics")
    if (
        not isinstance(layer_indices, list)
        or not layer_indices
        or any(not isinstance(layer, int) or isinstance(layer, bool) or layer < 0 for layer in layer_indices)
        or not isinstance(distance_metrics, list)
        or not distance_metrics
        or any(not isinstance(metric, str) or not metric for metric in distance_metrics)
    ):
        raise ValueError(f"invalid observer frame for {audit_row.get('lineage_id')}")
    for field in ("token_position", "aggregation"):
        if not isinstance(frame.get(field), str) or not frame[field]:
            raise ValueError(f"invalid observer frame {field} for {audit_row.get('lineage_id')}")
    return {
        "layer_indices": list(layer_indices),
        "token_position": frame["token_position"],
        "aggregation": frame["aggregation"],
        "distance_metrics": list(distance_metrics),
    }


def _gate_results(statuses: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "gate_id": gate_id,
            "status": statuses[gate_id],
            "blocks_claims": True,
        }
        for gate_id in GATE_IDS
    ]


def build_retrospective_family_disposition_matrix(
    audit: dict[str, Any],
    disposition: dict[str, Any],
    historical_gate_report: dict[str, Any],
    *,
    historical_gate_report_sha256: str,
    historical_gate_report_uri: str,
    matrix_id: str,
) -> dict[str, Any]:
    disposition_validation = validate_lineage_disposition(audit, disposition)
    if not disposition_validation["valid"]:
        raise ValueError("cannot build a family disposition matrix from an invalid disposition")
    if not isinstance(matrix_id, str) or not matrix_id:
        raise ValueError("matrix_id must be a non-empty string")
    if not SHA256_PATTERN.fullmatch(historical_gate_report_sha256):
        raise ValueError("historical gate report sha256 must be lowercase hexadecimal")
    if not isinstance(historical_gate_report_uri, str) or not historical_gate_report_uri.startswith("lab://"):
        raise ValueError("historical gate report URI must use the lab:// scheme")

    historical_ids = disposition.get("historical_regression_reference_lineage_ids")
    if not isinstance(historical_ids, list) or len(historical_ids) != 1:
        raise ValueError("exactly one historical regression reference is required")
    historical_lineage_id = historical_ids[0]
    entries = [entry for entry in disposition.get("entries", []) if isinstance(entry, dict)]
    if len(entries) != 8:
        raise ValueError("current Stage 1 payload count must remain eight")
    if any(entry.get("disposition_status") != "quarantined_exploratory_only" for entry in entries):
        raise ValueError("current Stage 1 entries must remain quarantined")
    if any(
        entry.get(field) is not False
        for entry in entries
        for field in (
            "retrospective_gating_authorized",
            "family_aggregation_authorized",
            "scientific_claim_authorized",
        )
    ):
        raise ValueError("current Stage 1 authorizations must remain false")
    historical_entries = [entry for entry in entries if entry.get("lineage_id") == historical_lineage_id]
    if len(historical_entries) != 1:
        raise ValueError("historical regression reference must resolve to exactly one disposition entry")
    historical_entry = historical_entries[0]
    if historical_entry.get("model_key") != "pythia6_9b":
        raise ValueError("the reviewed historical regression reference must remain pythia6_9b")
    if historical_entry.get("disposition_status") != "quarantined_exploratory_only":
        raise ValueError("historical regression reference must remain quarantined")

    statuses = _gate_statuses(historical_gate_report)
    if statuses != EXPECTED_HISTORICAL_GATE_STATUSES:
        raise ValueError("historical gate report must preserve only the reviewed G3 and G5 failures")
    if historical_gate_report.get("benchmark_id") != historical_entry.get("benchmark_id"):
        raise ValueError("historical gate report benchmark does not match the disposition entry")
    if historical_gate_report.get("evidence_class") != HISTORICAL_GATE_REPORT_EVIDENCE_CLASS:
        raise ValueError("historical gate report evidence class is not computed exploratory evidence")
    if historical_gate_report.get("claim_classification") != HISTORICAL_GATE_REPORT_CLAIM_CLASSIFICATION:
        raise ValueError("historical gate report claim classification is not claim-blocking")
    if historical_gate_report.get("human_review_required") is not True:
        raise ValueError("historical gate report must require human review")

    audit_rows = {
        str(row.get("lineage_id")): row
        for row in audit.get("payloads", [])
        if isinstance(row, dict) and isinstance(row.get("lineage_id"), str)
    }
    historical_attestation = {
        "attestation_id": "historical_pythia6_9b_g3_g5_failure_v1",
        "artifact_uri": historical_gate_report_uri,
        "sha256": historical_gate_report_sha256,
        "schema_version": historical_gate_report.get("schema_version"),
        "gate_report_id": historical_gate_report.get("gate_report_id"),
        "benchmark_id": historical_gate_report.get("benchmark_id"),
        "evidence_class": historical_gate_report.get("evidence_class"),
        "claim_classification": historical_gate_report.get("claim_classification"),
        "overall_status": historical_gate_report.get("overall_status"),
        "human_review_required": historical_gate_report.get("human_review_required"),
        "lineage_id": historical_entry.get("lineage_id"),
        "model_key": historical_entry.get("model_key"),
        "model_revision": historical_entry.get("model_revision"),
        "run_id": historical_entry.get("run_id"),
        "run_manifest_id": historical_entry.get("run_manifest_id"),
        "source_report_has_typed_lineage_binding": False,
        "binding_basis": HISTORICAL_GATE_REPORT_BINDING,
        "failed_gate_ids": list(EXPECTED_HISTORICAL_FAILED_GATE_IDS),
        "gate_results": _gate_results(statuses),
    }

    rows: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda item: (str(item.get("model_key")), str(item.get("lineage_id")))):
        lineage_id = str(entry.get("lineage_id"))
        audit_row = audit_rows.get(lineage_id)
        if audit_row is None:
            raise ValueError(f"missing audit row for {lineage_id}")
        historical = lineage_id == historical_lineage_id
        row_statuses = statuses if historical else {gate_id: NOT_EVALUATED_QUARANTINED for gate_id in GATE_IDS}
        rows.append(
            {
                "disposition_subject_sha256": entry.get("disposition_subject_sha256"),
                "lineage_id": lineage_id,
                "benchmark_id": entry.get("benchmark_id"),
                "model_key": entry.get("model_key"),
                "model_revision": entry.get("model_revision"),
                "run_id": entry.get("run_id"),
                "run_manifest_id": entry.get("run_manifest_id"),
                "identity_sha256": entry.get("identity_sha256"),
                "artifact_set_sha256": entry.get("artifact_set_sha256"),
                "observer_frame": _observer_frame(audit_row),
                "manifest_id_collision": audit_row.get("manifest_id_collision") is True,
                "missing_or_invalid_confirmatory_provenance": sorted(
                    str(field)
                    for field in audit_row.get("invalid_confirmatory_provenance", [])
                    if isinstance(field, str)
                ),
                "disposition_status": entry.get("disposition_status"),
                "reason_codes": list(entry.get("reason_codes", [])),
                "payload_preserved_in_place": entry.get("payload_preserved_in_place"),
                "retrospective_gating_authorized": False,
                "family_aggregation_authorized": False,
                "scientific_claim_authorized": False,
                "aggregate_conclusion_included": False,
                "dimension_coverage": {
                    "layer_outcomes": "not_reported_at_gate_granularity" if historical else "not_evaluated_quarantined",
                    "prompt_family_outcomes": "not_reported_at_gate_granularity" if historical else "not_evaluated_quarantined",
                    "control_role_outcomes": "run_aggregate_only" if historical else "not_evaluated_quarantined",
                },
                "gate_report": {
                    "availability": (
                        "historical_claim_blocking_reference" if historical else "unavailable_not_recomputed"
                    ),
                    "attestation_id": historical_attestation["attestation_id"] if historical else None,
                    "overall_status": historical_attestation["overall_status"] if historical else None,
                    "failed_gate_ids": list(EXPECTED_HISTORICAL_FAILED_GATE_IDS) if historical else [],
                    "gate_results": _gate_results(row_statuses),
                },
            }
        )

    collision_count = sum(row["manifest_id_collision"] is True for row in rows)
    return {
        "schema_version": RETROSPECTIVE_FAMILY_MATRIX_SCHEMA_VERSION,
        "matrix_id": matrix_id,
        "evidence_class": RETROSPECTIVE_FAMILY_MATRIX_EVIDENCE_CLASS,
        "claim_classification": RETROSPECTIVE_FAMILY_MATRIX_CLAIM_CLASSIFICATION,
        "raw_payloads_inspected": False,
        "gate_results_recomputed": False,
        "source": {
            "audit_sha256": canonical_json_sha256(audit),
            "audit_subject_set_sha256": disposition.get("source_audit_subject_set_sha256"),
            "disposition_registry_id": disposition.get("registry_id"),
            "disposition_sha256": canonical_json_sha256(disposition),
        },
        "policy": {
            "payload_files_moved_or_rewritten": False,
            "missing_gate_report_means_not_evaluated": True,
            "quarantined_payloads_are_excluded_from_gating_aggregation_and_claims": True,
            "historical_gate_reference_does_not_restore_confirmatory_provenance": True,
            "family_conclusions_require_superseding_confirmatory_dispositions": True,
        },
        "historical_gate_report_attestation": historical_attestation,
        "rows": rows,
        "summary": {
            "payload_count": len(rows),
            "quarantined_exploratory_only_count": sum(
                row["disposition_status"] == "quarantined_exploratory_only" for row in rows
            ),
            "admitted_for_retrospective_gating_count": sum(
                row["disposition_status"] == "admitted_for_retrospective_gating" for row in rows
            ),
            "manifest_collision_payload_count": collision_count,
            "available_gate_report_count": 1,
            "historical_failed_gate_report_count": 1,
            "excluded_from_aggregate_count": sum(row["aggregate_conclusion_included"] is False for row in rows),
            "unresolved_count": 0,
            "ready_for_bulk_gating": False,
            "family_conclusion_authorized": False,
            "stage1_retrospective_closure_satisfied": bool(rows)
            and all(row["disposition_status"] == "quarantined_exploratory_only" for row in rows),
        },
        "limitations": list(FAMILY_MATRIX_LIMITATIONS),
    }


def _prohibited_matrix_keys(value: object) -> list[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).lower() in PROHIBITED_MATRIX_KEYS:
                found.add(str(key).lower())
            found.update(_prohibited_matrix_keys(child))
    elif isinstance(value, list):
        for child in value:
            found.update(_prohibited_matrix_keys(child))
    return sorted(found)


def _validate_exact_keys(
    value: dict[str, Any],
    expected: set[str],
    *,
    prefix: str,
    errors: list[str],
) -> None:
    actual = set(value)
    if actual - expected:
        errors.append(f"{prefix}_unexpected_keys")
    if expected - actual:
        errors.append(f"{prefix}_missing_keys")


def validate_retrospective_family_disposition_matrix(
    disposition: dict[str, Any],
    matrix: dict[str, Any],
    *,
    audit: dict[str, Any] | None = None,
    historical_gate_report: dict[str, Any] | None = None,
    historical_gate_report_sha256: str | None = None,
    require_live_sources: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    _validate_exact_keys(matrix, FAMILY_MATRIX_KEYS, prefix="matrix", errors=errors)
    if (
        not require_live_sources
        and canonical_json_sha256(matrix) != STAGE1_FAMILY_MATRIX_CANONICAL_SHA256
    ):
        errors.append("family_matrix_canonical_digest_mismatch")
    if matrix.get("schema_version") != RETROSPECTIVE_FAMILY_MATRIX_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if matrix.get("evidence_class") != RETROSPECTIVE_FAMILY_MATRIX_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if matrix.get("claim_classification") != RETROSPECTIVE_FAMILY_MATRIX_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if not isinstance(matrix.get("matrix_id"), str) or not matrix["matrix_id"]:
        errors.append("invalid_matrix_id")
    if matrix.get("raw_payloads_inspected") is not False:
        errors.append("raw_payloads_inspected_must_be_false")
    if matrix.get("gate_results_recomputed") is not False:
        errors.append("gate_results_recomputed_must_be_false")
    prohibited_keys = _prohibited_matrix_keys(matrix)
    if prohibited_keys:
        errors.append("prohibited_raw_payload_keys_present")
    if matrix.get("limitations") != FAMILY_MATRIX_LIMITATIONS:
        errors.append("family_disposition_limitations_mismatch")

    source = matrix.get("source") if isinstance(matrix.get("source"), dict) else {}
    _validate_exact_keys(source, FAMILY_MATRIX_SOURCE_KEYS, prefix="source", errors=errors)
    if source.get("disposition_registry_id") != disposition.get("registry_id"):
        errors.append("disposition_registry_id_mismatch")
    if source.get("disposition_sha256") != canonical_json_sha256(disposition):
        errors.append("disposition_sha256_mismatch")
    if source.get("audit_subject_set_sha256") != disposition.get("source_audit_subject_set_sha256"):
        errors.append("audit_subject_set_sha256_mismatch")
    if not isinstance(source.get("audit_sha256"), str) or not SHA256_PATTERN.fullmatch(source["audit_sha256"]):
        errors.append("invalid_audit_sha256")

    expected_policy = {
        "payload_files_moved_or_rewritten": False,
        "missing_gate_report_means_not_evaluated": True,
        "quarantined_payloads_are_excluded_from_gating_aggregation_and_claims": True,
        "historical_gate_reference_does_not_restore_confirmatory_provenance": True,
        "family_conclusions_require_superseding_confirmatory_dispositions": True,
    }
    if matrix.get("policy") != expected_policy:
        errors.append("invalid_family_disposition_policy")

    entries = [entry for entry in disposition.get("entries", []) if isinstance(entry, dict)]
    if len(entries) != 8:
        errors.append("current_stage1_payload_count_must_be_eight")
    if any(entry.get("disposition_status") != "quarantined_exploratory_only" for entry in entries):
        errors.append("current_stage1_entries_must_remain_quarantined")
    if any(
        entry.get(field) is not False
        for entry in entries
        for field in (
            "retrospective_gating_authorized",
            "family_aggregation_authorized",
            "scientific_claim_authorized",
        )
    ):
        errors.append("current_stage1_authorizations_must_remain_false")
    entries_by_subject = {str(entry.get("disposition_subject_sha256")): entry for entry in entries}
    rows = matrix.get("rows")
    if not isinstance(rows, list):
        rows = []
        errors.append("invalid_rows")
    valid_rows = [row for row in rows if isinstance(row, dict)]
    if len(valid_rows) != len(rows):
        errors.append("row_not_object")
    subjects = [str(row.get("disposition_subject_sha256")) for row in valid_rows]
    if len(subjects) != len(set(subjects)):
        errors.append("duplicate_matrix_subjects")
    if set(subjects) != set(entries_by_subject):
        errors.append("matrix_subject_coverage_mismatch")

    attestation = (
        matrix.get("historical_gate_report_attestation")
        if isinstance(matrix.get("historical_gate_report_attestation"), dict)
        else {}
    )
    _validate_exact_keys(
        attestation,
        FAMILY_MATRIX_ATTESTATION_KEYS,
        prefix="historical_attestation",
        errors=errors,
    )
    historical_ids = disposition.get("historical_regression_reference_lineage_ids")
    if not isinstance(historical_ids, list) or len(historical_ids) != 1:
        errors.append("exactly_one_historical_reference_required")
        historical_ids = []
    historical_lineage_id = historical_ids[0] if historical_ids else None
    if attestation.get("lineage_id") != historical_lineage_id:
        errors.append("historical_attestation_lineage_mismatch")
    if attestation.get("model_key") != "pythia6_9b":
        errors.append("historical_attestation_model_mismatch")
    if attestation.get("source_report_has_typed_lineage_binding") is not False:
        errors.append("historical_source_binding_must_remain_untyped")
    if attestation.get("binding_basis") != HISTORICAL_GATE_REPORT_BINDING:
        errors.append("historical_binding_basis_mismatch")
    if not isinstance(attestation.get("sha256"), str) or not SHA256_PATTERN.fullmatch(attestation["sha256"]):
        errors.append("invalid_historical_gate_report_sha256")
    if not isinstance(attestation.get("artifact_uri"), str) or not attestation["artifact_uri"].startswith("lab://"):
        errors.append("invalid_historical_gate_report_uri")
    if attestation.get("evidence_class") != HISTORICAL_GATE_REPORT_EVIDENCE_CLASS:
        errors.append("historical_evidence_class_mismatch")
    if attestation.get("claim_classification") != HISTORICAL_GATE_REPORT_CLAIM_CLASSIFICATION:
        errors.append("historical_claim_classification_mismatch")
    if attestation.get("overall_status") != "FAIL" or attestation.get("human_review_required") is not True:
        errors.append("historical_report_must_remain_failed_and_review_required")
    if attestation.get("failed_gate_ids") != list(EXPECTED_HISTORICAL_FAILED_GATE_IDS):
        errors.append("historical_failed_gate_ids_mismatch")
    attestation_gate_rows = attestation.get("gate_results")
    if not isinstance(attestation_gate_rows, list):
        attestation_gate_rows = []
    for gate_index, gate_row in enumerate(attestation_gate_rows):
        if isinstance(gate_row, dict):
            _validate_exact_keys(
                gate_row,
                FAMILY_MATRIX_GATE_RESULT_KEYS,
                prefix=f"historical_attestation_gate_{gate_index}",
                errors=errors,
            )
    attestation_gate_ids = [
        str(row.get("gate_id")) for row in attestation_gate_rows if isinstance(row, dict)
    ]
    attestation_statuses = {
        str(row.get("gate_id")): str(row.get("status"))
        for row in attestation_gate_rows
        if isinstance(row, dict)
    }
    if tuple(attestation_gate_ids) != GATE_IDS:
        errors.append("historical_gate_coverage_mismatch")
    elif attestation_statuses != EXPECTED_HISTORICAL_GATE_STATUSES:
        errors.append("historical_gate_status_mismatch")
    if any(not isinstance(row, dict) or row.get("blocks_claims") is not True for row in attestation_gate_rows):
        errors.append("historical_gate_results_must_block_claims")
    historical_entry = next(
        (entry for entry in entries if entry.get("lineage_id") == historical_lineage_id),
        None,
    )
    if historical_entry is None:
        errors.append("historical_attestation_entry_missing")
    else:
        for field in ("model_key", "model_revision", "run_id", "run_manifest_id", "benchmark_id"):
            if attestation.get(field) != historical_entry.get(field):
                errors.append(f"historical_attestation_{field}_mismatch")

    audit_rows_by_subject: dict[str, dict[str, Any]] = {}
    live_audit_validated = False
    if audit is not None:
        disposition_validation = validate_lineage_disposition(audit, disposition)
        if not disposition_validation["valid"]:
            errors.append("invalid_live_disposition_sources")
        audit_sha_matches = source.get("audit_sha256") == canonical_json_sha256(audit)
        if not audit_sha_matches:
            errors.append("audit_sha256_mismatch")
        live_audit_validated = disposition_validation["valid"] and audit_sha_matches
        audit_rows_by_subject = {
            str(row.get("disposition_subject_sha256")): row
            for row in audit.get("payloads", [])
            if isinstance(row, dict)
        }
    elif require_live_sources:
        errors.append("live_audit_required")

    for index, row in enumerate(valid_rows):
        _validate_exact_keys(
            row,
            FAMILY_MATRIX_ROW_KEYS,
            prefix=f"matrix_row_{index}",
            errors=errors,
        )
        subject = str(row.get("disposition_subject_sha256"))
        entry = entries_by_subject.get(subject)
        if entry is None:
            continue
        prefix = str(entry.get("lineage_id") or f"row_{index}")
        for field in (
            "lineage_id",
            "benchmark_id",
            "model_key",
            "model_revision",
            "run_id",
            "run_manifest_id",
            "identity_sha256",
            "artifact_set_sha256",
            "disposition_status",
            "reason_codes",
            "payload_preserved_in_place",
        ):
            if row.get(field) != entry.get(field):
                errors.append(f"{prefix}_{field}_mismatch")
        expected_collision = "run_manifest_id_collision" in entry.get("reason_codes", [])
        if row.get("manifest_id_collision") is not expected_collision:
            errors.append(f"{prefix}_manifest_id_collision_mismatch")
        if row.get("missing_or_invalid_confirmatory_provenance") != _provenance_gaps(entry.get("reason_codes", [])):
            errors.append(f"{prefix}_provenance_gaps_mismatch")
        for field in (
            "retrospective_gating_authorized",
            "family_aggregation_authorized",
            "scientific_claim_authorized",
            "aggregate_conclusion_included",
        ):
            if row.get(field) is not False:
                errors.append(f"{prefix}_{field}_must_be_false")
        frame = row.get("observer_frame")
        if not isinstance(frame, dict):
            errors.append(f"{prefix}_invalid_observer_frame")
        else:
            _validate_exact_keys(
                frame,
                FAMILY_MATRIX_OBSERVER_FRAME_KEYS,
                prefix=f"{prefix}_observer_frame",
                errors=errors,
            )
            try:
                normalized_frame = _observer_frame({"lineage_id": prefix, "identity": {"frame_policy": frame}})
            except ValueError:
                errors.append(f"{prefix}_invalid_observer_frame")
            else:
                if frame != normalized_frame:
                    errors.append(f"{prefix}_observer_frame_shape_mismatch")
        historical = row.get("lineage_id") == historical_lineage_id
        expected_dimension_coverage = {
            "layer_outcomes": "not_reported_at_gate_granularity" if historical else "not_evaluated_quarantined",
            "prompt_family_outcomes": (
                "not_reported_at_gate_granularity" if historical else "not_evaluated_quarantined"
            ),
            "control_role_outcomes": "run_aggregate_only" if historical else "not_evaluated_quarantined",
        }
        dimension_coverage = row.get("dimension_coverage")
        if isinstance(dimension_coverage, dict):
            _validate_exact_keys(
                dimension_coverage,
                FAMILY_MATRIX_DIMENSION_COVERAGE_KEYS,
                prefix=f"{prefix}_dimension_coverage",
                errors=errors,
            )
        if dimension_coverage != expected_dimension_coverage:
            errors.append(f"{prefix}_dimension_coverage_mismatch")
        gate_report = row.get("gate_report") if isinstance(row.get("gate_report"), dict) else {}
        _validate_exact_keys(
            gate_report,
            FAMILY_MATRIX_GATE_REPORT_KEYS,
            prefix=f"{prefix}_gate_report",
            errors=errors,
        )
        gate_rows = gate_report.get("gate_results")
        if not isinstance(gate_rows, list):
            gate_rows = []
        for gate_index, gate_row in enumerate(gate_rows):
            if isinstance(gate_row, dict):
                _validate_exact_keys(
                    gate_row,
                    FAMILY_MATRIX_GATE_RESULT_KEYS,
                    prefix=f"{prefix}_gate_{gate_index}",
                    errors=errors,
                )
        gate_ids = [str(item.get("gate_id")) for item in gate_rows if isinstance(item, dict)]
        gate_statuses = {
            str(item.get("gate_id")): str(item.get("status"))
            for item in gate_rows
            if isinstance(item, dict)
        }
        if tuple(gate_ids) != GATE_IDS:
            errors.append(f"{prefix}_gate_coverage_mismatch")
        if any(not isinstance(item, dict) or item.get("blocks_claims") is not True for item in gate_rows):
            errors.append(f"{prefix}_gate_results_must_block_claims")
        if historical:
            if gate_report.get("availability") != "historical_claim_blocking_reference":
                errors.append(f"{prefix}_historical_gate_report_missing")
            if gate_report.get("attestation_id") != attestation.get("attestation_id"):
                errors.append(f"{prefix}_historical_attestation_id_mismatch")
            if gate_report.get("overall_status") != attestation.get("overall_status"):
                errors.append(f"{prefix}_historical_overall_status_mismatch")
            if gate_report.get("failed_gate_ids") != attestation.get("failed_gate_ids"):
                errors.append(f"{prefix}_historical_failed_gate_ids_mismatch")
            if gate_statuses != attestation_statuses:
                errors.append(f"{prefix}_historical_gate_statuses_mismatch")
        else:
            if gate_report.get("availability") != "unavailable_not_recomputed":
                errors.append(f"{prefix}_unavailable_gate_report_mismatch")
            if gate_report.get("attestation_id") is not None:
                errors.append(f"{prefix}_unavailable_gate_attestation_id_must_be_null")
            if gate_report.get("overall_status") is not None:
                errors.append(f"{prefix}_unavailable_gate_overall_status_must_be_null")
            expected_not_evaluated = {gate_id: NOT_EVALUATED_QUARANTINED for gate_id in GATE_IDS}
            if gate_statuses != expected_not_evaluated:
                errors.append(f"{prefix}_missing_gate_must_remain_not_evaluated")
            if gate_report.get("failed_gate_ids") != []:
                errors.append(f"{prefix}_unavailable_gate_must_not_fail")
        audit_row = audit_rows_by_subject.get(subject)
        if audit_row is not None:
            try:
                expected_frame = _observer_frame(audit_row)
            except ValueError:
                errors.append(f"{prefix}_invalid_live_observer_frame")
                live_audit_validated = False
            else:
                if frame != expected_frame:
                    errors.append(f"{prefix}_observer_frame_mismatch")
                    live_audit_validated = False
            if row.get("manifest_id_collision") is not (audit_row.get("manifest_id_collision") is True):
                errors.append(f"{prefix}_live_manifest_collision_mismatch")
                live_audit_validated = False
            expected_gaps = sorted(
                str(field)
                for field in audit_row.get("invalid_confirmatory_provenance", [])
                if isinstance(field, str)
            )
            if row.get("missing_or_invalid_confirmatory_provenance") != expected_gaps:
                errors.append(f"{prefix}_live_provenance_gaps_mismatch")
                live_audit_validated = False

    gate_report_validated = False
    if historical_gate_report is not None:
        gate_report_error_count = len(errors)
        try:
            live_statuses = _gate_statuses(historical_gate_report)
        except ValueError:
            errors.append("invalid_live_historical_gate_report")
        else:
            actual_sha256 = historical_gate_report_sha256
            if not isinstance(actual_sha256, str) or not SHA256_PATTERN.fullmatch(actual_sha256):
                errors.append("invalid_live_historical_gate_report_sha256")
            elif actual_sha256 != attestation.get("sha256"):
                errors.append("historical_gate_report_sha256_mismatch")
            expected_fields = {
                "schema_version": historical_gate_report.get("schema_version"),
                "gate_report_id": historical_gate_report.get("gate_report_id"),
                "benchmark_id": historical_gate_report.get("benchmark_id"),
                "evidence_class": historical_gate_report.get("evidence_class"),
                "claim_classification": historical_gate_report.get("claim_classification"),
                "overall_status": historical_gate_report.get("overall_status"),
                "human_review_required": historical_gate_report.get("human_review_required"),
            }
            for field, expected in expected_fields.items():
                if attestation.get(field) != expected:
                    errors.append(f"historical_gate_report_{field}_mismatch")
            if live_statuses != attestation_statuses:
                errors.append("historical_gate_report_results_mismatch")
            gate_report_validated = len(errors) == gate_report_error_count
    elif require_live_sources:
        errors.append("historical_gate_report_required")

    expected_summary = {
        "payload_count": len(entries),
        "quarantined_exploratory_only_count": sum(
            row.get("disposition_status") == "quarantined_exploratory_only" for row in valid_rows
        ),
        "admitted_for_retrospective_gating_count": sum(
            row.get("disposition_status") == "admitted_for_retrospective_gating" for row in valid_rows
        ),
        "manifest_collision_payload_count": sum(row.get("manifest_id_collision") is True for row in valid_rows),
        "available_gate_report_count": sum(
            isinstance(row.get("gate_report"), dict)
            and row["gate_report"].get("availability") == "historical_claim_blocking_reference"
            for row in valid_rows
        ),
        "historical_failed_gate_report_count": sum(
            isinstance(row.get("gate_report"), dict)
            and row["gate_report"].get("availability") == "historical_claim_blocking_reference"
            and row["gate_report"].get("overall_status") == "FAIL"
            for row in valid_rows
        ),
        "excluded_from_aggregate_count": sum(row.get("aggregate_conclusion_included") is False for row in valid_rows),
        "unresolved_count": len(set(entries_by_subject) - set(subjects)),
        "ready_for_bulk_gating": False,
        "family_conclusion_authorized": False,
        "stage1_retrospective_closure_satisfied": bool(valid_rows)
        and len(valid_rows) == len(entries)
        and all(row.get("disposition_status") == "quarantined_exploratory_only" for row in valid_rows)
        and all(row.get("aggregate_conclusion_included") is False for row in valid_rows),
    }
    summary = matrix.get("summary") if isinstance(matrix.get("summary"), dict) else {}
    _validate_exact_keys(summary, FAMILY_MATRIX_SUMMARY_KEYS, prefix="summary", errors=errors)
    if summary != expected_summary:
        errors.append("family_disposition_summary_mismatch")
    if require_live_sources and (audit is None or historical_gate_report is None):
        errors.append("live_sources_not_fully_validated")
    return {
        "schema_version": RETROSPECTIVE_FAMILY_MATRIX_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "STAGE1_RETROSPECTIVE_FAMILY_DISPOSITION_VALIDATION",
        "claim_classification": "family_disposition_validation_not_benchmark_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "payload_count": len(entries),
        "quarantined_exploratory_only_count": expected_summary["quarantined_exploratory_only_count"],
        "manifest_collision_payload_count": expected_summary["manifest_collision_payload_count"],
        "historical_failed_gate_report_count": expected_summary["historical_failed_gate_report_count"],
        "excluded_from_aggregate_count": expected_summary["excluded_from_aggregate_count"],
        "stage1_retrospective_closure_satisfied": expected_summary["stage1_retrospective_closure_satisfied"]
        and not errors,
        "live_audit_validated": live_audit_validated,
        "historical_gate_report_validated": gate_report_validated,
        "raw_payloads_inspected": False,
        "prohibited_matrix_keys_present": prohibited_keys,
    }


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate an exact-coverage local-lab lineage disposition registry and optional Stage 1 matrix."
    )
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--disposition", type=Path, required=True)
    parser.add_argument("--family-matrix", type=Path)
    parser.add_argument("--historical-gate-report", type=Path)
    args = parser.parse_args(argv)
    if args.historical_gate_report is not None and args.family_matrix is None:
        parser.error("--historical-gate-report requires --family-matrix")
    audit = load_json_object(args.audit)
    disposition = load_json_object(args.disposition)
    if args.family_matrix is None:
        report = validate_lineage_disposition(audit, disposition)
    else:
        historical_gate_report = (
            load_json_object(args.historical_gate_report) if args.historical_gate_report is not None else None
        )
        historical_gate_report_sha256 = (
            _file_sha256(args.historical_gate_report) if args.historical_gate_report is not None else None
        )
        report = validate_retrospective_family_disposition_matrix(
            disposition,
            load_json_object(args.family_matrix),
            audit=audit,
            historical_gate_report=historical_gate_report,
            historical_gate_report_sha256=historical_gate_report_sha256,
            require_live_sources=True,
        )
    emit_validation_result(report)


if __name__ == "__main__":
    validate_main()
