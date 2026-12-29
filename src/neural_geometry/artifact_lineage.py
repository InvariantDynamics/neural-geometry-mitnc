from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result


LINEAGE_CONTRACT_SCHEMA_VERSION = "sno.artifact_lineage.v1"
LINEAGE_VALIDATION_SCHEMA_VERSION = "sno.artifact_lineage_validation.v1"
LINEAGE_AUDIT_SCHEMA_VERSION = "sno.local_lab_lineage_audit.v1"
LINEAGE_AUDIT_VALIDATION_SCHEMA_VERSION = "sno.local_lab_lineage_audit_validation.v1"
LINEAGE_EVIDENCE_CLASS = "ARTIFACT_LINEAGE_CONTRACT"
LINEAGE_CLAIM_CLASSIFICATION = "artifact_lineage_contract_not_benchmark_evidence"
REQUIRED_IDENTITY_FIELDS = (
    "benchmark_id",
    "protocol_version",
    "model_key",
    "model_revision",
    "frame_policy",
    "run_id",
)
REQUIRED_CONFIRMATORY_PROVENANCE_FIELDS = (
    "origin_git_commit",
    "worktree_dirty",
    "uv_lock_sha256",
    "runtime_versions",
    "hardware",
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
GIT_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


def _safe_identifier(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return normalized or "unknown"


def build_lineage_contract(
    *,
    benchmark_id: str,
    protocol_version: str,
    model_key: str,
    model_revision: str,
    frame_policy: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    identity = {
        "benchmark_id": benchmark_id,
        "protocol_version": protocol_version,
        "model_key": model_key,
        "model_revision": model_revision,
        "frame_policy": frame_policy,
        "run_id": run_id,
    }
    digest = canonical_json_sha256(identity)
    return {
        "schema_version": LINEAGE_CONTRACT_SCHEMA_VERSION,
        "evidence_class": LINEAGE_EVIDENCE_CLASS,
        "claim_classification": LINEAGE_CLAIM_CLASSIFICATION,
        "lineage_id": f"lineage_{_safe_identifier(model_key)}_{digest[:20]}",
        "identity_sha256": digest,
        "identity": identity,
        "raw_payloads_inspected": False,
        "limitations": [
            "lineage identity only; not benchmark or SNO evidence",
            "does not validate artifact content, topology recovery, behavior alignment, or steering",
        ],
    }


def validate_lineage_contract(payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != LINEAGE_CONTRACT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if payload.get("evidence_class") != LINEAGE_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if payload.get("claim_classification") != LINEAGE_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    identity = payload.get("identity")
    if not isinstance(identity, dict):
        identity = {}
        errors.append("missing_identity")
    for field in REQUIRED_IDENTITY_FIELDS:
        value = identity.get(field)
        if field == "frame_policy":
            if not isinstance(value, dict) or not value:
                errors.append("invalid_identity_frame_policy")
        elif not isinstance(value, str) or not value:
            errors.append(f"invalid_identity_{field}")
    if identity:
        expected_digest = canonical_json_sha256(identity)
        if payload.get("identity_sha256") != expected_digest:
            errors.append("identity_sha256_mismatch")
        expected_id = f"lineage_{_safe_identifier(str(identity.get('model_key', 'unknown')))}_{expected_digest[:20]}"
        if payload.get("lineage_id") != expected_id:
            errors.append("lineage_id_mismatch")
    if payload.get("raw_payloads_inspected") is not False:
        errors.append("raw_payloads_inspected_must_be_false")
    return {
        "schema_version": LINEAGE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "ARTIFACT_LINEAGE_CONTRACT_VALIDATION",
        "claim_classification": "artifact_lineage_validation_not_benchmark_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "lineage_id": payload.get("lineage_id"),
    }


def _artifact_hashes(summary: dict[str, Any]) -> dict[str, str]:
    artifacts = summary.get("artifacts")
    if not isinstance(artifacts, dict):
        return {}
    return {
        str(kind): str(item.get("sha256"))
        for kind, item in artifacts.items()
        if isinstance(item, dict) and isinstance(item.get("sha256"), str)
    }


def _plan_for_summary(summary_path: Path, summary: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    declared = summary.get("plan_path")
    candidates = []
    if isinstance(declared, str) and declared:
        candidates.append(Path(declared).expanduser())
    candidates.append(summary_path.parent / "cyclic_benchmark_execution_plan.json")
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve(), load_json_object(candidate)
    return candidates[-1].resolve(), {}


def _invalid_confirmatory_provenance(summary: dict[str, Any]) -> list[str]:
    invalid: list[str] = []
    if not GIT_COMMIT_PATTERN.fullmatch(str(summary.get("origin_git_commit") or "")):
        invalid.append("origin_git_commit")
    if not isinstance(summary.get("worktree_dirty"), bool):
        invalid.append("worktree_dirty")
    if not SHA256_PATTERN.fullmatch(str(summary.get("uv_lock_sha256") or "")):
        invalid.append("uv_lock_sha256")
    for field in ("runtime_versions", "hardware"):
        if not isinstance(summary.get(field), dict) or not summary[field]:
            invalid.append(field)
    return invalid


def audit_local_lab_lineage(scan_root: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(scan_root.expanduser().resolve().rglob("payload_run_summary.json")):
        summary = load_json_object(summary_path)
        plan_path, plan = _plan_for_summary(summary_path, summary)
        model_ref = plan.get("model_ref") if isinstance(plan.get("model_ref"), dict) else {}
        frame_policy = plan.get("frame_policy") if isinstance(plan.get("frame_policy"), dict) else {}
        identity_values = {
            "benchmark_id": str(summary.get("benchmark_id") or plan.get("benchmark_id") or ""),
            "protocol_version": str(plan.get("schema_version") or ""),
            "model_key": str(model_ref.get("model_key") or ""),
            "model_revision": str(model_ref.get("model_revision") or ""),
            "frame_policy": frame_policy,
            "run_id": str(summary.get("run_id") or ""),
        }
        lineage = build_lineage_contract(**identity_values)
        lineage_validation = validate_lineage_contract(lineage)
        artifact_hashes = _artifact_hashes(summary)
        artifact_set_sha256 = canonical_json_sha256({"artifact_hashes": dict(sorted(artifact_hashes.items()))})
        invalid_artifact_hashes = sorted(kind for kind, digest in artifact_hashes.items() if not SHA256_PATTERN.fullmatch(digest))
        missing_artifact_hashes = sorted({"activation", "behavior", "metric_bundle"} - set(artifact_hashes))
        missing_provenance = [field for field in REQUIRED_CONFIRMATORY_PROVENANCE_FIELDS if field not in summary]
        invalid_provenance = _invalid_confirmatory_provenance(summary)
        disposition_subject_sha256 = canonical_json_sha256(
            {
                "lineage_id": lineage["lineage_id"],
                "identity_sha256": lineage["identity_sha256"],
                "artifact_set_sha256": artifact_set_sha256,
                "run_manifest_id": str(summary.get("run_manifest_id") or plan.get("run_manifest_id") or ""),
            }
        )
        rows.append(
            {
                "summary_path": str(summary_path),
                "plan_path": str(plan_path),
                "benchmark_id": identity_values["benchmark_id"],
                "model_key": identity_values["model_key"],
                "model_revision": identity_values["model_revision"],
                "run_id": identity_values["run_id"],
                "run_manifest_id": str(summary.get("run_manifest_id") or plan.get("run_manifest_id") or ""),
                "lineage_id": lineage["lineage_id"],
                "identity": lineage["identity"],
                "identity_sha256": lineage["identity_sha256"],
                "identity_contract_valid": lineage_validation["valid"],
                "lineage_contract_valid": lineage_validation["valid"],
                "artifact_hashes": dict(sorted(artifact_hashes.items())),
                "artifact_set_sha256": artifact_set_sha256,
                "disposition_subject_sha256": disposition_subject_sha256,
                "artifact_hash_count": len(artifact_hashes),
                "invalid_artifact_hashes": invalid_artifact_hashes,
                "missing_artifact_hashes": missing_artifact_hashes,
                "missing_confirmatory_provenance": missing_provenance,
                "invalid_confirmatory_provenance": invalid_provenance,
                "manifest_id_collision": False,
                "classification": "pending_collision_analysis",
            }
        )

    manifest_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        manifest_groups[str(row["run_manifest_id"])].append(row)
    collision_groups: list[dict[str, Any]] = []
    for manifest_id, group in sorted(manifest_groups.items()):
        model_keys = sorted({str(row["model_key"]) for row in group})
        if manifest_id and len(model_keys) > 1:
            collision_groups.append(
                {
                    "run_manifest_id": manifest_id,
                    "model_keys": model_keys,
                    "run_ids": sorted(str(row["run_id"]) for row in group),
                }
            )
            for row in group:
                row["manifest_id_collision"] = True

    for row in rows:
        if (
            not row["lineage_contract_valid"]
            or not row["run_manifest_id"]
            or row["invalid_artifact_hashes"]
            or row["missing_artifact_hashes"]
        ):
            row["classification"] = "invalid_metadata_requires_repair"
        elif row["invalid_confirmatory_provenance"] or row["manifest_id_collision"]:
            row["classification"] = "legacy_exploratory_requires_provenance_review"
        else:
            row["classification"] = "eligible_for_retrospective_gating"

    classification_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        classification_counts[str(row["classification"])] += 1
    ready_count = classification_counts.get("eligible_for_retrospective_gating", 0)
    return {
        "schema_version": LINEAGE_AUDIT_SCHEMA_VERSION,
        "evidence_class": "LOCAL_LAB_LINEAGE_AUDIT",
        "claim_classification": "lineage_audit_not_benchmark_evidence",
        "scan_root": str(scan_root.expanduser().resolve()),
        "raw_payloads_inspected": False,
        "summary": {
            "payload_count": len(rows),
            "lineage_id_count": len({str(row["lineage_id"]) for row in rows}),
            "manifest_collision_group_count": len(collision_groups),
            "eligible_for_retrospective_gating_count": ready_count,
            "classification_counts": dict(sorted(classification_counts.items())),
            "ready_for_bulk_gating": bool(rows) and ready_count == len(rows) and not collision_groups,
        },
        "manifest_collision_groups": collision_groups,
        "payloads": rows,
        "limitations": [
            "metadata-only lineage audit; raw activations, prompts, logits, behavior rows, tensors, and model outputs were not inspected",
            "artifact hashes are checked for presence and shape only; payload bytes are not rehashed",
            "legacy runs with missing code, lockfile, runtime, or hardware provenance remain exploratory",
            "audit validity means the report is internally consistent, not that payloads are eligible for scientific claims",
        ],
    }


def _expected_collision_groups(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    manifest_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        manifest_groups[str(row.get("run_manifest_id") or "")].append(row)
    groups: list[dict[str, Any]] = []
    for manifest_id, group in sorted(manifest_groups.items()):
        model_keys = sorted({str(row.get("model_key") or "") for row in group})
        if manifest_id and len(model_keys) > 1:
            groups.append(
                {
                    "run_manifest_id": manifest_id,
                    "model_keys": model_keys,
                    "run_ids": sorted(str(row.get("run_id") or "") for row in group),
                }
            )
    return groups


def _expected_audit_classification(row: dict[str, Any], *, collision_manifest_ids: set[str]) -> str:
    if (
        row.get("identity_contract_valid") is not True
        or not row.get("run_manifest_id")
        or row.get("invalid_artifact_hashes")
        or row.get("missing_artifact_hashes")
    ):
        return "invalid_metadata_requires_repair"
    if row.get("invalid_confirmatory_provenance") or str(row.get("run_manifest_id")) in collision_manifest_ids:
        return "legacy_exploratory_requires_provenance_review"
    return "eligible_for_retrospective_gating"


def validate_lineage_audit(payload: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if payload.get("schema_version") != LINEAGE_AUDIT_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if payload.get("evidence_class") != "LOCAL_LAB_LINEAGE_AUDIT":
        errors.append("invalid_evidence_class")
    if payload.get("claim_classification") != "lineage_audit_not_benchmark_evidence":
        errors.append("invalid_claim_classification")
    if payload.get("raw_payloads_inspected") is not False:
        errors.append("raw_payloads_inspected_must_be_false")
    raw_rows = payload.get("payloads")
    if not isinstance(raw_rows, list):
        raw_rows = []
        errors.append("invalid_payload_rows")
    rows: list[dict[str, Any]] = []
    for index, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            errors.append(f"payload_{index}_not_object")
            continue
        rows.append(row)
        prefix = str(row.get("lineage_id") or f"payload_{index}")
        identity = row.get("identity") if isinstance(row.get("identity"), dict) else {}
        lineage = {
            "schema_version": LINEAGE_CONTRACT_SCHEMA_VERSION,
            "evidence_class": LINEAGE_EVIDENCE_CLASS,
            "claim_classification": LINEAGE_CLAIM_CLASSIFICATION,
            "lineage_id": row.get("lineage_id"),
            "identity_sha256": row.get("identity_sha256"),
            "identity": identity,
            "raw_payloads_inspected": False,
        }
        identity_validation = validate_lineage_contract(lineage)
        if row.get("identity_contract_valid") is not identity_validation["valid"]:
            errors.append(f"{prefix}_identity_contract_valid_mismatch")
        if row.get("lineage_contract_valid") is not row.get("identity_contract_valid"):
            errors.append(f"{prefix}_legacy_lineage_valid_alias_mismatch")
        for field in ("benchmark_id", "model_key", "model_revision", "run_id"):
            if row.get(field) != identity.get(field):
                errors.append(f"{prefix}_{field}_identity_mismatch")
        artifact_hashes = row.get("artifact_hashes") if isinstance(row.get("artifact_hashes"), dict) else {}
        normalized_hashes = {str(kind): str(digest) for kind, digest in artifact_hashes.items()}
        invalid_hashes = sorted(kind for kind, digest in normalized_hashes.items() if not SHA256_PATTERN.fullmatch(digest))
        missing_hashes = sorted({"activation", "behavior", "metric_bundle"} - set(normalized_hashes))
        if row.get("artifact_hash_count") != len(normalized_hashes):
            errors.append(f"{prefix}_artifact_hash_count_mismatch")
        if row.get("invalid_artifact_hashes") != invalid_hashes:
            errors.append(f"{prefix}_invalid_artifact_hashes_mismatch")
        if row.get("missing_artifact_hashes") != missing_hashes:
            errors.append(f"{prefix}_missing_artifact_hashes_mismatch")
        expected_artifact_set_sha256 = canonical_json_sha256(
            {"artifact_hashes": dict(sorted(normalized_hashes.items()))}
        )
        if row.get("artifact_set_sha256") != expected_artifact_set_sha256:
            errors.append(f"{prefix}_artifact_set_sha256_mismatch")
        expected_subject = canonical_json_sha256(
            {
                "lineage_id": row.get("lineage_id"),
                "identity_sha256": row.get("identity_sha256"),
                "artifact_set_sha256": expected_artifact_set_sha256,
                "run_manifest_id": str(row.get("run_manifest_id") or ""),
            }
        )
        if row.get("disposition_subject_sha256") != expected_subject:
            errors.append(f"{prefix}_disposition_subject_sha256_mismatch")
        invalid_provenance = row.get("invalid_confirmatory_provenance")
        missing_provenance = row.get("missing_confirmatory_provenance")
        if (
            not isinstance(invalid_provenance, list)
            or not set(invalid_provenance) <= set(REQUIRED_CONFIRMATORY_PROVENANCE_FIELDS)
        ):
            errors.append(f"{prefix}_invalid_confirmatory_provenance_fields")
        if (
            not isinstance(missing_provenance, list)
            or not set(missing_provenance) <= set(REQUIRED_CONFIRMATORY_PROVENANCE_FIELDS)
        ):
            errors.append(f"{prefix}_invalid_missing_provenance_fields")

    expected_collision_groups = _expected_collision_groups(rows)
    collision_manifest_ids = {str(group["run_manifest_id"]) for group in expected_collision_groups}
    collision_groups = payload.get("manifest_collision_groups")
    if not isinstance(collision_groups, list):
        collision_groups = []
        errors.append("invalid_manifest_collision_groups")
    if collision_groups != expected_collision_groups:
        errors.append("manifest_collision_groups_mismatch")
    classification_counts: dict[str, int] = defaultdict(int)
    for row in rows:
        prefix = str(row.get("lineage_id") or "payload")
        expected_collision = str(row.get("run_manifest_id") or "") in collision_manifest_ids
        if row.get("manifest_id_collision") is not expected_collision:
            errors.append(f"{prefix}_manifest_collision_flag_mismatch")
        expected_classification = _expected_audit_classification(row, collision_manifest_ids=collision_manifest_ids)
        if row.get("classification") != expected_classification:
            errors.append(f"{prefix}_classification_mismatch")
        classification_counts[expected_classification] += 1

    lineage_ids = [row.get("lineage_id") for row in rows]
    valid_lineage_ids = [lineage_id for lineage_id in lineage_ids if isinstance(lineage_id, str) and lineage_id]
    if len(valid_lineage_ids) != len(lineage_ids):
        errors.append("invalid_lineage_ids")
    if len(valid_lineage_ids) != len(set(valid_lineage_ids)):
        errors.append("duplicate_lineage_ids")
    eligible_count = classification_counts.get("eligible_for_retrospective_gating", 0)
    expected_summary = {
        "payload_count": len(rows),
        "lineage_id_count": len(set(valid_lineage_ids)),
        "manifest_collision_group_count": len(expected_collision_groups),
        "eligible_for_retrospective_gating_count": eligible_count,
        "classification_counts": dict(sorted(classification_counts.items())),
        "ready_for_bulk_gating": bool(rows) and eligible_count == len(rows) and not expected_collision_groups,
    }
    summary = payload.get("summary") if isinstance(payload.get("summary"), dict) else {}
    if summary != expected_summary:
        errors.append("audit_summary_mismatch")
    return {
        "schema_version": LINEAGE_AUDIT_VALIDATION_SCHEMA_VERSION,
        "evidence_class": "LOCAL_LAB_LINEAGE_AUDIT_VALIDATION",
        "claim_classification": "lineage_audit_validation_not_benchmark_evidence",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "payload_count": len(rows),
        "lineage_id_count": len(set(valid_lineage_ids)),
        "manifest_collision_group_count": len(expected_collision_groups),
        "eligible_for_retrospective_gating_count": eligible_count,
        "ready_for_bulk_gating": expected_summary["ready_for_bulk_gating"],
    }


def audit_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit local payload lineage without reading or rewriting raw artifacts.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--scan-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    assert_path_outside_repo(args.output, args.repo_root)
    audit = audit_local_lab_lineage(args.scan_root)
    write_json_object(args.output, audit)
    emit_validation_result(validate_lineage_audit(audit))


def validate_lineage_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a versioned artifact lineage contract.")
    parser.add_argument("--lineage", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_lineage_contract(load_json_object(args.lineage)))


def validate_audit_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only local lab lineage audit.")
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args(argv)
    emit_validation_result(validate_lineage_audit(load_json_object(args.audit)))


if __name__ == "__main__":
    audit_main()
