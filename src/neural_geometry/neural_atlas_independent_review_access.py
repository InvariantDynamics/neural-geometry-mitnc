from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    load_json_object,
    write_json_object,
)
from neural_geometry.neural_atlas_independent_accessibility_handoff import (
    CONTRACT_PATH as HANDOFF_CONTRACT_PATH,
    load_independent_accessibility_handoff_package,
)

CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_independent_review_access_v1.json"
)
CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_independent_review_access_contract.v1"
ASSIGNMENT_SCHEMA_VERSION = "sno.neural_atlas_independent_review_assignment.v1"
REPORT_SCHEMA_VERSION = "sno.neural_atlas_independent_review_access_preflight.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_independent_review_access_preflight_validation.v1"
)
EVIDENCE_CLASS = "NEURAL_ATLAS_INDEPENDENT_REVIEW_ACCESS_PREFLIGHT"
CLAIM_CLASSIFICATION = (
    "reviewer_assignment_and_bounded_access_preflight_not_access_grant_"
    "accessibility_release_production_or_scientific_evidence"
)
CREATED_AT = "2026-09-01T00:00:00Z"
PACKAGE_FILE_SET = (
    "independent_review_handoff.json",
    "reviewer_assignment.json",
    "bounded_access_preflight.json",
    "operator_runbook.md",
    "validation.json",
)
REQUIRED_INDEPENDENCE_PRECHECKS = (
    "reviewer_did_not_author_the_neural_atlas_bundle",
    "reviewer_did_not_implement_the_hosted_release_package",
    "reviewer_conflicts_disclosed",
)
REQUIRED_ACCESS_ACKNOWLEDGEMENTS = (
    "least_privilege_exact_preview_scope",
    "credential_nonsharing",
    "automatic_or_manual_revocation_at_expiry",
    "no_production_access",
)
REQUIRED_HTTP_METHODS = ("GET", "HEAD")


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _json_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _parse_utc_timestamp(value: Any, field: str, errors: list[str]) -> datetime | None:
    if not isinstance(value, str) or not value.endswith("Z"):
        errors.append(f"{field}_invalid")
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        errors.append(f"{field}_invalid")
        return None
    if parsed.tzinfo != timezone.utc:
        errors.append(f"{field}_invalid")
        return None
    return parsed


def validate_access_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        errors.append("contract_schema_version_mismatch")
    if contract.get("assignment_schema_version") != ASSIGNMENT_SCHEMA_VERSION:
        errors.append("assignment_schema_version_mismatch")
    if contract.get("report_schema_version") != REPORT_SCHEMA_VERSION:
        errors.append("report_schema_version_mismatch")
    if contract.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("evidence_class_mismatch")
    if contract.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("claim_classification_mismatch")
    if contract.get("handoff_contract_ref") != HANDOFF_CONTRACT_PATH.as_posix():
        errors.append("handoff_contract_ref_mismatch")
    if tuple(contract.get("package_file_set", [])) != PACKAGE_FILE_SET:
        errors.append("package_file_set_mismatch")
    if contract.get("max_access_duration_hours") != 72:
        errors.append("max_access_duration_mismatch")
    if tuple(contract.get("required_http_methods", [])) != REQUIRED_HTTP_METHODS:
        errors.append("required_http_methods_mismatch")
    if (
        tuple(contract.get("required_independence_prechecks", []))
        != REQUIRED_INDEPENDENCE_PRECHECKS
    ):
        errors.append("independence_prechecks_mismatch")
    if (
        tuple(contract.get("required_access_acknowledgements", []))
        != REQUIRED_ACCESS_ACKNOWLEDGEMENTS
    ):
        errors.append("access_acknowledgements_mismatch")
    if (
        contract.get("wildcard_scope_allowed") is not False
        or contract.get("production_access_allowed") is not False
        or contract.get("review_access_granted") is not False
        or contract.get("production_promotion_authorized") is not False
        or contract.get("release_authorized") is not False
        or contract.get("scientific_claim_ready") is not False
        or contract.get("authority_state") != "VIEW_ONLY"
    ):
        errors.append("access_authority_boundary_drift")
    return {"valid": not errors, "errors": sorted(errors)}


def build_assignment_template(
    *, handoff: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    if not validate_access_contract(contract)["valid"]:
        raise ValueError("invalid independent review access contract")
    return {
        "schema_version": ASSIGNMENT_SCHEMA_VERSION,
        "status": "NOT_ASSIGNED",
        "handoff_report_id": handoff["report_id"],
        "handoff_sha256": _json_sha256(handoff),
        "bundle_id": handoff["bundle_id"],
        "project_id": handoff["project_id"],
        "deployment_id": handoff["deployment_id"],
        "preview_url": handoff["preview_url"],
        "protection_method": handoff["protection_method"],
        "route_ids": [row["route_id"] for row in handoff["routes"]],
        "allowed_http_methods": list(REQUIRED_HTTP_METHODS),
        "reviewer_id": None,
        "reviewer_organization": None,
        "reviewer_access_principal": None,
        "assigned_by": None,
        "authorized_by": None,
        "assigned_at": None,
        "access_starts_at": None,
        "access_expires_at": None,
        "independence_prechecks": {
            key: False for key in REQUIRED_INDEPENDENCE_PRECHECKS
        },
        "access_acknowledgements": {
            key: False for key in REQUIRED_ACCESS_ACKNOWLEDGEMENTS
        },
        "access_provisioned": False,
        "review_access_granted": False,
        "production_access_allowed": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def validate_assignment(
    *, assignment: dict[str, Any], handoff: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    expected = build_assignment_template(handoff=handoff, contract=contract)
    if set(assignment) != set(expected):
        errors.append("assignment_field_set_mismatch")
    for field in (
        "schema_version",
        "handoff_report_id",
        "handoff_sha256",
        "bundle_id",
        "project_id",
        "deployment_id",
        "preview_url",
        "protection_method",
        "route_ids",
        "allowed_http_methods",
        "access_provisioned",
        "review_access_granted",
        "production_access_allowed",
        "release_authorized",
        "scientific_claim_ready",
    ):
        if assignment.get(field) != expected[field]:
            errors.append(f"{field}_mismatch")
    status = assignment.get("status")
    if status == "NOT_ASSIGNED":
        if assignment != expected:
            errors.append("not_assigned_template_drift")
        return {
            "valid": not errors,
            "errors": sorted(set(errors)),
            "complete": False,
            "ready_for_provisioning": False,
        }
    if status != "ASSIGNED":
        errors.append("assignment_status_invalid")
    identity_fields = (
        "reviewer_id",
        "reviewer_organization",
        "reviewer_access_principal",
        "assigned_by",
        "authorized_by",
    )
    for field in identity_fields:
        value = assignment.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f"{field}_missing")
    reviewer_id = assignment.get("reviewer_id")
    reviewer_principal = assignment.get("reviewer_access_principal")
    assigned_by = assignment.get("assigned_by")
    authorized_by = assignment.get("authorized_by")
    if reviewer_id is not None and (
        reviewer_id == assigned_by or reviewer_id == authorized_by
    ):
        errors.append("reviewer_self_assignment_or_authorization")
    if reviewer_principal is not None and (
        reviewer_principal == assigned_by or reviewer_principal == authorized_by
    ):
        errors.append("reviewer_principal_self_assignment_or_authorization")
    independence_prechecks = assignment.get("independence_prechecks")
    if not isinstance(independence_prechecks, dict):
        errors.append("independence_prechecks_invalid")
        independence_prechecks = {}
    for key in REQUIRED_INDEPENDENCE_PRECHECKS:
        if independence_prechecks.get(key) is not True:
            errors.append(f"independence_precheck_missing:{key}")
    if set(independence_prechecks) != set(REQUIRED_INDEPENDENCE_PRECHECKS):
        errors.append("independence_precheck_field_set_mismatch")
    access_acknowledgements = assignment.get("access_acknowledgements")
    if not isinstance(access_acknowledgements, dict):
        errors.append("access_acknowledgements_invalid")
        access_acknowledgements = {}
    for key in REQUIRED_ACCESS_ACKNOWLEDGEMENTS:
        if access_acknowledgements.get(key) is not True:
            errors.append(f"access_acknowledgement_missing:{key}")
    if set(access_acknowledgements) != set(REQUIRED_ACCESS_ACKNOWLEDGEMENTS):
        errors.append("access_acknowledgement_field_set_mismatch")
    assigned_at = _parse_utc_timestamp(
        assignment.get("assigned_at"), "assigned_at", errors
    )
    starts_at = _parse_utc_timestamp(
        assignment.get("access_starts_at"), "access_starts_at", errors
    )
    expires_at = _parse_utc_timestamp(
        assignment.get("access_expires_at"), "access_expires_at", errors
    )
    if assigned_at and starts_at and starts_at < assigned_at:
        errors.append("access_starts_before_assignment")
    if starts_at and expires_at:
        duration_hours = (expires_at - starts_at).total_seconds() / 3600
        if duration_hours <= 0:
            errors.append("access_window_not_positive")
        elif duration_hours > contract["max_access_duration_hours"]:
            errors.append("access_window_exceeds_contract")
    return {
        "valid": not errors,
        "errors": sorted(set(errors)),
        "complete": True,
        "ready_for_provisioning": not errors,
    }


def build_access_preflight(
    *, assignment: dict[str, Any], handoff: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    validation = validate_assignment(
        assignment=assignment, handoff=handoff, contract=contract
    )
    if validation["valid"] is not True:
        raise ValueError("invalid independent reviewer assignment")
    ready = validation["ready_for_provisioning"] is True
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_id": "neural_atlas_independent_review_access_preflight_v1",
        "created_at": CREATED_AT,
        "contract_ref": CONTRACT_PATH.as_posix(),
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "handoff_report_id": handoff["report_id"],
        "handoff_sha256": _json_sha256(handoff),
        "assignment_sha256": _json_sha256(assignment),
        "assignment_status": assignment["status"],
        "assignment_validation": validation,
        "reviewer_id": assignment["reviewer_id"],
        "reviewer_organization": assignment["reviewer_organization"],
        "project_id": handoff["project_id"],
        "deployment_id": handoff["deployment_id"],
        "preview_url": handoff["preview_url"],
        "route_ids": assignment["route_ids"],
        "allowed_http_methods": assignment["allowed_http_methods"],
        "access_starts_at": assignment["access_starts_at"],
        "access_expires_at": assignment["access_expires_at"],
        "status": (
            "READY_FOR_BOUNDED_ACCESS_PROVISIONING"
            if ready
            else "AWAITING_REVIEWER_ASSIGNMENT"
        ),
        "access_provisioned": False,
        "review_access_granted": False,
        "review_complete": False,
        "accepted": False,
        "production_access_allowed": False,
        "production_promotion_authorized": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "next_required_slice": (
            "provision_exact_time_bounded_preview_access_and_capture_receipt"
            if ready
            else "record_named_independent_reviewer_and_access_authorizer"
        ),
        "limitations": [
            "This package validates assignment and access scope but does not provision access.",
            "The named reviewer must still attest independently in the completed review receipt.",
            "Only the exact protected preview, deployment, routes, methods, "
            "and time window are in scope.",
            "Production access, release authority, and scientific authority remain false.",
        ],
    }


def render_operator_runbook(report: dict[str, Any]) -> str:
    routes = "\n".join(f"- `{route_id}`" for route_id in report["route_ids"])
    return f"""# Neural Atlas independent-review access preflight

Status: `{report['status']}` · access provisioned: `false`

Target: `{report['preview_url']}`

Deployment: `{report['deployment_id']}`

## Authorized scope

- Methods: `{', '.join(report['allowed_http_methods'])}`
- Starts: `{report['access_starts_at']}`
- Expires: `{report['access_expires_at']}`
- Production access: `false`

Bound routes:

{routes}

## Operator boundary

This package is an immutable preflight, not an access grant. An explicitly
authorized operator must provision the named principal only to the exact
protected preview and capture a separate provider receipt with grant and expiry
identities. Revoke access at or before expiry. Do not add a production role,
wildcard deployment scope, shared credential, or broader project membership.

The reviewer must still complete the frozen independent accessibility workbook.
This package grants no accessibility, release, production, or scientific claim.
"""


def _validation_receipt(
    *,
    handoff: dict[str, Any],
    assignment: dict[str, Any],
    report: dict[str, Any],
    runbook: str,
    contract: dict[str, Any],
) -> dict[str, Any]:
    expected = build_access_preflight(
        assignment=assignment, handoff=handoff, contract=contract
    )
    valid = (
        report == expected
        and runbook == render_operator_runbook(report)
        and report["access_provisioned"] is False
        and report["review_access_granted"] is False
        and report["release_authorized"] is False
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "content_sha256": {
            "independent_review_handoff.json": _json_sha256(handoff),
            "reviewer_assignment.json": _json_sha256(assignment),
            "bounded_access_preflight.json": _json_sha256(report),
            "operator_runbook.md": _text_sha256(runbook),
        },
        "valid": valid,
        "access_provisioned": False,
        "review_access_granted": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def write_access_preflight_package(
    *,
    repo_root: Path,
    bundle_dir: Path,
    handoff_dir: Path,
    output_dir: Path,
    assignment_path: Path | None = None,
) -> dict[str, Any]:
    for path in (bundle_dir, handoff_dir, output_dir):
        assert_path_outside_repo(path, repo_root)
    if assignment_path is not None:
        assert_path_outside_repo(assignment_path, repo_root)
    if output_dir.exists() and (
        not output_dir.is_dir() or any(output_dir.iterdir())
    ):
        raise ValueError("access preflight output must be absent or empty")
    handoff = load_independent_accessibility_handoff_package(
        repo_root=repo_root, bundle_dir=bundle_dir, package_dir=handoff_dir
    )
    contract = load_json_object(repo_root / CONTRACT_PATH)
    assignment = (
        load_json_object(assignment_path)
        if assignment_path is not None
        else build_assignment_template(handoff=handoff, contract=contract)
    )
    report = build_access_preflight(
        assignment=assignment, handoff=handoff, contract=contract
    )
    runbook = render_operator_runbook(report)
    validation = _validation_receipt(
        handoff=handoff,
        assignment=assignment,
        report=report,
        runbook=runbook,
        contract=contract,
    )
    if validation["valid"] is not True:
        raise ValueError("refuse to write invalid access preflight")
    write_json_object(output_dir / "independent_review_handoff.json", handoff)
    write_json_object(output_dir / "reviewer_assignment.json", assignment)
    write_json_object(output_dir / "bounded_access_preflight.json", report)
    (output_dir / "operator_runbook.md").write_text(runbook)
    write_json_object(output_dir / "validation.json", validation)
    return report


def load_access_preflight_package(
    *, repo_root: Path, bundle_dir: Path, handoff_dir: Path, package_dir: Path
) -> dict[str, Any]:
    for path in (bundle_dir, handoff_dir, package_dir):
        assert_path_outside_repo(path, repo_root)
    if not package_dir.is_dir():
        raise ValueError("access preflight package is missing")
    paths = list(package_dir.iterdir())
    if {path.name for path in paths} != set(PACKAGE_FILE_SET):
        raise ValueError("access preflight package file set mismatch")
    if any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError("access preflight package contains unsafe paths")
    expected_handoff = load_independent_accessibility_handoff_package(
        repo_root=repo_root, bundle_dir=bundle_dir, package_dir=handoff_dir
    )
    handoff = load_json_object(package_dir / "independent_review_handoff.json")
    assignment = load_json_object(package_dir / "reviewer_assignment.json")
    report = load_json_object(package_dir / "bounded_access_preflight.json")
    runbook = (package_dir / "operator_runbook.md").read_text()
    validation = load_json_object(package_dir / "validation.json")
    contract = load_json_object(repo_root / CONTRACT_PATH)
    if handoff != expected_handoff:
        raise ValueError("access preflight handoff drift")
    expected_report = build_access_preflight(
        assignment=assignment, handoff=handoff, contract=contract
    )
    expected_validation = _validation_receipt(
        handoff=handoff,
        assignment=assignment,
        report=report,
        runbook=runbook,
        contract=contract,
    )
    if report != expected_report:
        raise ValueError("access preflight report drift")
    if runbook != render_operator_runbook(report):
        raise ValueError("access preflight runbook drift")
    if validation != expected_validation or validation.get("valid") is not True:
        raise ValueError("access preflight validation drift")
    return report


def _summary(report: dict[str, Any], package_dir: Path) -> dict[str, Any]:
    return {
        "schema_version": "sno.neural_atlas_independent_review_access_cli.v1",
        "package_dir": str(package_dir),
        "status": report["status"],
        "reviewer_id": report["reviewer_id"],
        "next_required_slice": report["next_required_slice"],
        "access_provisioned": False,
        "review_access_granted": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build an immutable Neural Atlas reviewer-assignment and bounded "
            "access preflight package without provisioning access."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--handoff-dir", required=True, type=Path)
    parser.add_argument("--assignment-record", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.expanduser().resolve()
    bundle_dir = args.bundle_dir.expanduser().resolve()
    handoff_dir = args.handoff_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    assignment_path = (
        args.assignment_record.expanduser().resolve()
        if args.assignment_record is not None
        else None
    )
    report = write_access_preflight_package(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
        handoff_dir=handoff_dir,
        assignment_path=assignment_path,
        output_dir=output_dir,
    )
    print(json.dumps(_summary(report, output_dir), indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an immutable Neural Atlas reviewer-assignment and bounded "
            "access preflight package without provisioning access."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--handoff-dir", required=True, type=Path)
    parser.add_argument("--package-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.expanduser().resolve()
    bundle_dir = args.bundle_dir.expanduser().resolve()
    handoff_dir = args.handoff_dir.expanduser().resolve()
    package_dir = args.package_dir.expanduser().resolve()
    report = load_access_preflight_package(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
        handoff_dir=handoff_dir,
        package_dir=package_dir,
    )
    print(json.dumps(_summary(report, package_dir), indent=2, sort_keys=True))
