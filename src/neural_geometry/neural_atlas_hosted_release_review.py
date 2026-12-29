from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    load_json_object,
    write_json_object,
)
from neural_geometry.neural_atlas_bundle import (
    BUNDLE_SCHEMA_VERSION,
    CONTRACT_PATH as BUNDLE_CONTRACT_PATH,
    load_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_hosted_release_preregistration import (
    CONTRACT_PATH as HOSTED_PREREGISTRATION_CONTRACT_PATH,
    validate_hosted_release_preregistration_contract,
    validate_hosted_validation_receipt,
    validate_independent_accessibility_review_receipt,
)

CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_hosted_release_review_v1.json"
)
CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_hosted_release_review_contract.v1"
REPORT_SCHEMA_VERSION = "sno.neural_atlas_hosted_release_review.v1"
VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_hosted_release_review_validation.v1"
EVIDENCE_CLASS = "NEURAL_ATLAS_HOSTED_RELEASE_GATE_REVIEW"
CLAIM_CLASSIFICATION = (
    "hosted_and_independent_review_gate_evaluation_not_release_production_or_"
    "scientific_evidence"
)
CREATED_AT = "2026-08-19T00:00:00Z"
EXPECTED_GATES = (
    "hosted_environment_validation",
    "independent_assistive_technology_review",
    "release_authority",
)
PACKAGE_FILE_SET = (
    "hosted_release_review.json",
    "hosted_release_review.md",
    "hosted_validation_receipt.json",
    "independent_accessibility_review_receipt.json",
    "validation.json",
)


def _json_sha256(value: dict[str, Any]) -> str:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _gate(
    gate_id: str,
    *,
    status: str,
    evidence: dict[str, Any],
    blockers: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "gate_id": gate_id,
        "status": status,
        "blockers": sorted(blockers or []),
        "evidence": evidence,
    }


def validate_hosted_release_review_contract(
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        errors.append("contract_schema_version_mismatch")
    if contract.get("report_schema_version") != REPORT_SCHEMA_VERSION:
        errors.append("report_schema_version_mismatch")
    if contract.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("evidence_class_mismatch")
    if contract.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("claim_classification_mismatch")
    if contract.get("bundle_contract_ref") != BUNDLE_CONTRACT_PATH.as_posix():
        errors.append("bundle_contract_ref_mismatch")
    if (
        contract.get("hosted_release_preregistration_ref")
        != HOSTED_PREREGISTRATION_CONTRACT_PATH.as_posix()
    ):
        errors.append("hosted_release_preregistration_ref_mismatch")
    if tuple(contract.get("required_gates", [])) != EXPECTED_GATES:
        errors.append("required_gate_set_mismatch")
    if tuple(contract.get("package_file_set", [])) != PACKAGE_FILE_SET:
        errors.append("package_file_set_mismatch")
    if contract.get("status_policy") != {
        "accepted_receipt_status": "PASS",
        "incomplete_receipt_status": "BLOCKED",
        "invalid_receipt_status": "FAIL",
        "rejected_receipt_status": "FAIL",
    }:
        errors.append("status_policy_invalid")
    if (
        contract.get("production_promotion_authorized") is not False
        or contract.get("release_authorized") is not False
        or contract.get("scientific_claim_ready") is not False
        or contract.get("authority_state") != "VIEW_ONLY"
        or contract.get("raw_payloads_included") is not False
    ):
        errors.append("contract_authority_boundary_drift")
    return {"valid": not errors, "errors": sorted(errors)}


def _validate_bundle_manifest(bundle_manifest: dict[str, Any]) -> None:
    routes = bundle_manifest.get("routes")
    hashes = bundle_manifest.get("html_sha256")
    if (
        bundle_manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION
        or bundle_manifest.get("authority_state") != "VIEW_ONLY"
        or bundle_manifest.get("scientific_claim_ready") is not False
        or bundle_manifest.get("raw_payloads_included") is not False
        or not isinstance(routes, list)
        or len(routes) != 7
        or not isinstance(hashes, dict)
        or len(hashes) != 5
    ):
        raise ValueError("invalid Neural Atlas bundle manifest for hosted review")


def _receipt_gate_status(
    validation: dict[str, Any], contract: dict[str, Any]
) -> str:
    policy = contract["status_policy"]
    if validation["valid"] is not True:
        return policy["invalid_receipt_status"]
    if validation["accepted"] is True:
        return policy["accepted_receipt_status"]
    if validation["complete"] is True:
        return policy["rejected_receipt_status"]
    return policy["incomplete_receipt_status"]


def _receipt_blockers(
    *, validation: dict[str, Any], incomplete_blocker: str
) -> list[str]:
    if validation["valid"] is not True:
        return [f"receipt_invalid:{error}" for error in validation["errors"]]
    if validation["complete"] is True and validation["accepted"] is not True:
        return ["completed_receipt_did_not_meet_acceptance_policy"]
    if validation["accepted"] is not True:
        return [incomplete_blocker]
    return []


def build_hosted_release_review(
    *,
    repo_root: Path,
    bundle_manifest: dict[str, Any],
    hosted_receipt: dict[str, Any],
    accessibility_receipt: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    contract_validation = validate_hosted_release_review_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError("invalid Neural Atlas hosted-release review contract")
    _validate_bundle_manifest(bundle_manifest)

    preregistration = load_json_object(
        repo_root / HOSTED_PREREGISTRATION_CONTRACT_PATH
    )
    preregistration_validation = validate_hosted_release_preregistration_contract(
        preregistration
    )
    if not preregistration_validation["valid"]:
        raise ValueError("invalid Neural Atlas hosted-release preregistration")

    hosted_validation = validate_hosted_validation_receipt(
        receipt=hosted_receipt,
        contract=preregistration,
        bundle_manifest=bundle_manifest,
    )
    accessibility_validation = validate_independent_accessibility_review_receipt(
        receipt=accessibility_receipt,
        contract=preregistration,
    )
    hosted_status = _receipt_gate_status(hosted_validation, contract)
    accessibility_status = _receipt_gate_status(accessibility_validation, contract)
    hosted_accepted = hosted_validation["accepted"] is True
    accessibility_accepted = accessibility_validation["accepted"] is True

    gates = [
        _gate(
            "hosted_environment_validation",
            status=hosted_status,
            evidence={
                "provider": hosted_receipt.get("provider"),
                "project_id": hosted_receipt.get("project_id"),
                "deployment_id": hosted_receipt.get("deployment_id"),
                "preview_url": hosted_receipt.get("preview_url"),
                "completed_at": hosted_receipt.get("completed_at"),
                "deployment_protection_validated": hosted_receipt.get(
                    "deployment_protection_validated"
                ),
                "protection_method": hosted_receipt.get("protection_method"),
                "tls_validated": hosted_receipt.get("tls_validated"),
                "tls_protocol": hosted_receipt.get("tls_protocol"),
                "route_count": len(hosted_receipt.get("route_results", [])),
                "receipt_validation": hosted_validation,
                "hosted_environment_validated": hosted_accepted,
            },
            blockers=_receipt_blockers(
                validation=hosted_validation,
                incomplete_blocker="hosted_validation_receipt_incomplete",
            ),
        ),
        _gate(
            "independent_assistive_technology_review",
            status=accessibility_status,
            evidence={
                "standard": accessibility_receipt.get("standard"),
                "reviewer_id": accessibility_receipt.get("reviewer_id"),
                "reviewer_organization": accessibility_receipt.get(
                    "reviewer_organization"
                ),
                "completed_at": accessibility_receipt.get("completed_at"),
                "environment_count": len(
                    accessibility_receipt.get("environment_results", [])
                ),
                "scenario_count": len(
                    accessibility_receipt.get("scenario_results", [])
                ),
                "critical_finding_count": accessibility_receipt.get(
                    "critical_finding_count"
                ),
                "serious_finding_count": accessibility_receipt.get(
                    "serious_finding_count"
                ),
                "receipt_validation": accessibility_validation,
                "review_complete": accessibility_accepted,
            },
            blockers=_receipt_blockers(
                validation=accessibility_validation,
                incomplete_blocker=(
                    "independent_assistive_technology_review_not_complete"
                ),
            ),
        ),
        _gate(
            "release_authority",
            status="BLOCKED",
            evidence={
                "upstream_external_gates_pass": (
                    hosted_accepted and accessibility_accepted
                ),
                "production_promotion_authorized": False,
                "release_authorized": False,
                "scientific_claim_ready": False,
            },
            blockers=["separate_release_authority_not_granted"],
        ),
    ]
    failed = [gate["gate_id"] for gate in gates if gate["status"] == "FAIL"]
    blocked = [gate["gate_id"] for gate in gates if gate["status"] == "BLOCKED"]
    if hosted_status == "FAIL":
        recommendation = "REMEDIATE_HOSTED_VALIDATION"
        next_required_slice = "repair_and_repeat_protected_preview_validation"
    elif not hosted_accepted:
        recommendation = "COMPLETE_HOSTED_VALIDATION"
        next_required_slice = "complete_protected_preview_validation"
    elif accessibility_status == "FAIL":
        recommendation = "REMEDIATE_INDEPENDENT_ACCESSIBILITY_REVIEW"
        next_required_slice = "remediate_and_repeat_independent_accessibility_review"
    elif not accessibility_accepted:
        recommendation = "COMPLETE_INDEPENDENT_ACCESSIBILITY_REVIEW"
        next_required_slice = "execute_frozen_independent_accessibility_matrix"
    else:
        recommendation = "REQUEST_SEPARATE_RELEASE_AUTHORITY"
        next_required_slice = "request_explicit_release_and_production_authority"

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_id": "neural_atlas_hosted_release_gate_review_v1",
        "created_at": CREATED_AT,
        "contract_ref": CONTRACT_PATH.as_posix(),
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "bundle_id": bundle_manifest["bundle_id"],
        "bundle_manifest_sha256": _json_sha256(bundle_manifest),
        "hosted_receipt_sha256": _json_sha256(hosted_receipt),
        "accessibility_receipt_sha256": _json_sha256(accessibility_receipt),
        "gates": gates,
        "gate_summary": {
            "pass_count": sum(gate["status"] == "PASS" for gate in gates),
            "fail_count": len(failed),
            "blocked_count": len(blocked),
            "failed_gate_ids": failed,
            "blocked_gate_ids": blocked,
        },
        "hosted_environment_validated": hosted_accepted,
        "independent_assistive_technology_review_complete": (
            accessibility_accepted
        ),
        "release_evidence_complete": hosted_accepted and accessibility_accepted,
        "production_promotion_authorized": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "recommendation": recommendation,
        "next_required_slice": next_required_slice,
        "limitations": [
            "A hosted receipt validates only the bound protected-preview deployment and exact bundle.",
            "Internal browser checks do not replace the frozen independent assistive-technology review.",
            "Passing external evidence gates does not grant production promotion or release authority.",
            "This review grants no execution, production, release, or scientific authority.",
        ],
    }


def validate_hosted_release_review(
    *,
    report: dict[str, Any],
    repo_root: Path,
    bundle_manifest: dict[str, Any],
    hosted_receipt: dict[str, Any],
    accessibility_receipt: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    expected = build_hosted_release_review(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        accessibility_receipt=accessibility_receipt,
        contract=contract,
    )
    errors: list[str] = []
    if report != expected:
        errors.append("hosted_release_review_not_exact_regeneration")
    if (
        report.get("production_promotion_authorized") is not False
        or report.get("release_authorized") is not False
        or report.get("scientific_claim_ready") is not False
        or report.get("authority_state") != "VIEW_ONLY"
        or report.get("raw_payloads_included") is not False
    ):
        errors.append("hosted_release_review_authority_boundary_drift")
    return {
        "valid": not errors,
        "errors": sorted(errors),
        "recommendation": report.get("recommendation"),
        "hosted_environment_validated": report.get(
            "hosted_environment_validated"
        ),
        "independent_assistive_technology_review_complete": report.get(
            "independent_assistive_technology_review_complete"
        ),
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def render_hosted_release_review_markdown(report: dict[str, Any]) -> str:
    rows = "\n".join(
        f"| `{gate['gate_id']}` | `{gate['status']}` | {len(gate['blockers'])} |"
        for gate in report["gates"]
    )
    blockers = "\n".join(
        f"- `{gate['gate_id']}`: {', '.join(gate['blockers'])}"
        for gate in report["gates"]
        if gate["blockers"]
    )
    limitations = "\n".join(f"- {item}" for item in report["limitations"])
    return f"""# Neural Atlas v1 hosted-release gate review

Recommendation: `{report['recommendation']}`

Hosted environment validated: `{str(report['hosted_environment_validated']).lower()}`

Independent assistive-technology review complete: `{str(report['independent_assistive_technology_review_complete']).lower()}`

Release authorized: `false`

## Gate results

| Gate | Status | Blockers |
| --- | --- | ---: |
{rows}

## Open blockers

{blockers or '- None in the evaluated evidence gates.'}

## Next required slice

`{report['next_required_slice']}`

## Limitations

{limitations}
"""


def _validation_receipt(
    *,
    report: dict[str, Any],
    report_markdown: str,
    repo_root: Path,
    bundle_manifest: dict[str, Any],
    hosted_receipt: dict[str, Any],
    accessibility_receipt: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    review_validation = validate_hosted_release_review(
        report=report,
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        accessibility_receipt=accessibility_receipt,
        contract=contract,
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "review_validation": review_validation,
        "content_sha256": {
            "hosted_release_review.json": _json_sha256(report),
            "hosted_release_review.md": _text_sha256(report_markdown),
            "hosted_validation_receipt.json": _json_sha256(hosted_receipt),
            "independent_accessibility_review_receipt.json": _json_sha256(
                accessibility_receipt
            ),
        },
        "valid": review_validation["valid"],
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def write_hosted_release_review_package(
    *,
    repo_root: Path,
    bundle_dir: Path,
    hosted_receipt_path: Path,
    accessibility_receipt_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("hosted review output must be absent or empty")
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root, bundle_dir=bundle_dir
    )
    hosted_receipt = load_json_object(hosted_receipt_path)
    accessibility_receipt = load_json_object(accessibility_receipt_path)
    contract = load_json_object(repo_root / CONTRACT_PATH)
    report = build_hosted_release_review(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        accessibility_receipt=accessibility_receipt,
        contract=contract,
    )
    report_markdown = render_hosted_release_review_markdown(report)
    validation = _validation_receipt(
        report=report,
        report_markdown=report_markdown,
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        accessibility_receipt=accessibility_receipt,
        contract=contract,
    )
    if validation["valid"] is not True:
        raise ValueError("refuse to write invalid hosted-release review")
    write_json_object(output_dir / "hosted_release_review.json", report)
    (output_dir / "hosted_release_review.md").write_text(report_markdown)
    write_json_object(output_dir / "hosted_validation_receipt.json", hosted_receipt)
    write_json_object(
        output_dir / "independent_accessibility_review_receipt.json",
        accessibility_receipt,
    )
    write_json_object(output_dir / "validation.json", validation)
    return report


def load_hosted_release_review_package(
    *, repo_root: Path, bundle_dir: Path, review_dir: Path
) -> dict[str, Any]:
    if not review_dir.is_dir():
        raise ValueError("hosted-release review directory is missing")
    paths = list(review_dir.iterdir())
    if {path.name for path in paths} != set(PACKAGE_FILE_SET):
        raise ValueError("hosted-release review package file set mismatch")
    if any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError("hosted-release review package contains unsafe paths")
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root, bundle_dir=bundle_dir
    )
    hosted_receipt = load_json_object(review_dir / "hosted_validation_receipt.json")
    accessibility_receipt = load_json_object(
        review_dir / "independent_accessibility_review_receipt.json"
    )
    contract = load_json_object(repo_root / CONTRACT_PATH)
    report = load_json_object(review_dir / "hosted_release_review.json")
    report_markdown = (review_dir / "hosted_release_review.md").read_text()
    validation = load_json_object(review_dir / "validation.json")
    expected = build_hosted_release_review(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        accessibility_receipt=accessibility_receipt,
        contract=contract,
    )
    expected_markdown = render_hosted_release_review_markdown(expected)
    expected_validation = _validation_receipt(
        report=report,
        report_markdown=report_markdown,
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        hosted_receipt=hosted_receipt,
        accessibility_receipt=accessibility_receipt,
        contract=contract,
    )
    if report != expected:
        raise ValueError("hosted-release review report drift")
    if report_markdown != expected_markdown:
        raise ValueError("hosted-release review Markdown drift")
    if validation != expected_validation or validation.get("valid") is not True:
        raise ValueError("hosted-release review validation drift")
    return report


def classify_independent_accessibility_intake(
    report: dict[str, Any],
) -> str:
    gates = report.get("gates")
    if not isinstance(gates, list):
        raise ValueError("hosted-release review gates are missing")
    matches = [
        gate
        for gate in gates
        if isinstance(gate, dict)
        and gate.get("gate_id") == "independent_assistive_technology_review"
    ]
    if len(matches) != 1:
        raise ValueError("independent accessibility gate is not unique")
    gate = matches[0]
    validation = gate.get("evidence", {}).get("receipt_validation")
    if not isinstance(validation, dict):
        raise ValueError("independent accessibility receipt validation is missing")
    if validation.get("valid") is not True:
        return "MALFORMED_EVIDENCE_PRESERVED"
    if validation.get("complete") is not True:
        return "INCOMPLETE_EVIDENCE_PRESERVED"
    if validation.get("accepted") is True:
        return "ACCEPTED_EVIDENCE"
    return "VALID_NEGATIVE_EVIDENCE_PRESERVED"


def _intake_summary(
    *, report: dict[str, Any], package_dir: Path
) -> dict[str, Any]:
    accessibility_gate = next(
        gate
        for gate in report["gates"]
        if gate["gate_id"] == "independent_assistive_technology_review"
    )
    return {
        "schema_version": "sno.neural_atlas_independent_accessibility_intake_cli.v1",
        "package_dir": str(package_dir),
        "intake_status": classify_independent_accessibility_intake(report),
        "accessibility_gate_status": accessibility_gate["status"],
        "recommendation": report["recommendation"],
        "next_required_slice": report["next_required_slice"],
        "production_promotion_authorized": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def intake_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and preserve a returned Neural Atlas independent "
            "accessibility receipt in an exact hosted-release review package."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--hosted-receipt", required=True, type=Path)
    parser.add_argument("--accessibility-receipt", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.expanduser().resolve()
    bundle_dir = args.bundle_dir.expanduser().resolve()
    hosted_receipt = args.hosted_receipt.expanduser().resolve()
    accessibility_receipt = args.accessibility_receipt.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    for path in (
        bundle_dir,
        hosted_receipt,
        accessibility_receipt,
        output_dir,
    ):
        assert_path_outside_repo(path, repo_root)
    report = write_hosted_release_review_package(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
        hosted_receipt_path=hosted_receipt,
        accessibility_receipt_path=accessibility_receipt,
        output_dir=output_dir,
    )
    print(
        json.dumps(
            _intake_summary(report=report, package_dir=output_dir),
            indent=2,
            sort_keys=True,
        )
    )


def validate_intake_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate an exact Neural Atlas independent accessibility "
            "receipt-intake package without changing any gate or authority."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--bundle-dir", required=True, type=Path)
    parser.add_argument("--review-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.expanduser().resolve()
    bundle_dir = args.bundle_dir.expanduser().resolve()
    review_dir = args.review_dir.expanduser().resolve()
    for path in (bundle_dir, review_dir):
        assert_path_outside_repo(path, repo_root)
    report = load_hosted_release_review_package(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
        review_dir=review_dir,
    )
    print(
        json.dumps(
            _intake_summary(report=report, package_dir=review_dir),
            indent=2,
            sort_keys=True,
        )
    )
