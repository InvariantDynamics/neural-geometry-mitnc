from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    load_json_object,
    write_json_object,
)
from neural_geometry.neural_atlas_bundle import (
    CONTRACT_PATH as BUNDLE_CONTRACT_PATH,
)
from neural_geometry.neural_atlas_bundle import (
    PACKAGE_FILE_SET as BUNDLE_PACKAGE_FILE_SET,
)
from neural_geometry.neural_atlas_bundle import (
    load_neural_atlas_bundle,
)

CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_hosted_release_preregistration_v1.json"
)
RELEASE_REVIEW_CONTRACT_PATH = Path(
    "protocols/product_contracts/neural_atlas_release_review_v1.json"
)
CONTRACT_SCHEMA_VERSION = (
    "sno.neural_atlas_hosted_release_preregistration_contract.v1"
)
REPORT_SCHEMA_VERSION = "sno.neural_atlas_hosted_release_preregistration.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_atlas_hosted_release_preregistration_validation.v1"
)
HOSTED_RECEIPT_SCHEMA_VERSION = "sno.neural_atlas_hosted_validation_receipt.v1"
ACCESSIBILITY_RECEIPT_SCHEMA_VERSION = (
    "sno.neural_atlas_independent_accessibility_review_receipt.v1"
)
EVIDENCE_CLASS = "NEURAL_ATLAS_HOSTED_RELEASE_PREREGISTRATION"
CLAIM_CLASSIFICATION = (
    "host_selection_and_review_preregistration_not_hosted_accessibility_"
    "scientific_or_release_evidence"
)
CREATED_AT = "2026-08-09T00:00:00Z"
PACKAGE_FILE_SET = (
    "deployment_runbook.md",
    "hosted_release_preregistration.json",
    "hosted_release_preregistration.md",
    "hosted_validation_template.json",
    "independent_accessibility_review_template.json",
    "static",
    "validation.json",
    "vercel.json",
)
EXPECTED_ENVIRONMENTS = (
    "macos_safari_voiceover",
    "windows_firefox_nvda",
    "keyboard_only_chrome",
)
EXPECTED_SCENARIOS = (
    "route_navigation_and_current_location",
    "heading_landmark_and_reading_order",
    "interactive_name_role_state",
    "keyboard_reachability_and_activation",
    "no_keyboard_trap",
    "visible_and_unobscured_focus",
    "status_failure_abstention_and_blocked_state_announcement",
    "table_and_evidence_lineage_navigation",
    "zoom_200_percent",
    "reflow_320_css_pixels",
    "color_independent_state_comprehension",
    "reduced_motion_preference",
)


def _json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _json_sha256(value: dict[str, Any]) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_hosted_release_preregistration_contract(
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
        contract.get("release_review_contract_ref")
        != RELEASE_REVIEW_CONTRACT_PATH.as_posix()
    ):
        errors.append("release_review_contract_ref_mismatch")
    if tuple(contract.get("package_file_set", [])) != PACKAGE_FILE_SET:
        errors.append("package_file_set_mismatch")

    selected = contract.get("selected_host")
    if (
        not isinstance(selected, dict)
        or selected.get("provider") != "VERCEL"
        or selected.get("deployment_class") != "PROTECTED_PREVIEW_FIRST"
        or selected.get("config_schema")
        != "https://openapi.vercel.sh/vercel.json"
        or selected.get("config_template_name") != "vercel.json"
        or selected.get("static_output_directory") != "static"
        or selected.get("project_binding") is not None
        or selected.get("preview_url") is not None
        or selected.get("production_domain") is not None
        or tuple(selected.get("selection_basis", []))
        != (
            "established_resonance_systems_product_stack",
            "static_output_directory_and_response_headers_supported",
            "protected_preview_and_shareable_review_supported",
        )
    ):
        errors.append("selected_host_contract_invalid")

    hosted = contract.get("hosted_validation")
    headers = hosted.get("required_response_headers") if isinstance(hosted, dict) else None
    if (
        not isinstance(hosted, dict)
        or hosted.get("deployment_protection_required") is not True
        or hosted.get("tls_required") is not True
        or hosted.get("expected_route_count") != 7
        or not isinstance(headers, dict)
        or len(headers) != 8
        or hosted.get("negative_checks")
        != {"non_allowlisted_path_status": 404, "post_method_status": 405}
    ):
        errors.append("hosted_validation_contract_invalid")

    review = contract.get("independent_accessibility_review")
    environments = review.get("required_environments") if isinstance(review, dict) else None
    scenarios = review.get("required_scenarios") if isinstance(review, dict) else None
    policy = review.get("acceptance_policy") if isinstance(review, dict) else None
    if (
        not isinstance(review, dict)
        or review.get("standard") != "WCAG_2_2_LEVEL_AA"
        or not isinstance(environments, list)
        or tuple(row.get("environment_id") for row in environments) != EXPECTED_ENVIRONMENTS
        or tuple(scenarios or []) != EXPECTED_SCENARIOS
        or not isinstance(policy, dict)
        or policy.get("all_required_scenarios_pass") is not True
        or policy.get("critical_findings_allowed") != 0
        or policy.get("serious_findings_allowed") != 0
        or len(review.get("independence_requirements", [])) != 3
    ):
        errors.append("independent_accessibility_review_contract_invalid")

    if (
        contract.get("hosted_environment_validated") is not False
        or contract.get("independent_assistive_technology_review_complete") is not False
        or contract.get("deployment_authorized") is not False
        or contract.get("production_promotion_authorized") is not False
        or contract.get("release_authorized") is not False
        or contract.get("scientific_claim_ready") is not False
        or contract.get("authority_state") != "VIEW_ONLY"
        or contract.get("raw_payloads_included") is not False
    ):
        errors.append("preregistration_authority_boundary_drift")
    return {"valid": not errors, "errors": sorted(errors)}


def build_vercel_config(contract: dict[str, Any]) -> dict[str, Any]:
    validation = validate_hosted_release_preregistration_contract(contract)
    if not validation["valid"]:
        raise ValueError("invalid hosted release preregistration contract")
    headers = [
        {"key": key, "value": value}
        for key, value in contract["hosted_validation"][
            "required_response_headers"
        ].items()
    ]
    return {
        "$schema": contract["selected_host"]["config_schema"],
        "cleanUrls": False,
        "framework": None,
        "headers": [{"source": "/(.*)", "headers": headers}],
        "outputDirectory": contract["selected_host"]["static_output_directory"],
        "trailingSlash": False,
    }


def build_hosted_validation_template(
    *, contract: dict[str, Any], bundle_manifest: dict[str, Any]
) -> dict[str, Any]:
    routes = [
        {
            "body_sha256": bundle_manifest["html_sha256"][
                str(route["href"]).split("#", 1)[0]
            ],
            "content_type": "text/html; charset=utf-8",
            "href": route["href"],
            "headers_validated": False,
            "observed_headers": {},
            "route_id": route["route_id"],
            "status": "NOT_RUN",
            "url": None,
        }
        for route in bundle_manifest["routes"]
    ]
    return {
        "schema_version": HOSTED_RECEIPT_SCHEMA_VERSION,
        "status": "NOT_RUN",
        "provider": "VERCEL",
        "project_id": None,
        "deployment_id": None,
        "preview_url": None,
        "completed_at": None,
        "deployment_protection_validated": False,
        "protection_method": None,
        "unauthenticated_access_blocked": False,
        "tls_validated": False,
        "tls_protocol": None,
        "certificate_hostname_validated": False,
        "http_redirects_to_https": False,
        "route_results": routes,
        "negative_checks": {
            "non_allowlisted_path": {"status": "NOT_RUN"},
            "post_method": {"status": "NOT_RUN"},
        },
        "hosted_environment_validated": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def validate_hosted_validation_receipt(
    *, receipt: dict[str, Any], contract: dict[str, Any], bundle_manifest: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    template = build_hosted_validation_template(
        contract=contract, bundle_manifest=bundle_manifest
    )
    if receipt.get("status") == "NOT_RUN":
        if receipt != template:
            errors.append("hosted_validation_template_drift")
        return {
            "valid": not errors,
            "errors": errors,
            "complete": False,
            "accepted": False,
        }
    if receipt.get("schema_version") != HOSTED_RECEIPT_SCHEMA_VERSION:
        errors.append("hosted_receipt_schema_version_mismatch")
    if receipt.get("status") != "COMPLETE":
        errors.append("hosted_receipt_status_invalid")
    if receipt.get("provider") != "VERCEL":
        errors.append("hosted_receipt_provider_mismatch")
    if not all(
        isinstance(receipt.get(key), str) and receipt[key]
        for key in ("project_id", "deployment_id", "completed_at")
    ):
        errors.append("hosted_receipt_identity_incomplete")
    preview_url = receipt.get("preview_url")
    if not isinstance(preview_url, str) or not preview_url.startswith("https://"):
        errors.append("hosted_receipt_preview_url_invalid")
    preview_base = preview_url.rstrip("/") if isinstance(preview_url, str) else ""
    if (
        receipt.get("deployment_protection_validated") is not True
        or receipt.get("protection_method") != "VERCEL_AUTHENTICATION"
        or receipt.get("unauthenticated_access_blocked") is not True
        or receipt.get("tls_validated") is not True
        or not isinstance(receipt.get("tls_protocol"), str)
        or not receipt["tls_protocol"].startswith("TLS")
        or receipt.get("certificate_hostname_validated") is not True
        or receipt.get("http_redirects_to_https") is not True
        or receipt.get("hosted_environment_validated") is not True
    ):
        errors.append("hosted_environment_acceptance_incomplete")
    expected_routes = {
        row["route_id"]: row for row in template["route_results"]
    }
    rows = receipt.get("route_results")
    if (
        not isinstance(rows, list)
        or any(not isinstance(row, dict) for row in rows)
        or {row.get("route_id") for row in rows} != set(expected_routes)
    ):
        errors.append("hosted_route_result_set_mismatch")
    else:
        for row in rows:
            expected = expected_routes[str(row["route_id"])]
            if (
                row.get("status") != 200
                or row.get("href") != expected["href"]
                or row.get("body_sha256") != expected["body_sha256"]
                or row.get("content_type") != expected["content_type"]
                or row.get("headers_validated") is not True
                or row.get("observed_headers")
                != contract["hosted_validation"]["required_response_headers"]
                or not isinstance(row.get("url"), str)
                or row["url"]
                != preview_base + "/" + str(expected["href"])
            ):
                errors.append(f"hosted_route_invalid:{row.get('route_id')}")
    negative = receipt.get("negative_checks")
    required_negative = contract["hosted_validation"]["negative_checks"]
    if (
        not isinstance(negative, dict)
        or negative.get("non_allowlisted_path", {}).get("status")
        != required_negative["non_allowlisted_path_status"]
        or negative.get("post_method", {}).get("status")
        != required_negative["post_method_status"]
    ):
        errors.append("hosted_negative_checks_invalid")
    if (
        receipt.get("release_authorized") is not False
        or receipt.get("scientific_claim_ready") is not False
    ):
        errors.append("hosted_receipt_authority_boundary_drift")
    return {
        "valid": not errors,
        "errors": sorted(errors),
        "complete": receipt.get("status") == "COMPLETE",
        "accepted": not errors,
    }


def build_independent_accessibility_review_template(
    *, contract: dict[str, Any]
) -> dict[str, Any]:
    review = contract["independent_accessibility_review"]
    return {
        "schema_version": ACCESSIBILITY_RECEIPT_SCHEMA_VERSION,
        "status": "NOT_RUN",
        "standard": review["standard"],
        "reviewer_id": None,
        "reviewer_organization": None,
        "completed_at": None,
        "independence_attestations": {
            requirement: False
            for requirement in review["independence_requirements"]
        },
        "environment_results": [
            {
                **environment,
                "operating_system_version": None,
                "browser_version": None,
                "assistive_technology_version": None,
                "status": "NOT_RUN",
            }
            for environment in review["required_environments"]
        ],
        "scenario_results": [
            {
                "environment_id": environment_id,
                "scenario_id": scenario_id,
                "status": "NOT_RUN",
                "notes": None,
            }
            for environment_id in EXPECTED_ENVIRONMENTS
            for scenario_id in EXPECTED_SCENARIOS
        ],
        "findings": [],
        "critical_finding_count": 0,
        "serious_finding_count": 0,
        "review_complete": False,
        "accepted": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def validate_independent_accessibility_review_receipt(
    *, receipt: dict[str, Any], contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    template = build_independent_accessibility_review_template(contract=contract)
    if receipt.get("status") == "NOT_RUN":
        if receipt != template:
            errors.append("independent_review_template_drift")
        return {
            "valid": not errors,
            "errors": errors,
            "complete": False,
            "accepted": False,
        }
    if receipt.get("schema_version") != ACCESSIBILITY_RECEIPT_SCHEMA_VERSION:
        errors.append("independent_review_schema_version_mismatch")
    if receipt.get("status") != "COMPLETE":
        errors.append("independent_review_status_invalid")
    if receipt.get("standard") != "WCAG_2_2_LEVEL_AA":
        errors.append("independent_review_standard_mismatch")
    if not all(
        isinstance(receipt.get(key), str) and receipt[key].strip()
        for key in ("reviewer_id", "reviewer_organization", "completed_at")
    ):
        errors.append("independent_reviewer_identity_incomplete")
    attestations = receipt.get("independence_attestations")
    if attestations != {
        requirement: True
        for requirement in contract["independent_accessibility_review"][
            "independence_requirements"
        ]
    }:
        errors.append("reviewer_independence_not_verified")
    environments = receipt.get("environment_results")
    expected_environment_rows = {
        row["environment_id"]: row for row in template["environment_results"]
    }
    if (
        not isinstance(environments, list)
        or len(environments) != len(EXPECTED_ENVIRONMENTS)
        or any(not isinstance(row, dict) for row in environments)
        or {row.get("environment_id") for row in environments}
        != set(EXPECTED_ENVIRONMENTS)
        or any(
            row.get("status") not in {"PASS", "FAIL"}
            or any(
                row.get(key)
                != expected_environment_rows[row["environment_id"]][key]
                for key in (
                    "operating_system",
                    "browser",
                    "assistive_technology",
                )
            )
            or not all(
                isinstance(row.get(key), str) and row[key].strip()
                for key in (
                    "operating_system_version",
                    "browser_version",
                    "assistive_technology_version",
                )
            )
            for row in environments
        )
    ):
        errors.append("independent_review_environment_matrix_incomplete")
    scenario_rows = receipt.get("scenario_results")
    expected_pairs = {
        (environment_id, scenario_id)
        for environment_id in EXPECTED_ENVIRONMENTS
        for scenario_id in EXPECTED_SCENARIOS
    }
    if (
        not isinstance(scenario_rows, list)
        or len(scenario_rows) != len(expected_pairs)
        or any(not isinstance(row, dict) for row in scenario_rows)
        or {(row.get("environment_id"), row.get("scenario_id")) for row in scenario_rows}
        != expected_pairs
        or any(
            row.get("status") not in {"PASS", "FAIL"}
            or (
                row.get("status") == "FAIL"
                and not (
                    isinstance(row.get("notes"), str) and row["notes"].strip()
                )
            )
            for row in scenario_rows
        )
    ):
        errors.append("independent_review_scenario_matrix_incomplete")
    findings = receipt.get("findings")
    finding_ids = (
        [finding.get("finding_id") for finding in findings]
        if isinstance(findings, list)
        and all(isinstance(finding, dict) for finding in findings)
        else []
    )
    if not isinstance(findings, list) or any(
        not isinstance(finding, dict)
        or finding.get("severity") not in {"CRITICAL", "SERIOUS", "MODERATE", "MINOR"}
        or not all(
            isinstance(finding.get(key), str) and finding[key].strip()
            for key in ("finding_id", "environment_id", "scenario_id", "disposition")
        )
        or (
            finding.get("environment_id"), finding.get("scenario_id")
        )
        not in expected_pairs
        for finding in findings
    ) or len(finding_ids) != len(set(finding_ids)):
        errors.append("independent_review_finding_ledger_invalid")
        findings = []
    computed_critical = sum(
        finding.get("severity") == "CRITICAL" for finding in findings
    )
    computed_serious = sum(
        finding.get("severity") == "SERIOUS" for finding in findings
    )
    computed_accepted = (
        isinstance(environments, list)
        and all(
            isinstance(row, dict) and row.get("status") == "PASS"
            for row in environments
        )
        and isinstance(scenario_rows, list)
        and all(
            isinstance(row, dict) and row.get("status") == "PASS"
            for row in scenario_rows
        )
        and computed_critical == 0
        and computed_serious == 0
    )
    if (
        receipt.get("critical_finding_count") != computed_critical
        or receipt.get("serious_finding_count") != computed_serious
        or receipt.get("review_complete") is not True
        or receipt.get("accepted") is not computed_accepted
    ):
        errors.append("independent_review_completion_or_acceptance_mismatch")
    if (
        receipt.get("release_authorized") is not False
        or receipt.get("scientific_claim_ready") is not False
    ):
        errors.append("independent_review_authority_boundary_drift")
    return {
        "valid": not errors,
        "errors": sorted(errors),
        "complete": receipt.get("status") == "COMPLETE",
        "accepted": not errors and computed_accepted,
    }


def build_hosted_release_preregistration(
    *, contract: dict[str, Any], bundle_manifest: dict[str, Any]
) -> dict[str, Any]:
    validation = validate_hosted_release_preregistration_contract(contract)
    if not validation["valid"]:
        raise ValueError("invalid hosted release preregistration contract")
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_id": "neural_atlas_hosted_release_preregistration_v1",
        "created_at": CREATED_AT,
        "contract_ref": CONTRACT_PATH.as_posix(),
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "bundle_id": bundle_manifest["bundle_id"],
        "selected_host": {
            "provider": "VERCEL",
            "deployment_class": "PROTECTED_PREVIEW_FIRST",
            "config_template_name": "vercel.json",
            "static_output_directory": "static",
        },
        "gate_summary": {
            "pass_count": 4,
            "fail_count": 0,
            "blocked_count": 3,
            "blocked_gate_ids": [
                "protected_preview_validation",
                "independent_assistive_technology_review",
                "release_authority",
            ],
        },
        "host_selection_ready": True,
        "deployment_package_ready": True,
        "independent_review_protocol_ready": True,
        "protected_preview_execution_ready": True,
        "hosted_environment_validated": False,
        "independent_assistive_technology_review_complete": False,
        "deployment_authorized": False,
        "production_promotion_authorized": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "recommendation": "READY_FOR_AUTHORIZED_PROTECTED_PREVIEW",
        "next_required_slice": (
            "authorize_protected_preview_deployment_and_schedule_independent_review"
        ),
        "limitations": [
            "Host selection and deployment packaging do not establish a hosted environment.",
            "The accessibility matrix is a frozen independent-review protocol, not a completed review.",
            "Project binding, credentials, deployment, DNS, and production promotion remain unauthorized.",
            "This package grants no release, execution, production, or scientific authority.",
        ],
    }


def render_preregistration_markdown(report: dict[str, Any]) -> str:
    limitations = "\n".join(f"- {item}" for item in report["limitations"])
    blocked = "\n".join(
        f"- `{gate_id}`" for gate_id in report["gate_summary"]["blocked_gate_ids"]
    )
    return f"""# Neural Atlas v1 hosted-release preregistration

Recommendation: `{report['recommendation']}`

Selected host: `VERCEL` · deployment class: `PROTECTED_PREVIEW_FIRST`

The exact static bundle and inert hosting configuration are packaged. No project
binding, deployment, domain, production promotion, release, or scientific
authority is granted.

## Open gates

{blocked}

## Next required slice

`{report['next_required_slice']}`

## Limitations

{limitations}
"""


def render_deployment_runbook() -> str:
    return """# Neural Atlas v1 protected-preview runbook

Status: preregistered and deployment-ready; deployment is not authorized.

1. Obtain separate authorization for an external protected-preview deployment.
2. Bind a Vercel project without adding a production domain or enabling
   production promotion.
3. Confirm Vercel Authentication protects the preview deployment.
4. Deploy this package with `static/` as the output directory and the committed
   `vercel.json` response-header policy.
5. Capture the real project ID, deployment ID, HTTPS preview URL, timestamp,
   route hashes, response headers, negative checks, and protection result in
   `hosted_validation_template.json`.
6. Give an independent reviewer protected access and complete the frozen
   VoiceOver, NVDA, and keyboard-only matrix in
   `independent_accessibility_review_template.json`.
7. Validate both receipts before requesting release authority. Do not promote
   to production or attach DNS under this runbook.

Rollback before release is deletion or deactivation of the preview deployment;
record the deployment ID before taking that external action.
"""


def _validation_receipt(
    *,
    report: dict[str, Any],
    report_markdown: str,
    runbook: str,
    hosted_template: dict[str, Any],
    accessibility_template: dict[str, Any],
    vercel_config: dict[str, Any],
    contract: dict[str, Any],
    bundle_manifest: dict[str, Any],
) -> dict[str, Any]:
    contract_validation = validate_hosted_release_preregistration_contract(contract)
    hosted_template_validation = validate_hosted_validation_receipt(
        receipt=hosted_template,
        contract=contract,
        bundle_manifest=bundle_manifest,
    )
    accessibility_template_validation = (
        validate_independent_accessibility_review_receipt(
            receipt=accessibility_template, contract=contract
        )
    )
    valid = (
        contract_validation["valid"]
        and hosted_template_validation["valid"]
        and not hosted_template_validation["complete"]
        and accessibility_template_validation["valid"]
        and not accessibility_template_validation["complete"]
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "contract_validation": contract_validation,
        "hosted_template_validation": hosted_template_validation,
        "accessibility_template_validation": accessibility_template_validation,
        "content_sha256": {
            "deployment_runbook.md": _text_sha256(runbook),
            "hosted_release_preregistration.json": _json_sha256(report),
            "hosted_release_preregistration.md": _text_sha256(report_markdown),
            "hosted_validation_template.json": _json_sha256(hosted_template),
            "independent_accessibility_review_template.json": _json_sha256(
                accessibility_template
            ),
            "vercel.json": _json_sha256(vercel_config),
        },
        "bundle_manifest_sha256": _json_sha256(bundle_manifest),
        "valid": valid,
        "deployment_authorized": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def write_hosted_release_preregistration_package(
    *, repo_root: Path, bundle_dir: Path, output_dir: Path
) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("hosted preregistration output must be absent or empty")
    else:
        output_dir.mkdir(parents=True)
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root, bundle_dir=bundle_dir
    )
    contract = load_json_object(repo_root / CONTRACT_PATH)
    report = build_hosted_release_preregistration(
        contract=contract, bundle_manifest=bundle_manifest
    )
    report_markdown = render_preregistration_markdown(report)
    runbook = render_deployment_runbook()
    hosted_template = build_hosted_validation_template(
        contract=contract, bundle_manifest=bundle_manifest
    )
    accessibility_template = build_independent_accessibility_review_template(
        contract=contract
    )
    vercel_config = build_vercel_config(contract)
    receipt = _validation_receipt(
        report=report,
        report_markdown=report_markdown,
        runbook=runbook,
        hosted_template=hosted_template,
        accessibility_template=accessibility_template,
        vercel_config=vercel_config,
        contract=contract,
        bundle_manifest=bundle_manifest,
    )
    if receipt["valid"] is not True:
        raise ValueError("refuse to write invalid hosted preregistration package")
    static_dir = output_dir / "static"
    static_dir.mkdir()
    for name in BUNDLE_PACKAGE_FILE_SET:
        shutil.copyfile(bundle_dir / name, static_dir / name)
    write_json_object(output_dir / "hosted_release_preregistration.json", report)
    (output_dir / "hosted_release_preregistration.md").write_text(report_markdown)
    (output_dir / "deployment_runbook.md").write_text(runbook)
    write_json_object(output_dir / "hosted_validation_template.json", hosted_template)
    write_json_object(
        output_dir / "independent_accessibility_review_template.json",
        accessibility_template,
    )
    write_json_object(output_dir / "vercel.json", vercel_config)
    write_json_object(output_dir / "validation.json", receipt)
    return report


def load_hosted_release_preregistration_package(
    *, repo_root: Path, package_dir: Path
) -> dict[str, Any]:
    if not package_dir.is_dir():
        raise ValueError("hosted preregistration package directory is missing")
    children = list(package_dir.iterdir())
    if {path.name for path in children} != set(PACKAGE_FILE_SET):
        raise ValueError("hosted preregistration package file set mismatch")
    if any(path.is_symlink() for path in children):
        raise ValueError("hosted preregistration package contains unsafe paths")
    if any(
        (path.name == "static" and not path.is_dir())
        or (path.name != "static" and not path.is_file())
        for path in children
    ):
        raise ValueError("hosted preregistration package path type mismatch")
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root, bundle_dir=package_dir / "static"
    )
    contract = load_json_object(repo_root / CONTRACT_PATH)
    report = load_json_object(package_dir / "hosted_release_preregistration.json")
    report_markdown = (package_dir / "hosted_release_preregistration.md").read_text()
    runbook = (package_dir / "deployment_runbook.md").read_text()
    hosted_template = load_json_object(package_dir / "hosted_validation_template.json")
    accessibility_template = load_json_object(
        package_dir / "independent_accessibility_review_template.json"
    )
    vercel_config = load_json_object(package_dir / "vercel.json")
    receipt = load_json_object(package_dir / "validation.json")
    expected_report = build_hosted_release_preregistration(
        contract=contract, bundle_manifest=bundle_manifest
    )
    expected_receipt = _validation_receipt(
        report=report,
        report_markdown=report_markdown,
        runbook=runbook,
        hosted_template=hosted_template,
        accessibility_template=accessibility_template,
        vercel_config=vercel_config,
        contract=contract,
        bundle_manifest=bundle_manifest,
    )
    if report != expected_report:
        raise ValueError("hosted preregistration report is not exact regeneration")
    if report_markdown != render_preregistration_markdown(report):
        raise ValueError("hosted preregistration Markdown drift")
    if runbook != render_deployment_runbook():
        raise ValueError("hosted preregistration runbook drift")
    if hosted_template != build_hosted_validation_template(
        contract=contract, bundle_manifest=bundle_manifest
    ):
        raise ValueError("hosted validation template drift")
    if accessibility_template != build_independent_accessibility_review_template(
        contract=contract
    ):
        raise ValueError("independent accessibility review template drift")
    if vercel_config != build_vercel_config(contract):
        raise ValueError("Vercel configuration drift")
    if receipt != expected_receipt or receipt.get("valid") is not True:
        raise ValueError("hosted preregistration validation receipt invalid")
    return report
