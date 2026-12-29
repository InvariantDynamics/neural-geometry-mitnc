from __future__ import annotations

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
    load_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_bundle import (
    CONTRACT_PATH as BUNDLE_CONTRACT_PATH,
)
from neural_geometry.neural_atlas_hosted_release_preregistration import (
    CONTRACT_PATH as HOSTED_PREREGISTRATION_CONTRACT_PATH,
)
from neural_geometry.neural_atlas_hosted_release_preregistration import (
    validate_hosted_release_preregistration_contract,
)
from neural_geometry.neural_atlas_product_proof import (
    CONTRACT_PATH as PRODUCT_PROOF_CONTRACT_PATH,
)
from neural_geometry.neural_atlas_product_proof import (
    build_product_proof_report,
    validate_product_proof_report,
)
from neural_geometry.neural_atlas_runtime import (
    run_neural_atlas_runtime_probe,
    validate_neural_atlas_runtime_probe,
)

CONTRACT_PATH = Path("protocols/product_contracts/neural_atlas_release_review_v1.json")
CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_release_review_contract.v1"
REPORT_SCHEMA_VERSION = "sno.neural_atlas_release_review.v1"
VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_release_review_validation.v1"
EVIDENCE_CLASS = "NEURAL_ATLAS_PRE_RELEASE_READINESS_REVIEW"
CLAIM_CLASSIFICATION = (
    "pre_release_runtime_and_governance_review_not_hosted_scientific_or_release_evidence"
)
CREATED_AT = "2026-08-09T00:00:00Z"
PACKAGE_FILE_SET = (
    "local_runtime_launch.md",
    "release_review.json",
    "release_review.md",
    "runtime_probe.json",
    "validation.json",
)
EXPECTED_GATES = (
    "static_product_acceptance",
    "exact_bundle_integrity",
    "loopback_runtime_behavior",
    "automated_accessibility_contract",
    "independent_assistive_technology_review",
    "hosted_environment_validation",
    "release_authority",
)
EXPECTED_BUNDLE_HTML_FILES = {
    "atlas_tomology.html",
    "evidence_cockpit.html",
    "frame_shadow.html",
    "index.html",
    "reconstruction_playback.html",
}


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _json_sha256(value: dict[str, Any]) -> str:
    encoded = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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


def _validate_bundle_manifest(bundle_manifest: dict[str, Any]) -> None:
    routes = bundle_manifest.get("routes")
    html_hashes = bundle_manifest.get("html_sha256")
    if (
        bundle_manifest.get("schema_version") != BUNDLE_SCHEMA_VERSION
        or bundle_manifest.get("authority_state") != "VIEW_ONLY"
        or bundle_manifest.get("scientific_claim_ready") is not False
        or bundle_manifest.get("raw_payloads_included") is not False
        or bundle_manifest.get("browser_network_access_required") is not False
        or not isinstance(routes, list)
        or len(routes) != 7
        or not isinstance(html_hashes, dict)
        or set(html_hashes) != EXPECTED_BUNDLE_HTML_FILES
    ):
        raise ValueError("invalid Neural Atlas bundle manifest for release review")


def validate_neural_atlas_release_review_contract(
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
        contract.get("product_proof_contract_ref")
        != PRODUCT_PROOF_CONTRACT_PATH.as_posix()
    ):
        errors.append("product_proof_contract_ref_mismatch")
    if (
        contract.get("hosted_release_preregistration_ref")
        != HOSTED_PREREGISTRATION_CONTRACT_PATH.as_posix()
    ):
        errors.append("hosted_release_preregistration_ref_mismatch")
    if tuple(contract.get("package_file_set", [])) != PACKAGE_FILE_SET:
        errors.append("package_file_set_mismatch")
    if tuple(contract.get("required_gates", [])) != EXPECTED_GATES:
        errors.append("required_gate_set_mismatch")
    if (
        contract.get("scientific_claim_ready") is not False
        or contract.get("authority_state") != "VIEW_ONLY"
        or contract.get("raw_payloads_included") is not False
        or contract.get("hosted_environment_validated") is not False
        or contract.get("hosted_release_ready") is not False
        or contract.get("independent_assistive_technology_review_complete")
        is not False
        or contract.get("tls_validated") is not False
        or contract.get("release_authorized") is not False
    ):
        errors.append("contract_authority_boundary_drift")
    policy = contract.get("status_policy")
    if (
        not isinstance(policy, dict)
        or policy.get("release_requires_all_gates_pass") is not True
        or policy.get("go_state") != "GO_HOSTED_RELEASE"
        or policy.get("no_go_state") != "NO_GO_HOSTED_RELEASE"
    ):
        errors.append("status_policy_invalid")
    runtime = contract.get("loopback_runtime")
    if not isinstance(runtime, dict):
        errors.append("loopback_runtime_policy_missing")
    else:
        hosts = runtime.get("allowed_bind_hosts")
        headers = runtime.get("required_response_headers")
        negative = runtime.get("required_negative_checks")
        if (
            not isinstance(hosts, list)
            or not hosts
            or any(host not in {"127.0.0.1", "localhost"} for host in hosts)
        ):
            errors.append("loopback_bind_policy_invalid")
        if not isinstance(headers, dict) or len(headers) < 8 or any(
            not isinstance(name, str) or not isinstance(value, str)
            for name, value in headers.items()
        ):
            errors.append("required_response_headers_invalid")
        if negative != {
            "non_allowlisted_path_status": 404,
            "post_method_status": 405,
        }:
            errors.append("runtime_negative_check_policy_invalid")
    return {"valid": not errors, "errors": sorted(errors)}


def build_neural_atlas_release_review(
    *,
    repo_root: Path,
    bundle_manifest: dict[str, Any],
    runtime_probe: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    contract_validation = validate_neural_atlas_release_review_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            "invalid Neural Atlas release-review contract: "
            + ", ".join(contract_validation["errors"])
        )
    _validate_bundle_manifest(bundle_manifest)
    product_contract = load_json_object(repo_root / PRODUCT_PROOF_CONTRACT_PATH)
    product_report = build_product_proof_report(
        repo_root=repo_root,
        contract=product_contract,
    )
    product_validation = validate_product_proof_report(
        report=product_report,
        repo_root=repo_root,
        contract=product_contract,
    )
    runtime_validation = validate_neural_atlas_runtime_probe(
        probe=runtime_probe,
        bundle_manifest=bundle_manifest,
        release_contract=contract,
    )
    hosted_preregistration = load_json_object(
        repo_root / HOSTED_PREREGISTRATION_CONTRACT_PATH
    )
    hosted_preregistration_validation = (
        validate_hosted_release_preregistration_contract(hosted_preregistration)
    )
    if not hosted_preregistration_validation["valid"]:
        raise ValueError("invalid Neural Atlas hosted-release preregistration")
    accessibility_audit = next(
        item
        for item in product_report["audits"]
        if item["audit_id"] == "static_accessibility"
    )
    gates = [
        _gate(
            "static_product_acceptance",
            status=(
                "PASS"
                if product_validation["valid"]
                and product_report["product_acceptance_ready"] is True
                else "FAIL"
            ),
            evidence={
                "product_proof_report_id": product_report["report_id"],
                "audit_summary": product_report["audit_summary"],
                "recommendation": product_report["go_no_go_recommendation"],
                "product_acceptance_ready": product_report[
                    "product_acceptance_ready"
                ],
            },
        ),
        _gate(
            "exact_bundle_integrity",
            status="PASS",
            evidence={
                "bundle_id": bundle_manifest["bundle_id"],
                "route_count": len(bundle_manifest["routes"]),
                "html_sha256": bundle_manifest["html_sha256"],
                "authority_state": bundle_manifest["authority_state"],
            },
        ),
        _gate(
            "loopback_runtime_behavior",
            status="PASS" if runtime_validation["valid"] else "FAIL",
            evidence={
                "runtime_probe_schema_version": runtime_probe.get("schema_version"),
                "runtime_class": runtime_probe.get("runtime_class"),
                "route_count": runtime_validation["route_count"],
                "negative_checks": runtime_probe.get("negative_checks"),
                "tls_validated": False,
                "hosted_environment_validated": False,
            },
            blockers=runtime_validation["errors"],
        ),
        _gate(
            "automated_accessibility_contract",
            status="PASS" if accessibility_audit["status"] == "PASS" else "FAIL",
            evidence={
                "audit_id": accessibility_audit["audit_id"],
                "finding_count": accessibility_audit["finding_count"],
                "scope": "static_contract_checks_not_assistive_technology_certification",
            },
            blockers=accessibility_audit["findings"],
        ),
        _gate(
            "independent_assistive_technology_review",
            status="BLOCKED",
            evidence={
                "review_protocol_frozen": True,
                "required_environment_count": len(
                    hosted_preregistration["independent_accessibility_review"][
                        "required_environments"
                    ]
                ),
                "review_complete": False,
                "reviewer_independence_verified": False,
                "screen_reader_matrix_executed": False,
                "keyboard_only_review_executed": False,
            },
            blockers=["independent_assistive_technology_review_not_performed"],
        ),
        _gate(
            "hosted_environment_validation",
            status="BLOCKED",
            evidence={
                "hosting_target_selected": True,
                "hosting_provider": hosted_preregistration["selected_host"][
                    "provider"
                ],
                "deployment_class": hosted_preregistration["selected_host"][
                    "deployment_class"
                ],
                "deployment_package_ready": True,
                "tls_validated": False,
                "cdn_or_edge_headers_validated": False,
                "hosted_runtime_telemetry_collected": False,
            },
            blockers=["protected_preview_not_deployed_or_validated"],
        ),
        _gate(
            "release_authority",
            status="BLOCKED",
            evidence={
                "release_authorized": False,
                "production_deployment_authorized": False,
                "scientific_claim_ready": False,
            },
            blockers=["release_authority_not_granted"],
        ),
    ]
    failed = [gate["gate_id"] for gate in gates if gate["status"] == "FAIL"]
    blocked = [gate["gate_id"] for gate in gates if gate["status"] == "BLOCKED"]
    all_pass = not failed and not blocked
    recommendation = (
        contract["status_policy"]["go_state"]
        if all_pass
        else contract["status_policy"]["no_go_state"]
    )
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_id": "neural_atlas_pre_release_readiness_review_v1",
        "created_at": CREATED_AT,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "contract_ref": CONTRACT_PATH.as_posix(),
        "bundle_id": bundle_manifest["bundle_id"],
        "runtime_probe_sha256": _json_sha256(runtime_probe),
        "gates": gates,
        "gate_summary": {
            "pass_count": sum(gate["status"] == "PASS" for gate in gates),
            "fail_count": len(failed),
            "blocked_count": len(blocked),
            "failed_gate_ids": failed,
            "blocked_gate_ids": blocked,
        },
        "recommendation": recommendation,
        "local_pre_release_runtime_ready": not failed,
        "hosted_environment_validated": False,
        "independent_assistive_technology_review_complete": False,
        "hosted_release_ready": False,
        "tls_validated": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "next_required_slice": (
            "authorize_protected_preview_deployment_and_schedule_independent_review"
        ),
        "limitations": [
            "The runtime probe exercises a hardened loopback server, not a hosted environment.",
            "Automated accessibility-contract checks are not independent assistive-technology certification.",
            "Vercel protected-preview selection and packaging do not establish a hosted environment.",
            "No TLS, CDN, edge-cache, hosted telemetry, or production rollback behavior is validated.",
            "This review grants no release, production-deployment, execution, or scientific authority.",
        ],
    }


def validate_neural_atlas_release_review(
    *,
    report: dict[str, Any],
    repo_root: Path,
    bundle_manifest: dict[str, Any],
    runtime_probe: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    expected = build_neural_atlas_release_review(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        runtime_probe=runtime_probe,
        contract=contract,
    )
    if report != expected:
        errors.append("release_review_not_exact_regeneration")
    if (
        report.get("hosted_environment_validated") is not False
        or report.get("independent_assistive_technology_review_complete") is not False
        or report.get("hosted_release_ready") is not False
        or report.get("tls_validated") is not False
        or report.get("release_authorized") is not False
        or report.get("scientific_claim_ready") is not False
        or report.get("authority_state") != "VIEW_ONLY"
        or report.get("raw_payloads_included") is not False
    ):
        errors.append("release_review_authority_boundary_drift")
    return {
        "valid": not errors,
        "errors": sorted(errors),
        "recommendation": report.get("recommendation"),
        "local_pre_release_runtime_ready": report.get(
            "local_pre_release_runtime_ready"
        ),
        "hosted_release_ready": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def render_release_review_markdown(report: dict[str, Any]) -> str:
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
    return f"""# Neural Atlas v1 pre-release readiness review

Recommendation: `{report['recommendation']}`

Local pre-release runtime ready: `{str(report['local_pre_release_runtime_ready']).lower()}`

This is a loopback runtime and governance review. It is not hosted-runtime,
assistive-technology-certification, release, production, or scientific evidence.

## Gate results

| Gate | Status | Blockers |
| --- | --- | ---: |
{rows}

## Open blockers

{blockers}

## Next required slice

`{report['next_required_slice']}`

## Limitations

{limitations}
"""


def render_local_runtime_launch_instructions() -> str:
    return """# Neural Atlas v1 hardened local runtime

Status: loopback-only pre-release runtime; not a hosted or production release.

1. Generate and validate the exact Neural Atlas bundle outside Git.
2. Load `protocols/product_contracts/neural_atlas_release_review_v1.json`.
3. Call `serve_neural_atlas_bundle` with the repository root, validated bundle
   directory, release contract, `bind_host="127.0.0.1"`, and an explicit port.
4. Open the returned loopback URL and perform the review.
5. Stop the context-managed server when review is complete.

The server refuses non-loopback binds, non-allowlisted paths, and unsupported
POST requests. It serves the exact validated package with the frozen security
headers. This does not validate TLS, hosting, CDN behavior, telemetry, release
authority, or production readiness.
"""


def _validation_receipt(
    *,
    report: dict[str, Any],
    report_markdown: str,
    launch_markdown: str,
    runtime_probe: dict[str, Any],
    repo_root: Path,
    bundle_manifest: dict[str, Any],
    contract: dict[str, Any],
) -> dict[str, Any]:
    review_validation = validate_neural_atlas_release_review(
        report=report,
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        runtime_probe=runtime_probe,
        contract=contract,
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "report_id": report.get("report_id"),
        "review_validation": review_validation,
        "content_sha256": {
            "local_runtime_launch.md": _sha256_text(launch_markdown),
            "release_review.json": _json_sha256(report),
            "release_review.md": _sha256_text(report_markdown),
            "runtime_probe.json": _json_sha256(runtime_probe),
        },
        "valid": review_validation["valid"],
        "hosted_release_ready": False,
        "release_authorized": False,
        "scientific_claim_ready": False,
    }


def write_neural_atlas_release_review_package(
    *, repo_root: Path, bundle_dir: Path, output_dir: Path
) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("release-review output directory must be absent or empty")
    else:
        output_dir.mkdir(parents=True)
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
    )
    contract = load_json_object(repo_root / CONTRACT_PATH)
    runtime_probe = run_neural_atlas_runtime_probe(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
        release_contract=contract,
    )
    report = build_neural_atlas_release_review(
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        runtime_probe=runtime_probe,
        contract=contract,
    )
    report_markdown = render_release_review_markdown(report)
    launch_markdown = render_local_runtime_launch_instructions()
    receipt = _validation_receipt(
        report=report,
        report_markdown=report_markdown,
        launch_markdown=launch_markdown,
        runtime_probe=runtime_probe,
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        contract=contract,
    )
    if receipt["valid"] is not True:
        raise ValueError("refuse to write invalid Neural Atlas release review")
    write_json_object(output_dir / "runtime_probe.json", runtime_probe)
    write_json_object(output_dir / "release_review.json", report)
    (output_dir / "release_review.md").write_text(report_markdown)
    (output_dir / "local_runtime_launch.md").write_text(launch_markdown)
    write_json_object(output_dir / "validation.json", receipt)
    return report


def load_neural_atlas_release_review_package(
    *, repo_root: Path, bundle_dir: Path, review_dir: Path
) -> dict[str, Any]:
    if not review_dir.is_dir():
        raise ValueError("release-review package directory is missing")
    paths = list(review_dir.iterdir())
    if {path.name for path in paths} != set(PACKAGE_FILE_SET):
        raise ValueError("release-review package file set mismatch")
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("release-review package contains unsafe paths")
    bundle_manifest = load_neural_atlas_bundle(
        repo_root=repo_root,
        bundle_dir=bundle_dir,
    )
    contract = load_json_object(repo_root / CONTRACT_PATH)
    runtime_probe = load_json_object(review_dir / "runtime_probe.json")
    report = load_json_object(review_dir / "release_review.json")
    report_markdown = (review_dir / "release_review.md").read_text()
    launch_markdown = (review_dir / "local_runtime_launch.md").read_text()
    receipt = load_json_object(review_dir / "validation.json")
    expected_receipt = _validation_receipt(
        report=report,
        report_markdown=report_markdown,
        launch_markdown=launch_markdown,
        runtime_probe=runtime_probe,
        repo_root=repo_root,
        bundle_manifest=bundle_manifest,
        contract=contract,
    )
    if receipt != expected_receipt or receipt.get("valid") is not True:
        raise ValueError("release-review validation receipt is stale or invalid")
    if report_markdown != render_release_review_markdown(report):
        raise ValueError("release-review Markdown is not exact regeneration")
    if launch_markdown != render_local_runtime_launch_instructions():
        raise ValueError("release-review launch instructions drift")
    return report
