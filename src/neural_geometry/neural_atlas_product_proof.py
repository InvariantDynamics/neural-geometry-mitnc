from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    load_json_object,
    write_json_object,
)
from neural_geometry.known_geometry_stage2g_v3_failure_review import (
    FAILURE_REVIEW_PATH,
    GENERATOR_SOURCE_PATH,
    build_failure_review,
)
from neural_geometry.neural_atlas_bundle import (
    CONTRACT_PATH as BUNDLE_CONTRACT_PATH,
    build_neural_atlas_bundle,
    validate_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_atlas_tomology import (
    CONTRACT_PATH as ATLAS_CONTRACT_PATH,
    build_atlas_tomology_read_model,
    render_atlas_tomology_instruments,
    validate_atlas_tomology_contract,
    validate_atlas_tomology_html,
    validate_atlas_tomology_read_model,
)
from neural_geometry.neural_atlas_frame_shadow import (
    CONTRACT_PATH as FRAME_CONTRACT_PATH,
    build_frame_shadow_read_model,
    render_frame_shadow_instruments,
    validate_frame_shadow_contract,
    validate_frame_shadow_html,
    validate_frame_shadow_read_model,
)
from neural_geometry.neural_atlas_reconstruction_playback import (
    CONTRACT_PATH as RECONSTRUCTION_CONTRACT_PATH,
    build_reconstruction_playback_read_model,
    render_reconstruction_playback,
    validate_reconstruction_playback_contract,
    validate_reconstruction_playback_html,
    validate_reconstruction_playback_read_model,
)
from neural_geometry.neural_atlas_ui import (
    CONTRACT_PATH as UI_CONTRACT_PATH,
    build_stage2g_v3_failure_read_model,
    build_ui_state_gallery_read_model,
    render_evidence_cockpit,
    validate_evidence_cockpit_html,
    validate_neural_atlas_read_model,
    validate_read_model_contract,
)

CONTRACT_PATH = Path("protocols/product_contracts/neural_atlas_product_proof_v1.json")
FRAME_FIXTURE_PATH = Path("tests/fixtures/neural_atlas/frame_shadow_gallery_v1.json")
ATLAS_FIXTURE_PATH = Path("tests/fixtures/neural_atlas/atlas_tomology_gallery_v1.json")
RECONSTRUCTION_FIXTURE_PATH = Path(
    "tests/fixtures/neural_atlas/reconstruction_playback_gallery_v1.json"
)
STATE_GALLERY_PATH = Path("tests/fixtures/neural_atlas/ui_state_gallery_v1.json")

CONTRACT_SCHEMA_VERSION = "sno.neural_atlas_product_proof_contract.v1"
REPORT_SCHEMA_VERSION = "sno.neural_atlas_product_proof_report.v1"
VALIDATION_SCHEMA_VERSION = "sno.neural_atlas_product_proof_validation.v1"
EVIDENCE_CLASS = "NEURAL_ATLAS_STATIC_PRODUCT_PROOF_REVIEW"
CLAIM_CLASSIFICATION = (
    "static_product_proof_not_measurement_model_scientific_or_release_evidence"
)
CREATED_AT = "2026-08-07T00:00:00Z"
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
SURFACE_IDS = (
    "evidence_cockpit",
    "frame_shadow",
    "atlas_tomology",
    "reconstruction_playback",
)
PACKAGE_FILE_SET = (
    "local_launch.md",
    "product_proof_report.json",
    "product_proof_report.md",
    "validation.json",
)


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if isinstance(item, str) and item]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _audit(audit_id: str, findings: list[str], evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "audit_id": audit_id,
        "status": "PASS" if not findings else "FAIL",
        "finding_count": len(findings),
        "findings": sorted(findings),
        "evidence": evidence,
    }


def validate_product_proof_contract(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract.get("schema_version") != CONTRACT_SCHEMA_VERSION:
        errors.append("contract_schema_version_mismatch")
    if contract.get("report_schema_version") != REPORT_SCHEMA_VERSION:
        errors.append("report_schema_version_mismatch")
    if contract.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("evidence_class_mismatch")
    if contract.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("claim_classification_mismatch")
    if contract.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_authority_must_be_false")
    if contract.get("authority_state") != "VIEW_ONLY":
        errors.append("authority_state_must_be_view_only")
    if contract.get("raw_payloads_included") is not False:
        errors.append("raw_payloads_must_be_excluded")
    if contract.get("browser_network_access") is not False:
        errors.append("browser_network_access_must_be_false")
    if contract.get("bundle_contract_ref") != BUNDLE_CONTRACT_PATH.as_posix():
        errors.append("bundle_contract_ref_mismatch")
    if tuple(_string_list(contract.get("package_file_set"))) != PACKAGE_FILE_SET:
        errors.append("package_file_set_mismatch")

    screens = _string_list(contract.get("required_screens"))
    if len(screens) != 7 or len(set(screens)) != 7:
        errors.append("required_screen_set_invalid")
    surface_map = contract.get("surface_screen_map")
    if not isinstance(surface_map, dict) or set(surface_map) != set(SURFACE_IDS):
        errors.append("surface_screen_map_invalid")
    else:
        mapped = [screen for value in surface_map.values() for screen in _string_list(value)]
        if Counter(mapped) != Counter(screens):
            errors.append("surface_screen_coverage_mismatch")

    snapshots = contract.get("expected_snapshot_sha256")
    if not isinstance(snapshots, dict) or set(snapshots) != set(SURFACE_IDS):
        errors.append("snapshot_set_invalid")
    elif any(
        not isinstance(value, str) or not DIGEST_RE.fullmatch(value)
        for value in snapshots.values()
    ):
        errors.append("snapshot_digest_invalid")

    audits = _string_list(contract.get("required_audits"))
    if len(audits) != 9 or len(set(audits)) != 9:
        errors.append("required_audit_set_invalid")
    binding_field_sets = contract.get("required_binding_field_sets")
    if (
        not isinstance(binding_field_sets, list)
        or len(binding_field_sets) != 2
        or any(
            not isinstance(item, list)
            or not item
            or len(_string_list(item)) != len(set(_string_list(item)))
            for item in binding_field_sets
        )
    ):
        errors.append("required_binding_field_sets_invalid")

    policy = contract.get("go_no_go_policy")
    if not isinstance(policy, dict):
        errors.append("go_no_go_policy_missing")
    elif (
        policy.get("broader_implementation_requires_all_audits_pass") is not True
        or policy.get("broader_implementation_requires_single_bundle_navigation")
        is not True
        or policy.get("current_single_bundle_navigation_implemented") is not True
        or policy.get("go_recommendation_does_not_grant_authority") is not True
        or policy.get("no_go_state") != "NO_GO_BROADER_IMPLEMENTATION"
        or policy.get("pass_state") != "GO_BROADER_IMPLEMENTATION"
    ):
        errors.append("go_no_go_policy_drift")

    budgets = contract.get("performance_budgets")
    if not isinstance(budgets, dict) or any(
        not isinstance(budgets.get(key), int) or budgets[key] < 0
        for key in (
            "maximum_individual_html_bytes",
            "maximum_total_html_bytes",
            "maximum_external_resource_count",
        )
    ):
        errors.append("performance_budget_invalid")
    return {"valid": not errors, "errors": sorted(errors)}


def collect_product_proof_surfaces(*, repo_root: Path) -> dict[str, dict[str, Any]]:
    ui_contract = load_json_object(repo_root / UI_CONTRACT_PATH)
    failure_review = build_failure_review(
        failure_review_text=(repo_root / FAILURE_REVIEW_PATH).read_text(),
        generator_source_text=(repo_root / GENERATOR_SOURCE_PATH).read_text(),
    )
    ui_model = build_stage2g_v3_failure_read_model(
        failure_review=failure_review,
        contract=ui_contract,
    )
    ui_html = render_evidence_cockpit(ui_model)

    frame_contract = load_json_object(repo_root / FRAME_CONTRACT_PATH)
    frame_fixture = load_json_object(repo_root / FRAME_FIXTURE_PATH)
    frame_model = build_frame_shadow_read_model(
        fixture=frame_fixture,
        contract=frame_contract,
    )
    frame_html = render_frame_shadow_instruments(frame_model)

    atlas_contract = load_json_object(repo_root / ATLAS_CONTRACT_PATH)
    atlas_fixture = load_json_object(repo_root / ATLAS_FIXTURE_PATH)
    atlas_model = build_atlas_tomology_read_model(
        fixture=atlas_fixture,
        contract=atlas_contract,
    )
    atlas_html = render_atlas_tomology_instruments(atlas_model)

    reconstruction_contract = load_json_object(repo_root / RECONSTRUCTION_CONTRACT_PATH)
    reconstruction_fixture = load_json_object(repo_root / RECONSTRUCTION_FIXTURE_PATH)
    reconstruction_model = build_reconstruction_playback_read_model(
        fixture=reconstruction_fixture,
        contract=reconstruction_contract,
    )
    reconstruction_html = render_reconstruction_playback(reconstruction_model)

    return {
        "evidence_cockpit": {
            "html": ui_html,
            "read_model": ui_model,
            "contract_validation": validate_read_model_contract(ui_contract),
            "read_model_validation": validate_neural_atlas_read_model(
                ui_model, ui_contract
            ),
            "html_validation": validate_evidence_cockpit_html(
                ui_html,
                read_model=ui_model,
                contract=ui_contract,
            ),
        },
        "frame_shadow": {
            "html": frame_html,
            "read_model": frame_model,
            "contract_validation": validate_frame_shadow_contract(frame_contract),
            "read_model_validation": validate_frame_shadow_read_model(
                frame_model,
                contract=frame_contract,
                fixture=frame_fixture,
            ),
            "html_validation": validate_frame_shadow_html(
                frame_html,
                read_model=frame_model,
                contract=frame_contract,
                fixture=frame_fixture,
            ),
        },
        "atlas_tomology": {
            "html": atlas_html,
            "read_model": atlas_model,
            "contract_validation": validate_atlas_tomology_contract(atlas_contract),
            "read_model_validation": validate_atlas_tomology_read_model(
                atlas_model,
                contract=atlas_contract,
                fixture=atlas_fixture,
            ),
            "html_validation": validate_atlas_tomology_html(
                atlas_html,
                read_model=atlas_model,
                contract=atlas_contract,
                fixture=atlas_fixture,
            ),
        },
        "reconstruction_playback": {
            "html": reconstruction_html,
            "read_model": reconstruction_model,
            "contract_validation": validate_reconstruction_playback_contract(
                reconstruction_contract
            ),
            "read_model_validation": validate_reconstruction_playback_read_model(
                reconstruction_model,
                contract=reconstruction_contract,
                fixture=reconstruction_fixture,
            ),
            "html_validation": validate_reconstruction_playback_html(
                reconstruction_html,
                read_model=reconstruction_model,
                contract=reconstruction_contract,
                fixture=reconstruction_fixture,
            ),
        },
    }


def _fixture_state_audit(
    *, repo_root: Path, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    ui_contract = load_json_object(repo_root / UI_CONTRACT_PATH)
    state_fixture = load_json_object(repo_root / STATE_GALLERY_PATH)
    gallery = build_ui_state_gallery_read_model(
        state_fixture=state_fixture,
        contract=ui_contract,
    )
    gallery_html = render_evidence_cockpit(gallery)
    gallery_html_validation = validate_evidence_cockpit_html(
        gallery_html,
        read_model=gallery,
        contract=ui_contract,
    )
    expected = contract["fixture_expectations"]
    observed_gate = sorted(
        {str(item.get("gate_outcome")) for item in _dict_list(gallery.get("gate_cells"))}
    )
    observed_validity = sorted(
        {
            str(item.get("artifact_validity"))
            for item in _dict_list(gallery.get("gate_cells"))
        }
    )
    observed_reconstruction = sorted(
        {
            str(item.get("case_state"))
            for item in _dict_list(
                surfaces["reconstruction_playback"]["read_model"].get("cases")
            )
        }
    )
    findings: list[str] = []
    for label, observed, required in (
        ("gate_outcome", observed_gate, _string_list(expected.get("gate_outcomes"))),
        (
            "artifact_validity",
            observed_validity,
            _string_list(expected.get("artifact_validity_states")),
        ),
        (
            "reconstruction_case",
            observed_reconstruction,
            _string_list(expected.get("reconstruction_case_states")),
        ),
    ):
        for missing in sorted(set(required) - set(observed)):
            findings.append(f"missing_fixture_state:{label}:{missing}")
    if gallery_html_validation["valid"] is not True:
        findings.append("state_gallery_not_renderable")
    return _audit(
        "fixture_state_coverage",
        findings,
        {
            "gate_outcomes": observed_gate,
            "artifact_validity_states": observed_validity,
            "reconstruction_case_states": observed_reconstruction,
            "state_gallery_html_valid": gallery_html_validation["valid"],
            "state_gallery_html_sha256": _sha256_text(gallery_html),
        },
    )


def _snapshot_audit(
    *, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    expected = contract["expected_snapshot_sha256"]
    observed = {
        surface_id: _sha256_text(str(surface["html"]))
        for surface_id, surface in surfaces.items()
    }
    findings = [
        f"snapshot_digest_mismatch:{surface_id}"
        for surface_id in SURFACE_IDS
        if observed[surface_id] != expected[surface_id]
    ]
    return _audit(
        "snapshot_regression",
        findings,
        {"expected_sha256": expected, "observed_sha256": observed},
    )


def _accessibility_audit(
    *, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    requirements = contract["accessibility_requirements"]
    minimum_tables = requirements["minimum_table_counts"]
    findings: list[str] = []
    evidence: dict[str, Any] = {}
    nav_label = f'aria-label="{requirements["navigation_accessible_name"]}"'
    for surface_id, surface in surfaces.items():
        html = str(surface["html"])
        lower = html.lower()
        table_count = lower.count("<table")
        role_button_count = lower.count('role="button"')
        keyboard_parity = role_button_count == 0 or (
            lower.count('tabindex="0"') >= role_button_count
            and "addeventlistener('keydown'" in lower
            and re.search(r"event\.key\s*===\s*['\"]enter['\"]", lower) is not None
            and re.search(r"event\.key\s*===\s*['\"] ['\"]", lower) is not None
        )
        checks = {
            "doctype": lower.startswith("<!doctype html>"),
            "document_language": '<html lang="en"' in lower,
            "main_landmark": "<main" in lower,
            "named_navigation": nav_label.lower() in lower,
            "live_inspector": 'aria-live="polite"' in lower,
            "reduced_motion": "prefers-reduced-motion" in lower,
            "content_security_policy": "content-security-policy" in lower,
            "custom_role_button_count": role_button_count,
            "custom_control_keyboard_parity": keyboard_parity,
            "table_count": table_count,
        }
        evidence[surface_id] = checks
        for check_id, passed in checks.items():
            if check_id in {"table_count", "custom_role_button_count"}:
                continue
            if passed is not True:
                findings.append(f"accessibility_check_failed:{surface_id}:{check_id}")
        if table_count < int(minimum_tables[surface_id]):
            findings.append(f"table_equivalent_count_below_minimum:{surface_id}")
    return _audit("static_accessibility", findings, evidence)


def _offline_audit(
    *, surfaces: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], int]:
    findings: list[str] = []
    evidence: dict[str, Any] = {}
    total_external = 0
    patterns = {
        "http": "http://",
        "https": "https://",
        "fetch": "fetch(",
        "xhr": "xmlhttprequest",
        "script_src": "<script src=",
        "stylesheet_link": '<link rel="stylesheet"',
        "iframe": "<iframe",
        "object": "<object",
        "embed": "<embed",
    }
    for surface_id, surface in surfaces.items():
        lower = str(surface["html"]).lower()
        hits = sorted(name for name, token in patterns.items() if token in lower)
        csp = "content-security-policy" in lower and "default-src 'none'" in lower
        evidence[surface_id] = {"external_or_network_tokens": hits, "static_csp": csp}
        total_external += len(hits)
        findings.extend(f"offline_token_present:{surface_id}:{hit}" for hit in hits)
        if not csp:
            findings.append(f"static_csp_missing:{surface_id}")
    return _audit("offline_network", findings, evidence), total_external


def _performance_audit(
    *, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]], external_count: int
) -> dict[str, Any]:
    budgets = contract["performance_budgets"]
    sizes = {
        surface_id: len(str(surface["html"]).encode("utf-8"))
        for surface_id, surface in surfaces.items()
    }
    total = sum(sizes.values())
    findings: list[str] = []
    for surface_id, size in sizes.items():
        if size > int(budgets["maximum_individual_html_bytes"]):
            findings.append(f"individual_html_budget_exceeded:{surface_id}")
    if total > int(budgets["maximum_total_html_bytes"]):
        findings.append("total_html_budget_exceeded")
    if external_count > int(budgets["maximum_external_resource_count"]):
        findings.append("external_resource_budget_exceeded")
    return _audit(
        "static_performance",
        findings,
        {
            "surface_html_bytes": sizes,
            "total_html_bytes": total,
            "external_resource_count": external_count,
            "budgets": budgets,
        },
    )


def _traceability_audit(
    *, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    required_sets = [
        set(_string_list(item))
        for item in contract.get("required_binding_field_sets", [])
        if isinstance(item, list)
    ]
    findings: list[str] = []
    evidence: dict[str, Any] = {}
    for surface_id, surface in surfaces.items():
        bindings = _dict_list(surface["read_model"].get("source_bindings"))
        contract_valid = surface["contract_validation"].get("valid") is True
        model_valid = surface["read_model_validation"].get("valid") is True
        html_valid = surface["html_validation"].get("valid") is True
        incomplete = [
            str(item.get("source_binding_id", "unknown"))
            for item in bindings
            if not any(required.issubset(item) for required in required_sets)
        ]
        evidence[surface_id] = {
            "binding_count": len(bindings),
            "contract_valid": contract_valid,
            "read_model_valid": model_valid,
            "html_valid": html_valid,
            "incomplete_binding_ids": sorted(incomplete),
        }
        if not contract_valid:
            findings.append(f"source_contract_invalid:{surface_id}")
        if not model_valid:
            findings.append(f"read_model_invalid:{surface_id}")
        if not html_valid:
            findings.append(f"html_invalid:{surface_id}")
        if not bindings:
            findings.append(f"source_bindings_missing:{surface_id}")
        findings.extend(
            f"source_binding_incomplete:{surface_id}:{binding_id}"
            for binding_id in incomplete
        )
    return _audit("scientific_traceability", findings, evidence)


def _claim_language_audit(
    *, contract: dict[str, Any], surfaces: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    requirements = contract["claim_language_requirements"]
    forbidden = [item.lower() for item in _string_list(requirements["prohibited_assertions"])]
    boundaries = requirements["required_boundaries"]
    findings: list[str] = []
    evidence: dict[str, Any] = {}
    for surface_id, surface in surfaces.items():
        html = str(surface["html"])
        lower = html.lower()
        hits = sorted(token for token in forbidden if token in lower)
        boundary = str(boundaries[surface_id])
        boundary_present = boundary in html
        evidence[surface_id] = {
            "prohibited_assertion_hits": hits,
            "required_boundary": boundary,
            "required_boundary_present": boundary_present,
        }
        findings.extend(f"prohibited_claim_assertion:{surface_id}:{hit}" for hit in hits)
        if not boundary_present:
            findings.append(f"required_claim_boundary_missing:{surface_id}")
    return _audit("claim_language", findings, evidence)


def render_local_launch_instructions() -> str:
    return """# Neural Atlas v1 local packaging and launch

Status: `VIEW_ONLY`; static product-proof instructions, not a hosted release.

1. Generate the consolidated workspace into an absent or empty directory outside Git
   with `write_neural_atlas_bundle`.
2. Validate the exact seven-file package with `load_neural_atlas_bundle` before
   launch.
3. Serve only that validated directory locally:

   `python3 -m http.server 8765 --bind 127.0.0.1 --directory /absolute/path/to/package`

4. Open `http://127.0.0.1:8765/` and keep browser outbound networking disabled.
5. Stop the local server after review. Do not copy raw artifacts into the package.

The consolidated bundle provides all seven primary screens from one versioned,
offline navigation shell. Its static product-acceptance result does not grant
scientific, execution, hosted-release, or production authority.
"""


def build_product_proof_report(
    *, repo_root: Path, contract: dict[str, Any]
) -> dict[str, Any]:
    contract_validation = validate_product_proof_contract(contract)
    if not contract_validation["valid"]:
        raise ValueError(
            "invalid Neural Atlas product-proof contract: "
            + ", ".join(contract_validation["errors"])
        )
    surfaces = collect_product_proof_surfaces(repo_root=repo_root)
    bundle_contract = load_json_object(repo_root / BUNDLE_CONTRACT_PATH)
    bundle = build_neural_atlas_bundle(
        contract=bundle_contract,
        surfaces=surfaces,
    )
    bundle_validation = validate_neural_atlas_bundle(
        contract=bundle_contract,
        surfaces=surfaces,
        bundle=bundle,
    )
    offline_audit, external_count = _offline_audit(surfaces=surfaces)
    audits = [
        _fixture_state_audit(repo_root=repo_root, contract=contract, surfaces=surfaces),
        _snapshot_audit(contract=contract, surfaces=surfaces),
        _accessibility_audit(contract=contract, surfaces=surfaces),
        offline_audit,
        _performance_audit(
            contract=contract,
            surfaces=surfaces,
            external_count=external_count,
        ),
        _traceability_audit(contract=contract, surfaces=surfaces),
        _claim_language_audit(contract=contract, surfaces=surfaces),
        _audit(
            "local_packaging_launch",
            [],
            {
                "instructions_sha256": _sha256_text(render_local_launch_instructions()),
                "outside_git_required": True,
                "validated_package_required": True,
            },
        ),
        _audit(
            "single_bundle_navigation",
            [] if bundle_validation["valid"] else bundle_validation["errors"],
            {
                "required_screens": contract["required_screens"],
                "bundle_contract_ref": BUNDLE_CONTRACT_PATH.as_posix(),
                "bundle_id": bundle["manifest"]["bundle_id"],
                "route_count": bundle_validation.get("route_count"),
                "screen_count": bundle_validation.get("screen_count"),
                "total_html_bytes": bundle_validation.get("total_html_bytes"),
                "single_bundle_navigation_implemented": bundle_validation["valid"],
            },
        ),
    ]
    failed = [item["audit_id"] for item in audits if item["status"] == "FAIL"]
    recommendation = (
        contract["go_no_go_policy"]["pass_state"]
        if not failed
        else contract["go_no_go_policy"]["no_go_state"]
    )
    snapshot_digests = {
        surface_id: _sha256_text(str(surface["html"]))
        for surface_id, surface in surfaces.items()
    }
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "report_id": "neural_atlas_product_proof_review_v1",
        "created_at": CREATED_AT,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "raw_payloads_included": False,
        "research_recomputation_performed": False,
        "browser_network_access_required": False,
        "contract_ref": CONTRACT_PATH.as_posix(),
        "required_screens": contract["required_screens"],
        "surface_snapshot_sha256": snapshot_digests,
        "audits": audits,
        "audit_summary": {
            "pass_count": sum(item["status"] == "PASS" for item in audits),
            "fail_count": sum(item["status"] == "FAIL" for item in audits),
            "failed_audit_ids": failed,
        },
        "go_no_go_recommendation": recommendation,
        "broader_implementation_authorized": False,
        "product_acceptance_ready": not failed,
        "next_required_slice": (
            "external_host_selection_and_independent_accessibility_review"
            if not failed
            else "repair_failed_static_product_audits"
        ),
        "limitations": [
            "Static accessibility checks are not an assistive-technology certification.",
            "Performance checks are deterministic byte budgets, not hosted runtime telemetry.",
            "The review consumes validated metadata-only fixtures and does not validate scientific claims.",
            "GO_BROADER_IMPLEMENTATION is a product recommendation, not execution, hosted-release, or production authority.",
        ],
    }


def validate_product_proof_report(
    *, report: dict[str, Any], repo_root: Path, contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    contract_validation = validate_product_proof_contract(contract)
    if not contract_validation["valid"]:
        errors.append("contract_invalid")
    if report.get("schema_version") != REPORT_SCHEMA_VERSION:
        errors.append("report_schema_version_mismatch")
    if report.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("report_evidence_class_mismatch")
    if report.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("report_claim_classification_mismatch")
    if (
        report.get("scientific_claim_ready") is not False
        or report.get("authority_state") != "VIEW_ONLY"
        or report.get("raw_payloads_included") is not False
        or report.get("research_recomputation_performed") is not False
        or report.get("broader_implementation_authorized") is not False
    ):
        errors.append("report_authority_boundary_drift")
    expected = build_product_proof_report(repo_root=repo_root, contract=contract)
    if report != expected:
        errors.append("report_not_exact_regeneration")
    return {
        "valid": not errors,
        "errors": sorted(errors),
        "go_no_go_recommendation": report.get("go_no_go_recommendation"),
        "product_acceptance_ready": report.get("product_acceptance_ready"),
        "scientific_claim_ready": False,
    }


def render_product_proof_markdown(report: dict[str, Any]) -> str:
    rows = "\n".join(
        f"| `{item['audit_id']}` | `{item['status']}` | {item['finding_count']} |"
        for item in _dict_list(report.get("audits"))
    )
    blockers = "\n".join(
        f"- `{item}`" for item in report["audit_summary"]["failed_audit_ids"]
    ) or "- None"
    limitations = "\n".join(f"- {item}" for item in _string_list(report.get("limitations")))
    return f"""# Neural Atlas v1 product-proof review

Recommendation: `{report['go_no_go_recommendation']}`

This is a static, metadata-only product review. It is not measurement, model,
scientific, hosted-runtime, accessibility-certification, or release evidence.

## Audit results

| Audit | Status | Findings |
| --- | --- | ---: |
{rows}

## Blocking audits

{blockers}

## Next required slice

`{report['next_required_slice']}`

## Limitations

{limitations}
"""


def _validation_receipt(
    *, repo_root: Path, report: dict[str, Any], report_markdown: str, launch_markdown: str
) -> dict[str, Any]:
    contract = load_json_object(repo_root / CONTRACT_PATH)
    report_validation = validate_product_proof_report(
        report=report,
        repo_root=repo_root,
        contract=contract,
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "created_at": CREATED_AT,
        "report_id": report.get("report_id"),
        "report_validation": report_validation,
        "content_sha256": {
            "local_launch.md": _sha256_text(launch_markdown),
            "product_proof_report.json": hashlib.sha256(
                (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
            ).hexdigest(),
            "product_proof_report.md": _sha256_text(report_markdown),
        },
        "valid": report_validation["valid"],
        "scientific_claim_ready": False,
        "authority_state": "VIEW_ONLY",
        "broader_implementation_authorized": False,
        "product_acceptance_ready": report.get("product_acceptance_ready"),
    }


def write_product_proof_package(*, repo_root: Path, output_dir: Path) -> dict[str, Any]:
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        if not output_dir.is_dir() or any(output_dir.iterdir()):
            raise ValueError("product-proof output directory must be absent or empty")
    else:
        output_dir.mkdir(parents=True)
    contract = load_json_object(repo_root / CONTRACT_PATH)
    report = build_product_proof_report(repo_root=repo_root, contract=contract)
    report_markdown = render_product_proof_markdown(report)
    launch_markdown = render_local_launch_instructions()
    receipt = _validation_receipt(
        repo_root=repo_root,
        report=report,
        report_markdown=report_markdown,
        launch_markdown=launch_markdown,
    )
    if not receipt["valid"]:
        raise ValueError("refuse to write invalid product-proof package")
    write_json_object(output_dir / "product_proof_report.json", report)
    (output_dir / "product_proof_report.md").write_text(report_markdown)
    (output_dir / "local_launch.md").write_text(launch_markdown)
    write_json_object(output_dir / "validation.json", receipt)
    return report


def load_product_proof_package(*, repo_root: Path, report_dir: Path) -> dict[str, Any]:
    if not report_dir.is_dir():
        raise ValueError("product-proof package directory is missing")
    paths = list(report_dir.iterdir())
    if {path.name for path in paths} != set(PACKAGE_FILE_SET):
        raise ValueError("product-proof package file set mismatch")
    if any(path.is_symlink() or not path.is_file() for path in paths):
        raise ValueError("product-proof package contains unsafe paths")
    report = load_json_object(report_dir / "product_proof_report.json")
    report_markdown = (report_dir / "product_proof_report.md").read_text()
    launch_markdown = (report_dir / "local_launch.md").read_text()
    receipt = load_json_object(report_dir / "validation.json")
    expected_receipt = _validation_receipt(
        repo_root=repo_root,
        report=report,
        report_markdown=report_markdown,
        launch_markdown=launch_markdown,
    )
    if receipt != expected_receipt or receipt.get("valid") is not True:
        raise ValueError("product-proof validation receipt is stale or invalid")
    if report_markdown != render_product_proof_markdown(report):
        raise ValueError("product-proof Markdown is not exact regeneration")
    if launch_markdown != render_local_launch_instructions():
        raise ValueError("product-proof launch instructions drift")
    for name, digest in receipt["content_sha256"].items():
        if _file_sha256(report_dir / name) != digest:
            raise ValueError(f"product-proof digest mismatch: {name}")
    return report
