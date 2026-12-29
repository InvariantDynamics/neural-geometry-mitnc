from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_bundle import (
    load_neural_atlas_bundle,
    write_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_hosted_release_preregistration import (
    CONTRACT_PATH,
    EXPECTED_ENVIRONMENTS,
    EXPECTED_SCENARIOS,
    PACKAGE_FILE_SET,
    build_hosted_release_preregistration,
    build_hosted_validation_template,
    build_independent_accessibility_review_template,
    build_vercel_config,
    load_hosted_release_preregistration_package,
    validate_hosted_release_preregistration_contract,
    validate_hosted_validation_receipt,
    validate_independent_accessibility_review_receipt,
    write_hosted_release_preregistration_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture()
def bundle_dir(tmp_path: Path) -> Path:
    output = tmp_path / "bundle"
    write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=output)
    return output


def test_contract_selects_inert_protected_preview_without_authority(
    contract: dict[str, object],
) -> None:
    assert validate_hosted_release_preregistration_contract(contract) == {
        "valid": True,
        "errors": [],
    }
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET
    assert contract["selected_host"]["provider"] == "VERCEL"  # type: ignore[index]
    assert contract["selected_host"]["deployment_class"] == (  # type: ignore[index]
        "PROTECTED_PREVIEW_FIRST"
    )
    assert contract["selected_host"]["project_binding"] is None  # type: ignore[index]
    assert contract["deployment_authorized"] is False
    assert contract["production_promotion_authorized"] is False
    assert contract["release_authorized"] is False
    assert contract["scientific_claim_ready"] is False


def test_contract_rejects_host_and_authority_drift(
    contract: dict[str, object],
) -> None:
    mutated = deepcopy(contract)
    mutated["selected_host"]["provider"] = "UNFROZEN"  # type: ignore[index]
    mutated["selected_host"]["preview_url"] = "https://unauthorized-preview.test"  # type: ignore[index]
    mutated["deployment_authorized"] = True

    validation = validate_hosted_release_preregistration_contract(mutated)
    assert validation["valid"] is False
    assert "selected_host_contract_invalid" in validation["errors"]
    assert "preregistration_authority_boundary_drift" in validation["errors"]


def test_vercel_config_is_static_header_bound_and_inert(
    contract: dict[str, object],
) -> None:
    config = build_vercel_config(contract)
    assert config["framework"] is None
    assert config["outputDirectory"] == "static"
    assert config["headers"][0]["source"] == "/(.*)"
    assert len(config["headers"][0]["headers"]) == 8
    assert "buildCommand" not in config
    assert "project" not in config
    assert "alias" not in config
    assert "domains" not in config


def test_not_run_receipts_are_valid_templates_but_not_evidence(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = build_hosted_validation_template(
        contract=contract, bundle_manifest=manifest
    )
    accessibility = build_independent_accessibility_review_template(
        contract=contract
    )

    assert validate_hosted_validation_receipt(
        receipt=hosted, contract=contract, bundle_manifest=manifest
    ) == {"valid": True, "errors": [], "complete": False, "accepted": False}
    assert validate_independent_accessibility_review_receipt(
        receipt=accessibility, contract=contract
    ) == {"valid": True, "errors": [], "complete": False, "accepted": False}
    assert len(accessibility["scenario_results"]) == len(EXPECTED_ENVIRONMENTS) * len(
        EXPECTED_SCENARIOS
    )


def test_completed_hosted_receipt_requires_exact_bundle_and_boundary(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    receipt = build_hosted_validation_template(
        contract=contract, bundle_manifest=manifest
    )
    receipt.update(
        {
            "status": "COMPLETE",
            "project_id": "project-receipt",
            "deployment_id": "deployment-receipt",
            "preview_url": "https://protected-preview.example",
            "completed_at": "2026-08-09T12:00:00Z",
            "deployment_protection_validated": True,
            "protection_method": "VERCEL_AUTHENTICATION",
            "unauthenticated_access_blocked": True,
            "tls_validated": True,
            "tls_protocol": "TLSv1.3",
            "certificate_hostname_validated": True,
            "http_redirects_to_https": True,
            "hosted_environment_validated": True,
        }
    )
    for row in receipt["route_results"]:
        row["status"] = 200
        row["headers_validated"] = True
        row["observed_headers"] = contract["hosted_validation"][  # type: ignore[index]
            "required_response_headers"
        ]
        row["url"] = f"https://protected-preview.example/{row['href']}"
    receipt["negative_checks"] = {
        "non_allowlisted_path": {"status": 404},
        "post_method": {"status": 405},
    }

    assert validate_hosted_validation_receipt(
        receipt=receipt, contract=contract, bundle_manifest=manifest
    ) == {"valid": True, "errors": [], "complete": True, "accepted": True}

    forged = deepcopy(receipt)
    forged["route_results"][0]["body_sha256"] = "0" * 64
    forged["release_authorized"] = True
    validation = validate_hosted_validation_receipt(
        receipt=forged, contract=contract, bundle_manifest=manifest
    )
    assert validation["valid"] is False
    assert "hosted_route_invalid:overview" in validation["errors"]
    assert "hosted_receipt_authority_boundary_drift" in validation["errors"]


def test_completed_independent_review_requires_matrix_and_independence(
    contract: dict[str, object],
) -> None:
    receipt = build_independent_accessibility_review_template(contract=contract)
    receipt.update(
        {
            "status": "COMPLETE",
            "reviewer_id": "independent-reviewer-receipt",
            "reviewer_organization": "external-review-organization",
            "completed_at": "2026-08-09T12:00:00Z",
            "review_complete": True,
            "accepted": True,
        }
    )
    receipt["independence_attestations"] = {
        key: True for key in receipt["independence_attestations"]
    }
    for row in receipt["environment_results"]:
        row["operating_system_version"] = "recorded-version"
        row["browser_version"] = "recorded-version"
        row["assistive_technology_version"] = "recorded-version"
        row["status"] = "PASS"
    for row in receipt["scenario_results"]:
        row["status"] = "PASS"
        row["notes"] = "independent reviewer receipt"

    assert validate_independent_accessibility_review_receipt(
        receipt=receipt, contract=contract
    ) == {"valid": True, "errors": [], "complete": True, "accepted": True}

    rejected = deepcopy(receipt)
    rejected["accepted"] = False
    rejected["environment_results"][0]["status"] = "FAIL"
    rejected["scenario_results"][0]["status"] = "FAIL"
    rejected["scenario_results"][0]["notes"] = "Focus is obscured at 200% zoom."
    assert validate_independent_accessibility_review_receipt(
        receipt=rejected, contract=contract
    ) == {"valid": True, "errors": [], "complete": True, "accepted": False}

    self_certified = deepcopy(receipt)
    first_key = next(iter(self_certified["independence_attestations"]))
    self_certified["independence_attestations"][first_key] = False
    validation = validate_independent_accessibility_review_receipt(
        receipt=self_certified, contract=contract
    )
    assert validation["valid"] is False
    assert "reviewer_independence_not_verified" in validation["errors"]

    undisclosed_serious = deepcopy(receipt)
    undisclosed_serious["findings"] = [
        {
            "finding_id": "finding-1",
            "environment_id": "windows_firefox_nvda",
            "scenario_id": "interactive_name_role_state",
            "severity": "SERIOUS",
            "disposition": "OPEN",
        }
    ]
    validation = validate_independent_accessibility_review_receipt(
        receipt=undisclosed_serious, contract=contract
    )
    assert validation["valid"] is False
    assert (
        "independent_review_completion_or_acceptance_mismatch"
        in validation["errors"]
    )


def test_independent_review_rejects_matrix_and_finding_identity_drift(
    contract: dict[str, object],
) -> None:
    receipt = build_independent_accessibility_review_template(contract=contract)
    receipt.update(
        {
            "status": "COMPLETE",
            "reviewer_id": "independent-reviewer-receipt",
            "reviewer_organization": "external-review-organization",
            "completed_at": "2026-08-19T12:00:00Z",
            "review_complete": True,
            "accepted": True,
        }
    )
    receipt["independence_attestations"] = {
        key: True for key in receipt["independence_attestations"]
    }
    for row in receipt["environment_results"]:
        row["operating_system_version"] = "recorded-version"
        row["browser_version"] = "recorded-version"
        row["assistive_technology_version"] = "recorded-version"
        row["status"] = "PASS"
    for row in receipt["scenario_results"]:
        row["status"] = "PASS"

    duplicate_scenario = deepcopy(receipt)
    duplicate_scenario["scenario_results"].append(
        deepcopy(duplicate_scenario["scenario_results"][0])
    )
    assert "independent_review_scenario_matrix_incomplete" in (
        validate_independent_accessibility_review_receipt(
            receipt=duplicate_scenario, contract=contract
        )["errors"]
    )

    environment_drift = deepcopy(receipt)
    environment_drift["environment_results"][0]["browser"] = "UnboundBrowser"
    assert "independent_review_environment_matrix_incomplete" in (
        validate_independent_accessibility_review_receipt(
            receipt=environment_drift, contract=contract
        )["errors"]
    )

    malformed = deepcopy(receipt)
    malformed["environment_results"] = ["not-an-environment-row"]
    validation = validate_independent_accessibility_review_receipt(
        receipt=malformed, contract=contract
    )
    assert validation["valid"] is False
    assert "independent_review_environment_matrix_incomplete" in validation["errors"]

    duplicate_findings = deepcopy(receipt)
    duplicate_findings["accepted"] = False
    duplicate_findings["findings"] = [
        {
            "finding_id": "duplicate-finding",
            "environment_id": "macos_safari_voiceover",
            "scenario_id": "route_navigation_and_current_location",
            "severity": "MINOR",
            "disposition": "OPEN",
        },
        {
            "finding_id": "duplicate-finding",
            "environment_id": "windows_firefox_nvda",
            "scenario_id": "route_navigation_and_current_location",
            "severity": "MINOR",
            "disposition": "OPEN",
        },
    ]
    validation = validate_independent_accessibility_review_receipt(
        receipt=duplicate_findings, contract=contract
    )
    assert "independent_review_finding_ledger_invalid" in validation["errors"]


def test_preregistration_is_ready_for_authorized_preview_not_release(
    bundle_dir: Path, contract: dict[str, object]
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    report = build_hosted_release_preregistration(
        contract=contract, bundle_manifest=manifest
    )

    assert report["recommendation"] == "READY_FOR_AUTHORIZED_PROTECTED_PREVIEW"
    assert report["host_selection_ready"] is True
    assert report["deployment_package_ready"] is True
    assert report["protected_preview_execution_ready"] is True
    assert report["hosted_environment_validated"] is False
    assert report["deployment_authorized"] is False
    assert report["release_authorized"] is False
    assert report["scientific_claim_ready"] is False
    assert report["gate_summary"] == {
        "pass_count": 4,
        "fail_count": 0,
        "blocked_count": 3,
        "blocked_gate_ids": [
            "protected_preview_validation",
            "independent_assistive_technology_review",
            "release_authority",
        ],
    }


def test_package_round_trip_and_tamper_rejection(
    tmp_path: Path, bundle_dir: Path
) -> None:
    output = tmp_path / "hosted-preregistration"
    written = write_hosted_release_preregistration_package(
        repo_root=REPO_ROOT, bundle_dir=bundle_dir, output_dir=output
    )
    loaded = load_hosted_release_preregistration_package(
        repo_root=REPO_ROOT, package_dir=output
    )

    assert loaded == written
    assert {path.name for path in output.iterdir()} == set(PACKAGE_FILE_SET)
    assert written["release_authorized"] is False

    config = load_json_object(output / "vercel.json")
    config["outputDirectory"] = "unvalidated"
    write_json_object(output / "vercel.json", config)
    with pytest.raises(ValueError, match="Vercel configuration drift"):
        load_hosted_release_preregistration_package(
            repo_root=REPO_ROOT, package_dir=output
        )


def test_package_rejects_static_bundle_tampering(
    tmp_path: Path, bundle_dir: Path
) -> None:
    output = tmp_path / "static-tamper"
    write_hosted_release_preregistration_package(
        repo_root=REPO_ROOT, bundle_dir=bundle_dir, output_dir=output
    )
    target = output / "static" / "index.html"
    target.write_text(target.read_text() + "<!-- tampered -->")

    with pytest.raises(ValueError):
        load_hosted_release_preregistration_package(
            repo_root=REPO_ROOT, package_dir=output
        )
