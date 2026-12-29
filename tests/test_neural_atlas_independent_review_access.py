from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_bundle import (
    load_neural_atlas_bundle,
    write_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_hosted_release_preregistration import (
    CONTRACT_PATH as PREREGISTRATION_CONTRACT_PATH,
    build_hosted_validation_template,
)
from neural_geometry.neural_atlas_independent_accessibility_handoff import (
    write_independent_accessibility_handoff_package,
)
from neural_geometry.neural_atlas_independent_review_access import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    build_access_preflight,
    build_assignment_template,
    load_access_preflight_package,
    main,
    validate_access_contract,
    validate_assignment,
    validate_main,
    write_access_preflight_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def preregistration() -> dict[str, object]:
    return load_json_object(REPO_ROOT / PREREGISTRATION_CONTRACT_PATH)


@pytest.fixture()
def bundle_dir(tmp_path: Path) -> Path:
    output = tmp_path / "bundle"
    write_neural_atlas_bundle(repo_root=REPO_ROOT, output_dir=output)
    return output


def _completed_hosted_receipt(
    *, bundle_manifest: dict[str, object], preregistration: dict[str, object]
) -> dict[str, object]:
    receipt = build_hosted_validation_template(
        contract=preregistration, bundle_manifest=bundle_manifest
    )
    receipt.update(
        {
            "status": "COMPLETE",
            "project_id": "prj_access_preflight",
            "deployment_id": "dpl_access_preflight",
            "preview_url": "https://protected-preview.example",
            "completed_at": "2026-08-19T12:00:00Z",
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
        row["observed_headers"] = preregistration["hosted_validation"][
            "required_response_headers"
        ]
        row["url"] = f"https://protected-preview.example/{row['href']}"
    receipt["negative_checks"] = {
        "non_allowlisted_path": {"status": 404},
        "post_method": {"status": 405},
    }
    return receipt


@pytest.fixture()
def handoff_dir(
    tmp_path: Path,
    bundle_dir: Path,
    preregistration: dict[str, object],
) -> Path:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    hosted_path = tmp_path / "hosted_validation_receipt.json"
    write_json_object(hosted_path, hosted)
    output = tmp_path / "handoff"
    write_independent_accessibility_handoff_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        hosted_receipt_path=hosted_path,
        output_dir=output,
    )
    return output


def _handoff(handoff_dir: Path) -> dict[str, object]:
    return load_json_object(handoff_dir / "independent_review_handoff.json")


def _completed_assignment(
    *, handoff: dict[str, object], contract: dict[str, object]
) -> dict[str, object]:
    assignment = build_assignment_template(handoff=handoff, contract=contract)
    assignment.update(
        {
            "status": "ASSIGNED",
            "reviewer_id": "independent-reviewer-17",
            "reviewer_organization": "External Accessibility Lab",
            "reviewer_access_principal": "reviewer-principal-17",
            "assigned_by": "product-governance-owner",
            "authorized_by": "access-control-owner",
            "assigned_at": "2026-09-01T15:00:00Z",
            "access_starts_at": "2026-09-01T16:00:00Z",
            "access_expires_at": "2026-09-03T16:00:00Z",
            "independence_prechecks": {
                key: True for key in assignment["independence_prechecks"]
            },
            "access_acknowledgements": {
                key: True for key in assignment["access_acknowledgements"]
            },
        }
    )
    return assignment


def test_contract_freezes_non_provisioning_boundary(
    contract: dict[str, object],
) -> None:
    assert validate_access_contract(contract) == {"valid": True, "errors": []}
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET
    assert contract["max_access_duration_hours"] == 72
    assert contract["wildcard_scope_allowed"] is False
    assert contract["production_access_allowed"] is False
    assert contract["review_access_granted"] is False
    assert contract["release_authorized"] is False
    assert contract["scientific_claim_ready"] is False


def test_unassigned_template_is_valid_but_not_ready(
    handoff_dir: Path, contract: dict[str, object]
) -> None:
    handoff = _handoff(handoff_dir)
    assignment = build_assignment_template(handoff=handoff, contract=contract)

    assert validate_assignment(
        assignment=assignment, handoff=handoff, contract=contract
    ) == {
        "valid": True,
        "errors": [],
        "complete": False,
        "ready_for_provisioning": False,
    }
    report = build_access_preflight(
        assignment=assignment, handoff=handoff, contract=contract
    )
    assert report["status"] == "AWAITING_REVIEWER_ASSIGNMENT"
    assert report["reviewer_id"] is None
    assert report["access_provisioned"] is False
    assert report["review_access_granted"] is False


def test_completed_assignment_is_ready_without_granting_access(
    handoff_dir: Path, contract: dict[str, object]
) -> None:
    handoff = _handoff(handoff_dir)
    assignment = _completed_assignment(handoff=handoff, contract=contract)
    validation = validate_assignment(
        assignment=assignment, handoff=handoff, contract=contract
    )
    assert validation == {
        "valid": True,
        "errors": [],
        "complete": True,
        "ready_for_provisioning": True,
    }
    report = build_access_preflight(
        assignment=assignment, handoff=handoff, contract=contract
    )
    assert report["status"] == "READY_FOR_BOUNDED_ACCESS_PROVISIONING"
    assert report["reviewer_id"] == "independent-reviewer-17"
    assert report["allowed_http_methods"] == ["GET", "HEAD"]
    assert report["access_provisioned"] is False
    assert report["production_access_allowed"] is False
    assert report["release_authorized"] is False


def test_assignment_rejects_self_authorization_scope_drift_and_long_window(
    handoff_dir: Path, contract: dict[str, object]
) -> None:
    handoff = _handoff(handoff_dir)
    assignment = _completed_assignment(handoff=handoff, contract=contract)
    assignment["authorized_by"] = assignment["reviewer_id"]
    assignment["route_ids"].append("*")
    assignment["access_expires_at"] = "2026-09-05T16:00:00Z"

    validation = validate_assignment(
        assignment=assignment, handoff=handoff, contract=contract
    )
    assert validation["valid"] is False
    assert validation["ready_for_provisioning"] is False
    assert "reviewer_self_assignment_or_authorization" in validation["errors"]
    assert "route_ids_mismatch" in validation["errors"]
    assert "access_window_exceeds_contract" in validation["errors"]


def test_assignment_rejects_malformed_check_containers_without_crashing(
    handoff_dir: Path, contract: dict[str, object]
) -> None:
    handoff = _handoff(handoff_dir)
    assignment = _completed_assignment(handoff=handoff, contract=contract)
    assignment["independence_prechecks"] = ["not", "a", "mapping"]
    assignment["access_acknowledgements"] = None

    validation = validate_assignment(
        assignment=assignment, handoff=handoff, contract=contract
    )
    assert validation["valid"] is False
    assert "independence_prechecks_invalid" in validation["errors"]
    assert "access_acknowledgements_invalid" in validation["errors"]


def test_package_round_trip_and_tamper_rejection(
    tmp_path: Path,
    bundle_dir: Path,
    handoff_dir: Path,
    contract: dict[str, object],
) -> None:
    handoff = _handoff(handoff_dir)
    assignment = _completed_assignment(handoff=handoff, contract=contract)
    assignment_path = tmp_path / "assignment.json"
    write_json_object(assignment_path, assignment)
    output = tmp_path / "access-preflight"
    written = write_access_preflight_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        handoff_dir=handoff_dir,
        assignment_path=assignment_path,
        output_dir=output,
    )
    loaded = load_access_preflight_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        handoff_dir=handoff_dir,
        package_dir=output,
    )
    assert loaded == written
    assert {path.name for path in output.iterdir()} == set(PACKAGE_FILE_SET)

    runbook = output / "operator_runbook.md"
    runbook.write_text(runbook.read_text() + "\nAccess granted.\n")
    with pytest.raises(ValueError, match="runbook drift"):
        load_access_preflight_package(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            handoff_dir=handoff_dir,
            package_dir=output,
        )


def test_cli_builds_and_validates_unassigned_preflight(
    tmp_path: Path,
    bundle_dir: Path,
    handoff_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "access-preflight"
    main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--bundle-dir",
            str(bundle_dir),
            "--handoff-dir",
            str(handoff_dir),
            "--output-dir",
            str(output),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "AWAITING_REVIEWER_ASSIGNMENT"
    assert summary["reviewer_id"] is None
    assert summary["access_provisioned"] is False

    validate_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--bundle-dir",
            str(bundle_dir),
            "--handoff-dir",
            str(handoff_dir),
            "--package-dir",
            str(output),
        ]
    )
    assert json.loads(capsys.readouterr().out) == summary


def test_invalid_assignment_fails_before_output_materialization(
    tmp_path: Path,
    bundle_dir: Path,
    handoff_dir: Path,
    contract: dict[str, object],
) -> None:
    handoff = _handoff(handoff_dir)
    assignment = _completed_assignment(handoff=handoff, contract=contract)
    assignment["access_acknowledgements"] = deepcopy(
        assignment["access_acknowledgements"]
    )
    assignment["access_acknowledgements"]["no_production_access"] = False
    assignment_path = tmp_path / "invalid-assignment.json"
    write_json_object(assignment_path, assignment)
    output = tmp_path / "access-preflight"

    with pytest.raises(ValueError, match="invalid independent reviewer assignment"):
        write_access_preflight_package(
            repo_root=REPO_ROOT,
            bundle_dir=bundle_dir,
            handoff_dir=handoff_dir,
            assignment_path=assignment_path,
            output_dir=output,
        )
    assert not output.exists()
