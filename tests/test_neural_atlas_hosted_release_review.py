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
    build_independent_accessibility_review_template,
)
from neural_geometry.neural_atlas_hosted_release_review import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    build_hosted_release_review,
    classify_independent_accessibility_intake,
    intake_main,
    load_hosted_release_review_package,
    render_hosted_release_review_markdown,
    validate_hosted_release_review,
    validate_hosted_release_review_contract,
    validate_intake_main,
    write_hosted_release_review_package,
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
            "project_id": "project-receipt",
            "deployment_id": "deployment-receipt",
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


def _completed_accessibility_receipt(
    *, preregistration: dict[str, object]
) -> dict[str, object]:
    receipt = build_independent_accessibility_review_template(
        contract=preregistration
    )
    receipt.update(
        {
            "status": "COMPLETE",
            "reviewer_id": "independent-reviewer",
            "reviewer_organization": "external-review-organization",
            "completed_at": "2026-08-19T13:00:00Z",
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
        row["notes"] = "independent review evidence"
    return receipt


def test_contract_freezes_gate_status_and_authority_boundary(
    contract: dict[str, object],
) -> None:
    assert validate_hosted_release_review_contract(contract) == {
        "valid": True,
        "errors": [],
    }
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET
    assert contract["production_promotion_authorized"] is False
    assert contract["release_authorized"] is False
    assert contract["scientific_claim_ready"] is False


def test_completed_hosted_receipt_advances_only_the_hosted_gate(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    accessibility = build_independent_accessibility_review_template(
        contract=preregistration
    )
    report = build_hosted_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        accessibility_receipt=accessibility,
        contract=contract,
    )

    assert report["gate_summary"] == {
        "pass_count": 1,
        "fail_count": 0,
        "blocked_count": 2,
        "failed_gate_ids": [],
        "blocked_gate_ids": [
            "independent_assistive_technology_review",
            "release_authority",
        ],
    }
    assert report["hosted_environment_validated"] is True
    assert report["independent_assistive_technology_review_complete"] is False
    assert report["release_evidence_complete"] is False
    assert report["recommendation"] == "COMPLETE_INDEPENDENT_ACCESSIBILITY_REVIEW"
    assert report["release_authorized"] is False
    assert report["scientific_claim_ready"] is False
    assert validate_hosted_release_review(
        report=report,
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        accessibility_receipt=accessibility,
        contract=contract,
    )["valid"] is True


def test_invalid_hosted_receipt_is_preserved_as_failed_gate(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    hosted["route_results"][0]["body_sha256"] = "0" * 64
    accessibility = build_independent_accessibility_review_template(
        contract=preregistration
    )
    report = build_hosted_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        accessibility_receipt=accessibility,
        contract=contract,
    )
    hosted_gate = report["gates"][0]

    assert hosted_gate["status"] == "FAIL"
    assert hosted_gate["blockers"] == [
        "receipt_invalid:hosted_route_invalid:overview"
    ]
    assert report["recommendation"] == "REMEDIATE_HOSTED_VALIDATION"
    assert report["hosted_environment_validated"] is False


def test_completed_external_evidence_still_requires_separate_release_authority(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    accessibility = _completed_accessibility_receipt(
        preregistration=preregistration
    )
    report = build_hosted_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        accessibility_receipt=accessibility,
        contract=contract,
    )

    assert report["gate_summary"]["pass_count"] == 2
    assert report["gate_summary"]["blocked_gate_ids"] == ["release_authority"]
    assert report["release_evidence_complete"] is True
    assert report["recommendation"] == "REQUEST_SEPARATE_RELEASE_AUTHORITY"
    assert report["production_promotion_authorized"] is False
    assert report["release_authorized"] is False


def test_completed_negative_accessibility_review_is_a_failed_valid_gate(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    accessibility = _completed_accessibility_receipt(
        preregistration=preregistration
    )
    accessibility["accepted"] = False
    accessibility["environment_results"][0]["status"] = "FAIL"
    accessibility["scenario_results"][0]["status"] = "FAIL"
    accessibility["scenario_results"][0]["notes"] = (
        "The active navigation state was not announced."
    )
    report = build_hosted_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        accessibility_receipt=accessibility,
        contract=contract,
    )
    accessibility_gate = report["gates"][1]

    assert accessibility_gate["status"] == "FAIL"
    assert accessibility_gate["evidence"]["receipt_validation"] == {
        "valid": True,
        "errors": [],
        "complete": True,
        "accepted": False,
    }
    assert accessibility_gate["blockers"] == [
        "completed_receipt_did_not_meet_acceptance_policy"
    ]
    assert report["recommendation"] == (
        "REMEDIATE_INDEPENDENT_ACCESSIBILITY_REVIEW"
    )


def test_review_tampering_cannot_grant_authority(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    accessibility = build_independent_accessibility_review_template(
        contract=preregistration
    )
    report = build_hosted_release_review(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        accessibility_receipt=accessibility,
        contract=contract,
    )
    forged = deepcopy(report)
    forged["release_authorized"] = True

    validation = validate_hosted_release_review(
        report=forged,
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        accessibility_receipt=accessibility,
        contract=contract,
    )
    assert validation["valid"] is False
    assert "hosted_release_review_not_exact_regeneration" in validation["errors"]
    assert "hosted_release_review_authority_boundary_drift" in validation["errors"]


def test_hosted_release_review_package_round_trip(
    tmp_path: Path,
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    accessibility = build_independent_accessibility_review_template(
        contract=preregistration
    )
    hosted_path = tmp_path / "hosted.json"
    accessibility_path = tmp_path / "accessibility.json"
    output = tmp_path / "review"
    write_json_object(hosted_path, hosted)
    write_json_object(accessibility_path, accessibility)

    written = write_hosted_release_review_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        hosted_receipt_path=hosted_path,
        accessibility_receipt_path=accessibility_path,
        output_dir=output,
    )
    loaded = load_hosted_release_review_package(
        repo_root=REPO_ROOT, bundle_dir=bundle_dir, review_dir=output
    )

    assert loaded == written
    assert set(path.name for path in output.iterdir()) == set(PACKAGE_FILE_SET)
    markdown = render_hosted_release_review_markdown(loaded)
    assert "COMPLETE_INDEPENDENT_ACCESSIBILITY_REVIEW" in markdown
    assert "Release authorized: `false`" in markdown


def test_intake_classification_preserves_all_receipt_states(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    incomplete = build_independent_accessibility_review_template(
        contract=preregistration
    )
    accepted = _completed_accessibility_receipt(preregistration=preregistration)
    negative = deepcopy(accepted)
    negative["accepted"] = False
    negative["environment_results"][0]["status"] = "FAIL"
    negative["scenario_results"][0]["status"] = "FAIL"
    negative["scenario_results"][0]["notes"] = "Focus order skipped the inspector."
    malformed = deepcopy(accepted)
    first_attestation = next(iter(malformed["independence_attestations"]))
    malformed["independence_attestations"][first_attestation] = False

    def classify(receipt: dict[str, object]) -> str:
        report = build_hosted_release_review(
            repo_root=REPO_ROOT,
            bundle_manifest=manifest,
            hosted_receipt=hosted,
            accessibility_receipt=receipt,
            contract=contract,
        )
        return classify_independent_accessibility_intake(report)

    assert classify(incomplete) == "INCOMPLETE_EVIDENCE_PRESERVED"
    assert classify(accepted) == "ACCEPTED_EVIDENCE"
    assert classify(negative) == "VALID_NEGATIVE_EVIDENCE_PRESERVED"
    assert classify(malformed) == "MALFORMED_EVIDENCE_PRESERVED"


def test_intake_cli_writes_and_validates_negative_evidence_package(
    tmp_path: Path,
    bundle_dir: Path,
    preregistration: dict[str, object],
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    accessibility = _completed_accessibility_receipt(
        preregistration=preregistration
    )
    accessibility["accepted"] = False
    accessibility["environment_results"][0]["status"] = "FAIL"
    accessibility["scenario_results"][0]["status"] = "FAIL"
    accessibility["scenario_results"][0]["notes"] = (
        "The current route was not announced."
    )
    hosted_path = tmp_path / "hosted.json"
    accessibility_path = tmp_path / "accessibility.json"
    output = tmp_path / "review"
    write_json_object(hosted_path, hosted)
    write_json_object(accessibility_path, accessibility)

    intake_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--bundle-dir",
            str(bundle_dir),
            "--hosted-receipt",
            str(hosted_path),
            "--accessibility-receipt",
            str(accessibility_path),
            "--output-dir",
            str(output),
        ]
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["intake_status"] == "VALID_NEGATIVE_EVIDENCE_PRESERVED"
    assert summary["accessibility_gate_status"] == "FAIL"
    assert summary["recommendation"] == (
        "REMEDIATE_INDEPENDENT_ACCESSIBILITY_REVIEW"
    )
    assert summary["release_authorized"] is False

    validate_intake_main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--bundle-dir",
            str(bundle_dir),
            "--review-dir",
            str(output),
        ]
    )
    validation_summary = json.loads(capsys.readouterr().out)
    assert validation_summary == summary


def test_intake_cli_fails_without_materializing_output_for_invalid_bundle(
    tmp_path: Path,
    preregistration: dict[str, object],
) -> None:
    invalid_bundle = tmp_path / "invalid-bundle"
    invalid_bundle.mkdir()
    hosted_path = tmp_path / "hosted.json"
    accessibility_path = tmp_path / "accessibility.json"
    output = tmp_path / "review"
    write_json_object(hosted_path, {"status": "NOT_RUN"})
    write_json_object(
        accessibility_path,
        build_independent_accessibility_review_template(
            contract=preregistration
        ),
    )

    with pytest.raises(ValueError, match="bundle file set mismatch"):
        intake_main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--bundle-dir",
                str(invalid_bundle),
                "--hosted-receipt",
                str(hosted_path),
                "--accessibility-receipt",
                str(accessibility_path),
                "--output-dir",
                str(output),
            ]
        )
    assert not output.exists()
