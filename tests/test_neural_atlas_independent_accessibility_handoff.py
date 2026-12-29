from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object
from neural_geometry.neural_atlas_bundle import (
    load_neural_atlas_bundle,
    write_neural_atlas_bundle,
)
from neural_geometry.neural_atlas_hosted_release_preregistration import (
    CONTRACT_PATH as PREREGISTRATION_CONTRACT_PATH,
    build_hosted_validation_template,
)
from neural_geometry.neural_atlas_independent_accessibility_handoff import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    build_independent_accessibility_handoff,
    load_independent_accessibility_handoff_package,
    render_review_workbook,
    validate_independent_accessibility_handoff_contract,
    write_independent_accessibility_handoff_package,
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
            "project_id": "prj_review_handoff",
            "deployment_id": "dpl_review_handoff",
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


def test_contract_freezes_inert_reviewer_handoff(
    contract: dict[str, object],
) -> None:
    assert validate_independent_accessibility_handoff_contract(contract) == {
        "valid": True,
        "errors": [],
    }
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET
    assert contract["workbook"]["prefilled_pass_results_allowed"] is False
    assert contract["authority_state"] == "VIEW_ONLY"
    assert contract["production_promotion_authorized"] is False
    assert contract["release_authorized"] is False
    assert contract["scientific_claim_ready"] is False


def test_handoff_requires_accepted_hosted_receipt(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    incomplete = build_hosted_validation_template(
        contract=preregistration, bundle_manifest=manifest
    )

    with pytest.raises(
        ValueError, match="independent review requires an accepted hosted receipt"
    ):
        build_independent_accessibility_handoff(
            repo_root=REPO_ROOT,
            bundle_manifest=manifest,
            hosted_receipt=incomplete,
            contract=contract,
        )


def test_handoff_fails_before_materializing_output_for_invalid_bundle(
    tmp_path: Path,
) -> None:
    invalid_bundle = tmp_path / "invalid-bundle"
    invalid_bundle.mkdir()
    hosted_path = tmp_path / "hosted_validation_receipt.json"
    hosted_path.write_text("{}\n")
    output = tmp_path / "independent-review-handoff"

    with pytest.raises(ValueError, match="bundle file set mismatch"):
        write_independent_accessibility_handoff_package(
            repo_root=REPO_ROOT,
            bundle_dir=invalid_bundle,
            hosted_receipt_path=hosted_path,
            output_dir=output,
        )
    assert not output.exists()


def test_handoff_binds_exact_preview_bundle_and_non_authority(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    report = build_independent_accessibility_handoff(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        contract=contract,
    )

    assert report["project_id"] == "prj_review_handoff"
    assert report["deployment_id"] == "dpl_review_handoff"
    assert report["preview_url"] == "https://protected-preview.example"
    assert len(report["routes"]) == 7
    assert report["environment_count"] == 3
    assert report["scenario_count"] == 36
    assert report["ready_for_independent_reviewer"] is True
    assert report["review_access_granted"] is False
    assert report["review_complete"] is False
    assert report["accepted"] is False
    assert report["release_authorized"] is False
    assert report["scientific_claim_ready"] is False
    assert report["recommendation"] == (
        "ASSIGN_INDEPENDENT_REVIEWER_AND_GRANT_BOUNDED_ACCESS"
    )


def test_workbook_is_offline_and_has_no_prefilled_success(
    bundle_dir: Path,
    contract: dict[str, object],
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    report = build_independent_accessibility_handoff(
        repo_root=REPO_ROOT,
        bundle_manifest=manifest,
        hosted_receipt=hosted,
        contract=contract,
    )
    template = load_json_object(
        REPO_ROOT
        / "protocols/product_contracts/"
        "neural_atlas_hosted_release_preregistration_v1.json"
    )
    from neural_geometry.neural_atlas_hosted_release_preregistration import (
        build_independent_accessibility_review_template,
    )

    receipt = build_independent_accessibility_review_template(contract=template)
    workbook = render_review_workbook(report=report, receipt_template=receipt)

    assert "https://protected-preview.example" in workbook
    assert "All results begin NOT_RUN." in workbook
    assert "Completed negative receipt exported; remediation is required." in workbook
    assert "independent_accessibility_review_receipt.json" in workbook
    assert "<script src=" not in workbook
    assert "<link rel=" not in workbook
    assert "fetch(" not in workbook
    assert "XMLHttpRequest" not in workbook
    assert 'value="PASS"' not in workbook


def test_package_round_trip_and_tamper_rejection(
    tmp_path: Path,
    bundle_dir: Path,
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    hosted_path = tmp_path / "hosted_validation_receipt.json"
    hosted_path.write_text(json.dumps(hosted, indent=2, sort_keys=True) + "\n")
    output = tmp_path / "independent-review-handoff"

    written = write_independent_accessibility_handoff_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        hosted_receipt_path=hosted_path,
        output_dir=output,
    )
    loaded = load_independent_accessibility_handoff_package(
        repo_root=REPO_ROOT, bundle_dir=bundle_dir, package_dir=output
    )

    assert loaded == written
    assert {path.name for path in output.iterdir()} == set(PACKAGE_FILE_SET)

    brief = output / "review_brief.md"
    brief.write_text(brief.read_text() + "\nforged release approval\n")
    with pytest.raises(ValueError, match="brief drift"):
        load_independent_accessibility_handoff_package(
            repo_root=REPO_ROOT, bundle_dir=bundle_dir, package_dir=output
        )


def test_package_rejects_extra_files(
    tmp_path: Path,
    bundle_dir: Path,
    preregistration: dict[str, object],
) -> None:
    manifest = load_neural_atlas_bundle(repo_root=REPO_ROOT, bundle_dir=bundle_dir)
    hosted = _completed_hosted_receipt(
        bundle_manifest=manifest, preregistration=preregistration
    )
    hosted_path = tmp_path / "hosted_validation_receipt.json"
    hosted_path.write_text(json.dumps(hosted, indent=2, sort_keys=True) + "\n")
    output = tmp_path / "independent-review-handoff"
    write_independent_accessibility_handoff_package(
        repo_root=REPO_ROOT,
        bundle_dir=bundle_dir,
        hosted_receipt_path=hosted_path,
        output_dir=output,
    )

    manifest_path = output / "bundle_manifest.json"
    original_manifest = manifest_path.read_text()
    forged_manifest = json.loads(original_manifest)
    forged_manifest["bundle_id"] = "forged-bundle"
    manifest_path.write_text(
        json.dumps(forged_manifest, indent=2, sort_keys=True) + "\n"
    )
    with pytest.raises(ValueError, match="bundle manifest drift"):
        load_independent_accessibility_handoff_package(
            repo_root=REPO_ROOT, bundle_dir=bundle_dir, package_dir=output
        )
    manifest_path.write_text(original_manifest)

    (output / "undeclared.txt").write_text("undeclared")

    with pytest.raises(ValueError, match="package file set mismatch"):
        load_independent_accessibility_handoff_package(
            repo_root=REPO_ROOT, bundle_dir=bundle_dir, package_dir=output
        )
