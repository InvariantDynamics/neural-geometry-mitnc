from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_product_proof import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    build_product_proof_report,
    collect_product_proof_surfaces,
    load_product_proof_package,
    render_local_launch_instructions,
    render_product_proof_markdown,
    validate_product_proof_contract,
    validate_product_proof_report,
    write_product_proof_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def surfaces() -> dict[str, dict[str, object]]:
    return collect_product_proof_surfaces(repo_root=REPO_ROOT)


@pytest.fixture(scope="module")
def report(contract: dict[str, object]) -> dict[str, object]:
    return build_product_proof_report(repo_root=REPO_ROOT, contract=contract)


def _audits(report: dict[str, object]) -> dict[str, dict[str, object]]:
    return {item["audit_id"]: item for item in report["audits"]}  # type: ignore[index]


def test_product_proof_contract_is_fail_closed(contract: dict[str, object]) -> None:
    validation = validate_product_proof_contract(contract)

    assert validation == {"valid": True, "errors": []}
    assert contract["scientific_claim_ready"] is False
    assert contract["authority_state"] == "VIEW_ONLY"
    assert contract["raw_payloads_included"] is False
    assert contract["browser_network_access"] is False
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET
    assert contract["go_no_go_policy"][  # type: ignore[index]
        "current_single_bundle_navigation_implemented"
    ] is True


def test_all_shipped_surface_contracts_models_and_html_validate(
    surfaces: dict[str, dict[str, object]],
) -> None:
    assert set(surfaces) == {
        "evidence_cockpit",
        "frame_shadow",
        "atlas_tomology",
        "reconstruction_playback",
    }
    for surface in surfaces.values():
        assert surface["contract_validation"]["valid"] is True  # type: ignore[index]
        assert surface["read_model_validation"]["valid"] is True  # type: ignore[index]
        assert surface["html_validation"]["valid"] is True  # type: ignore[index]


def test_report_is_valid_static_product_acceptance_review(
    report: dict[str, object], contract: dict[str, object]
) -> None:
    validation = validate_product_proof_report(
        report=report,
        repo_root=REPO_ROOT,
        contract=contract,
    )

    assert validation["valid"] is True
    assert report["go_no_go_recommendation"] == "GO_BROADER_IMPLEMENTATION"
    assert report["broader_implementation_authorized"] is False
    assert report["product_acceptance_ready"] is True
    assert report["scientific_claim_ready"] is False
    assert report["audit_summary"] == {  # type: ignore[index]
        "pass_count": 9,
        "fail_count": 0,
        "failed_audit_ids": [],
    }


def test_fixture_gallery_covers_and_renders_invalid_state(
    report: dict[str, object],
) -> None:
    audit = _audits(report)["fixture_state_coverage"]

    assert audit["status"] == "PASS"
    assert audit["findings"] == []
    assert audit["evidence"]["artifact_validity_states"] == [  # type: ignore[index]
        "INVALID",
        "UNVALIDATED",
        "VALID",
    ]
    assert audit["evidence"]["state_gallery_html_valid"] is True  # type: ignore[index]
    assert set(audit["evidence"]["gate_outcomes"]) == {  # type: ignore[index]
        "PASS",
        "FAIL",
        "ABSTAIN",
        "BLOCKED",
        "MISSING",
        "NOT_RUN",
    }


def test_snapshot_accessibility_and_offline_audits_pass(
    report: dict[str, object],
) -> None:
    audits = _audits(report)

    for audit_id in (
        "snapshot_regression",
        "static_accessibility",
        "offline_network",
    ):
        assert audits[audit_id]["status"] == "PASS"
        assert audits[audit_id]["findings"] == []
    performance = audits["static_performance"]
    assert performance["status"] == "PASS"
    assert performance["findings"] == []
    assert performance["evidence"]["surface_html_bytes"][  # type: ignore[index]
        "frame_shadow"
    ] == 97854
    assert performance["evidence"]["total_html_bytes"] == 325122  # type: ignore[index]
    assert performance["evidence"]["external_resource_count"] == 0  # type: ignore[index]


def test_static_accessibility_contract_covers_every_surface(
    report: dict[str, object],
) -> None:
    evidence = _audits(report)["static_accessibility"]["evidence"]

    for surface in evidence.values():  # type: ignore[union-attr]
        assert surface["doctype"] is True
        assert surface["document_language"] is True
        assert surface["main_landmark"] is True
        assert surface["named_navigation"] is True
        assert surface["live_inspector"] is True
        assert surface["reduced_motion"] is True
        assert surface["content_security_policy"] is True
        assert surface["custom_control_keyboard_parity"] is True
        assert surface["table_count"] >= 1


def test_traceability_audit_accepts_both_frozen_binding_vocabularies(
    report: dict[str, object],
) -> None:
    audit = _audits(report)["scientific_traceability"]

    assert audit["status"] == "PASS"
    assert {
        key: value["binding_count"]
        for key, value in audit["evidence"].items()  # type: ignore[union-attr]
    } == {
        "evidence_cockpit": 8,
        "frame_shadow": 18,
        "atlas_tomology": 30,
        "reconstruction_playback": 32,
    }


def test_single_bundle_navigation_closes_static_acceptance_gate(
    report: dict[str, object],
) -> None:
    audit = _audits(report)["single_bundle_navigation"]

    assert audit["status"] == "PASS"
    assert audit["findings"] == []
    assert audit["evidence"]["route_count"] == 7  # type: ignore[index]
    assert audit["evidence"]["screen_count"] == 7  # type: ignore[index]
    assert audit["evidence"]["single_bundle_navigation_implemented"] is True  # type: ignore[index]
    assert report["next_required_slice"] == (
        "external_host_selection_and_independent_accessibility_review"
    )


def test_snapshot_digest_drift_is_visible_not_silently_rebased(
    contract: dict[str, object],
) -> None:
    mutated = deepcopy(contract)
    mutated["expected_snapshot_sha256"]["evidence_cockpit"] = "f" * 64  # type: ignore[index]

    drifted = build_product_proof_report(repo_root=REPO_ROOT, contract=mutated)
    snapshot = _audits(drifted)["snapshot_regression"]
    assert snapshot["status"] == "FAIL"
    assert snapshot["findings"] == ["snapshot_digest_mismatch:evidence_cockpit"]


def test_contract_rejects_claim_and_navigation_state_drift(
    contract: dict[str, object],
) -> None:
    mutated = deepcopy(contract)
    mutated["scientific_claim_ready"] = True
    mutated["go_no_go_policy"][  # type: ignore[index]
        "current_single_bundle_navigation_implemented"
    ] = False

    validation = validate_product_proof_contract(mutated)
    assert validation["valid"] is False
    assert "scientific_claim_authority_must_be_false" in validation["errors"]
    assert "go_no_go_policy_drift" in validation["errors"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("go_no_go_recommendation", "NO_GO_BROADER_IMPLEMENTATION"),
        ("broader_implementation_authorized", True),
        ("product_acceptance_ready", False),
        ("scientific_claim_ready", True),
        ("raw_payloads_included", True),
    ],
)
def test_report_tampering_fails_exact_regeneration(
    report: dict[str, object],
    contract: dict[str, object],
    field: str,
    value: object,
) -> None:
    mutated = deepcopy(report)
    mutated[field] = value

    validation = validate_product_proof_report(
        report=mutated,
        repo_root=REPO_ROOT,
        contract=contract,
    )
    assert validation["valid"] is False
    assert "report_not_exact_regeneration" in validation["errors"]


def test_markdown_and_launch_instructions_preserve_authority_boundary(
    report: dict[str, object],
) -> None:
    markdown = render_product_proof_markdown(report)
    launch = render_local_launch_instructions()

    assert "GO_BROADER_IMPLEMENTATION" in markdown
    assert "None" in markdown
    assert "127.0.0.1" in launch
    assert "outside Git" in launch
    assert "seven-file package" in launch
    assert "does not grant" in launch


def test_product_proof_package_round_trip(tmp_path: Path) -> None:
    output = tmp_path / "proof"

    written = write_product_proof_package(repo_root=REPO_ROOT, output_dir=output)
    loaded = load_product_proof_package(repo_root=REPO_ROOT, report_dir=output)

    assert loaded == written
    assert {path.name for path in output.iterdir()} == set(PACKAGE_FILE_SET)
    assert loaded["go_no_go_recommendation"] == "GO_BROADER_IMPLEMENTATION"
    assert loaded["product_acceptance_ready"] is True


@pytest.mark.parametrize(
    ("path", "mutation"),
    [
        ("product_proof_report.json", "json"),
        ("product_proof_report.md", "text"),
        ("local_launch.md", "text"),
        ("validation.json", "json"),
    ],
)
def test_product_proof_package_rejects_tampering(
    tmp_path: Path, path: str, mutation: str
) -> None:
    output = tmp_path / path.replace(".", "-")
    write_product_proof_package(repo_root=REPO_ROOT, output_dir=output)
    target = output / path
    if mutation == "json":
        payload = load_json_object(target)
        payload["tampered"] = True
        write_json_object(target, payload)
    else:
        target.write_text(target.read_text() + "\ntampered\n")

    with pytest.raises(ValueError):
        load_product_proof_package(repo_root=REPO_ROOT, report_dir=output)


def test_product_proof_package_rejects_extra_file_and_symlink(tmp_path: Path) -> None:
    output = tmp_path / "extra"
    write_product_proof_package(repo_root=REPO_ROOT, output_dir=output)
    (output / "extra.txt").write_text("not allowlisted")
    with pytest.raises(ValueError, match="file set mismatch"):
        load_product_proof_package(repo_root=REPO_ROOT, report_dir=output)

    symlink_output = tmp_path / "symlink"
    write_product_proof_package(repo_root=REPO_ROOT, output_dir=symlink_output)
    target = symlink_output / "product_proof_report.md"
    target.unlink()
    target.symlink_to(symlink_output / "local_launch.md")
    with pytest.raises(ValueError, match="unsafe paths"):
        load_product_proof_package(repo_root=REPO_ROOT, report_dir=symlink_output)


def test_product_proof_writer_rejects_repo_and_nonempty_destination(
    tmp_path: Path,
) -> None:
    with pytest.raises(RuntimeError, match="inside repo"):
        write_product_proof_package(
            repo_root=REPO_ROOT,
            output_dir=REPO_ROOT / "product-proof-output",
        )

    output = tmp_path / "nonempty"
    output.mkdir()
    (output / "keep.txt").write_text("user content")
    with pytest.raises(ValueError, match="absent or empty"):
        write_product_proof_package(repo_root=REPO_ROOT, output_dir=output)
