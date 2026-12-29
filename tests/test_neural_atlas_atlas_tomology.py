from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object, write_json_object
from neural_geometry.neural_atlas_atlas_tomology import (
    CONTRACT_PATH,
    PACKAGE_FILE_SET,
    READ_MODEL_CLAIM_CLASSIFICATION,
    READ_MODEL_EVIDENCE_CLASS,
    READ_MODEL_SCHEMA_VERSION,
    build_atlas_tomology_read_model,
    load_atlas_tomology_package,
    render_atlas_tomology_instruments,
    validate_atlas_tomology_contract,
    validate_atlas_tomology_html,
    validate_atlas_tomology_read_model,
    write_atlas_tomology_package,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path("tests/fixtures/neural_atlas/atlas_tomology_gallery_v1.json")


@pytest.fixture(scope="module")
def contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def fixture() -> dict[str, object]:
    return load_json_object(REPO_ROOT / FIXTURE_PATH)


@pytest.fixture(scope="module")
def read_model(
    fixture: dict[str, object], contract: dict[str, object]
) -> dict[str, object]:
    return build_atlas_tomology_read_model(fixture=fixture, contract=contract)


def test_atlas_tomology_contract_is_fail_closed(contract: dict[str, object]) -> None:
    validation = validate_atlas_tomology_contract(contract)

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert contract["scientific_claim_ready"] is False
    assert contract["authority_state"] == "VIEW_ONLY"
    assert contract["raw_payloads_included"] is False
    assert contract["research_recomputation_allowed"] is False
    assert tuple(contract["package_file_set"]) == PACKAGE_FILE_SET


def test_adapter_builds_complete_atlas_and_tomology_surfaces(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    validation = validate_atlas_tomology_read_model(
        read_model, contract=contract, fixture=fixture
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert read_model["schema_version"] == READ_MODEL_SCHEMA_VERSION
    assert read_model["evidence_class"] == READ_MODEL_EVIDENCE_CLASS
    assert read_model["claim_classification"] == READ_MODEL_CLAIM_CLASSIFICATION
    assert read_model["authority_state"] == "VIEW_ONLY"
    assert read_model["scientific_claim_ready"] is False
    assert read_model["research_recomputation_performed"] is False
    assert validation["atlas_cell_count"] == 12
    assert validation["profile_count"] == 3
    assert validation["pattern_count"] == 5
    assert validation["transition_count"] == 6
    assert validation["registry_count"] == 4
    assert validation["source_binding_count"] == 30


def test_matrix_is_rectangular_and_contributions_are_declared(
    read_model: dict[str, object],
) -> None:
    cells = read_model["atlas_cells"]
    pairs = {(item["family_id"], item["layer_index"]) for item in cells}  # type: ignore[union-attr]

    assert len(pairs) == 12
    measured = [
        item
        for item in cells  # type: ignore[union-attr]
        if item["cell_state"] in {"SUPPORTED", "AMBIGUOUS"}
    ]
    assert measured
    assert all(
        set(item["contribution_shares"]) == {"identity", "line", "cycle", "residual"}
        for item in measured
    )
    assert all(abs(sum(item["contribution_shares"].values()) - 1.0) < 1e-9 for item in measured)


def test_unknown_and_failed_control_remain_first_class(
    read_model: dict[str, object],
) -> None:
    cells = read_model["atlas_cells"]
    by_state = {item["cell_state"]: item for item in cells}  # type: ignore[union-attr]

    assert by_state["UNKNOWN"]["structural_glyph"] == "UNKNOWN_SIGNATURE"
    assert by_state["FAILED_CONTROL"]["structural_glyph"] == "FAILED_CONTROL_MARK"
    for state in ("UNKNOWN", "FAILED_CONTROL"):
        assert by_state[state]["support_score"] is None
        assert by_state[state]["contribution_shares"] is None
    assert {item["pattern_state"] for item in read_model["patterns"]} >= {  # type: ignore[union-attr]
        "UNKNOWN",
        "AMBIGUOUS",
        "NEGATIVE_CONTROL_FAILED",
    }


def test_emergence_annotations_are_diagnostic_and_unknown_can_abstain(
    read_model: dict[str, object],
) -> None:
    annotations = {
        profile["family_id"]: profile["emergence_annotation"]
        for profile in read_model["layer_profiles"]  # type: ignore[union-attr]
    }

    assert annotations["cyclic_weekday"]["annotation_state"] == "DECLARED_DIAGNOSTIC"
    assert "not an optimized winner" in annotations["cyclic_weekday"]["rationale"]
    assert annotations["cyclic_month"]["annotation_state"] == "UNKNOWN"
    assert annotations["cyclic_month"]["layer_index"] is None


def test_registry_preserves_all_review_states(read_model: dict[str, object]) -> None:
    assert {item["review_state"] for item in read_model["open_registry"]} == {  # type: ignore[union-attr]
        "OPEN",
        "EXPLAINED_BY_KNOWN_ARTIFACT",
        "STILL_AMBIGUOUS",
        "RETIRED",
    }


@pytest.mark.parametrize(
    ("mutator", "expected_error"),
    [
        (
            lambda model: model["observer_frame"].update({"projection": "invented_projection"}),  # type: ignore[union-attr]
            "observer_frame_drift",
        ),
        (
            lambda model: model["atlas_cells"][0].update({"structural_glyph": "BRAIN_GLOBE"}),  # type: ignore[index,union-attr]
            "atlas_glyph_invalid:atlas_cyclic_weekday_L00",
        ),
        (
            lambda model: model["atlas_cells"][0]["contribution_shares"].update({"cycle": 0.90}),  # type: ignore[index,union-attr]
            "atlas_contribution_sum_invalid:atlas_cyclic_weekday_L00",
        ),
        (
            lambda model: model["atlas_cells"][6].update({"support_score": 0.70}),  # type: ignore[index,union-attr]
            "atlas_nonmeasured_value_present:atlas_cyclic_month_L12",
        ),
        (
            lambda model: model.update({"activations": [1, 2, 3]}),
            "prohibited_raw_key:$.activations",
        ),
    ],
)
def test_validator_rejects_drift_and_raw_payloads(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
    mutator: object,
    expected_error: str,
) -> None:
    mutated = deepcopy(read_model)
    mutator(mutated)  # type: ignore[operator]

    validation = validate_atlas_tomology_read_model(
        mutated, contract=contract, fixture=fixture
    )

    assert validation["valid"] is False
    assert expected_error in validation["errors"]


def test_renderer_exposes_equivalent_views_and_boundaries(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    content = render_atlas_tomology_instruments(read_model)
    validation = validate_atlas_tomology_html(
        content, read_model=read_model, contract=contract, fixture=fixture
    )

    assert validation["valid"] is True
    assert validation["errors"] == []
    assert 'id="atlas-instrument"' in content
    assert 'id="tomology-instrument"' in content
    assert "Layer × family matrix" in content
    assert "Layer emergence profile" in content
    assert "Contribution-share view" in content
    assert "Pattern catalog" in content
    assert "Observed transition map" in content
    assert "OSTR open registry" in content
    assert content.count("Table equivalent") >= 6
    assert "Unknown and ambiguity remain first-class" in content
    assert "No invented coordinates" in content
    assert "No research recomputation" in content
    assert "Content-Security-Policy" in content
    assert "prefers-reduced-motion" in content
    assert "@media print" in content
    assert all(token not in content.lower() for token in ("http://", "https://", "fetch("))


def test_html_validator_rejects_boundary_or_render_drift(
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    content = render_atlas_tomology_instruments(read_model)
    mutated = content.replace("No invented coordinates", "Invented coordinates enabled")

    validation = validate_atlas_tomology_html(
        mutated, read_model=read_model, contract=contract, fixture=fixture
    )

    assert validation["valid"] is False
    assert "html_not_exact_regeneration" in validation["errors"]
    assert "required_html_text_missing:No invented coordinates" in validation["errors"]


def test_package_is_deterministic_and_round_trips(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    write_atlas_tomology_package(
        repo_root=REPO_ROOT,
        output_dir=first,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    write_atlas_tomology_package(
        repo_root=REPO_ROOT,
        output_dir=second,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )

    assert {path.name for path in first.iterdir()} == set(PACKAGE_FILE_SET)
    assert {path.name: path.read_bytes() for path in first.iterdir()} == {
        path.name: path.read_bytes() for path in second.iterdir()
    }
    assert (
        load_atlas_tomology_package(
            report_dir=first, contract=contract, fixture=fixture
        )
        == read_model
    )


def test_loader_rejects_digest_tamper(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    report_dir = tmp_path / "package"
    write_atlas_tomology_package(
        repo_root=REPO_ROOT,
        output_dir=report_dir,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    model_path = report_dir / "atlas_tomology_read_model.json"
    payload = load_json_object(model_path)
    payload["authority_state"] = "EXECUTE"
    write_json_object(model_path, payload)

    with pytest.raises(ValueError, match="digest mismatch"):
        load_atlas_tomology_package(
            report_dir=report_dir, contract=contract, fixture=fixture
        )


def test_loader_rejects_extra_file_and_stale_receipt(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    report_dir = tmp_path / "package"
    write_atlas_tomology_package(
        repo_root=REPO_ROOT,
        output_dir=report_dir,
        read_model=read_model,
        contract=contract,
        fixture=fixture,
    )
    (report_dir / "undeclared.txt").write_text("undeclared")
    with pytest.raises(ValueError, match="file set mismatch"):
        load_atlas_tomology_package(
            report_dir=report_dir, contract=contract, fixture=fixture
        )
    (report_dir / "undeclared.txt").unlink()
    validation_path = report_dir / "validation.json"
    receipt = load_json_object(validation_path)
    receipt["created_at"] = "stale"
    write_json_object(validation_path, receipt)
    manifest_path = report_dir / "manifest.json"
    manifest = load_json_object(manifest_path)
    for entry in manifest["files"]:
        if entry["path"] == "validation.json":
            import hashlib

            entry["sha256"] = hashlib.sha256(validation_path.read_bytes()).hexdigest()
    write_json_object(manifest_path, manifest)
    with pytest.raises(ValueError, match="receipt is stale"):
        load_atlas_tomology_package(
            report_dir=report_dir, contract=contract, fixture=fixture
        )


def test_writer_rejects_repo_and_nonempty_destinations(
    tmp_path: Path,
    read_model: dict[str, object],
    fixture: dict[str, object],
    contract: dict[str, object],
) -> None:
    with pytest.raises(RuntimeError, match="inside repo"):
        write_atlas_tomology_package(
            repo_root=REPO_ROOT,
            output_dir=REPO_ROOT / "generated-atlas-tomology",
            read_model=read_model,
            contract=contract,
            fixture=fixture,
        )
    nonempty = tmp_path / "nonempty"
    nonempty.mkdir()
    (nonempty / "existing").write_text("keep")
    with pytest.raises(ValueError, match="absent or empty"):
        write_atlas_tomology_package(
            repo_root=REPO_ROOT,
            output_dir=nonempty,
            read_model=read_model,
            contract=contract,
            fixture=fixture,
        )
