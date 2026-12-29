from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_v3_failure_review import (
    FAILURE_REVIEW_PATH,
    GENERATOR_SOURCE_PATH,
    build_failure_review,
)
from neural_geometry.neural_atlas_ui import (
    CONTRACT_PATH,
    build_stage2g_v3_failure_read_model,
    build_ui_state_gallery_read_model,
    render_evidence_cockpit,
    validate_evidence_cockpit_html,
)
from neural_geometry.neural_atlas_visuals import (
    ATLAS_FIELD_CONTRACT_PATH,
    build_atlas_field_scene,
    load_atlas_field_contract,
    render_atlas_field,
    validate_atlas_field_contract,
    validate_atlas_field_scene,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
STATE_GALLERY_PATH = Path("tests/fixtures/neural_atlas/ui_state_gallery_v1.json")


@pytest.fixture(scope="module")
def read_model_contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def atlas_contract() -> dict[str, object]:
    return load_atlas_field_contract(REPO_ROOT)


@pytest.fixture(scope="module")
def failure_read_model(
    read_model_contract: dict[str, object],
) -> dict[str, object]:
    review = build_failure_review(
        failure_review_text=(REPO_ROOT / FAILURE_REVIEW_PATH).read_text(),
        generator_source_text=(REPO_ROOT / GENERATOR_SOURCE_PATH).read_text(),
    )
    return build_stage2g_v3_failure_read_model(
        failure_review=review,
        contract=read_model_contract,
    )


def test_atlas_field_contract_is_additive_and_fail_closed(
    atlas_contract: dict[str, object],
) -> None:
    validation = validate_atlas_field_contract(atlas_contract)

    assert ATLAS_FIELD_CONTRACT_PATH == Path(
        "protocols/product_contracts/neural_atlas_atlas_field_v1.json"
    )
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert atlas_contract["visual_role"] == "PRESENTATION_COORDINATES_ONLY"
    assert set(atlas_contract["ui_authority"].values()) == {False}  # type: ignore[union-attr]
    assert atlas_contract["raw_payloads_rendered"] is False
    assert atlas_contract["research_recomputation_performed"] is False


def test_atlas_field_contract_rejects_semantic_or_authorized_geometry(
    atlas_contract: dict[str, object],
) -> None:
    mutated = deepcopy(atlas_contract)
    mutated["coordinate_policy"]["semantic_distance_claimed"] = True  # type: ignore[index]
    mutated["ui_authority"]["model_execution_authorized"] = True  # type: ignore[index]

    validation = validate_atlas_field_contract(mutated)

    assert validation["valid"] is False
    assert "coordinate_policy_semantic_distance_claimed_must_be_false" in validation[
        "errors"
    ]
    assert "atlas_field_ui_authority_must_be_false" in validation["errors"]


def test_atlas_field_scene_binds_every_gate_once(
    failure_read_model: dict[str, object],
    atlas_contract: dict[str, object],
) -> None:
    scene = build_atlas_field_scene(
        read_model=failure_read_model,
        contract=atlas_contract,
    )
    validation = validate_atlas_field_scene(
        scene,
        read_model=failure_read_model,
        contract=atlas_contract,
    )

    assert validation["valid"] is True
    assert validation["mark_count"] == len(failure_read_model["gate_cells"])  # type: ignore[arg-type]
    assert scene["source_read_model_canonical_sha256"] == canonical_json_sha256(
        failure_read_model
    )
    assert scene["contract_canonical_sha256"] == canonical_json_sha256(
        atlas_contract
    )
    assert {mark["gate_id"] for mark in scene["marks"]} == {  # type: ignore[union-attr]
        cell["gate_id"] for cell in failure_read_model["gate_cells"]  # type: ignore[union-attr]
    }
    assert scene["raw_payloads_rendered"] is False
    assert scene["research_recomputation_performed"] is False
    assert scene["scientific_claim_ready"] is False


def test_atlas_field_scene_preserves_failure_and_authority_strata(
    failure_read_model: dict[str, object],
    atlas_contract: dict[str, object],
) -> None:
    scene = build_atlas_field_scene(
        read_model=failure_read_model,
        contract=atlas_contract,
    )
    stratum_by_gate = {
        mark["gate_id"]: mark["stratum"] for mark in scene["marks"]  # type: ignore[union-attr]
    }

    assert stratum_by_gate["v3_lgd_ordering"] == "FRACTURE"
    assert stratum_by_gate["v3_ood_error_limit"] == "FRACTURE"
    assert stratum_by_gate["v3_retry_authority"] == "AUTHORITY_BOUNDARY"
    assert stratum_by_gate["v3_ps_ordering"] == "SUPPORTED"


def test_atlas_field_scene_rejects_coordinate_or_binding_tamper(
    failure_read_model: dict[str, object],
    atlas_contract: dict[str, object],
) -> None:
    scene = build_atlas_field_scene(
        read_model=failure_read_model,
        contract=atlas_contract,
    )
    scene["marks"][0]["x"] = 999  # type: ignore[index]
    scene["marks"][1]["source_binding_id"] = "unknown_binding"  # type: ignore[index]

    validation = validate_atlas_field_scene(
        scene,
        read_model=failure_read_model,
        contract=atlas_contract,
    )

    assert validation["valid"] is False
    assert "atlas_field_mark_binding_or_layout_mismatch" in validation["errors"]
    assert "atlas_field_unknown_source_binding" in validation["errors"]


def test_atlas_field_scene_rejects_observer_frame_digest_tamper(
    failure_read_model: dict[str, object],
    atlas_contract: dict[str, object],
) -> None:
    scene = build_atlas_field_scene(
        read_model=failure_read_model,
        contract=atlas_contract,
    )
    scene["observer_frame_canonical_sha256"] = "0" * 64

    validation = validate_atlas_field_scene(
        scene,
        read_model=failure_read_model,
        contract=atlas_contract,
    )

    assert validation["valid"] is False
    assert "atlas_field_observer_frame_digest_mismatch" in validation["errors"]


def test_atlas_field_renderer_is_source_bound_and_accessible(
    failure_read_model: dict[str, object],
    atlas_contract: dict[str, object],
) -> None:
    scene = build_atlas_field_scene(
        read_model=failure_read_model,
        contract=atlas_contract,
    )
    content = render_atlas_field(scene)

    assert "Atlas Field" in content
    assert "Presentation coordinates only" in content
    assert 'data-atlas-lens="FRACTURE"' in content
    assert 'role="img"' in content
    assert 'role="button" tabindex="0"' in content
    assert "PRESENTATION FIELD / NOT LATENT SPACE" in content
    for mark in scene["marks"]:  # type: ignore[union-attr]
        assert mark["source_binding_id"] in content
        assert mark["endpoint_id"] in content
    assert "http://" not in content
    assert "https://" not in content


def test_atlas_field_renderer_escapes_derived_labels(
    failure_read_model: dict[str, object],
    atlas_contract: dict[str, object],
) -> None:
    mutated = deepcopy(failure_read_model)
    mutated["gate_cells"][0]["label"] = "<script>not markup</script>"  # type: ignore[index]
    scene = build_atlas_field_scene(read_model=mutated, contract=atlas_contract)
    content = render_atlas_field(scene)

    assert "&lt;script&gt;not markup&lt;/script&gt;" in content
    assert "<script>not markup</script>" not in content


def test_state_gallery_maps_all_declared_states_without_hiding_failures(
    read_model_contract: dict[str, object],
    atlas_contract: dict[str, object],
) -> None:
    state_fixture = load_json_object(REPO_ROOT / STATE_GALLERY_PATH)
    read_model = build_ui_state_gallery_read_model(
        state_fixture=state_fixture,
        contract=read_model_contract,
    )
    scene = build_atlas_field_scene(
        read_model=read_model,
        contract=atlas_contract,
    )
    outcomes = {mark["gate_outcome"] for mark in scene["marks"]}  # type: ignore[union-attr]
    strata = {mark["stratum"] for mark in scene["marks"]}  # type: ignore[union-attr]

    assert outcomes == set(read_model_contract["allowed_gate_outcomes"])
    assert strata == {
        "SUPPORTED",
        "FRACTURE",
        "AUTHORITY_BOUNDARY",
        "UNRESOLVED",
    }


def test_evidence_cockpit_integrates_atlas_field_without_new_authority(
    failure_read_model: dict[str, object],
    read_model_contract: dict[str, object],
) -> None:
    content = render_evidence_cockpit(failure_read_model)
    validation = validate_evidence_cockpit_html(
        content,
        read_model=failure_read_model,
        contract=read_model_contract,
    )

    assert validation["valid"] is True
    assert validation["atlas_field_scene_validation"]["valid"] is True  # type: ignore[index]
    assert 'data-view-target="atlas_field"' in content
    assert 'id="atlas-field-scene-data"' in content
    assert "FRACTURE: 'Fracture lens" in content
    assert "No research execution authority" in content
    assert "No metric recomputation" in content
