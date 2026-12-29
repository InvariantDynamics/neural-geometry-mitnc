from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.neural_atlas_frame_parallax import (
    FRAME_PARALLAX_CONTRACT_PATH,
    build_frame_parallax_scene,
    load_frame_parallax_contract,
    render_frame_parallax,
    validate_frame_parallax_contract,
    validate_frame_parallax_scene,
)
from neural_geometry.neural_atlas_frame_shadow import (
    CONTRACT_PATH,
    build_frame_shadow_read_model,
    render_frame_shadow_instruments,
    validate_frame_shadow_html,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_PATH = Path("tests/fixtures/neural_atlas/frame_shadow_gallery_v1.json")


@pytest.fixture(scope="module")
def frame_shadow_contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CONTRACT_PATH)


@pytest.fixture(scope="module")
def fixture() -> dict[str, object]:
    return load_json_object(REPO_ROOT / FIXTURE_PATH)


@pytest.fixture(scope="module")
def read_model(
    fixture: dict[str, object], frame_shadow_contract: dict[str, object]
) -> dict[str, object]:
    return build_frame_shadow_read_model(
        fixture=fixture,
        contract=frame_shadow_contract,
    )


@pytest.fixture(scope="module")
def parallax_contract() -> dict[str, object]:
    return load_frame_parallax_contract(REPO_ROOT)


def test_frame_parallax_contract_is_presentation_only_and_fail_closed(
    parallax_contract: dict[str, object],
) -> None:
    validation = validate_frame_parallax_contract(parallax_contract)

    assert FRAME_PARALLAX_CONTRACT_PATH == Path(
        "protocols/product_contracts/neural_atlas_frame_parallax_v1.json"
    )
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert parallax_contract["visual_role"] == "OBSERVER_RELATIVE_PRESENTATION"
    assert set(parallax_contract["ui_authority"].values()) == {False}  # type: ignore[union-attr]
    assert parallax_contract["coordinate_policy"]["shared_axis_assumed"] is False  # type: ignore[index]
    assert parallax_contract["connector_policy"]["meaning"] == (  # type: ignore[index]
        "ENDPOINT_IDENTITY_ONLY"
    )


def test_frame_parallax_contract_rejects_delta_or_shared_axis_authority(
    parallax_contract: dict[str, object],
) -> None:
    mutated = deepcopy(parallax_contract)
    mutated["coordinate_policy"]["shared_axis_assumed"] = True  # type: ignore[index]
    mutated["connector_policy"]["cross_frame_delta_claimed"] = True  # type: ignore[index]
    mutated["ui_authority"]["winner_selection_authorized"] = True  # type: ignore[index]

    validation = validate_frame_parallax_contract(mutated)

    assert validation["valid"] is False
    assert "frame_parallax_shared_axis_assumed_must_be_false" in validation["errors"]
    assert "frame_parallax_cross_frame_delta_claimed_must_be_false" in validation[
        "errors"
    ]
    assert "frame_parallax_ui_authority_must_be_false" in validation["errors"]


def test_frame_parallax_scene_binds_both_planes_and_every_metric_cell(
    read_model: dict[str, object],
    parallax_contract: dict[str, object],
) -> None:
    scene = build_frame_parallax_scene(
        read_model=read_model,
        comparison_id="identity_vs_collapse",
        contract=parallax_contract,
    )
    validation = validate_frame_parallax_scene(
        scene,
        read_model=read_model,
        contract=parallax_contract,
    )

    assert validation["valid"] is True
    assert validation["plane_count"] == 2
    assert validation["mark_count"] == 10
    assert validation["connector_count"] == 5
    assert scene["source_read_model_canonical_sha256"] == canonical_json_sha256(
        read_model
    )
    assert {plane["side"] for plane in scene["frame_planes"]} == {"A", "B"}  # type: ignore[union-attr]
    assert {mark["source_binding_id"] for mark in scene["marks"]} == {  # type: ignore[union-attr]
        cell["source_binding_id"]
        for cell in read_model["metric_cells"]  # type: ignore[union-attr]
        if cell["observer_frame_id"]
        in {"frame_identity_preserving", "frame_rank_collapse"}
    }


def test_frame_parallax_positions_values_only_within_each_declared_axis(
    read_model: dict[str, object],
    parallax_contract: dict[str, object],
) -> None:
    scene = build_frame_parallax_scene(
        read_model=read_model,
        comparison_id="identity_vs_angular_control",
        contract=parallax_contract,
    )
    marks = {
        (mark["observer_frame_id"], mark["endpoint_id"]): mark
        for mark in scene["marks"]  # type: ignore[union-attr]
    }

    identity_ps = marks[("frame_identity_preserving", "PS_v1")]
    angular_ps = marks[("frame_angular_control", "PS_v1")]
    angular_pse = marks[("frame_angular_control", "PSE_v1")]
    assert identity_ps["x"] == 447.0
    assert angular_ps["x"] == pytest.approx(809.67, abs=0.001)
    assert identity_ps["numeric_position_rendered"] is True
    assert angular_ps["numeric_position_rendered"] is True
    assert angular_pse["x"] == 900.0
    assert angular_pse["numeric_position_rendered"] is False
    assert scene["compatibility"] == "INCOMPATIBLE_UNITS"
    assert all(
        connector["numeric_delta_computed"] is False
        and connector["meaning"] == "ENDPOINT_IDENTITY_ONLY"
        for connector in scene["connectors"]  # type: ignore[union-attr]
    )


def test_frame_parallax_scene_rejects_layout_and_connector_tamper(
    read_model: dict[str, object],
    parallax_contract: dict[str, object],
) -> None:
    scene = build_frame_parallax_scene(
        read_model=read_model,
        comparison_id="identity_vs_collapse",
        contract=parallax_contract,
    )
    scene["marks"][0]["x"] = 999  # type: ignore[index]
    scene["connectors"][0]["numeric_delta_computed"] = True  # type: ignore[index]

    validation = validate_frame_parallax_scene(
        scene,
        read_model=read_model,
        contract=parallax_contract,
    )

    assert validation["valid"] is False
    assert "frame_parallax_mark_binding_or_layout_mismatch" in validation["errors"]
    assert "frame_parallax_connector_mismatch" in validation["errors"]


def test_frame_parallax_renderer_is_source_bound_accessible_and_offline(
    read_model: dict[str, object],
    parallax_contract: dict[str, object],
) -> None:
    scene = build_frame_parallax_scene(
        read_model=read_model,
        comparison_id="identity_vs_collapse",
        contract=parallax_contract,
    )
    content = render_frame_parallax(scene)

    assert "Observer Parallax" in content
    assert "Independent axes" in content
    assert "Connector = endpoint identity only" in content
    assert 'role="img"' in content
    assert 'role="button" tabindex="0"' in content
    assert "PRESENTATION FIELD / NOT LATENT SPACE" in content
    for mark in scene["marks"]:  # type: ignore[union-attr]
        assert mark["source_binding_id"] in content
    assert "http://" not in content
    assert "https://" not in content


def test_frame_shadow_instruments_validate_all_scenes_and_render_one_live_field(
    read_model: dict[str, object],
    fixture: dict[str, object],
    frame_shadow_contract: dict[str, object],
) -> None:
    content = render_frame_shadow_instruments(read_model)
    validation = validate_frame_shadow_html(
        content,
        read_model=read_model,
        contract=frame_shadow_contract,
        fixture=fixture,
    )

    assert validation["valid"] is True
    assert len(validation["frame_parallax_scene_validations"]) == 3
    assert all(
        item["valid"] for item in validation["frame_parallax_scene_validations"]
    )
    assert content.count(">Observer Parallax</h3>") == 1
    assert "data-parallax-plane-label" in content
    assert "updateParallax" in content
    assert "[hidden]{display:none!important}" in content
    assert "No metric recomputation" in content
    assert "No research execution authority" in content
