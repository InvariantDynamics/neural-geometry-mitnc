from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.capacity_jump_cell_universe_amendment import (
    AMENDMENT_CANONICAL_SHA256,
    AMENDMENT_PATH,
    ANALYSIS_CONTRACT_PATH,
    CONDITION_ASSIGNMENTS_PER_CELL,
    CONDITION_ASSIGNMENTS_PER_MODEL,
    CONDITION_ASSIGNMENTS_TOTAL,
    INFERENTIAL_CELLS_PER_MODEL,
    INFERENTIAL_CELLS_TOTAL,
    MAX_STAT_FAMILY_SIZE,
    PREREGISTRATION_PATH,
    build_capacity_jump_cell_universe_amendment,
    main,
    validate_capacity_jump_cell_universe_amendment,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / AMENDMENT_PATH),
        load_json_object(REPO_ROOT / PREREGISTRATION_PATH),
        load_json_object(REPO_ROOT / ANALYSIS_CONTRACT_PATH),
    )


def _validate(payload: dict) -> dict:
    _, preregistration, analysis_contract = _inputs()
    return validate_capacity_jump_cell_universe_amendment(
        payload,
        preregistration=preregistration,
        analysis_contract=analysis_contract,
    )


def test_committed_amendment_matches_builder_and_frozen_digest() -> None:
    payload, preregistration, analysis_contract = _inputs()
    expected = build_capacity_jump_cell_universe_amendment(
        preregistration=preregistration,
        analysis_contract=analysis_contract,
    )
    report = _validate(payload)

    assert payload == expected
    assert canonical_json_sha256(payload) == AMENDMENT_CANONICAL_SHA256
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["scientific_claim_ready"] is False


def test_cell_universe_distinguishes_inference_from_condition_assignments() -> None:
    payload, *_ = _inputs()
    cells = payload["cell_universe_contract"]
    dimensions = cells["inferential_dimensions"]

    assert INFERENTIAL_CELLS_PER_MODEL == (
        dimensions["depth_fraction_count_per_model"]
        * dimensions["prompt_family_count"]
    )
    assert INFERENTIAL_CELLS_TOTAL == (
        dimensions["model_count"] * INFERENTIAL_CELLS_PER_MODEL
    )
    assert CONDITION_ASSIGNMENTS_PER_CELL == 2
    assert CONDITION_ASSIGNMENTS_PER_MODEL == (
        INFERENTIAL_CELLS_PER_MODEL * CONDITION_ASSIGNMENTS_PER_CELL
    )
    assert CONDITION_ASSIGNMENTS_TOTAL == (
        INFERENTIAL_CELLS_TOTAL * CONDITION_ASSIGNMENTS_PER_CELL
    )
    assert cells["condition_assignments_are_separate_inferential_cells"] is False
    assert cells["positive_and_control_are_one_matched_inferential_cell"] is True


def test_density_max_stat_and_opportunity_interpretation_are_exact() -> None:
    payload, *_ = _inputs()
    inference = payload["density_and_multiplicity_contract"]
    opportunity = payload["opportunity_surface_contract"]

    assert inference["candidate_density_denominator_per_model"] == 10
    assert inference["max_stat_family_size"] == MAX_STAT_FAMILY_SIZE == 20
    assert inference["models_pooled_for_density"] is False
    assert opportunity["identifiability"] == "not_separately_identifiable"
    assert opportunity["absolute_count_and_density_can_diverge_within_model"] is False
    assert opportunity["opportunity_surface_supported_conclusion_permitted"] is False


def test_supersession_is_narrow_and_all_other_fields_remain_frozen() -> None:
    payload, *_ = _inputs()
    supersession = payload["supersession"]
    fields = {
        item["path"] for item in supersession["superseded_upstream_fields"]
    }

    assert fields == {
        "preregistration.search_budget_contract.identical_cells_per_model",
        "preregistration.hypotheses.opportunity_surface_alternative",
        (
            "preregistration.interpretation_contract."
            "absolute_count_up_density_and_strength_flat"
        ),
    }
    assert supersession["all_other_upstream_fields_remain_frozen"] is True
    retained = supersession["retained_clarifications_not_supersessions"]
    assert (
        retained[
            "preregistration.search_budget_contract."
            "standardized_model_layer_family_condition_cells"
        ]
        == 40
    )
    assert (
        retained[
            "analysis_contract.analysis_contract.model_level_reporting."
            "candidate_density"
        ]
        == "candidate_count_divided_by_10"
    )


def test_validator_rejects_payload_authority_count_and_supersession_mutation() -> None:
    payload, *_ = _inputs()
    tampered = deepcopy(payload)
    tampered["results"] = {"candidate_count": 4}
    tampered["execution_boundary"]["model_inference_authorized"] = True
    tampered["cell_universe_contract"]["inferential_cells_per_model"] = 20
    tampered["supersession"]["superseded_upstream_fields"].append(
        {"path": "preregistration.endpoint_contract", "replacement_value": {}}
    )
    report = _validate(tampered)

    assert report["valid"] is False
    assert "cell_universe_amendment_contains_result_or_payload_fields" in report[
        "errors"
    ]
    assert "cell_universe_amendment_execution_boundary_mismatch" in report["errors"]
    assert "cell_universe_contract_mismatch" in report["errors"]
    assert "cell_universe_supersession_scope_mismatch" in report["errors"]
    assert "cell_universe_amendment_does_not_match_frozen_builder" in report["errors"]
    assert "cell_universe_amendment_canonical_sha256_mismatch" in report["errors"]


def test_builder_rejects_either_upstream_digest_drift() -> None:
    _, preregistration, analysis_contract = _inputs()
    drifted_preregistration = deepcopy(preregistration)
    drifted_preregistration["search_budget_contract"]["model_count"] = 3
    with pytest.raises(ValueError, match="frozen preregistration"):
        build_capacity_jump_cell_universe_amendment(
            preregistration=drifted_preregistration,
            analysis_contract=analysis_contract,
        )

    drifted_analysis = deepcopy(analysis_contract)
    drifted_analysis["analysis_contract"]["cell_aggregation"]["cell_count"] = 40
    with pytest.raises(ValueError, match="frozen analysis contract"):
        build_capacity_jump_cell_universe_amendment(
            preregistration=preregistration,
            analysis_contract=drifted_analysis,
        )


def test_cli_is_payload_free_and_authority_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["inferential_cells_per_model"] == 10
    assert report["condition_assignments_total"] == 40
    assert report["max_stat_family_size"] == 20
    assert report["opportunity_surface_identifiable"] is False
    assert report["model_cache_read"] is False
    assert report["hardware_memory_read"] is False
    assert report["model_loaded"] is False
    assert report["model_inference_used"] is False
    assert report["payload_generated"] is False
    assert report["capacity_one_shot_authorized"] is False
