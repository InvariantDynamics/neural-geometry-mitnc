from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.capacity_jump_preregistration import (
    CONTINUOUS_ENDPOINTS,
    EVIDENCE_CLASS,
    FAILURE_REVIEW_PATH,
    MODEL_REGISTRY_PATH,
    PREREGISTRATION_ID,
    SCHEMA_VERSION,
    SPEC_CANONICAL_SHA256,
    SPEC_PATH,
    _sha256_file,
    build_capacity_jump_preregistration,
    main,
    validate_capacity_jump_preregistration,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, str]:
    return (
        load_json_object(REPO_ROOT / SPEC_PATH),
        load_json_object(REPO_ROOT / MODEL_REGISTRY_PATH),
        _sha256_file(REPO_ROOT / FAILURE_REVIEW_PATH),
    )


def _validate(payload: dict) -> dict:
    _, registry, review_sha256 = _inputs()
    return validate_capacity_jump_preregistration(
        payload,
        model_registry=registry,
        failure_review_sha256=review_sha256,
    )


def test_committed_capacity_jump_spec_matches_builder_and_digest() -> None:
    payload, registry, review_sha256 = _inputs()
    expected = build_capacity_jump_preregistration(
        model_registry=registry,
        failure_review_sha256=review_sha256,
    )
    validation = _validate(payload)

    assert payload == expected
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["preregistration_id"] == PREREGISTRATION_ID
    assert payload["evidence_class"] == EVIDENCE_CLASS
    assert canonical_json_sha256(payload) == SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_model_depth_prompt_and_search_budget_are_matched() -> None:
    payload, *_ = _inputs()
    models = payload["model_registry_binding"]["models"]

    assert [model["model_key"] for model in models] == ["pythia410m", "pythia12b"]
    assert [model["layer_indices"] for model in models] == [[12, 24], [18, 36]]
    assert all(model["depth_fractions"] == [0.5, 1.0] for model in models)
    assert payload["prompt_and_control_contract"]["pair_count"] == 5
    assert payload["search_budget_contract"] == {
        "condition_count_per_pair": 2,
        "depth_fraction_count_per_model": 2,
        "fixed_before_execution": True,
        "identical_cells_per_model": 20,
        "model_count": 2,
        "opportunity_normalization_unit": "model_layer_prompt_family_cell",
        "prompt_control_pair_count": 5,
        "standardized_model_layer_family_condition_cells": 40,
        "unplanned_scan_or_best_layer_selection": "forbidden",
    }


def test_continuous_endpoints_multiplicity_and_interpretation_are_frozen() -> None:
    payload, *_ = _inputs()
    endpoints = payload["endpoint_contract"]
    multiplicity = payload["multiplicity_and_uncertainty"]
    interpretation = payload["interpretation_contract"]

    assert endpoints["continuous_endpoint_ids"] == list(CONTINUOUS_ENDPOINTS)
    assert endpoints["binary_only_conclusion"] == "forbidden"
    assert endpoints["analysis_spec_required_before_any_model_execution"] is True
    assert multiplicity["method"] == (
        "paired_sign_flip_max_statistic_familywise_error_control"
    )
    assert multiplicity["familywise_alpha"] == 0.05
    assert multiplicity["resample_count"] == 10000
    assert interpretation["absolute_count_up_density_and_strength_flat"] == (
        "opportunity_surface_supported"
    )
    assert interpretation["causal_or_mechanistic_claim"] == "not_permitted"


def test_resource_stops_and_all_execution_authority_are_fail_closed() -> None:
    payload, *_ = _inputs()
    stops = payload["resource_stop_contract"]
    boundary = payload["execution_boundary"]

    assert stops["one_model_resident_at_a_time"] is True
    assert stops["410m_and_12b_concurrent_residency"] == "forbidden"
    assert stops["runtime_available_memory_floor_gib"] == 8
    assert stops["swap_delta_from_preload_baseline_bytes_maximum"] == 0
    assert stops["automatic_retry_after_resource_stop"] == "forbidden"
    assert boundary["contract_only"] is True
    assert all(
        boundary[key] is False
        for key in (
            "model_cache_read",
            "model_load_authorized",
            "model_inference_authorized",
            "payload_generation_authorized",
            "metric_execution_authorized",
            "stage2g_role_reopened",
        )
    )


def test_validator_rejects_payload_authority_budget_resource_and_multiplicity_mutation() -> None:
    payload, *_ = _inputs()
    tampered = deepcopy(payload)
    tampered["results"] = {"pocket_count_observed": 4}
    tampered["execution_boundary"]["model_load_authorized"] = True
    tampered["search_budget_contract"]["identical_cells_per_model"] = 40
    tampered["resource_stop_contract"]["runtime_available_memory_floor_gib"] = 1
    tampered["multiplicity_and_uncertainty"]["familywise_alpha"] = 0.2
    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "capacity_jump_contains_result_or_payload_fields" in validation["errors"]
    assert "capacity_jump_execution_authority_must_remain_false" in validation["errors"]
    assert "capacity_jump_search_budget_mismatch" in validation["errors"]
    assert "capacity_jump_resource_stop_contract_mismatch" in validation["errors"]
    assert "capacity_jump_multiplicity_contract_mismatch" in validation["errors"]
    assert "capacity_jump_preregistration_does_not_match_frozen_builder" in validation[
        "errors"
    ]
    assert "capacity_jump_preregistration_canonical_sha256_mismatch" in validation[
        "errors"
    ]


def test_builder_rejects_model_registry_or_failure_review_drift() -> None:
    _, registry, review_sha256 = _inputs()
    drifted = deepcopy(registry)
    next(
        model for model in drifted["models"] if model["model_key"] == "pythia12b"
    )["default_layer_indices"] = [17, 36]

    with pytest.raises(ValueError, match="frozen local model registry"):
        build_capacity_jump_preregistration(
            model_registry=drifted,
            failure_review_sha256=review_sha256,
        )
    with pytest.raises(ValueError, match="exact Stage 2G v3 failure review"):
        build_capacity_jump_preregistration(
            model_registry=registry,
            failure_review_sha256="0" * 64,
        )


def test_cli_validates_without_model_or_payload_access(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["stage2g_support_read"] is False
    assert report["model_cache_read"] is False
    assert report["model_inference_used"] is False
    assert report["payload_generated"] is False
    assert report["execution_authorized"] is False
    assert report["next_step"] == (
        "payload_free_capacity_jump_analysis_and_runner_contract"
    )
