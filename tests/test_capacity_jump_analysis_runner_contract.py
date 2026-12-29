from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.capacity_jump_analysis_runner_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    EVIDENCE_CLASS,
    MODEL_REGISTRY_PATH,
    PREREGISTRATION_PATH,
    RESAMPLE_COUNT,
    SCHEMA_VERSION,
    build_capacity_jump_analysis_runner_contract,
    exploratory_shape_error,
    jackknife_pseudovalues,
    main,
    max_stat_adjusted_pvalues,
    summarize_template_contrasts,
    template_contrast,
    validate_capacity_jump_analysis_runner_contract,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / CONTRACT_PATH),
        load_json_object(REPO_ROOT / PREREGISTRATION_PATH),
        load_json_object(REPO_ROOT / MODEL_REGISTRY_PATH),
    )


def _validate(payload: dict) -> dict:
    _, preregistration, registry = _inputs()
    return validate_capacity_jump_analysis_runner_contract(
        payload,
        repo_root=REPO_ROOT,
        preregistration=preregistration,
        model_registry=registry,
    )


def test_committed_contract_matches_builder_and_digest() -> None:
    payload, preregistration, registry = _inputs()
    expected = build_capacity_jump_analysis_runner_contract(
        repo_root=REPO_ROOT,
        preregistration=preregistration,
        model_registry=registry,
    )
    validation = _validate(payload)

    assert payload == expected
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["analysis_runner_contract_id"] == CONTRACT_ID
    assert payload["evidence_class"] == EVIDENCE_CLASS
    assert canonical_json_sha256(payload) == CONTRACT_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_fixture_pairs_are_text_identical_and_forward_deduplicated() -> None:
    payload, *_ = _inputs()
    fixtures = payload["prompt_fixture_bindings"]

    assert fixtures["pair_count"] == 5
    assert fixtures["prompt_count_per_model"] == 174
    assert fixtures["condition_evaluations_per_model"] == 348
    assert fixtures["duplicate_control_forward_passes"] == 0
    assert all(
        pair["prompt_text_template_and_label_identity_verified"] is True
        and pair["structural_assignment_differs"] is True
        and pair["control_forward_pass_deduplicated"] is True
        for pair in fixtures["pairs"]
    )


def test_template_endpoints_prefer_exact_geometry_to_shuffled_control() -> None:
    observed = [1.0, 2.0, 3.0, 1.0, 2.0, 1.0]
    positive = list(observed)
    control = [3.0, 1.0, 2.0, 2.0, 1.0, 3.0]
    contrast = template_contrast(
        positive_expected_distances=positive,
        control_expected_distances=control,
        observed_distances=observed,
    )

    assert contrast["distance_rank_margin"] > 0.5
    assert contrast["projection_shape_error_margin"] > 0.1
    assert exploratory_shape_error(positive, observed) == pytest.approx(0.0)


def test_template_aggregation_and_jackknife_are_exact() -> None:
    contrasts = [
        {"distance_rank_margin": 0.15, "projection_shape_error_margin": 0.08},
        {"distance_rank_margin": 0.20, "projection_shape_error_margin": 0.07},
        {"distance_rank_margin": 0.10, "projection_shape_error_margin": 0.06},
        {"distance_rank_margin": 0.18, "projection_shape_error_margin": 0.09},
    ]
    summary = summarize_template_contrasts(contrasts)
    pseudovalues = jackknife_pseudovalues(0.20, [0.18, 0.19, 0.17, 0.21])

    assert summary["distance_rank_margin"] == pytest.approx(0.1575)
    assert summary["projection_shape_error_margin"] == pytest.approx(0.075)
    assert summary["cross_template_persistence_margin"] == pytest.approx(0.0675)
    assert summary["joint_positive_template_fraction"] == 1.0
    assert pseudovalues == pytest.approx([0.26, 0.23, 0.29, 0.17])


def test_max_stat_is_deterministic_and_orders_strong_before_null_cell() -> None:
    cells = {
        "strong": {f"unit_{i}": value for i, value in enumerate([0.4, 0.5, 0.3, 0.6, 0.45, 0.55])},
        "null": {f"unit_{i}": value for i, value in enumerate([0.02, -0.01, 0.0, 0.01, -0.02, 0.0])},
    }
    first = max_stat_adjusted_pvalues(cells, resample_count=500, seed=17)
    second = max_stat_adjusted_pvalues(cells, resample_count=500, seed=17)

    assert first == second
    assert first["strong"] < first["null"]


def test_contract_freezes_gate_runner_resources_and_no_execution() -> None:
    payload, *_ = _inputs()
    gate = payload["analysis_contract"]["pocket_candidate_gate"]
    runner = payload["runner_contract"]
    resources = payload["resource_preflight_contract"]
    boundary = payload["execution_boundary"]

    assert gate["distance_rank_margin_minimum"] == 0.10
    assert gate["projection_shape_error_margin_minimum"] == 0.05
    assert gate["cross_template_persistence_margin_minimum"] == 0.025
    assert gate["max_stat_adjusted_pvalue_maximum"] == 0.05
    assert runner["forward_prompt_count_total"] == 348
    assert runner["condition_evaluation_count_total"] == 696
    assert runner["architecture"] == (
        "parent_orchestrator_plus_one_fresh_child_process_per_model"
    )
    assert resources["runner_preflight_reads_model_cache"] is False
    assert boundary["contract_only"] is True
    assert all(
        boundary[key] is False
        for key in (
            "runner_implementation_complete",
            "model_cache_read",
            "hardware_memory_read",
            "model_load_authorized",
            "model_inference_authorized",
            "payload_generation_authorized",
            "metric_execution_authorized",
            "capacity_one_shot_authorized",
            "stage2g_role_reopened",
        )
    )


def test_validator_rejects_result_authority_analysis_runner_and_resource_mutation() -> None:
    payload, *_ = _inputs()
    tampered = deepcopy(payload)
    tampered["results"] = {"pocket_count_observed": 3}
    tampered["execution_boundary"]["model_inference_authorized"] = True
    tampered["analysis_contract"]["pocket_candidate_gate"][
        "distance_rank_margin_minimum"
    ] = 0.0
    tampered["runner_contract"]["microbatch_size"] = 8
    tampered["resource_preflight_contract"]["runtime_available_memory_floor_gib"] = 1
    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "capacity_analysis_runner_contains_result_or_payload_fields" in validation[
        "errors"
    ]
    assert "capacity_analysis_runner_execution_boundary_mismatch" in validation[
        "errors"
    ]
    assert "capacity_analysis_contract_mismatch" in validation["errors"]
    assert "capacity_runner_contract_mismatch" in validation["errors"]
    assert "capacity_resource_preflight_contract_mismatch" in validation["errors"]
    assert "capacity_analysis_runner_does_not_match_frozen_builder" in validation[
        "errors"
    ]


def test_builder_rejects_upstream_drift() -> None:
    _, preregistration, registry = _inputs()
    drifted = deepcopy(preregistration)
    drifted["research_question"] = "changed"
    with pytest.raises(ValueError, match="frozen capacity preregistration"):
        build_capacity_jump_analysis_runner_contract(
            repo_root=REPO_ROOT,
            preregistration=drifted,
            model_registry=registry,
        )


def test_cli_validates_without_hardware_model_or_payload_access(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["max_stat_sentinel"]["resample_count"] == RESAMPLE_COUNT
    assert report["stage2g_support_read"] is False
    assert report["model_cache_read"] is False
    assert report["hardware_memory_read"] is False
    assert report["model_inference_used"] is False
    assert report["payload_generated"] is False
    assert report["execution_authorized"] is False
    assert report["next_step"] == (
        "guarded_capacity_jump_runner_implementation_and_synthetic_conformance"
    )
