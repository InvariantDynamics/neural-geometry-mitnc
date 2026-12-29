from __future__ import annotations

import copy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object
from neural_geometry.reference_capture_finiteness_canary_failure_review import (
    CONTRACT_PATH as CANARY_FAILURE_REVIEW_PATH,
)
from neural_geometry.reference_capture_v2_runner import (
    CONTRACT_PATH as V2_RUNNER_CONTRACT_PATH,
)
from neural_geometry.reference_capture_v3_contract import (
    AUTHORITY_FIELDS,
    CONTRACT_PATH,
    PLAN_PATH,
    adjudicate_reference_capture_v3_gates,
    build_reference_capture_v3_contract,
    validate_reference_capture_v3_contract,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict[str, object], dict[str, object], str]:
    return (
        load_json_object(REPO_ROOT / CANARY_FAILURE_REVIEW_PATH),
        load_json_object(REPO_ROOT / V2_RUNNER_CONTRACT_PATH),
        (REPO_ROOT / PLAN_PATH).read_text(encoding="utf-8"),
    )


def test_frozen_v3_contract_matches_builder_and_validates() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    canary_review, v2_contract, plan_text = _inputs()
    assert contract == build_reference_capture_v3_contract()

    report = validate_reference_capture_v3_contract(
        contract,
        canary_failure_review=canary_review,
        v2_runner_contract=v2_contract,
        plan_text=plan_text,
    )

    assert report["valid"] is True
    assert report["plan_document_bound"] is True
    assert report["synthetic_conformance"]["valid"] is True
    assert report["model_cache_read"] is False
    assert report["model_or_tokenizer_loaded"] is False
    assert report["mps_accessed"] is False
    assert report["forward_pass_performed"] is False
    assert all(contract[field] is False for field in AUTHORITY_FIELDS)


def test_v3_candidate_uses_sdpa_and_preserves_measurement_semantics() -> None:
    contract = build_reference_capture_v3_contract()
    candidate = contract["capture_candidate"]

    assert candidate["attention_implementation"] == "sdpa"
    assert candidate["source_dtype"] == "float16"
    assert candidate["layer_indices"] == [0, 3, 6]
    assert candidate["expected_shape"] == [8, 3, 512]
    assert candidate["maximum_forward_pass_count"] == 8
    assert candidate["maximum_model_load_count"] == 1
    assert candidate["raw_prompt_text_persisted"] is False


def test_v3_contract_requires_source_witness_and_round_trip_identity() -> None:
    contract = build_reference_capture_v3_contract()
    package = contract["success_package_contract"]

    assert package["source_witness"]["path"] == "source_hidden_states.f16le"
    assert package["source_witness"]["purpose"] == "SOURCE_F16_WITNESS_REQUIRED"
    assert package["stage_b_candidate"]["path"] == "hidden_states.f32le"
    requirements = [
        requirement
        for gate in contract["ordered_prepublication_gates"]
        for requirement in gate["requirements"]
    ]
    assert any("bitwise identity" in requirement for requirement in requirements)
    assert any("before dtype conversion" in requirement for requirement in requirements)


@pytest.mark.parametrize(
    ("gates", "expected"),
    [
        ({}, "PASS_REFERENCE_CAPTURE_V3_SANITY"),
        ({"operational_complete": False}, "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL"),
        (
            {"tokenization_contract_valid": False},
            "FAIL_REFERENCE_CAPTURE_V3_TOKENIZATION_CONTRACT",
        ),
        ({"source_f16_finite": False}, "FAIL_REFERENCE_CAPTURE_V3_SOURCE_NUMERICS"),
        (
            {"f16_to_f32_to_f16_bitwise_identity": False},
            "FAIL_REFERENCE_CAPTURE_V3_MATERIALIZATION_IDENTITY",
        ),
        (
            {"prompt_rows_unique": False},
            "FAIL_REFERENCE_CAPTURE_V3_STRUCTURE_SANITY",
        ),
        (
            {"positive_controls_pass": False},
            "FAIL_REFERENCE_CAPTURE_V3_CONTROL_SENSITIVITY",
        ),
    ],
)
def test_v3_gate_order_is_frozen(gates: dict[str, bool], expected: str) -> None:
    assert adjudicate_reference_capture_v3_gates(gates) == expected


def test_v3_next_gate_is_runner_implementation_not_execution() -> None:
    contract = build_reference_capture_v3_contract()
    next_gate = contract["preservation_and_next_gate"]

    assert next_gate["runner_status"] == "RUNNER_NOT_IMPLEMENTED"
    assert next_gate["execution_status"] == "REFERENCE_CAPTURE_V3_EXECUTION_NOT_AUTHORIZED"
    assert next_gate["next_eligible_action"] == (
        "payload_free_guarded_reference_capture_v3_runner_implementation"
    )
    assert next_gate["passing_capture_authorizes_stage_b_equivalence"] is False
    assert contract["reference_capture_v3_execution_authorized"] is False


def test_v3_validator_rejects_authority_predecessor_or_document_drift() -> None:
    contract = build_reference_capture_v3_contract()
    canary_review, v2_contract, plan_text = _inputs()

    authorized = copy.deepcopy(contract)
    authorized["reference_capture_v3_execution_authorized"] = True
    assert validate_reference_capture_v3_contract(
        authorized,
        canary_failure_review=canary_review,
        v2_runner_contract=v2_contract,
        plan_text=plan_text,
    )["valid"] is False

    drifted_review = copy.deepcopy(canary_review)
    drifted_review["status"] = "MUTATED"
    assert validate_reference_capture_v3_contract(
        contract,
        canary_failure_review=drifted_review,
        v2_runner_contract=v2_contract,
        plan_text=plan_text,
    )["valid"] is False

    assert validate_reference_capture_v3_contract(
        contract,
        canary_failure_review=canary_review,
        v2_runner_contract=v2_contract,
        plan_text="RUNNER_NOT_IMPLEMENTED",
    )["valid"] is False
