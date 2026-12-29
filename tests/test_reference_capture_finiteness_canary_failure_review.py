from __future__ import annotations

import copy
from pathlib import Path

from neural_geometry.artifact_io import load_json_object
from neural_geometry.reference_capture_finiteness_canary import (
    CONTRACT_PATH as CANARY_CONTRACT_PATH,
)
from neural_geometry.reference_capture_finiteness_canary_failure_review import (
    AUTHORITY_FIELDS,
    CONTRACT_PATH,
    REVIEW_PATH,
    build_finiteness_canary_failure_review,
    validate_finiteness_canary_failure_review,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _review_text() -> str:
    return (REPO_ROOT / REVIEW_PATH).read_text(encoding="utf-8")


def _canary_contract() -> dict[str, object]:
    return load_json_object(REPO_ROOT / CANARY_CONTRACT_PATH)


def test_frozen_failure_review_matches_builder_and_validates() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    assert contract == build_finiteness_canary_failure_review()

    report = validate_finiteness_canary_failure_review(
        contract, review_text=_review_text(), canary_contract=_canary_contract()
    )

    assert report["valid"] is True
    assert report["review_document_bound"] is True
    assert report["canary_package_read"] is False
    assert report["raw_experiment_payload_accessed"] is False
    assert report["model_or_tokenizer_accessed"] is False
    assert report["mps_accessed"] is False
    assert report["forward_pass_performed"] is False
    assert all(contract[field] is False for field in AUTHORITY_FIELDS)


def test_review_distinguishes_successful_canary_from_numerical_arm_failure() -> None:
    contract = build_finiteness_canary_failure_review()
    plain = contract["plain_language_adjudication"]
    eager = contract["arm_observations"][2]

    assert plain["experiment_status"] == (
        "THE_CANARY_SUCCEEDED_THE_EAGER_ARM_FAILED_FINITENESS"
    )
    assert plain["failure_type"] == "NUMERICAL_PATH_FAILURE_NOT_MODEL_LOAD_OR_MEMORY_FAILURE"
    assert eager["status"] == "COMPLETE"
    assert eager["first_nonfinite_hidden_state_index"] == 4
    assert eager["hidden_state_nonfinite_counts"] == [0, 0, 0, 0, 512, 512, 512]
    assert eager["logits_nonfinite_count"] == 50304


def test_review_localizes_attention_path_without_claiming_internal_mechanism() -> None:
    contract = build_finiteness_canary_failure_review()
    adjudication = contract["causal_adjudication"]

    assert adjudication["status"] == (
        "CONFIRMED_MPS_FLOAT16_EAGER_ATTENTION_FINITE_TO_NONFINITE_PATH_DIFFERENTIAL_INTERNAL_OPERATION_UNRESOLVED"
    )
    assert "necessary contributor" in adjudication["inference"]
    assert "the internal eager-attention operation that first generated a NaN" in adjudication[
        "not_established"
    ]
    assert "model-capacity adequacy or neural-pocket existence" in adjudication[
        "not_established"
    ]
    implementation = contract["implementation_path_analysis"]
    assert implementation["model_shape_context"]["head_size"] == 64
    assert implementation["model_shape_context"]["attention_scale"] == 0.125
    assert "may overflow" in implementation["leading_hypothesis"]
    assert implementation["hypothesis_status"] == (
        "CODE_GROUNDED_NOT_INTERMEDIATE_TENSOR_CONFIRMED"
    )
    assert implementation["direct_intermediate_instrumentation_performed"] is False


def test_next_gate_is_design_only_and_execution_remains_blocked() -> None:
    contract = build_finiteness_canary_failure_review()
    next_gate = contract["preservation_and_next_gate"]

    assert next_gate["same_canary_retry_forbidden"] is True
    assert next_gate["next_eligible_action"] == (
        "payload_free_reference_capture_v3_contract_design"
    )
    assert next_gate["next_action_requires_model_execution"] is False
    assert next_gate["reference_capture_v3_execution_authorized"] is False
    assert contract["reference_capture_v3_execution_authorized"] is False
    assert contract["stage_b_equivalence_authorized"] is False


def test_validator_rejects_authority_causal_document_or_predecessor_drift() -> None:
    contract = build_finiteness_canary_failure_review()
    canary_contract = _canary_contract()

    authorized = copy.deepcopy(contract)
    authorized["reference_capture_v3_execution_authorized"] = True
    assert validate_finiteness_canary_failure_review(
        authorized, review_text=_review_text(), canary_contract=canary_contract
    )["valid"] is False

    overstated = copy.deepcopy(contract)
    overstated["causal_adjudication"]["status"] = "EAGER_ATTENTION_INTERNAL_MECHANISM_PROVEN"
    assert validate_finiteness_canary_failure_review(
        overstated, review_text=_review_text(), canary_contract=canary_contract
    )["valid"] is False

    assert validate_finiteness_canary_failure_review(
        contract, review_text="NO_RETRY", canary_contract=canary_contract
    )["valid"] is False

    drifted_canary = copy.deepcopy(canary_contract)
    drifted_canary["status"] = "MUTATED"
    assert validate_finiteness_canary_failure_review(
        contract, review_text=_review_text(), canary_contract=drifted_canary
    )["valid"] is False
