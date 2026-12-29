from __future__ import annotations

import copy
from pathlib import Path

from neural_geometry.artifact_io import load_json_object
from neural_geometry.reference_capture_v2_failure_review import (
    AUTHORITY_FIELDS,
    CONTRACT_PATH,
    REVIEW_PATH,
    build_reference_capture_v2_failure_review,
    validate_reference_capture_v2_failure_review,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _review_text() -> str:
    return (REPO_ROOT / REVIEW_PATH).read_text(encoding="utf-8")


def test_frozen_failure_review_matches_builder_and_validates() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    assert contract == build_reference_capture_v2_failure_review()

    report = validate_reference_capture_v2_failure_review(
        contract, review_text=_review_text()
    )

    assert report["valid"] is True
    assert report["review_document_bound"] is True
    assert report["experiment_payload_accessed"] is False
    assert report["model_or_tokenizer_accessed"] is False
    assert report["mps_accessed"] is False
    assert all(contract[field] is False for field in AUTHORITY_FIELDS)


def test_failure_review_binds_v2_failure_and_narrows_without_overclaim() -> None:
    contract = build_reference_capture_v2_failure_review()

    assert contract["failed_v2_binding"]["forward_pass_count"] == 8
    assert contract["failed_v2_binding"]["raw_capture_published"] is False
    assert contract["prior_v1_binding"][
        "staged_transfer_is_sufficient_remediation"
    ] is False
    assert contract["pinned_snapshot_static_audit"][
        "unexpected_nonfinite_element_count"
    ] == 0
    assert contract["historical_mps_comparator"][
        "raw_activation_values_read_for_this_review"
    ] is False
    assert contract["causal_adjudication"]["status"] == (
        "CONFIRMED_CONFIGURATION_SPECIFIC_MPS_FLOAT16_NONFINITE_REFERENCE_OUTPUT_CAUSAL_OPERATION_UNRESOLVED"
    )
    assert "whether eager attention alone is causal" in contract[
        "causal_adjudication"
    ]["not_established"]


def test_next_gate_is_metadata_only_and_not_authorized() -> None:
    contract = build_reference_capture_v2_failure_review()
    next_gate = contract["preservation_and_next_gate"]

    assert next_gate["same_contract_retry_forbidden"] is True
    assert next_gate["next_action_requires_separate_authorization"] is True
    assert next_gate["canary_scope"]["maximum_forward_pass_count"] == 3
    assert next_gate["canary_scope"]["reference_capture_publication"] is False
    assert next_gate["canary_scope"]["automatic_retry"] is False
    assert contract["attention_path_canary_authorized"] is False
    assert contract["stage_b_equivalence_authorized"] is False


def test_validator_rejects_authority_causal_or_document_drift() -> None:
    contract = build_reference_capture_v2_failure_review()

    authorized = copy.deepcopy(contract)
    authorized["attention_path_canary_authorized"] = True
    assert validate_reference_capture_v2_failure_review(
        authorized, review_text=_review_text()
    )["valid"] is False

    mutated = copy.deepcopy(contract)
    mutated["causal_adjudication"]["status"] = "EAGER_ATTENTION_PROVEN_CAUSAL"
    assert validate_reference_capture_v2_failure_review(
        mutated, review_text=_review_text()
    )["valid"] is False

    assert validate_reference_capture_v2_failure_review(
        contract, review_text="NO_RETRY"
    )["valid"] is False
