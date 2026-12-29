from __future__ import annotations

import copy
from pathlib import Path

import numpy as np

from neural_geometry.artifact_io import load_json_object
from neural_geometry.reference_capture_remediation import (
    AUTHORITY_FIELDS,
    CONTRACT_PATH,
    FLOAT16_MAXIMUM_FINITE_VALUE,
    build_reference_capture_remediation_contract,
    evaluate_capture_sanity,
    validate_reference_capture_remediation,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _healthy_capture() -> np.ndarray:
    prompt = np.arange(8, dtype=np.float32)[:, None, None]
    layer = np.arange(3, dtype=np.float32)[None, :, None]
    hidden = np.arange(512, dtype=np.float32)[None, None, :]
    return (
        np.sin((prompt + 1) * (hidden + 1) * 0.017)
        + np.cos((layer + 1) * (hidden + 1) * 0.011)
        + prompt * 0.03
        + layer * 0.2
    ).astype("<f4")


def _evaluate(hidden: np.ndarray) -> dict[str, object]:
    return evaluate_capture_sanity(
        hidden,
        expected_prompt_count=8,
        expected_layer_count=3,
        expected_hidden_size=512,
        source_maximum_absolute_value=FLOAT16_MAXIMUM_FINITE_VALUE,
    )


def test_frozen_remediation_contract_matches_builder_and_validates() -> None:
    contract = load_json_object(REPO_ROOT / CONTRACT_PATH)
    assert contract == build_reference_capture_remediation_contract()
    report = validate_reference_capture_remediation(contract)
    assert report["valid"] is True
    assert report["experiment_payload_accessed"] is False
    assert all(contract[field] is False for field in AUTHORITY_FIELDS)


def test_contract_binds_defect_mechanism_and_preserves_failed_capture() -> None:
    contract = build_reference_capture_remediation_contract()
    adjudication = contract["causal_adjudication"]
    assert adjudication["status"] == (
        "CONFIRMED_MPS_FUSED_VIEW_TRANSFER_AND_CAST_CORRUPTION"
    )
    assert adjudication["synthetic_control"][
        "staged_cpu_then_float_exact_identity"
    ] is True
    assert contract["failed_run_binding"]["failed_capture_immutable"] is True
    assert contract["preservation_and_next_gate"][
        "next_action_requires_separate_authorization"
    ] is True
    assert contract["preservation_and_next_gate"][
        "successful_sanity_gate_authorizes_equivalence"
    ] is False


def test_sanity_gate_accepts_structurally_healthy_capture() -> None:
    report = _evaluate(_healthy_capture())
    assert report["valid"] is True
    assert report["unique_prompt_count"] == 8
    assert report["all_layers_identical_prompt_indices"] == []
    assert report["serialized_round_trip_identity"] is True
    assert report["wrong_layer_mapping_rejected"] is True


def test_sanity_gate_rejects_observed_corruption_signatures() -> None:
    healthy = _healthy_capture()

    repeated_prompts = healthy.copy()
    repeated_prompts[1:] = repeated_prompts[0]
    repeated_report = _evaluate(repeated_prompts)
    assert repeated_report["valid"] is False
    assert "capture_prompt_rows_not_unique" in repeated_report["errors"]

    identical_layers = healthy.copy()
    identical_layers[:, 1:] = identical_layers[:, :1]
    layer_report = _evaluate(identical_layers)
    assert layer_report["valid"] is False
    assert "capture_prompt_layers_identical" in layer_report["errors"]
    assert "wrong_layer_mapping_not_rejected" in layer_report["errors"]

    excessive = healthy.copy()
    excessive[0, 0, 0] = FLOAT16_MAXIMUM_FINITE_VALUE * 2
    magnitude_report = _evaluate(excessive)
    assert magnitude_report["valid"] is False
    assert "capture_exceeds_source_dtype_finite_range" in magnitude_report["errors"]


def test_contract_validator_rejects_authority_or_mechanism_drift() -> None:
    contract = build_reference_capture_remediation_contract()
    authorized = copy.deepcopy(contract)
    authorized["reference_recapture_authorized"] = True
    assert validate_reference_capture_remediation(authorized)["valid"] is False

    mutated = copy.deepcopy(contract)
    mutated["causal_adjudication"]["status"] = "MODEL_FAILURE"
    assert validate_reference_capture_remediation(mutated)["valid"] is False
