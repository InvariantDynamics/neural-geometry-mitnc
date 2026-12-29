from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import load_json_object
from neural_geometry.known_geometry_stage2g_v2_operational_failure_review import (
    EXPECTED_ZERO_MAD_FEATURES,
    FAILURE_REVIEW_PATH,
    OBSERVED_FAILURE,
    build_nonreserved_ood_diagnostic,
    build_operational_failure_review,
    main,
    validate_operational_failure_review,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def review_inputs() -> tuple[dict, str]:
    redesign = load_json_object(REPO_ROOT / STAGE2G_V2_REDESIGN_SPEC_PATH)
    review_text = (REPO_ROOT / FAILURE_REVIEW_PATH).read_text(encoding="utf-8")
    return redesign, review_text


@pytest.fixture(scope="module")
def diagnostic(review_inputs: tuple[dict, str]) -> dict:
    redesign, _ = review_inputs
    return build_nonreserved_ood_diagnostic(redesign)


def test_nonreserved_diagnostic_reproduces_unavoidable_zero_mad_path(
    diagnostic: dict,
) -> None:
    assert diagnostic["bundle_count_per_candidate"] == 252
    assert diagnostic["candidate_count"] == 6
    assert diagnostic["feature_evaluation_count"] == 1512
    assert diagnostic["distance_q50_zero_MAD_for_every_candidate"] is True
    assert diagnostic["triangle_slack_q10_zero_MAD_for_every_candidate"] is True
    for row in diagnostic["candidate_diagnostics"]:
        candidate = float(row["topology_tolerance_multiplier"])
        assert row["zero_MAD_feature_ids"] == list(
            EXPECTED_ZERO_MAD_FEATURES[candidate]
        )
    assert diagnostic["reserved_support_generated"] is False
    assert diagnostic["reserved_support_read"] is False
    assert diagnostic["raw_or_per_case_payloads_persisted"] is False
    assert diagnostic["model_inference_used"] is False


def test_review_binds_consumed_failure_and_authorizes_no_retry(
    review_inputs: tuple[dict, str],
) -> None:
    redesign, review_text = review_inputs
    payload = build_operational_failure_review(
        redesign_spec=redesign,
        failure_review_text=review_text,
    )
    validation = validate_operational_failure_review(
        payload,
        redesign_spec=redesign,
        failure_review_text=review_text,
    )
    assert validation["valid"] is True
    assert payload["observed_failure"] == OBSERVED_FAILURE
    assert payload["historical_trace_boundary"] == {
        "failure_stage_recorded": False,
        "exception_message_recorded": False,
        "exact_observed_raise_site_recoverable": False,
    }
    assert payload["root_cause_adjudication"][
        "current_runner_can_complete_OOD_reference_fit"
    ] is False
    assert payload["v2_retry_authorized"] is False
    assert payload["successor_execution_authorized"] is False
    assert validation["scientific_claim_ready"] is False


def test_review_rejects_diagnostic_or_authority_mutation(
    review_inputs: tuple[dict, str],
) -> None:
    redesign, review_text = review_inputs
    payload = build_operational_failure_review(
        redesign_spec=redesign,
        failure_review_text=review_text,
    )
    mutated = deepcopy(payload)
    mutated["nonreserved_ood_diagnostic"]["candidate_diagnostics"][0][
        "zero_MAD_feature_ids"
    ] = []
    assert validate_operational_failure_review(
        mutated,
        redesign_spec=redesign,
        failure_review_text=review_text,
    )["valid"] is False
    authorized = deepcopy(payload)
    authorized["successor_execution_authorized"] = True
    assert validate_operational_failure_review(
        authorized,
        redesign_spec=redesign,
        failure_review_text=review_text,
    )["valid"] is False


def test_review_cli_is_payload_free_and_valid(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"v2_retry_authorized": false' in output
    assert '"successor_execution_authorized": false' in output
    assert '"reserved_support_read": false' in output
    assert "not_read_default_payload_free_validation" in output
