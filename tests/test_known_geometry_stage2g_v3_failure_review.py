from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.known_geometry_stage2g_v3_failure_review import (
    EXPECTED_ENVELOPE_ROWS,
    FAILURE_REVIEW_PATH,
    GENERATOR_SOURCE_PATH,
    OBSERVED_FAILURE,
    _aggregate_envelope_rows,
    _validate_exact_packages,
    build_failure_review,
    main,
    validate_failure_review,
)
from neural_geometry.artifact_io import load_json_object
from neural_geometry.known_geometry_stage2g_v3_analysis_spec import (
    V3_ANALYSIS_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_PATH,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN_DIR = Path(
    "$NG_LAB_ROOT/reports/"
    "stage2g-v3-development-readiness-20260804.c49bfc65/plan"
)
REPORT_DIR = Path(
    "$NG_LAB_ROOT/reports/"
    "stage2g-v3-development-readiness-20260804.c49bfc65/execution"
)


@pytest.fixture(scope="module")
def review_inputs() -> tuple[str, str]:
    review_text = (REPO_ROOT / FAILURE_REVIEW_PATH).read_text(encoding="utf-8")
    source_text = (REPO_ROOT / GENERATOR_SOURCE_PATH).read_text(encoding="utf-8")
    return review_text, source_text


def test_review_binds_exact_failure_and_preserves_boundaries(
    review_inputs: tuple[str, str],
) -> None:
    review_text, source_text = review_inputs
    payload = build_failure_review(
        failure_review_text=review_text,
        generator_source_text=source_text,
    )
    validation = validate_failure_review(
        payload,
        failure_review_text=review_text,
        generator_source_text=source_text,
    )

    assert validation["valid"] is True
    assert payload["observed_failure"] == OBSERVED_FAILURE
    assert payload["operational_adjudication"][
        "result_is_valid_fail_closed_gate_failure"
    ] is True
    assert payload["LGD_failure_adjudication"]["status"] == (
        "CONFIRMED_HIGH_NOISE_CONTROL_INVERSION"
    )
    assert payload["OOD_failure_adjudication"]["excess_error_count"] == 4
    assert payload["OOD_failure_adjudication"][
        "one_sided_binomial_upper_tail_at_p_0_05"
    ] == 0.385896629915
    assert payload["v3_retry_authorized"] is False
    assert payload["v4_contract_authorized"] is False
    assert payload["v4_execution_authorized"] is False
    assert payload["model_inference_authorized"] is False


def test_review_rejects_root_cause_or_authority_mutation(
    review_inputs: tuple[str, str],
) -> None:
    review_text, source_text = review_inputs
    payload = build_failure_review(
        failure_review_text=review_text,
        generator_source_text=source_text,
    )
    mutated = deepcopy(payload)
    mutated["LGD_failure_adjudication"]["dominant_control_frame"] = "edge_rewiring"
    assert validate_failure_review(
        mutated,
        failure_review_text=review_text,
        generator_source_text=source_text,
    )["valid"] is False
    authorized = deepcopy(payload)
    authorized["v4_contract_authorized"] = True
    assert validate_failure_review(
        authorized,
        failure_review_text=review_text,
        generator_source_text=source_text,
    )["valid"] is False


def test_aggregate_envelope_localizes_line_high_noise_failure() -> None:
    if not REPORT_DIR.is_dir():
        pytest.skip("exact outside-Git Stage 2G v3 execution package unavailable")
    summary = load_json_object(REPORT_DIR / "stage2g_v3_development_summary.json")
    envelopes = _aggregate_envelope_rows(summary["family_frame_cell_summaries"])

    assert envelopes == [dict(row) for row in EXPECTED_ENVELOPE_ROWS]
    assert envelopes[0]["aggregate_envelope_margin"] > 0.0
    assert envelopes[1]["aggregate_envelope_margin"] < 0.0
    assert envelopes[2]["aggregate_envelope_margin"] < 0.0
    assert envelopes[1]["aggregate_envelope_margin"] < -0.084105444818
    assert envelopes[2]["aggregate_envelope_margin"] > -0.084105444818


def test_exact_packages_validate_without_recomputing_support() -> None:
    if not PLAN_DIR.is_dir() or not REPORT_DIR.is_dir():
        pytest.skip("exact outside-Git Stage 2G v3 packages unavailable")
    result = _validate_exact_packages(
        repo_root=REPO_ROOT,
        plan_dir=PLAN_DIR,
        report_dir=REPORT_DIR,
        successor_contract=load_json_object(REPO_ROOT / CONTRACT_PATH),
        generator_spec=load_json_object(REPO_ROOT / V3_GENERATOR_SPEC_PATH),
        analysis_spec=load_json_object(REPO_ROOT / V3_ANALYSIS_SPEC_PATH),
    )

    assert result["valid"] is True
    assert result["plan_package_valid"] is True
    assert result["execution_package_valid"] is True
    assert result["reserved_support_recomputed"] is False
    assert result["raw_or_per_case_payloads_read"] is False


def test_review_cli_is_payload_free_and_valid(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    output = capsys.readouterr().out

    assert '"valid": true' in output
    assert '"v3_retry_authorized": false' in output
    assert '"v4_contract_authorized": false' in output
    assert '"v4_execution_authorized": false' in output
    assert "not_read_default_payload_free_validation" in output
