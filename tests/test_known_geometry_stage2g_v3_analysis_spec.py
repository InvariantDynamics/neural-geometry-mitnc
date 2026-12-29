from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_v2_analysis_spec import (
    V2_ANALYSIS_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v2_generator import (
    V2_GENERATOR_SPEC_PATH,
    observer_adapter_input,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)
from neural_geometry.known_geometry_stage2g_v3_analysis_spec import (
    V3_ANALYSIS_SPEC_CANONICAL_SHA256,
    V3_ANALYSIS_SPEC_PATH,
    build_stage2g_v3_analysis_spec,
    fit_ood_reference,
    main,
    observer_feature_vector,
    score_ood_nonconformity,
    validate_stage2g_v3_analysis_spec,
)
from neural_geometry.known_geometry_stage2g_v3_generator import (
    V3_GENERATOR_SPEC_PATH,
    generate_v3_sentinel_bundle,
)
from neural_geometry.known_geometry_stage2g_v3_successor_contract import (
    CONTRACT_PATH,
    ELIGIBLE_OOD_FEATURE_IDS,
    EXCLUDED_OOD_FEATURE_IDS,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict, dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / CONTRACT_PATH),
        load_json_object(REPO_ROOT / STAGE2G_V2_REDESIGN_SPEC_PATH),
        load_json_object(REPO_ROOT / V2_ANALYSIS_SPEC_PATH),
        load_json_object(REPO_ROOT / V3_GENERATOR_SPEC_PATH),
        load_json_object(REPO_ROOT / V2_GENERATOR_SPEC_PATH),
        load_json_object(REPO_ROOT / V3_ANALYSIS_SPEC_PATH),
    )


def _validate(payload: dict, *, generator: dict | None = None) -> dict:
    successor, redesign, v2_analysis, canonical_generator, v2_generator, _ = (
        _inputs()
    )
    return validate_stage2g_v3_analysis_spec(
        payload,
        successor_contract=successor,
        redesign_spec=redesign,
        v2_analysis_spec=v2_analysis,
        v3_generator_spec=generator or canonical_generator,
        v2_generator_spec=v2_generator,
    )


def test_v3_analysis_matches_frozen_builder_and_digest() -> None:
    successor, redesign, v2_analysis, v3_generator, v2_generator, payload = (
        _inputs()
    )

    rebuilt = build_stage2g_v3_analysis_spec(
        successor_contract=successor,
        redesign_spec=redesign,
        v2_analysis_spec=v2_analysis,
        v3_generator_spec=v3_generator,
        v2_generator_spec=v2_generator,
    )
    validation = _validate(payload)

    assert payload == rebuilt
    assert canonical_json_sha256(payload) == V3_ANALYSIS_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["reserved_support_read"] is False
    assert validation["development_execution_authorized"] is False


def test_v3_observer_vector_is_exact_frozen_nine_feature_space() -> None:
    successor, redesign, _, _, _, _ = _inputs()
    bundle = generate_v3_sentinel_bundle(
        successor,
        redesign,
        family_id="stochastic_cycle",
        frame_transform_id="identity",
        noise_amplitude=0.015,
        missing_point_count=2,
    )

    features = observer_feature_vector(
        observer_adapter_input(bundle), topology_tolerance_multiplier=0.0
    )

    assert list(features) == list(ELIGIBLE_OOD_FEATURE_IDS)
    assert not set(EXCLUDED_OOD_FEATURE_IDS).intersection(features)
    assert all(math.isfinite(value) for value in features.values())
    assert "family" not in str(features)


def test_v3_ood_reference_fit_and_score_fail_closed_without_floor() -> None:
    feature_ids = list(ELIGIBLE_OOD_FEATURE_IDS)
    rows = [
        {feature_id: float(index + offset) for index, feature_id in enumerate(feature_ids)}
        for offset in (0.0, 1.0, 3.0)
    ]
    fit = fit_ood_reference(rows)
    score = score_ood_nonconformity(rows[1], reference_fit=fit)

    assert fit["feature_ids"] == feature_ids
    assert all(scale > 0.0 for scale in fit["scales"].values())
    assert score == pytest.approx(0.0)

    constant = [{feature_id: 1.0 for feature_id in feature_ids}] * 3
    with pytest.raises(ValueError, match="nonpositive MAD"):
        fit_ood_reference(constant)
    tampered_fit = deepcopy(fit)
    tampered_fit["scales"][feature_ids[0]] = 0.0
    with pytest.raises(ValueError, match="positive scales"):
        score_ood_nonconformity(rows[0], reference_fit=tampered_fit)


def test_v3_analysis_freezes_full_nonreserved_fit_and_score_gate() -> None:
    *_, payload = _inputs()
    sentinel = payload["sentinel_software_validation"]

    assert sentinel["candidate_count"] == 6
    assert sentinel["reference_support_count_per_candidate"] == 252
    assert sentinel["out_of_library_count_per_candidate"] == 12
    assert sentinel["eligible_feature_ids"] == list(ELIGIBLE_OOD_FEATURE_IDS)
    assert sentinel["all_candidates_fit_and_score"] is True
    assert all(
        receipt["minimum_eligible_feature_MAD"] > 0.0
        and receipt["reference_fit_completed"] is True
        and receipt["out_of_library_scoring_completed"] is True
        for receipt in sentinel["candidate_receipts"]
    )
    assert sentinel["calibration_cutoff_selected"] is False
    assert sentinel["reserved_support_read"] is False


def test_v3_analysis_validator_rejects_feature_floor_truth_and_authority_tampering() -> None:
    *_, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["metric_training_contract"]["OOD_numeric_epsilon_or_floor"] = 1e-12
    tampered["OOD_contract"]["eligible_feature_ids"].append("distance_q50")
    tampered["OOD_contract"]["family_id_available_to_decision"] = True
    tampered["runtime_boundary"]["development_executed"] = True
    tampered["selected_OOD_cutoff"] = 2.0

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "stage2g_v3_analysis_contains_result_payload_parameter_or_model_fields" in (
        validation["errors"]
    )
    assert "stage2g_v3_analysis_OOD_fit_rule_mismatch" in validation["errors"]
    assert "stage2g_v3_analysis_OOD_contract_mismatch" in validation["errors"]
    assert "stage2g_v3_analysis_runtime_boundary_mismatch" in validation["errors"]


def test_v3_analysis_rejects_generator_drift() -> None:
    *_, generator, _, payload = _inputs()
    tampered = deepcopy(generator)
    tampered["runtime_boundary"]["reserved_support_generated"] = True

    validation = _validate(payload, generator=tampered)

    assert validation["valid"] is False
    assert "upstream_or_sentinel_validation_error:ValueError" in validation["errors"]


def test_v3_analysis_cli_validates_without_execution(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_read": false' in output
