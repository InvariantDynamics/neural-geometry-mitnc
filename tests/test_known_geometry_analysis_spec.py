from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_analysis_spec import (
    ANALYSIS_SPEC_CLAIM_CLASSIFICATION,
    ANALYSIS_SPEC_EVIDENCE_CLASS,
    ANALYSIS_SPEC_ID,
    ANALYSIS_SPEC_SCHEMA_VERSION,
    KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256,
    PROHIBITED_RESULT_OR_PAYLOAD_FIELDS,
    build_known_geometry_analysis_spec,
    main,
    validate_known_geometry_analysis_spec,
)
from neural_geometry.known_geometry_generator import build_generator_validation_report


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
FORMAL_METRIC_PROTOCOL_PATH = REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"
ANALYSIS_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
)


def _inputs() -> tuple[dict, dict, dict]:
    protocol = load_json_object(PROTOCOL_PATH)
    formal_metric_protocol = load_json_object(FORMAL_METRIC_PROTOCOL_PATH)
    generator_validation = build_generator_validation_report(protocol)
    return protocol, formal_metric_protocol, generator_validation


def _validate(payload: dict, *, generator_validation: dict | None = None) -> dict:
    protocol, formal_metric_protocol, canonical_generator_validation = _inputs()
    return validate_known_geometry_analysis_spec(
        payload,
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation or canonical_generator_validation,
    )


def _field_names(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_field_names(child) for child in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_field_names(child) for child in value), set())
    return set()


def test_committed_analysis_spec_matches_frozen_builder_and_digest_chain() -> None:
    protocol, formal_metric_protocol, generator_validation = _inputs()
    payload = load_json_object(ANALYSIS_SPEC_PATH)
    expected = build_known_geometry_analysis_spec(
        protocol=protocol,
        formal_metric_protocol=formal_metric_protocol,
        generator_validation=generator_validation,
    )
    validation = _validate(payload)

    assert payload == expected
    assert payload["schema_version"] == ANALYSIS_SPEC_SCHEMA_VERSION
    assert payload["analysis_spec_id"] == ANALYSIS_SPEC_ID
    assert payload["evidence_class"] == ANALYSIS_SPEC_EVIDENCE_CLASS
    assert payload["claim_classification"] == ANALYSIS_SPEC_CLAIM_CLASSIFICATION
    assert canonical_json_sha256(payload) == KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256
    assert payload["generator_validation_binding"]["generator_validation_id"] == generator_validation[
        "generator_validation_id"
    ]
    assert payload["generator_validation_binding"]["canonical_sha256"] == canonical_json_sha256(
        generator_validation
    )
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_analysis_spec_freezes_smallest_metric_decision_and_scope_without_results() -> None:
    payload = load_json_object(ANALYSIS_SPEC_PATH)

    assert payload["formal_metric_binding"]["primary_metric_id"] == "PS_v1"
    assert payload["observer_and_metric_policy"]["deferred_metric_ids"] == [
        "SO_v1",
        "LGD_v1",
        "LGDisc_v1",
    ]
    assert payload["decision_rule"]["equality_decision"] == "PRESERVE"
    assert payload["selection_objective"]["support_split_role"] == "CALIBRATION"
    assert payload["analysis_population"]["primary_and_replication_pooling"] == "forbidden"
    assert payload["analysis_population"]["calibration_internal_support_policy"] == (
        "disjoint_latent_instances"
    )
    assert payload["analysis_population"]["calibration_scale_latent_index"] == 0
    assert payload["analysis_population"]["calibration_threshold_latent_index"] == 1
    assert payload["analysis_population"]["calibration_scale_threshold_latent_overlap"] == (
        "forbidden"
    )
    observer_policy = payload["observer_and_metric_policy"]
    assert observer_policy["expected_distance_axis_index_rule"] == (
        "p_zero_padded_nonnegative_integer_suffix"
    )
    assert observer_policy["expected_distance_matrix_axis_order"] == (
        "p000_through_p015_ascending"
    )
    assert observer_policy["observed_distance_round_digits"] == 10
    assert observer_policy["locked_numeric_round_digits"] == 12
    assert observer_policy["distance_matrix_validation"] == (
        "finite_nonnegative_symmetric_zero_diagonal"
    )
    assert payload["stage_scope"]["calibration_payloads_read"] is False
    assert payload["stage_scope"]["numeric_threshold_selected"] is False
    assert payload["stage_scope"]["scale_value_selected"] is False
    assert payload["scientific_claim_ready"] is False
    assert PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.isdisjoint(_field_names(payload))


def test_analysis_spec_rejects_calibration_read_or_numeric_result_injection() -> None:
    payload = deepcopy(load_json_object(ANALYSIS_SPEC_PATH))
    payload["stage_scope"]["calibration_payloads_read"] = True
    payload["numeric_threshold"] = 0.75

    validation = _validate(payload)

    assert validation["valid"] is False
    assert "stage2c_must_remain_precalibration_and_contract_only" in validation["errors"]
    assert "analysis_spec_contains_result_or_payload_fields" in validation["errors"]
    assert "analysis_spec_does_not_match_frozen_v1_contract" in validation["errors"]


def test_analysis_spec_rejects_target_leakage_or_condition_specific_thresholds() -> None:
    payload = deepcopy(load_json_object(ANALYSIS_SPEC_PATH))
    payload["decision_rule"]["allowed_inputs"].append("expected_decision")
    payload["decision_rule"]["condition_specific_thresholds"] = "allowed"

    validation = _validate(payload)

    assert validation["valid"] is False
    assert "analysis_spec_does_not_match_frozen_v1_contract" in validation["errors"]


def test_analysis_spec_rejects_wrong_interval_count_or_row_resampling() -> None:
    payload = deepcopy(load_json_object(ANALYSIS_SPEC_PATH))
    payload["resampling_count"] = 999
    payload["interval_method"]["retain_matched_conditions_with_cluster"] = False
    payload["latent_instance_resampling_unit"]["unit"] = "condition_row"

    validation = _validate(payload)

    assert validation["valid"] is False
    assert "resampling_count_must_be_frozen_to_10000" in validation["errors"]
    assert "interval_method_must_be_exact_and_cluster_preserving" in validation["errors"]
    assert "resampling_unit_must_be_latent_fixture_instance_seed" in validation["errors"]


def test_analysis_spec_rejects_missing_required_field_or_type_confused_false() -> None:
    payload = deepcopy(load_json_object(ANALYSIS_SPEC_PATH))
    payload.pop("tie_break")
    payload["scientific_claim_ready"] = 0

    validation = _validate(payload)

    assert validation["valid"] is False
    assert "required_precalibration_analysis_fields_missing" in validation["errors"]
    assert "scientific_claim_ready_must_be_false" in validation["errors"]


def test_analysis_spec_rejects_tampered_generator_validation_binding_source() -> None:
    payload = load_json_object(ANALYSIS_SPEC_PATH)
    _, _, generator_validation = _inputs()
    tampered_generator = deepcopy(generator_validation)
    tampered_generator["instance_records"][0]["observed_frame_sha256"] = "0" * 64

    validation = _validate(payload, generator_validation=tampered_generator)

    assert validation["valid"] is False
    assert "upstream_binding_error:ValueError" in validation["errors"]


def test_analysis_spec_builder_rejects_protocol_or_formal_metric_drift() -> None:
    protocol, formal_metric_protocol, generator_validation = _inputs()
    drifted_protocol = deepcopy(protocol)
    drifted_protocol["threshold_policy"]["condition_specific_thresholds"] = "allowed"
    with pytest.raises(ValueError, match="frozen known-geometry protocol digest"):
        build_known_geometry_analysis_spec(
            protocol=drifted_protocol,
            formal_metric_protocol=formal_metric_protocol,
            generator_validation=generator_validation,
        )

    drifted_formal = deepcopy(formal_metric_protocol)
    drifted_formal["support_policy"]["imputation"] = True
    with pytest.raises(ValueError, match="frozen formal metric protocol digest"):
        build_known_geometry_analysis_spec(
            protocol=protocol,
            formal_metric_protocol=drifted_formal,
            generator_validation=generator_validation,
        )


def test_analysis_spec_cli_validates_in_memory_generator_binding(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert KNOWN_GEOMETRY_ANALYSIS_SPEC_CANONICAL_SHA256 in output


def test_analysis_spec_cli_accepts_exact_outside_git_generator_report(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, _, generator_validation = _inputs()
    generator_path = tmp_path / "generator_validation.json"
    generator_path.write_text(json.dumps(generator_validation, indent=2, sort_keys=True) + "\n")

    main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--generator-validation",
            str(generator_path),
        ]
    )

    assert '"valid": true' in capsys.readouterr().out


@pytest.mark.parametrize("invalid_json", ["[]\n", "{not-json\n"])
def test_analysis_spec_cli_fails_closed_on_invalid_spec_shape(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    invalid_json: str,
) -> None:
    invalid_path = tmp_path / "analysis_spec.json"
    invalid_path.write_text(invalid_json)

    with pytest.raises(SystemExit):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--analysis-spec",
                str(invalid_path),
            ]
        )

    output = capsys.readouterr().out
    assert '"valid": false' in output
    assert "analysis_spec_input_error" in output
