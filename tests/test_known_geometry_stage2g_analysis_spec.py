from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_analysis_spec import (
    ANALYSIS_CLAIM_CLASSIFICATION,
    ANALYSIS_EVIDENCE_CLASS,
    ANALYSIS_SCHEMA_VERSION,
    ANALYSIS_SPEC_CANONICAL_SHA256,
    ANALYSIS_SPEC_ID,
    build_stage2g_analysis_spec,
    main,
    validate_stage2g_analysis_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
GENERATOR_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json"
)
ANALYSIS_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json"
)


def _inputs() -> tuple[dict, dict, dict]:
    return (
        load_json_object(PREREGISTRATION_PATH),
        load_json_object(GENERATOR_PATH),
        load_json_object(ANALYSIS_PATH),
    )


def _validate(payload: dict, *, generator: dict | None = None) -> dict:
    preregistration, canonical_generator, _ = _inputs()
    return validate_stage2g_analysis_spec(
        payload,
        preregistration=preregistration,
        generator_spec=generator or canonical_generator,
    )


def test_committed_analysis_spec_matches_builder_and_digest_chain() -> None:
    preregistration, generator, payload = _inputs()
    expected = build_stage2g_analysis_spec(
        preregistration=preregistration, generator_spec=generator
    )
    validation = _validate(payload)

    assert payload == expected
    assert payload["schema_version"] == ANALYSIS_SCHEMA_VERSION
    assert payload["analysis_spec_id"] == ANALYSIS_SPEC_ID
    assert payload["evidence_class"] == ANALYSIS_EVIDENCE_CLASS
    assert payload["claim_classification"] == ANALYSIS_CLAIM_CLASSIFICATION
    assert canonical_json_sha256(payload) == ANALYSIS_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_analysis_freezes_role_separation_and_all_parameter_rules() -> None:
    _, _, payload = _inputs()
    parameters = payload["parameter_estimation"]

    assert parameters["PS_v1_scale"]["support_role"] == "METRIC_TRAINING"
    assert parameters["PS_v1_scale"]["estimator"] == (
        "formal_calibration_scale_v1_least_squares_through_origin"
    )
    assert parameters["PS_v1_scale"]["eligible_frame_ids"] == ["identity"]
    assert parameters["LGD_v1_local_radius"]["support_role"] == "METRIC_TRAINING"
    assert parameters["PS_v1_threshold"]["support_role"] == "CALIBRATION"
    assert "adjacent_midpoints" in parameters["PS_v1_threshold"]["candidate_rule"]
    assert parameters["topology_adapter_parameter"]["candidate_construction_role"] == "METRIC_TRAINING"
    assert parameters["topology_adapter_parameter"]["selection_role"] == "CALIBRATION"
    assert parameters["topology_adapter_parameter"]["selection_frame_ids"] == [
        "identity",
        "coordinate_permutation",
        "seeded_gaussian_random_projection",
    ]
    assert parameters["parameter_lock"]["numeric_parameters_present_in_this_spec"] is False
    assert payload["analysis_population"]["primary_and_replication_pooling"] == "forbidden"
    assert payload["metric_training_lock_contract"]["artifact_location"] == "outside_git"
    assert payload["calibration_lock_contract"]["artifact_location"] == "outside_git"
    assert payload["metric_training_lock_contract"]["failure_preservation"] == "required"
    assert payload["calibration_lock_contract"]["failure_preservation"] == "required"


def test_analysis_freezes_projection_ordering_uncertainty_and_conjunctive_gate() -> None:
    _, _, payload = _inputs()

    projection = payload["comparison_rules"]["projection_stability"]
    assert projection["PS_v1_rule"] == "projection_minus_each_destructive_control"
    assert projection["required_interval_rule"].endswith("strictly_greater_than_zero")
    assert payload["uncertainty"]["resample_count"] == 10000
    assert payload["uncertainty"]["primary_bootstrap_seed"] == 53031
    assert payload["uncertainty"]["replication_bootstrap_seed"] == 53033
    assert payload["multiplicity_policy"]["formal_claim_unit"] == "conjunctive_whole_split_gate_only"
    assert payload["split_gate_logic"]["final_stage2g_gate"] == "primary_pass_and_replication_pass_without_pooling"


def test_analysis_freezes_abstention_failure_output_and_ui_contracts() -> None:
    _, _, payload = _inputs()

    assert payload["expected_condition_decisions"]["stochastic_grid_out_of_recognition_library"] == "ABSTAIN_BEFORE_METRIC_APPLICATION"
    assert payload["failure_and_abstention"]["retry_under_same_contract_and_support"] == "forbidden"
    output = payload["aggregate_output_contract"]
    assert output["primary_and_replication_documents"] == "separate"
    assert output["failure_package_uses_same_schema"] is True
    assert payload["ui_read_model_projection"]["schema_is_frozen_for_ui_implementation"] is True
    assert payload["ui_read_model_projection"]["research_recomputation"] == "forbidden"


def test_analysis_remains_premeasurement_and_blocks_execution() -> None:
    _, _, payload = _inputs()
    boundary = payload["runtime_boundary"]

    assert boundary["contract_only"] is True
    assert all(value is False for key, value in boundary.items() if key != "contract_only")
    assert payload["next_gate"]["execution_requires_separate_explicit_authorization"] is True
    assert payload["next_gate"]["held_out_access_remains_blocked"] is True
    assert payload["next_gate"]["model_inference_remains_blocked"] is True


def test_analysis_validator_rejects_result_parameter_pooling_and_authority_tampering() -> None:
    _, _, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["selected_PS_v1_threshold"] = 0.5
    tampered["analysis_population"]["primary_and_replication_pooling"] = "allowed"
    tampered["runtime_boundary"]["metric_values_read"] = True
    tampered["runtime_boundary"]["execution_authorized"] = True

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "stage2g_analysis_contains_result_payload_parameter_or_model_fields" in validation["errors"]
    assert "stage2g_analysis_primary_replication_pooling_forbidden" in validation["errors"]
    assert "stage2g_analysis_must_remain_premeasurement_and_execution_blocked" in validation["errors"]
    assert "stage2g_analysis_spec_does_not_match_frozen_builder" in validation["errors"]


def test_analysis_rejects_tampered_generator_binding() -> None:
    _, generator, payload = _inputs()
    tampered_generator = deepcopy(generator)
    tampered_generator["runtime_boundary"]["reserved_support_generated"] = True

    validation = _validate(payload, generator=tampered_generator)

    assert validation["valid"] is False
    assert "upstream_binding_error:ValueError" in validation["errors"]


def test_analysis_cli_validates_without_metric_or_model_execution(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"metric_values_read": false' in output
    assert '"model_inference_used": false' in output
    assert ANALYSIS_SPEC_CANONICAL_SHA256 in output


@pytest.mark.parametrize("invalid_json", ["[]\n", "{not-json\n"])
def test_analysis_cli_fails_closed_on_invalid_shape(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    invalid_json: str,
) -> None:
    invalid_path = tmp_path / "analysis.json"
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

    assert '"valid": false' in capsys.readouterr().out
