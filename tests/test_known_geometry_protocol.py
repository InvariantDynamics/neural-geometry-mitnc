from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_protocol import (
    FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256,
    KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256,
    SEED_NAMESPACES,
    SPLIT_ROLES,
    build_known_geometry_protocol,
    validate_known_geometry_protocol,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
FORMAL_PROTOCOL_PATH = REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"


def _canonical_payload() -> dict:
    return load_json_object(PROTOCOL_PATH)


def _formal_payload() -> dict:
    return load_json_object(FORMAL_PROTOCOL_PATH)


def _validate(payload: dict) -> dict:
    return validate_known_geometry_protocol(payload, formal_metric_protocol=_formal_payload())


def _role(payload: dict, role_name: str) -> dict:
    return next(role for role in payload["split_policy"]["roles"] if role["role"] == role_name)


def test_committed_protocol_matches_frozen_builder_and_formal_binding() -> None:
    payload = _canonical_payload()
    formal_payload = _formal_payload()

    report = validate_known_geometry_protocol(payload, formal_metric_protocol=formal_payload)

    assert payload == build_known_geometry_protocol()
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["scientific_claim_ready"] is False
    assert canonical_json_sha256(formal_payload) == FORMAL_METRIC_PROTOCOL_CANONICAL_SHA256
    assert canonical_json_sha256(payload) == KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256
    assert report["builder_protocol_sha256"] == KNOWN_GEOMETRY_PROTOCOL_CANONICAL_SHA256
    assert report["expected_protocol_sha256"] == report["actual_protocol_sha256"]


def test_protocol_freezes_exact_disjoint_split_roles_and_seed_namespaces() -> None:
    payload = _canonical_payload()
    roles = payload["split_policy"]["roles"]

    assert tuple(role["role"] for role in roles) == SPLIT_ROLES
    for namespace in payload["seed_namespace_policy"]["namespaces"]:
        seed_sets = [set(role["seeds"][namespace]) for role in roles]
        assert all(seed_sets)
        assert all(left.isdisjoint(right) for index, left in enumerate(seed_sets) for right in seed_sets[index + 1 :])


def test_protocol_rejects_formal_metric_protocol_hash_drift() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["formal_metric_binding"]["canonical_sha256"] = "0" * 64

    report = _validate(payload)

    assert report["valid"] is False
    assert "formal_metric_protocol_sha256_mismatch" in report["errors"]


def test_protocol_rejects_actual_formal_metric_protocol_content_drift() -> None:
    formal_payload = copy.deepcopy(_formal_payload())
    formal_payload["support_policy"]["imputation"] = True

    report = validate_known_geometry_protocol(
        _canonical_payload(), formal_metric_protocol=formal_payload
    )

    assert report["valid"] is False
    assert "formal_metric_protocol_invalid" in report["errors"]
    assert "formal_metric_protocol_sha256_mismatch" in report["errors"]


def test_protocol_rejects_missing_split_role() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["split_policy"]["roles"] = payload["split_policy"]["roles"][:-1]

    report = _validate(payload)

    assert report["valid"] is False
    assert "split_roles_must_be_exact_and_complete" in report["errors"]


@pytest.mark.parametrize("namespace", SEED_NAMESPACES)
def test_protocol_rejects_cross_role_seed_overlap(namespace: str) -> None:
    payload = copy.deepcopy(_canonical_payload())
    training_seed = _role(payload, "METRIC_TRAINING")["seeds"][namespace][0]
    _role(payload, "PRIMARY_EVALUATION")["seeds"][namespace][0] = training_seed

    report = _validate(payload)

    assert report["valid"] is False
    assert f"{namespace}_seed_overlap_across_split_roles" in report["errors"]


def test_protocol_rejects_primary_or_replication_tuning_authorization() -> None:
    payload = copy.deepcopy(_canonical_payload())
    _role(payload, "PRIMARY_EVALUATION")["threshold_selection_authorized"] = True
    _role(payload, "REPLICATION")["scale_selection_authorized"] = True

    report = _validate(payload)

    assert report["valid"] is False
    assert "primary_evaluation_threshold_tuning_forbidden" in report["errors"]
    assert "replication_scale_fitting_forbidden" in report["errors"]


def test_protocol_rejects_evaluation_support_scale_or_threshold_fitting() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["scale_policy"]["evaluation_support_scale_fitting"] = "allowed"
    payload["threshold_policy"]["evaluation_support_threshold_fitting"] = "allowed"

    report = _validate(payload)

    assert report["valid"] is False
    assert "evaluation_support_scale_fitting_must_be_forbidden" in report["errors"]
    assert "evaluation_support_threshold_fitting_must_be_forbidden" in report["errors"]


def test_protocol_rejects_missing_or_inverted_destructive_control() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["conditions"] = [
        condition for condition in payload["conditions"] if condition["condition_id"] != "cycle_axis_collapse"
    ]

    report = _validate(payload)

    assert report["valid"] is False
    assert "stochastic_cycle_destructive_control_required" in report["errors"]


def test_protocol_rejects_unmatched_control_latent_binding() -> None:
    payload = copy.deepcopy(_canonical_payload())
    condition = next(
        condition for condition in payload["conditions"] if condition["condition_id"] == "cycle_axis_collapse"
    )
    condition["matched_control_group_id"] = "different_latent"
    payload["matched_control_policy"]["shared_fields"].remove("observation_noise_seed")

    report = _validate(payload)

    assert report["valid"] is False
    assert "stochastic_cycle_matched_control_latent_binding_required" in report["errors"]
    assert "matched_control_policy_must_bind_shared_latent_instances" in report["errors"]


def test_protocol_rejects_out_of_library_non_abstention() -> None:
    payload = copy.deepcopy(_canonical_payload())
    condition = next(condition for condition in payload["conditions"] if condition["role"] == "OUT_OF_LIBRARY")
    condition["expected_decision"] = "REJECT"

    report = _validate(payload)

    assert report["valid"] is False
    assert "out_of_library_condition_must_abstain" in report["errors"]


def test_protocol_rejects_recognition_library_member_as_out_of_library() -> None:
    payload = copy.deepcopy(_canonical_payload())
    condition = next(condition for condition in payload["conditions"] if condition["role"] == "OUT_OF_LIBRARY")
    condition["family_id"] = "stochastic_cycle"

    report = _validate(payload)

    assert report["valid"] is False
    assert "out_of_library_condition_must_not_be_recognition_library_member" in report["errors"]


def test_protocol_rejects_ambiguous_control_and_recognition_precedence() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["recognition_library"]["control_role_recognition_behavior"] = (
        "inject_expected_decision"
    )
    payload["recognition_library"]["expected_decision_usage"] = "decision_function_input"

    report = _validate(payload)

    assert report["valid"] is False
    assert "pilot_recognition_library_must_be_exact" in report["errors"]


def test_protocol_rejects_target_leakage_and_wrong_resampling_unit() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["provenance_firewall"]["target_or_truth_consumption_by_measurement_adapter"] = "allowed"
    payload["uncertainty_policy"]["resampling_unit"] = "point_pair"

    report = _validate(payload)

    assert report["valid"] is False
    assert "measurement_adapter_target_leakage_must_be_forbidden" in report["errors"]
    assert "uncertainty_must_resample_latent_fixture_instances" in report["errors"]


def test_protocol_rejects_inert_seed_contract_inside_git_payloads_and_missing_baselines() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["seed_namespace_policy"]["identifier_only_seed_effect"] = "allowed"
    payload["artifact_policy"]["generated_payload_location"] = "inside_git"
    payload["baselines"] = payload["baselines"][:-1]

    report = _validate(payload)

    assert report["valid"] is False
    assert "semantic_seed_validation_contract_must_be_exact" in report["errors"]
    assert "generated_payloads_must_remain_outside_git" in report["errors"]
    assert "required_observed_frame_baselines_must_be_exact" in report["errors"]


def test_protocol_rejects_execution_or_scientific_claim_upgrade() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["scientific_claim_ready"] = True
    payload["stage_scope"]["primary_evaluation_authorized"] = True

    report = _validate(payload)

    assert report["valid"] is False
    assert "scientific_claim_ready_must_be_false" in report["errors"]
    assert "stage2a_execution_must_remain_blocked" in report["errors"]


def test_protocol_rejects_numeric_threshold_or_wrong_next_artifact_order() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["threshold_policy"]["numeric_thresholds_selected_in_stage2a"] = True
    payload["threshold_policy"]["condition_specific_thresholds"] = "allowed"
    payload["precalibration_analysis_spec"]["calibration_results_allowed"] = True
    payload["stage_scope"]["ordered_next_artifacts"].reverse()

    report = _validate(payload)

    assert report["valid"] is False
    assert "numeric_thresholds_must_not_be_selected_in_stage2a" in report["errors"]
    assert "threshold_scope_and_decision_inputs_must_be_preregistered" in report["errors"]
    assert "precalibration_analysis_spec_must_precede_calibration_read" in report["errors"]
    assert "stage2b_generator_must_precede_stage2c_calibration_lock" in report["errors"]


def test_protocol_rejects_broken_artifact_digest_binding_chain() -> None:
    payload = copy.deepcopy(_canonical_payload())
    calibration = next(
        item
        for item in payload["artifact_lineage_policy"]["required_binding_chain"]
        if item["artifact_schema"] == "sno.known_geometry_calibration_lock.v1"
    )
    calibration["must_bind"].remove("analysis_spec_canonical_sha256")

    report = _validate(payload)

    assert report["valid"] is False
    assert "artifact_digest_binding_chain_must_be_exact" in report["errors"]


def test_protocol_rejects_result_fields_and_unknown_contract_drift() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["results"] = {"value": 1.0}
    payload["unexpected_policy"] = "permissive"

    report = _validate(payload)

    assert report["valid"] is False
    assert "protocol_contains_prohibited_result_or_payload_fields" in report["errors"]
    assert "protocol_does_not_match_frozen_v1_contract" in report["errors"]


def test_protocol_returns_structured_invalid_report_for_unhashable_nested_values() -> None:
    payload = copy.deepcopy(_canonical_payload())
    payload["split_policy"]["roles"][0]["latent_instance_id_prefix"] = []
    payload["conditions"][0]["condition_id"] = {}

    report = _validate(payload)

    assert report["valid"] is False
    assert "latent_instance_namespaces_must_be_disjoint" in report["errors"]
    assert "condition_ids_must_be_unique" in report["errors"]


def test_protocol_cli_exits_nonzero_with_structured_invalid_report(tmp_path: Path) -> None:
    invalid = copy.deepcopy(_canonical_payload())
    invalid["formal_metric_binding"]["path"] = "wrong.json"
    invalid_path = tmp_path / "invalid_protocol.json"
    invalid_path.write_text(json.dumps(invalid))
    code = (
        "from neural_geometry.known_geometry_protocol import main; "
        f"main(['--protocol', {str(invalid_path)!r}, '--formal-metric-protocol', {str(FORMAL_PROTOCOL_PATH)!r}])"
    )

    completed = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert completed.returncode == 1
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["valid"] is False
    assert "formal_metric_protocol_path_mismatch" in report["errors"]


@pytest.mark.parametrize("invalid_json", ["[]\n", "{not-json\n"])
def test_protocol_cli_returns_structured_load_error_for_invalid_json_shape(
    tmp_path: Path, invalid_json: str
) -> None:
    invalid_path = tmp_path / "invalid_protocol.json"
    invalid_path.write_text(invalid_json)
    code = (
        "from neural_geometry.known_geometry_protocol import main; "
        f"main(['--protocol', {str(invalid_path)!r}, '--formal-metric-protocol', {str(FORMAL_PROTOCOL_PATH)!r}])"
    )

    completed = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)

    assert completed.returncode == 1
    assert completed.stderr == ""
    report = json.loads(completed.stdout)
    assert report["valid"] is False
    assert report["errors"][0].startswith("input_load_error:")
