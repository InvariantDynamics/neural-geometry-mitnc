from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_v2_redesign import (
    PROHIBITED_V2_RESULT_OR_PAYLOAD_FIELDS,
    V2_REDESIGN_CLAIM_CLASSIFICATION,
    V2_REDESIGN_EVIDENCE_CLASS,
    V2_REDESIGN_SPEC_CANONICAL_SHA256,
    V2_REDESIGN_SPEC_ID,
    V2_REDESIGN_SPEC_SCHEMA_VERSION,
    build_known_geometry_v2_redesign_spec,
    main,
    validate_known_geometry_v2_redesign_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
V1_PROTOCOL_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
V1_ANALYSIS_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
)
V2_REDESIGN_SPEC_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json"
)


def _inputs() -> tuple[dict, dict, dict]:
    protocol = load_json_object(V1_PROTOCOL_PATH)
    analysis_spec = load_json_object(V1_ANALYSIS_SPEC_PATH)
    redesign = load_json_object(V2_REDESIGN_SPEC_PATH)
    return protocol, analysis_spec, redesign


def _validate(payload: dict) -> dict:
    protocol, analysis_spec, _ = _inputs()
    return validate_known_geometry_v2_redesign_spec(
        payload,
        v1_protocol=protocol,
        v1_analysis_spec=analysis_spec,
    )


def _field_names(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_field_names(child) for child in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_field_names(child) for child in value), set())
    return set()


def _expanded_seed_range(contract: dict) -> set[int]:
    return set(range(contract["first"], contract["last"] + 1))


def test_committed_v2_redesign_matches_frozen_builder_and_digest() -> None:
    protocol, analysis_spec, payload = _inputs()
    expected = build_known_geometry_v2_redesign_spec(
        v1_protocol=protocol,
        v1_analysis_spec=analysis_spec,
    )
    validation = _validate(payload)

    assert payload == expected
    assert payload["schema_version"] == V2_REDESIGN_SPEC_SCHEMA_VERSION
    assert payload["redesign_spec_id"] == V2_REDESIGN_SPEC_ID
    assert payload["evidence_class"] == V2_REDESIGN_EVIDENCE_CLASS
    assert payload["claim_classification"] == V2_REDESIGN_CLAIM_CLASSIFICATION
    assert canonical_json_sha256(payload) == V2_REDESIGN_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["v1_primary_payloads_read"] is False
    assert validation["development_payloads_read"] is False


def test_v2_redesign_quarantines_v1_primary_and_blocks_every_execution_role() -> None:
    _, _, payload = _inputs()

    assert payload["evidence_use_policy"]["v1_primary_role"] == (
        "consumed_postmortem_evidence_only"
    )
    assert payload["evidence_use_policy"]["v1_primary_reexecution"] == "forbidden"
    assert payload["evidence_use_policy"][
        "v1_primary_metric_value_use_for_v2_selection"
    ] == "forbidden"
    assert payload["decision_gate"]["development_execution_not_authorized_by_this_contract"]
    assert payload["development_support_plan"]["payload_generation_in_this_stage"] is False
    assert payload["reserved_v2_split_namespaces"]["payload_generation_authorized"] is False
    assert all(
        payload["stage_scope"][field] is False
        for field in (
            "development_payloads_read",
            "v1_primary_payloads_read",
            "v1_replication_payloads_read",
            "v2_calibration_authorized",
            "v2_primary_evaluation_authorized",
            "v2_replication_authorized",
        )
    )
    assert PROHIBITED_V2_RESULT_OR_PAYLOAD_FIELDS.isdisjoint(_field_names(payload))


def test_v2_redesign_reserves_fresh_disjoint_seed_namespaces() -> None:
    protocol, _, payload = _inputs()
    v1_seeds = {
        seed
        for role in protocol["split_policy"]["roles"]
        for values in role["seeds"].values()
        for seed in values
    }
    development_ranges = payload["development_support_plan"]["seed_namespaces"]
    development_sets = [_expanded_seed_range(value) for value in development_ranges.values()]
    reserved_ranges = payload["reserved_v2_split_namespaces"]
    reserved_sets = [
        _expanded_seed_range(reserved_ranges[role][namespace])
        for role in ("CALIBRATION", "PRIMARY_EVALUATION", "REPLICATION")
        for namespace in (
            "latent_generation",
            "observation_noise",
            "missingness",
            "control_transform",
        )
    ]

    all_new_sets = development_sets + reserved_sets
    assert all(not v1_seeds.intersection(seed_set) for seed_set in all_new_sets)
    for index, seed_set in enumerate(all_new_sets):
        assert all(seed_set.isdisjoint(other) for other in all_new_sets[index + 1 :])

    condition_families = {
        condition["family_id"]
        for condition in protocol["conditions"]
        if condition["condition_id"]
        in payload["development_support_plan"]["condition_ids"]
    }
    assert set(payload["development_support_plan"]["families"]) == condition_families


def test_v2_redesign_freezes_margin_question_and_diagnostic_ablation_boundary() -> None:
    _, _, payload = _inputs()
    sensitivity = payload["sensitivity_design"]
    threshold_rules = {
        rule["threshold_rule_id"]: rule for rule in sensitivity["threshold_rule_candidates"]
    }
    scale_scopes = {
        scope["scale_scope_id"]: scope for scope in sensitivity["scale_scope_candidates"]
    }

    assert sensitivity["primary_endpoint"] == "minimum_two_sided_class_margin"
    assert threshold_rules["observed_score_candidate_v1_replay"]["eligibility"] == (
        "diagnostic_replay_only"
    )
    assert threshold_rules["max_margin_midpoint_v2_candidate"]["eligibility"] == (
        "v2_candidate"
    )
    assert scale_scopes["one_scale_per_family"]["eligibility"] == (
        "diagnostic_ablation_only"
    )
    assert sensitivity["condition_specific_thresholds"] == "forbidden"
    assert sensitivity["v1_primary_feedback"] == "forbidden"
    assert "minimum_two_sided_class_margin_is_strictly_positive_in_every_cell" in payload[
        "decision_gate"
    ]["advance_to_v2_preregistration_only_if"]


def test_v2_redesign_rejects_primary_reuse_or_execution_authority() -> None:
    _, _, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["evidence_use_policy"]["v1_primary_metric_value_use_for_v2_selection"] = (
        "allowed"
    )
    tampered["stage_scope"]["v2_primary_evaluation_authorized"] = True

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "v1_primary_quarantine_policy_mismatch" in validation["errors"]
    assert "stage2f0_must_remain_contract_only_and_payload_free" in validation["errors"]
    assert "v2_redesign_spec_does_not_match_frozen_contract" in validation["errors"]


def test_v2_redesign_rejects_seed_overlap_and_result_injection() -> None:
    _, _, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["development_support_plan"]["seed_namespaces"]["latent_generation"] = {
        "first": 3001,
        "last": 3016,
        "count": 16,
    }
    tampered["development_results"] = {"selected_threshold": 0.8}

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "v1_and_v2_seed_namespaces_overlap" in validation["errors"]
    assert "v2_redesign_spec_contains_result_or_payload_fields" in validation["errors"]


def test_v2_redesign_builder_rejects_v1_protocol_or_analysis_drift() -> None:
    protocol, analysis_spec, _ = _inputs()
    drifted_protocol = deepcopy(protocol)
    drifted_protocol["threshold_policy"]["primary_or_replication_tuning"] = "allowed"
    with pytest.raises(ValueError, match="frozen v1 protocol digest"):
        build_known_geometry_v2_redesign_spec(
            v1_protocol=drifted_protocol,
            v1_analysis_spec=analysis_spec,
        )

    drifted_analysis = deepcopy(analysis_spec)
    drifted_analysis["decision_rule"]["condition_specific_thresholds"] = "allowed"
    with pytest.raises(ValueError, match="frozen v1 analysis-spec digest"):
        build_known_geometry_v2_redesign_spec(
            v1_protocol=protocol,
            v1_analysis_spec=drifted_analysis,
        )


def test_v2_redesign_cli_is_contract_only_and_payload_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"v1_primary_payloads_read": false' in output
    assert '"development_payloads_read": false' in output
    assert '"v2_calibration_authorized": false' in output
    assert V2_REDESIGN_SPEC_CANONICAL_SHA256 in output
