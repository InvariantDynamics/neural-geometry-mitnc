from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_v2_preregistration import (
    PROHIBITED_RESULT_OR_PAYLOAD_FIELDS,
    SEED_NAMESPACES,
    V2_PREREGISTRATION_CLAIM_CLASSIFICATION,
    V2_PREREGISTRATION_EVIDENCE_CLASS,
    V2_PREREGISTRATION_SCHEMA_VERSION,
    V2_PREREGISTRATION_SPEC_CANONICAL_SHA256,
    V2_PREREGISTRATION_SPEC_ID,
    build_known_geometry_v2_preregistration_spec,
    main,
    validate_known_geometry_v2_preregistration_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json"
)
REDESIGN_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json"
)
V1_PROTOCOL_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json"
)
V1_ANALYSIS_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_analysis_spec_v1.json"
)
FORMAL_METRIC_PATH = REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"


def _inputs() -> tuple[dict, dict, dict, dict, dict]:
    return (
        load_json_object(SPEC_PATH),
        load_json_object(REDESIGN_PATH),
        load_json_object(V1_PROTOCOL_PATH),
        load_json_object(V1_ANALYSIS_PATH),
        load_json_object(FORMAL_METRIC_PATH),
    )


def _validate(payload: dict) -> dict:
    _, redesign, protocol, analysis, formal = _inputs()
    return validate_known_geometry_v2_preregistration_spec(
        payload,
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
    )


def _field_names(value: object) -> set[str]:
    if isinstance(value, dict):
        return set(value).union(*(_field_names(child) for child in value.values()), set())
    if isinstance(value, list):
        return set().union(*(_field_names(child) for child in value), set())
    return set()


def _range_values(contract: dict) -> set[int]:
    return set(range(contract["first"], contract["last"] + 1))


def test_committed_preregistration_matches_builder_and_frozen_digest() -> None:
    payload, redesign, protocol, analysis, formal = _inputs()
    expected = build_known_geometry_v2_preregistration_spec(
        redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
        formal_metric_protocol=formal,
    )
    validation = _validate(payload)

    assert payload == expected
    assert payload["schema_version"] == V2_PREREGISTRATION_SCHEMA_VERSION
    assert payload["preregistration_spec_id"] == V2_PREREGISTRATION_SPEC_ID
    assert payload["evidence_class"] == V2_PREREGISTRATION_EVIDENCE_CLASS
    assert payload["claim_classification"] == V2_PREREGISTRATION_CLAIM_CLASSIFICATION
    assert canonical_json_sha256(payload) == V2_PREREGISTRATION_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["development_package_revalidated"] is False


def test_contract_admits_procedure_without_copying_development_candidates() -> None:
    payload, *_ = _inputs()
    binding = payload["development_evidence_binding"]
    design = payload["admitted_design"]

    assert binding["required_outcome_status"] == "PASS_DEVELOPMENT_GATE"
    assert binding["development_numeric_scale_or_threshold_copied_into_contract"] is False
    assert binding["development_support_reuse_for_calibration"] == "forbidden"
    assert design["scale_scope"] == "one_global_scale_across_pilot_families"
    assert design["threshold_rule"].startswith("midpoint_of_maximum_reject")
    assert design["condition_or_family_specific_thresholds"] == "forbidden"
    assert design["diagnostic_ablation_promotion"] == "forbidden"
    assert PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.isdisjoint(_field_names(payload))


def test_calibration_partition_and_confirmatory_workloads_are_frozen() -> None:
    payload, *_ = _inputs()
    calibration = payload["calibration_contract"]
    primary = payload["primary_evaluation_contract"]
    replication = payload["replication_contract"]

    scale_indices = _range_values(calibration["scale_fit"]["cluster_index_range"])
    threshold_indices = _range_values(
        calibration["threshold_fit"]["cluster_index_range"]
    )
    assert scale_indices == set(range(0, 16))
    assert threshold_indices == set(range(16, 32))
    assert scale_indices.isdisjoint(threshold_indices)
    assert calibration["support"]["workload"] == {
        "nuisance_cell_count": 12,
        "case_count_per_cell": 192,
        "case_count": 2304,
        "pair_observation_count": 212736,
        "observation_noise_amplitudes": [0.0, 0.0075, 0.015, 0.03],
        "missing_point_counts": [0, 2, 4],
        "pair_observation_count_per_case_by_missing_point_count": {
            "0": 120,
            "2": 91,
            "4": 66,
        },
    }
    assert primary["support"]["workload"]["case_count"] == 1152
    assert primary["support"]["workload"]["pair_observation_count"] == 106368
    assert replication["support"]["workload"] == primary["support"]["workload"]


def test_reserved_seed_namespaces_are_mutually_disjoint_and_do_not_reuse_v1_or_development() -> None:
    payload, redesign, protocol, *_ = _inputs()
    reserved_sets: list[set[int]] = []
    for contract_name in (
        "calibration_contract",
        "primary_evaluation_contract",
        "replication_contract",
    ):
        support = payload[contract_name]["support"]
        for namespace in SEED_NAMESPACES:
            reserved_sets.append(_range_values(support["seed_namespaces"][namespace]))
    v1_seeds = {
        seed
        for role in protocol["split_policy"]["roles"]
        for values in role["seeds"].values()
        for seed in values
    }
    development_seeds = {
        seed
        for namespace in SEED_NAMESPACES
        for seed in _range_values(
            redesign["development_support_plan"]["seed_namespaces"][namespace]
        )
    }
    for index, seed_set in enumerate(reserved_sets):
        assert seed_set.isdisjoint(v1_seeds)
        assert seed_set.isdisjoint(development_seeds)
        assert all(seed_set.isdisjoint(other) for other in reserved_sets[index + 1 :])


def test_contract_blocks_execution_and_preserves_one_shot_heldout_order() -> None:
    payload, *_ = _inputs()
    scope = payload["stage_scope"]
    calibration = payload["calibration_contract"]
    primary = payload["primary_evaluation_contract"]
    replication = payload["replication_contract"]

    assert scope["contract_only"] is True
    assert all(
        scope[field] is False
        for field in (
            "reserved_v2_payloads_read",
            "calibration_payloads_read",
            "primary_payloads_read",
            "replication_payloads_read",
            "numeric_scale_selected",
            "numeric_threshold_selected",
            "v2_calibration_authorized",
            "v2_primary_evaluation_authorized",
            "v2_replication_authorized",
        )
    )
    assert calibration["execution_authorization"]["current_contract_authorizes_execution"] is False
    assert primary["one_shot"] is True
    assert primary["scale_or_threshold_refit"] == "forbidden"
    assert primary["replication_access"] == "forbidden_unless_primary_passes"
    assert replication["one_shot"] is True
    assert replication["primary_and_replication_pooling"] == "forbidden"
    assert replication["pass_gate"] == primary["pass_gate"]
    assert replication["uncertainty"]["bootstrap_seed"] == 92033
    assert primary["uncertainty"]["bootstrap_seed"] == 92031


def test_validator_rejects_result_injection_authority_and_partition_tampering() -> None:
    payload, *_ = _inputs()
    tampered = deepcopy(payload)
    tampered["development_evidence_binding"]["global_threshold_candidate"] = 0.5
    tampered["stage_scope"]["v2_calibration_authorized"] = True
    tampered["calibration_contract"]["threshold_fit"]["cluster_index_range"] = {
        "first": 15,
        "last": 30,
        "count": 16,
    }
    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "v2_preregistration_contains_result_or_payload_fields" in validation["errors"]
    assert "stage2f3_must_remain_contract_only_and_execution_blocked" in validation["errors"]
    assert "calibration_threshold_partition_mismatch" in validation["errors"]
    assert "calibration_scale_threshold_overlap" in validation["errors"]
    assert "v2_preregistration_does_not_match_frozen_builder" in validation["errors"]
    assert "v2_preregistration_canonical_sha256_mismatch" in validation["errors"]


def test_validator_rejects_seed_overlap_and_upstream_drift() -> None:
    payload, redesign, protocol, analysis, formal = _inputs()
    tampered = deepcopy(payload)
    tampered["primary_evaluation_contract"]["support"]["seed_namespaces"][
        "latent_generation"
    ] = {"first": 6001, "last": 6016, "count": 16}
    validation = _validate(tampered)
    assert validation["valid"] is False
    assert "reserved_v2_seed_namespace_overlap" in validation["errors"]

    drifted = deepcopy(redesign)
    drifted["sensitivity_design"]["condition_specific_thresholds"] = "allowed"
    with pytest.raises(ValueError, match="frozen redesign spec"):
        build_known_geometry_v2_preregistration_spec(
            redesign_spec=drifted,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
            formal_metric_protocol=formal,
        )


def test_cli_validates_default_contract_without_external_package_or_reserved_support(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["development_package_revalidated"] is False
    assert report["reserved_v2_payloads_read"] is False
    assert report["calibration_payloads_read"] is False
    assert report["primary_payloads_read"] is False
    assert report["replication_payloads_read"] is False
    assert report["next_step"] == "implement_guarded_v2_calibration_runner_without_execution"


def test_cli_requires_external_plan_and_report_as_a_pair(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--development-plan-dir",
                str(tmp_path / "plan"),
            ]
        )
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is False
    assert "must be supplied together" in report["errors"][0]
