from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_preregistration import (
    DEFERRED_METRIC_FAMILIES,
    DESTRUCTIVE_TRANSFORMS,
    PRESERVING_TRANSFORMS,
    PRIMARY_METRIC_IDS,
    REQUIRED_FAMILIES,
    SEED_NAMESPACES,
    SPLIT_ROLES,
    STAGE2G_CLAIM_CLASSIFICATION,
    STAGE2G_EVIDENCE_CLASS,
    STAGE2G_SCHEMA_VERSION,
    STAGE2G_SPEC_CANONICAL_SHA256,
    STAGE2G_SPEC_ID,
    build_stage2g_preregistration_spec,
    main,
    validate_stage2g_preregistration_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
V2_PREREGISTRATION_PATH = (
    REPO_ROOT
    / "protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json"
)
V2_REDESIGN_PATH = (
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


def _inputs() -> tuple[dict, dict, dict, dict, dict, dict]:
    return (
        load_json_object(SPEC_PATH),
        load_json_object(V2_PREREGISTRATION_PATH),
        load_json_object(FORMAL_METRIC_PATH),
        load_json_object(V2_REDESIGN_PATH),
        load_json_object(V1_PROTOCOL_PATH),
        load_json_object(V1_ANALYSIS_PATH),
    )


def _validate(payload: dict) -> dict:
    _, v2_preregistration, formal, redesign, protocol, analysis = _inputs()
    return validate_stage2g_preregistration_spec(
        payload,
        v2_preregistration=v2_preregistration,
        formal_metric_protocol=formal,
        v2_redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
    )


def _range_values(contract: dict) -> set[int]:
    return set(range(contract["first"], contract["last"] + 1))


def test_committed_stage2g_spec_matches_builder_and_frozen_digest() -> None:
    payload, v2_preregistration, formal, redesign, protocol, analysis = _inputs()
    expected = build_stage2g_preregistration_spec(
        v2_preregistration=v2_preregistration,
        formal_metric_protocol=formal,
        v2_redesign_spec=redesign,
        v1_protocol=protocol,
        v1_analysis_spec=analysis,
    )
    validation = _validate(payload)

    assert payload == expected
    assert payload["schema_version"] == STAGE2G_SCHEMA_VERSION
    assert payload["preregistration_spec_id"] == STAGE2G_SPEC_ID
    assert payload["evidence_class"] == STAGE2G_EVIDENCE_CLASS
    assert payload["claim_classification"] == STAGE2G_CLAIM_CLASSIFICATION
    assert canonical_json_sha256(payload) == STAGE2G_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_family_frame_metric_and_deferred_boundaries_are_frozen() -> None:
    payload, *_ = _inputs()

    assert payload["family_contract"]["recognition_family_ids"] == list(REQUIRED_FAMILIES)
    assert payload["family_contract"]["out_of_library_family_id"] not in REQUIRED_FAMILIES
    assert payload["observer_frame_contract"]["exact_preserving_transform_ids"] == list(
        PRESERVING_TRANSFORMS
    )
    assert payload["observer_frame_contract"]["destructive_transform_ids"] == list(
        DESTRUCTIVE_TRANSFORMS
    )
    assert payload["measurement_contract"]["primary_metric_ids"] == list(PRIMARY_METRIC_IDS)
    assert payload["measurement_contract"]["deferred_metric_families"] == list(
        DEFERRED_METRIC_FAMILIES
    )
    assert payload["measurement_contract"]["deferred_metrics_implied_by_stage2g"] is False
    assert payload["measurement_contract"]["SO_v1_status"].startswith("audit_only")


def test_fresh_split_and_namespace_seeds_are_pairwise_disjoint() -> None:
    payload, *_ = _inputs()
    seed_sets: list[set[int]] = []

    for role in SPLIT_ROLES:
        split = payload["split_contracts"][role]
        assert split["role"] == role
        assert split["cluster_count_per_family"] == 16
        assert split["family_ids"] == list(REQUIRED_FAMILIES)
        for namespace in SEED_NAMESPACES:
            values = _range_values(split["seed_namespaces"][namespace])
            assert min(values) >= 11001
            seed_sets.append(values)

    for index, seed_set in enumerate(seed_sets):
        assert all(seed_set.isdisjoint(other) for other in seed_sets[index + 1 :])


def test_contract_freezes_projection_uncertainty_and_no_pooling() -> None:
    payload, *_ = _inputs()
    projection = payload["observer_frame_contract"]["projection_perturbation"]
    gate = payload["held_out_gate_contract"]

    assert projection == {
        "entry_distribution": "standard_normal",
        "matrix_source": "observer_frame_transform_seed_namespace",
        "normalization": "divide_by_sqrt_target_dimension",
        "parameter_refit": "forbidden",
        "source_dimension": 8,
        "target_dimension": 4,
        "transform_id": "seeded_gaussian_random_projection",
    }
    assert gate["primary_and_replication_reported_separately"] is True
    assert gate["pooling"] == "forbidden"
    assert gate["uncertainty"]["resample_count"] == 10000
    assert gate["uncertainty"]["primary_bootstrap_seed"] == 53031
    assert gate["uncertainty"]["replication_bootstrap_seed"] == 53033


def test_contract_blocks_every_execution_authority_and_metric_value_read() -> None:
    payload, *_ = _inputs()
    scope = payload["stage_scope"]
    authority = payload["execution_authorization"]

    assert scope["contract_only"] is True
    assert all(
        scope[field] is False
        for field in (
            "fixture_support_generated",
            "metric_values_read",
            "calibration_payloads_read",
            "primary_payloads_read",
            "replication_payloads_read",
            "model_inference_used",
            "stage3_execution_authorized",
        )
    )
    assert all(
        authority[field] is False
        for field in authority
        if field.startswith("current_contract_authorizes_")
    )
    assert payload["analysis_spec_requirements"]["required_before_any_metric_value_read"] is True
    assert (
        payload["analysis_spec_requirements"][
            "numeric_scale_threshold_radius_or_adapter_parameter_selected_here"
        ]
        is False
    )


def test_validator_rejects_result_injection_authority_and_parameter_tampering() -> None:
    payload, *_ = _inputs()
    tampered = deepcopy(payload)
    tampered["upstream_bindings"]["stage2f6_replication_receipt"]["model_key"] = "forbidden"
    tampered["stage_scope"]["model_inference_used"] = True
    tampered["execution_authorization"]["current_contract_authorizes_stage3"] = True
    tampered["observer_frame_contract"]["projection_perturbation"]["target_dimension"] = 8
    tampered["analysis_spec_requirements"]["required_before_any_metric_value_read"] = False
    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "stage2g_preregistration_contains_result_model_or_payload_fields" in validation["errors"]
    assert "stage2g_must_remain_contract_only_and_execution_blocked" in validation["errors"]
    assert "stage2g_execution_authority_must_be_false" in validation["errors"]
    assert "stage2g_random_projection_contract_mismatch" in validation["errors"]
    assert "stage2g_analysis_spec_must_precede_metric_values" in validation["errors"]
    assert "stage2g_preregistration_does_not_match_frozen_builder" in validation["errors"]
    assert "stage2g_preregistration_canonical_sha256_mismatch" in validation["errors"]


def test_validator_rejects_seed_overlap_and_upstream_drift() -> None:
    payload, v2_preregistration, formal, redesign, protocol, analysis = _inputs()
    tampered = deepcopy(payload)
    tampered["split_contracts"]["PRIMARY_EVALUATION"]["seed_namespaces"][
        "latent_generation"
    ] = deepcopy(
        tampered["split_contracts"]["METRIC_TRAINING"]["seed_namespaces"][
            "latent_generation"
        ]
    )
    validation = _validate(tampered)
    assert validation["valid"] is False
    assert "stage2g_reserved_seed_namespace_overlap" in validation["errors"]

    drifted = deepcopy(formal)
    drifted["metrics"]["PS_v1"]["direction"] = "lower_is_better"
    with pytest.raises(ValueError, match="frozen formal metric protocol"):
        build_stage2g_preregistration_spec(
            v2_preregistration=v2_preregistration,
            formal_metric_protocol=drifted,
            v2_redesign_spec=redesign,
            v1_protocol=protocol,
            v1_analysis_spec=analysis,
        )


def test_cli_validates_default_contract_without_support_or_model_access(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["--repo-root", str(REPO_ROOT)])
    report = json.loads(capsys.readouterr().out)

    assert report["valid"] is True
    assert report["fixture_support_generated"] is False
    assert report["metric_values_read"] is False
    assert report["calibration_payloads_read"] is False
    assert report["primary_payloads_read"] is False
    assert report["replication_payloads_read"] is False
    assert report["model_inference_used"] is False
    assert report["stage3_execution_authorized"] is False
    assert report["next_step"] == (
        "implement_guarded_stage2g_metric_training_and_calibration_runners"
    )


def test_cli_fails_closed_for_missing_spec(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit, match="1"):
        main(
            [
                "--repo-root",
                str(REPO_ROOT),
                "--spec",
                str(tmp_path / "missing.json"),
            ]
        )
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is False
    assert report["model_inference_used"] is False
    assert report["stage3_execution_authorized"] is False
