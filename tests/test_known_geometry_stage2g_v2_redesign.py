from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_preregistration import SEED_NAMESPACES
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    FAILURE_REVIEW_PATH,
    STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    STAGE2G_V2_REDESIGN_SPEC_PATH,
    V2_SPLIT_ROLES,
    _sha256_file,
    build_stage2g_v2_redesign_spec,
    main,
    validate_stage2g_v2_redesign_spec,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PREREGISTRATION_PATH = REPO_ROOT / (
    "protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json"
)
GENERATOR_PATH = REPO_ROOT / (
    "protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json"
)
ANALYSIS_PATH = REPO_ROOT / (
    "protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json"
)
FORMAL_METRIC_PATH = REPO_ROOT / "protocols/metric_contracts/sno_formal_metrics_v1.json"


def _inputs() -> tuple[dict, dict, dict, dict, str, dict]:
    preregistration = load_json_object(PREREGISTRATION_PATH)
    generator = load_json_object(GENERATOR_PATH)
    analysis = load_json_object(ANALYSIS_PATH)
    formal = load_json_object(FORMAL_METRIC_PATH)
    review_sha = _sha256_file(REPO_ROOT / FAILURE_REVIEW_PATH)
    payload = load_json_object(REPO_ROOT / STAGE2G_V2_REDESIGN_SPEC_PATH)
    return preregistration, generator, analysis, formal, review_sha, payload


def _validate(payload: dict) -> dict:
    preregistration, generator, analysis, formal, review_sha, _ = _inputs()
    return validate_stage2g_v2_redesign_spec(
        payload,
        preregistration=preregistration,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=formal,
        failure_review_sha256=review_sha,
    )


def test_stage2g_v2_redesign_matches_frozen_builder_and_digest() -> None:
    preregistration, generator, analysis, formal, review_sha, payload = _inputs()
    rebuilt = build_stage2g_v2_redesign_spec(
        preregistration=preregistration,
        generator_spec=generator,
        analysis_spec=analysis,
        formal_metric_protocol=formal,
        failure_review_sha256=review_sha,
    )

    assert payload == rebuilt
    assert canonical_json_sha256(payload) == STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256
    validation = _validate(payload)
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["fresh_support_generated"] is False
    assert validation["development_execution_authorized"] is False
    assert validation["held_out_access_authorized"] is False
    assert validation["model_inference_authorized"] is False


def test_stage2g_v2_redesign_separates_measured_objects_and_rewiring_claims() -> None:
    *_, payload = _inputs()
    measured = payload["measured_objects"]

    assert measured["distance_preservation"]["eligible_decision_rule_id"] == (
        "matched_within_cluster_ordering_margin_v1"
    )
    assert measured["distance_preservation"]["absolute_PS_v1_threshold_classifier"] == (
        "negative_baseline_only"
    )
    assert measured["topology_class_recovery"]["target_representation"] == (
        "present_vertex_graph_geodesic_distance_frame"
    )
    assert measured["edge_rewiring_fidelity"][
        "degree_preserving_rewiring_class_rejection_required"
    ] is False
    assert measured["edge_rewiring_fidelity"][
        "degree_preserving_rewiring_edge_rejection_required"
    ] is True


def test_stage2g_v2_redesign_freezes_identifiable_topology_and_observer_firewall() -> None:
    *_, payload = _inputs()
    topology = payload["measured_objects"]["topology_class_recovery"]

    assert topology["eligible_adapter_id"] == "scale_invariant_metric_decomposition_v1"
    assert topology["identifiability_proof_required_before_support_generation"] is True
    assert topology["allowed_observer_inputs"] == [
        "present_point_pairwise_graph_geodesic_distances",
        "present_point_mask",
    ]
    assert {
        "family_id",
        "latent_graph_edges",
        "observer_graph_edges",
        "expected_topology_class",
    } <= set(topology["forbidden_observer_inputs"])
    assert topology["confirmatory_missing_point_counts"] == [0]


def test_stage2g_v2_redesign_freezes_partial_topology_and_OOD_semantics() -> None:
    *_, payload = _inputs()

    assert payload["missingness_semantics"][
        "topology_at_positive_missing_point_count"
    ] == "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
    assert payload["missingness_semantics"][
        "partial_topology_abstention_counts_as_success"
    ] is False
    assert payload["missingness_semantics"][
        "partial_topology_abstention_counts_as_failure"
    ] is False
    abstention = payload["measured_objects"]["abstention"]
    assert abstention["eligible_candidate_id"] == "observer_feature_split_conformal_v1"
    assert abstention["known_family_id_available_to_decision"] is False
    assert abstention["family_id_router"] == (
        "negative_routing_baseline_not_OOD_evidence"
    )


def test_stage2g_v2_redesign_reserves_fresh_disjoint_roles_without_generation() -> None:
    preregistration, *_, payload = _inputs()
    reservations = payload["fresh_split_reservations"]
    assert set(reservations) == set(V2_SPLIT_ROLES)

    v1_seeds: set[int] = set()
    for split in preregistration["split_contracts"].values():
        for seed_range in split["seed_namespaces"].values():
            v1_seeds.update(range(seed_range["first"], seed_range["last"] + 1))
    v2_seeds: set[int] = set()
    for role in V2_SPLIT_ROLES:
        assert reservations[role]["reservation_only"] is True
        assert reservations[role]["support_generation_authorized"] is False
        assert set(reservations[role]["seed_namespaces"]) == set(SEED_NAMESPACES)
        for seed_range in reservations[role]["seed_namespaces"].values():
            values = set(range(seed_range["first"], seed_range["last"] + 1))
            assert not values.intersection(v2_seeds)
            v2_seeds.update(values)
    assert not v1_seeds.intersection(v2_seeds)


def test_stage2g_v2_redesign_rejects_truth_routing_missingness_and_gate_weakening() -> None:
    *_, payload = _inputs()
    tampered = deepcopy(payload)
    topology = tampered["measured_objects"]["topology_class_recovery"]
    topology["allowed_observer_inputs"].append("observer_graph_edges")
    tampered["measured_objects"]["abstention"][
        "known_family_id_available_to_decision"
    ] = True
    tampered["missingness_semantics"]["silent_complete_case_deletion"] = "allowed"
    tampered["future_candidate_selection_contract"]["gate_weakening"] = "allowed"

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "topology_observer_firewall_mismatch" in validation["errors"]
    assert "abstention_must_be_observer_derived" in validation["errors"]
    assert "missingness_semantics_mismatch" in validation["errors"]
    assert "future_candidate_selection_boundary_mismatch" in validation["errors"]


def test_stage2g_v2_redesign_rejects_seed_overlap_and_result_injection() -> None:
    *_, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["fresh_split_reservations"]["V2_REDESIGN_DEVELOPMENT"][
        "seed_namespaces"
    ]["latent_generation"] = {"first": 61001, "last": 61016, "count": 16}
    tampered["development_results"] = {"selected_threshold": 0.1}

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "stage2g_v2_seed_namespaces_overlap" in validation["errors"]
    assert "stage2g_v2_redesign_contains_result_or_payload_fields" in validation["errors"]


def test_stage2g_v2_redesign_builder_rejects_upstream_or_review_drift() -> None:
    preregistration, generator, analysis, formal, review_sha, _ = _inputs()
    drifted = deepcopy(preregistration)
    drifted["research_question"] = "changed"
    with pytest.raises(ValueError, match="frozen Stage 2G v1 preregistration"):
        build_stage2g_v2_redesign_spec(
            preregistration=drifted,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            failure_review_sha256=review_sha,
        )
    with pytest.raises(ValueError, match="exact committed failure review"):
        build_stage2g_v2_redesign_spec(
            preregistration=preregistration,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            failure_review_sha256="0" * 64,
        )


def test_stage2g_v2_redesign_cli_is_payload_free(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"fresh_support_generated": false' in output
    assert '"development_execution_authorized": false' in output
    assert '"held_out_access_authorized": false' in output
    assert '"model_inference_authorized": false' in output
    assert STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256 in output
