from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.known_geometry_stage2g_v2_analysis_spec import (
    OOD_ALPHA,
    V2_ANALYSIS_SPEC_CANONICAL_SHA256,
    V2_ANALYSIS_SPEC_PATH,
    build_stage2g_v2_analysis_spec,
    edge_fidelity,
    main,
    matched_metric_margin,
    observer_feature_vector,
    split_conformal_quantile,
    topology_adapter_decision,
    validate_stage2g_v2_analysis_spec,
)
from neural_geometry.known_geometry_stage2g_v2_generator import (
    RECOGNITION_FAMILIES,
    V2_GENERATOR_SPEC_PATH,
    generate_v2_sentinel_bundle,
    observer_adapter_input,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_PATH,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _inputs() -> tuple[dict, dict, dict]:
    return (
        load_json_object(REPO_ROOT / STAGE2G_V2_REDESIGN_SPEC_PATH),
        load_json_object(REPO_ROOT / V2_GENERATOR_SPEC_PATH),
        load_json_object(REPO_ROOT / V2_ANALYSIS_SPEC_PATH),
    )


def _validate(payload: dict, *, generator: dict | None = None) -> dict:
    redesign, canonical_generator, _ = _inputs()
    return validate_stage2g_v2_analysis_spec(
        payload,
        redesign_spec=redesign,
        generator_spec=generator or canonical_generator,
    )


def test_v2_analysis_matches_frozen_builder_and_digest() -> None:
    redesign, generator, payload = _inputs()
    rebuilt = build_stage2g_v2_analysis_spec(
        redesign_spec=redesign, generator_spec=generator
    )
    validation = _validate(payload)

    assert payload == rebuilt
    assert canonical_json_sha256(payload) == V2_ANALYSIS_SPEC_CANONICAL_SHA256
    assert validation["valid"] is True
    assert validation["errors"] == []
    assert validation["reserved_support_read"] is False
    assert validation["numeric_parameters_selected"] is False
    assert validation["development_execution_authorized"] is False


@pytest.mark.parametrize("family_id", RECOGNITION_FAMILIES)
def test_clean_metric_decomposition_recovers_identifiable_topology(family_id: str) -> None:
    redesign, _, _ = _inputs()
    bundle = generate_v2_sentinel_bundle(
        redesign,
        family_id=family_id,
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )

    decision = topology_adapter_decision(
        observer_adapter_input(bundle), tolerance_multiplier=0.0
    )

    assert decision["decision"] == "SCORE"
    assert decision["topology_class"] == bundle["audit_target"][
        "expected_topology_class"
    ]
    assert decision["reconstructed_edges"] == bundle["audit_target"][
        "reference_graph_edges"
    ]


def test_partial_topology_abstains_without_silent_deletion() -> None:
    redesign, _, _ = _inputs()
    bundle = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_tree",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=2,
    )

    decision = topology_adapter_decision(
        observer_adapter_input(bundle), tolerance_multiplier=0.0
    )

    assert decision == {
        "decision": "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION",
        "reconstructed_edges": [],
        "topology_class": None,
    }


@pytest.mark.parametrize("family_id", RECOGNITION_FAMILIES)
def test_degree_rewiring_keeps_class_but_fails_edge_fidelity(family_id: str) -> None:
    redesign, _, _ = _inputs()
    identity = generate_v2_sentinel_bundle(
        redesign,
        family_id=family_id,
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    rewired = generate_v2_sentinel_bundle(
        redesign,
        family_id=family_id,
        frame_transform_id="degree_preserving_rewiring",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    identity_decision = topology_adapter_decision(
        observer_adapter_input(identity), tolerance_multiplier=0.0
    )
    rewired_decision = topology_adapter_decision(
        observer_adapter_input(rewired), tolerance_multiplier=0.0
    )
    fidelity = edge_fidelity(
        rewired_decision["reconstructed_edges"],
        rewired["audit_target"]["reference_graph_edges"],
    )

    assert rewired_decision["topology_class"] == identity_decision["topology_class"]
    assert fidelity["edge_f1"] < 1.0


def test_observer_features_are_finite_and_do_not_require_family_truth() -> None:
    redesign, _, payload = _inputs()
    recognition = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_cycle",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    ool = generate_v2_sentinel_bundle(
        redesign,
        family_id="stochastic_grid_out_of_recognition_library",
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )

    recognition_features = observer_feature_vector(
        observer_adapter_input(recognition), topology_tolerance_multiplier=0.0
    )
    ool_features = observer_feature_vector(
        observer_adapter_input(ool), topology_tolerance_multiplier=0.0
    )

    assert list(recognition_features) == payload["OOD_contract"]["feature_ids"]
    assert list(ool_features) == payload["OOD_contract"]["feature_ids"]
    assert recognition_features != ool_features
    assert "family" not in str(recognition_features)


def test_matched_margin_orients_distance_and_error_metrics() -> None:
    assert matched_metric_margin(
        "PS_v1", preserving_values=[0.9, 0.8], control_values=[0.4, 0.5]
    ) == pytest.approx(0.3)
    assert matched_metric_margin(
        "PSE_v1", preserving_values=[0.1, 0.2], control_values=[0.6, 0.5]
    ) == pytest.approx(0.3)
    assert matched_metric_margin(
        "LGD_v1", preserving_values=[0.2, 0.25], control_values=[0.7, 0.6]
    ) == pytest.approx(0.35)
    with pytest.raises(ValueError, match="unsupported"):
        matched_metric_margin(
            "unknown", preserving_values=[1.0], control_values=[0.0]
        )


def test_split_conformal_quantile_uses_frozen_finite_sample_rank() -> None:
    scores = [float(value) for value in range(1, 20)]
    assert split_conformal_quantile(scores, alpha=OOD_ALPHA) == 19.0
    assert split_conformal_quantile([1.0, 2.0, 3.0], alpha=0.5) == 2.0


def test_v2_analysis_freezes_no_threshold_missingness_OOD_and_output_boundaries() -> None:
    _, _, payload = _inputs()

    assert payload["distance_endpoint_contract"][
        "absolute_PS_v1_threshold_classifier"
    ] == "negative_baseline_only"
    assert payload["metric_training_contract"]["global_PS_v1_threshold_fit"] == (
        "forbidden"
    )
    assert payload["topology_endpoint_contract"][
        "degree_preserving_rewiring_class_change_required"
    ] is False
    assert payload["topology_endpoint_contract"][
        "degree_preserving_rewiring_edge_change_required"
    ] is True
    assert payload["missingness_contract"]["positive_missing"] == (
        "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
    )
    assert payload["OOD_contract"]["family_id_available_to_decision"] is False
    assert payload["aggregate_output_contract"]["raw_or_per_case_records"] == (
        "forbidden"
    )


def test_v2_analysis_validator_rejects_selection_truth_pooling_and_execution_tampering() -> None:
    _, _, payload = _inputs()
    tampered = deepcopy(payload)
    tampered["selected_topology_tolerance"] = 0.02
    tampered["development_candidate_contract"]["held_out_feedback"] = "allowed"
    tampered["OOD_contract"]["family_id_available_to_decision"] = True
    tampered["aggregate_output_contract"]["raw_or_per_case_records"] = "allowed"
    tampered["runtime_boundary"]["development_executed"] = True

    validation = _validate(tampered)

    assert validation["valid"] is False
    assert "stage2g_v2_analysis_contains_result_payload_parameter_or_model_fields" in (
        validation["errors"]
    )
    assert "stage2g_v2_analysis_selection_leakage_boundary_mismatch" in validation[
        "errors"
    ]
    assert "stage2g_v2_analysis_OOD_rule_mismatch" in validation["errors"]
    assert "stage2g_v2_analysis_aggregate_output_mismatch" in validation["errors"]
    assert "stage2g_v2_analysis_runtime_boundary_mismatch" in validation["errors"]


def test_v2_analysis_rejects_generator_drift() -> None:
    _, generator, payload = _inputs()
    tampered = deepcopy(generator)
    tampered["runtime_boundary"]["reserved_support_generated"] = True

    validation = _validate(payload, generator=tampered)

    assert validation["valid"] is False
    assert "upstream_or_sentinel_validation_error:ValueError" in validation["errors"]


def test_v2_analysis_cli_validates_without_execution(capsys: pytest.CaptureFixture[str]) -> None:
    main(["--repo-root", str(REPO_ROOT)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert '"reserved_support_read": false' in output
    assert '"numeric_parameters_selected": false' in output
    assert '"development_execution_authorized": false' in output
    assert V2_ANALYSIS_SPEC_CANONICAL_SHA256 in output
