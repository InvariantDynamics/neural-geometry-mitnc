from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.known_geometry_stage2g_v2_generator import (
    OUT_OF_LIBRARY_FAMILY,
    RECOGNITION_FAMILIES,
    V2_GENERATOR_SPEC_CANONICAL_SHA256,
    V2_GENERATOR_SPEC_ID,
    V2_GENERATOR_SPEC_PATH,
    generate_v2_sentinel_bundle,
    observer_adapter_input,
    validate_stage2g_v2_generator_spec,
)
from neural_geometry.known_geometry_stage2g_v2_redesign import (
    STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
    STAGE2G_V2_REDESIGN_SPEC_ID,
    STAGE2G_V2_REDESIGN_SPEC_PATH,
    V2_SPLIT_ROLES,
)


V2_ANALYSIS_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v2_premeasurement_analysis_spec.v1"
)
V2_ANALYSIS_VALIDATION_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_v2_premeasurement_analysis_spec_validation.v1"
)
V2_ANALYSIS_SPEC_ID = "known_geometry_stage2g_v2_premeasurement_analysis_spec_v1"
V2_ANALYSIS_EVIDENCE_CLASS = "PREMEASUREMENT_STAGE2G_V2_ANALYSIS_SPECIFICATION"
V2_ANALYSIS_CLAIM_CLASSIFICATION = (
    "stage2g_v2_analysis_software_not_development_calibration_heldout_model_or_scientific_evidence"
)
V2_ANALYSIS_SPEC_PATH = Path(
    "protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json"
)
V2_ANALYSIS_SPEC_CANONICAL_SHA256 = (
    "d0c103d235d28f68013e221c24e202da83301e13474f3c7355459915a5e5ee70"
)

TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES = (
    0.0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.04,
)
OOD_ALPHA = 0.05
FEATURE_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
    "activation",
    "calibration_result",
    "case_rows",
    "coordinates",
    "development_result",
    "hidden_state",
    "logit",
    "metric_value",
    "model_id",
    "model_key",
    "per_case_result",
    "primary_result",
    "raw_payload",
    "replication_result",
    "selected_LGD_v1_radius",
    "selected_PS_v1_scale",
    "selected_OOD_cutoff",
    "selected_topology_tolerance",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _type7_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("quantile requires nonempty support")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("quantile probability must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    if any(not math.isfinite(value) for value in ordered):
        raise ValueError("quantile support must be finite")
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _observer_parts(observer_input: dict[str, Any]) -> tuple[dict[str, Any], list[int]]:
    if set(observer_input) != {"observer_frame"}:
        raise ValueError("analysis adapter accepts observer_frame only")
    frame = observer_input["observer_frame"]
    if not isinstance(frame, dict):
        raise ValueError("observer_frame must be an object")
    expected_fields = {
        "schema_version",
        "point_count",
        "present_mask",
        "distance_channel",
        "topology_channel",
    }
    if set(frame) != expected_fields:
        raise ValueError("observer frame contains missing or extra fields")
    point_count = frame.get("point_count")
    mask = frame.get("present_mask")
    if type(point_count) is not int or point_count <= 0:
        raise ValueError("invalid observer point count")
    if (
        not isinstance(mask, list)
        or len(mask) != point_count
        or any(type(value) is not bool for value in mask)
    ):
        raise ValueError("invalid observer present mask")
    for channel_id in ("distance_channel", "topology_channel"):
        channel = frame.get(channel_id)
        if not isinstance(channel, list) or len(channel) != point_count:
            raise ValueError(f"invalid {channel_id} shape")
        for row in channel:
            if not isinstance(row, list) or len(row) != point_count:
                raise ValueError(f"invalid {channel_id} row shape")
    return frame, [index for index, present in enumerate(mask) if present]


def reconstruct_metric_edges(
    observer_input: dict[str, Any], *, tolerance_multiplier: float
) -> list[tuple[int, int]]:
    if (
        isinstance(tolerance_multiplier, bool)
        or not isinstance(tolerance_multiplier, int | float)
        or not math.isfinite(float(tolerance_multiplier))
        or tolerance_multiplier < 0.0
    ):
        raise ValueError("topology tolerance multiplier must be finite and nonnegative")
    frame, present = _observer_parts(observer_input)
    channel = frame["topology_channel"]
    positive = [
        float(channel[left][right])
        for position, left in enumerate(present)
        for right in present[position + 1 :]
        if channel[left][right] is not None and float(channel[left][right]) > 0.0
    ]
    if not positive:
        return []
    scale = _type7_quantile(positive, 0.5)
    absolute_tolerance = float(tolerance_multiplier) * scale
    edges: list[tuple[int, int]] = []
    for position, left in enumerate(present):
        for right in present[position + 1 :]:
            raw_direct = channel[left][right]
            if raw_direct is None:
                raise ValueError("present topology pair cannot be missing")
            direct = float(raw_direct)
            if not math.isfinite(direct) or direct <= 0.0:
                continue
            decomposable = False
            for middle in present:
                if middle in {left, right}:
                    continue
                left_middle = channel[left][middle]
                middle_right = channel[middle][right]
                if left_middle is None or middle_right is None:
                    raise ValueError("present topology decomposition pair cannot be missing")
                first = float(left_middle)
                second = float(middle_right)
                if not math.isfinite(first) or not math.isfinite(second):
                    raise ValueError("topology channel must be finite on present points")
                if abs(direct - (first + second)) <= absolute_tolerance:
                    decomposable = True
                    break
            if not decomposable:
                edges.append((left, right))
    return sorted(edges)


def classify_reconstructed_topology(
    edges: Iterable[tuple[int, int]], *, present_vertices: Sequence[int]
) -> str:
    vertices = sorted(set(int(vertex) for vertex in present_vertices))
    edge_set = sorted(
        {
            tuple(sorted((int(left), int(right))))
            for left, right in edges
            if left != right
        }
    )
    if len(vertices) < 3:
        return "unclassified_graph"
    adjacency = {vertex: set() for vertex in vertices}
    for left, right in edge_set:
        if left not in adjacency or right not in adjacency:
            raise ValueError("reconstructed edge references a nonpresent vertex")
        adjacency[left].add(right)
        adjacency[right].add(left)
    seen = {vertices[0]}
    pending = [vertices[0]]
    while pending:
        node = pending.pop()
        for neighbor in adjacency[node] - seen:
            seen.add(neighbor)
            pending.append(neighbor)
    if len(seen) != len(vertices):
        return "disconnected_or_empty_graph"
    degrees = sorted(len(adjacency[vertex]) for vertex in vertices)
    edge_count = len(edge_set)
    if edge_count == len(vertices) and all(degree == 2 for degree in degrees):
        return "cycle_graph"
    if (
        edge_count == len(vertices) - 1
        and degrees.count(1) == 2
        and all(degree in {1, 2} for degree in degrees)
    ):
        return "path_graph"
    if edge_count == len(vertices) - 1 and max(degrees) >= 3:
        return "nonpath_tree"
    return "unclassified_graph"


def topology_adapter_decision(
    observer_input: dict[str, Any], *, tolerance_multiplier: float
) -> dict[str, Any]:
    frame, present = _observer_parts(observer_input)
    if len(present) != int(frame["point_count"]):
        return {
            "decision": "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION",
            "reconstructed_edges": [],
            "topology_class": None,
        }
    edges = reconstruct_metric_edges(
        observer_input, tolerance_multiplier=tolerance_multiplier
    )
    return {
        "decision": "SCORE",
        "reconstructed_edges": [list(edge) for edge in edges],
        "topology_class": classify_reconstructed_topology(
            edges, present_vertices=present
        ),
    }


def edge_fidelity(
    reconstructed_edges: Iterable[tuple[int, int] | list[int]],
    reference_edges: Iterable[tuple[int, int] | list[int]],
) -> dict[str, float]:
    reconstructed = {
        tuple(sorted((int(edge[0]), int(edge[1])))) for edge in reconstructed_edges
    }
    reference = {tuple(sorted((int(edge[0]), int(edge[1])))) for edge in reference_edges}
    true_positive = len(reconstructed.intersection(reference))
    precision = true_positive / len(reconstructed) if reconstructed else float(not reference)
    recall = true_positive / len(reference) if reference else float(not reconstructed)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0.0
        else 0.0
    )
    return {
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
    }


def matched_metric_margin(
    metric_id: str,
    *,
    preserving_values: Sequence[float],
    control_values: Sequence[float],
) -> float:
    if not preserving_values or not control_values:
        raise ValueError("matched margin requires preserving and control values")
    preserving = [float(value) for value in preserving_values]
    controls = [float(value) for value in control_values]
    if any(not math.isfinite(value) for value in [*preserving, *controls]):
        raise ValueError("matched margin inputs must be finite")
    if metric_id == "PS_v1":
        return min(preserving) - max(controls)
    if metric_id in {"PSE_v1", "LGD_v1"}:
        return min(controls) - max(preserving)
    raise ValueError(f"unsupported matched-margin metric: {metric_id!r}")


def split_conformal_quantile(scores: Sequence[float], *, alpha: float) -> float:
    if not scores:
        raise ValueError("split conformal quantile requires scores")
    if not 0.0 < alpha < 1.0:
        raise ValueError("split conformal alpha must be in (0, 1)")
    ordered = sorted(float(score) for score in scores)
    if any(not math.isfinite(score) for score in ordered):
        raise ValueError("split conformal scores must be finite")
    rank = min(len(ordered), math.ceil((len(ordered) + 1) * (1.0 - alpha)))
    return ordered[rank - 1]


def observer_feature_vector(
    observer_input: dict[str, Any], *, topology_tolerance_multiplier: float
) -> dict[str, float]:
    frame, present = _observer_parts(observer_input)
    distance_channel = frame["distance_channel"]
    topology_channel = frame["topology_channel"]
    positive_distances = [
        float(distance_channel[left][right])
        for position, left in enumerate(present)
        for right in present[position + 1 :]
        if distance_channel[left][right] is not None
        and float(distance_channel[left][right]) > 0.0
    ]
    if not positive_distances:
        positive_distances = [0.0]
    distance_scale = max(_type7_quantile(positive_distances, 0.5), 1e-12)
    features = {
        f"distance_q{int(probability * 100):02d}": _type7_quantile(
            positive_distances, probability
        )
        / distance_scale
        for probability in FEATURE_QUANTILES
    }

    topology_positive = [
        float(topology_channel[left][right])
        for position, left in enumerate(present)
        for right in present[position + 1 :]
        if topology_channel[left][right] is not None
        and float(topology_channel[left][right]) > 0.0
    ]
    topology_scale = max(
        _type7_quantile(topology_positive, 0.5) if topology_positive else 0.0,
        1e-12,
    )
    triangle_slacks: list[float] = []
    for left in present:
        for middle in present:
            for right in present:
                if len({left, middle, right}) != 3:
                    continue
                direct = topology_channel[left][right]
                first = topology_channel[left][middle]
                second = topology_channel[middle][right]
                if direct is None or first is None or second is None:
                    continue
                triangle_slacks.append(
                    max(0.0, float(first) + float(second) - float(direct))
                    / topology_scale
                )
    if not triangle_slacks:
        triangle_slacks = [0.0]
    features.update(
        {
            f"triangle_slack_q{int(probability * 100):02d}": _type7_quantile(
                triangle_slacks, probability
            )
            for probability in FEATURE_QUANTILES
        }
    )
    reconstructed = reconstruct_metric_edges(
        observer_input, tolerance_multiplier=topology_tolerance_multiplier
    )
    degrees = {vertex: 0 for vertex in present}
    for left, right in reconstructed:
        degrees[left] += 1
        degrees[right] += 1
    possible_edges = len(present) * (len(present) - 1) / 2.0
    features["graph_edge_density"] = (
        len(reconstructed) / possible_edges if possible_edges > 0.0 else 0.0
    )
    features["graph_max_degree_fraction"] = (
        max(degrees.values(), default=0) / max(len(present) - 1, 1)
    )
    features["present_fraction"] = len(present) / int(frame["point_count"])
    if any(not math.isfinite(value) for value in features.values()):
        raise ValueError("observer feature vector must be finite")
    return features


def _validate_upstream(
    *, redesign_spec: dict[str, Any], generator_spec: dict[str, Any]
) -> None:
    if redesign_spec.get("redesign_spec_id") != STAGE2G_V2_REDESIGN_SPEC_ID:
        raise ValueError("unexpected Stage 2G v2 redesign ID")
    if canonical_json_sha256(redesign_spec) != (
        STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v2 analysis requires the frozen redesign")
    validation = validate_stage2g_v2_generator_spec(
        generator_spec, redesign_spec=redesign_spec
    )
    if validation["valid"] is not True:
        raise ValueError("Stage 2G v2 generator contract does not validate")
    if generator_spec.get("generator_spec_id") != V2_GENERATOR_SPEC_ID or (
        canonical_json_sha256(generator_spec) != V2_GENERATOR_SPEC_CANONICAL_SHA256
    ):
        raise ValueError("Stage 2G v2 analysis requires the frozen generator")


def _sentinel_analysis_validation(
    *, redesign_spec: dict[str, Any]
) -> dict[str, Any]:
    clean_classification_failures = 0
    partial_abstention_failures = 0
    degree_rewire_class_failures = 0
    degree_rewire_edge_failures = 0
    feature_failures = 0
    for family_id in RECOGNITION_FAMILIES:
        clean = generate_v2_sentinel_bundle(
            redesign_spec,
            family_id=family_id,
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=0,
        )
        clean_observer = observer_adapter_input(clean)
        clean_result = topology_adapter_decision(
            clean_observer, tolerance_multiplier=0.0
        )
        if clean_result["topology_class"] != clean["audit_target"][
            "expected_topology_class"
        ]:
            clean_classification_failures += 1
        features = observer_feature_vector(
            clean_observer, topology_tolerance_multiplier=0.0
        )
        if len(features) != 13 or any(not math.isfinite(value) for value in features.values()):
            feature_failures += 1

        partial = generate_v2_sentinel_bundle(
            redesign_spec,
            family_id=family_id,
            frame_transform_id="identity",
            noise_amplitude=0.0,
            missing_point_count=2,
        )
        if topology_adapter_decision(
            observer_adapter_input(partial), tolerance_multiplier=0.0
        )["decision"] != "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION":
            partial_abstention_failures += 1

        rewired = generate_v2_sentinel_bundle(
            redesign_spec,
            family_id=family_id,
            frame_transform_id="degree_preserving_rewiring",
            noise_amplitude=0.0,
            missing_point_count=0,
        )
        rewired_result = topology_adapter_decision(
            observer_adapter_input(rewired), tolerance_multiplier=0.0
        )
        if rewired_result["topology_class"] != clean_result["topology_class"]:
            degree_rewire_class_failures += 1
        fidelity = edge_fidelity(
            rewired_result["reconstructed_edges"],
            rewired["audit_target"]["reference_graph_edges"],
        )
        if fidelity["edge_f1"] >= 1.0:
            degree_rewire_edge_failures += 1

    ool = generate_v2_sentinel_bundle(
        redesign_spec,
        family_id=OUT_OF_LIBRARY_FAMILY,
        frame_transform_id="identity",
        noise_amplitude=0.0,
        missing_point_count=0,
    )
    ool_features = observer_feature_vector(
        observer_adapter_input(ool), topology_tolerance_multiplier=0.0
    )
    if len(ool_features) != 13:
        feature_failures += 1
    return {
        "clean_topology_class_check_count": len(RECOGNITION_FAMILIES),
        "clean_topology_class_failure_count": clean_classification_failures,
        "partial_topology_abstention_check_count": len(RECOGNITION_FAMILIES),
        "partial_topology_abstention_failure_count": partial_abstention_failures,
        "degree_rewire_class_check_count": len(RECOGNITION_FAMILIES),
        "degree_rewire_class_failure_count": degree_rewire_class_failures,
        "degree_rewire_edge_check_count": len(RECOGNITION_FAMILIES),
        "degree_rewire_edge_failure_count": degree_rewire_edge_failures,
        "observer_feature_check_count": len(RECOGNITION_FAMILIES) + 1,
        "observer_feature_failure_count": feature_failures,
        "reserved_support_read": False,
        "metric_values_read": False,
        "raw_or_per_case_payloads_persisted": False,
    }


def build_stage2g_v2_analysis_spec(
    *, redesign_spec: dict[str, Any], generator_spec: dict[str, Any]
) -> dict[str, Any]:
    _validate_upstream(redesign_spec=redesign_spec, generator_spec=generator_spec)
    sentinel = _sentinel_analysis_validation(redesign_spec=redesign_spec)
    return {
        "schema_version": V2_ANALYSIS_SCHEMA_VERSION,
        "analysis_spec_id": V2_ANALYSIS_SPEC_ID,
        "evidence_class": V2_ANALYSIS_EVIDENCE_CLASS,
        "claim_classification": V2_ANALYSIS_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "redesign": {
                "redesign_spec_id": STAGE2G_V2_REDESIGN_SPEC_ID,
                "canonical_sha256": STAGE2G_V2_REDESIGN_SPEC_CANONICAL_SHA256,
            },
            "generator": {
                "generator_spec_id": V2_GENERATOR_SPEC_ID,
                "canonical_sha256": V2_GENERATOR_SPEC_CANONICAL_SHA256,
            },
        },
        "analysis_population": {
            "role_order": list(V2_SPLIT_ROLES),
            "candidate_selection_role": "V2_REDESIGN_DEVELOPMENT",
            "numeric_fit_role": "METRIC_TRAINING",
            "conformal_calibration_role": "CALIBRATION",
            "held_out_roles": ["PRIMARY_EVALUATION", "REPLICATION"],
            "role_reuse": "forbidden",
            "cross_role_pooling": "forbidden",
            "matched_cluster_keys": [
                "latent_cluster_id",
                "family_id",
                "observation_noise_amplitude",
                "missing_point_count",
            ],
            "family_id_is_stratification_metadata_not_observer_input": True,
        },
        "development_candidate_contract": {
            "support_role": "V2_REDESIGN_DEVELOPMENT",
            "topology_adapter_id": "scale_invariant_metric_decomposition_v1",
            "topology_tolerance_multiplier_candidates": list(
                TOPOLOGY_TOLERANCE_MULTIPLIER_CANDIDATES
            ),
            "tolerance_normalizer": "median_positive_present_topology_distance",
            "candidate_grid_rationale": "bounded_pair_noise_and_unit_edge_nonedge_identifiability_margin",
            "objective_order": [
                "maximize_minimum_matched_distance_ordering_margin",
                "maximize_minimum_zero_missing_topology_class_accuracy",
                "maximize_minimum_zero_missing_edge_fidelity",
                "maximize_declared_grid_OOD_coverage_at_frozen_error_control",
                "choose_lowest_topology_tolerance_multiplier",
            ],
            "all_gate_conditions_required": True,
            "no_passing_candidate": "stop_and_preserve_failure",
            "v1_metric_or_parameter_feedback": "forbidden",
            "held_out_feedback": "forbidden",
            "numeric_candidate_selected_in_this_spec": False,
        },
        "metric_training_contract": {
            "support_role": "METRIC_TRAINING",
            "PS_v1_scale_estimator": "formal_calibration_scale_v1_least_squares_through_origin",
            "LGD_v1_radius_estimator": "type_7_quantile_of_positive_identity_reference_distances",
            "LGD_v1_radius_quantile_probability": 0.25,
            "OOD_feature_normalization": "featurewise_median_and_positive_MAD_with_fail_closed_zero_scale",
            "global_PS_v1_threshold_fit": "forbidden",
            "post_fit_refit": "forbidden",
            "numeric_values_present_in_this_spec": False,
        },
        "calibration_contract": {
            "support_role": "CALIBRATION",
            "distance_gate": "all_matched_ordering_margins_strictly_positive_in_every_declared_stratum",
            "topology_gate": "exact_class_and_edge_fidelity_requirements_at_zero_missing_only",
            "OOD_method": "observer_feature_split_conformal_v1",
            "OOD_nonconformity": "minimum_robust_normalized_distance_to_metric_training_recognition_support",
            "OOD_alpha": OOD_ALPHA,
            "OOD_quantile_rule": "ceil_n_plus_1_times_one_minus_alpha_capped_at_n",
            "family_id_router": "negative_baseline_without_OOD_gate_authority",
            "all_gate_conditions_required": True,
            "retry_or_refit": "forbidden",
        },
        "distance_endpoint_contract": {
            "metric_ids": ["PS_v1", "PSE_v1", "LGD_v1"],
            "decision_rule_id": "matched_within_cluster_ordering_margin_v1",
            "PS_v1_margin": "minimum_preserving_minus_maximum_control",
            "PSE_v1_margin": "minimum_control_minus_maximum_preserving",
            "LGD_v1_margin": "minimum_control_minus_maximum_preserving",
            "required_margin": "strictly_greater_than_zero",
            "absolute_PS_v1_threshold_classifier": "negative_baseline_only",
            "preserving_frame_ids": [
                "identity",
                "coordinate_permutation",
                "seeded_gaussian_random_projection",
            ],
            "control_frame_ids": [
                "edge_rewiring",
                "degree_preserving_rewiring",
                "collapse_to_point",
                "seeded_distance_permutation",
            ],
        },
        "topology_endpoint_contract": {
            "adapter_input": "observer_frame_topology_channel_and_present_mask_only",
            "adapter_rule": "scale_normalized_metric_decomposition",
            "required_classes": ["path_graph", "cycle_graph", "nonpath_tree"],
            "confirmatory_missing_point_counts": [0],
            "topology_class_accuracy_required": 1.0,
            "preserving_edge_fidelity_required": 1.0,
            "rewiring_edge_fidelity_required": "strictly_less_than_one_against_reference_graph",
            "degree_preserving_rewiring_class_change_required": False,
            "degree_preserving_rewiring_edge_change_required": True,
            "audit_edges_used_after_reconstruction_for_scoring_only": True,
            "v1_absolute_threshold_graph": "negative_baseline_only",
        },
        "missingness_contract": {
            "zero_missing": "score_topology_class_and_edge_fidelity",
            "positive_missing": "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION",
            "positive_missing_counts": [2, 4],
            "partial_abstention_counts_as_success": False,
            "partial_abstention_counts_as_failure": False,
            "distance_and_local_geometry_remain_scored": True,
            "silent_complete_case_deletion": "forbidden",
        },
        "OOD_contract": {
            "method_id": "observer_feature_split_conformal_v1",
            "feature_ids": [
                *[
                    f"distance_q{int(probability * 100):02d}"
                    for probability in FEATURE_QUANTILES
                ],
                *[
                    f"triangle_slack_q{int(probability * 100):02d}"
                    for probability in FEATURE_QUANTILES
                ],
                "graph_edge_density",
                "graph_max_degree_fraction",
                "present_fraction",
            ],
            "features_are_observer_computable": True,
            "family_id_available_to_decision": False,
            "fit_role": "METRIC_TRAINING",
            "calibration_role": "CALIBRATION",
            "claim_scope": "declared_grid_out_of_library_only",
            "broader_open_set_claim": "forbidden",
        },
        "aggregate_output_contract": {
            "required_strata": [
                "family_id",
                "frame_transform_id",
                "observation_noise_amplitude",
                "missing_point_count",
            ],
            "required_endpoints": [
                "minimum_matched_PS_v1_margin",
                "minimum_matched_PSE_v1_margin",
                "minimum_matched_LGD_v1_margin",
                "topology_class_accuracy_zero_missing",
                "edge_fidelity_zero_missing",
                "partial_topology_abstention_rate",
                "observer_OOD_coverage",
                "observer_OOD_error_rate",
            ],
            "family_by_frame_by_cell_required": True,
            "raw_or_per_case_records": "forbidden",
            "aggregate_counts_extrema_and_rates_only": True,
            "failure_package_uses_same_schema": True,
            "primary_and_replication_documents": "separate",
            "research_recomputation_in_UI": "forbidden",
        },
        "failure_policy": {
            "no_pooling_across_roles": True,
            "failed_role_retry": "forbidden",
            "failed_outputs_preserved": True,
            "outside_git_artifact_packages": True,
            "gate_weakening_after_failure": "forbidden",
            "primary_requires_passing_metric_training_and_calibration_locks": True,
            "replication_requires_independent_passing_primary": True,
        },
        "sentinel_software_validation": sentinel,
        "runtime_boundary": {
            "contract_only": True,
            "reserved_support_generated": False,
            "reserved_support_read": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "development_executed": False,
            "calibration_executed": False,
            "primary_executed": False,
            "replication_executed": False,
            "model_inference_used": False,
            "execution_authorized": False,
        },
        "next_gate": {
            "next_authorized_artifact": "payload_free_stage2g_v2_development_execution_plan_and_guarded_runner",
            "development_execution_requires_separate_explicit_authorization": True,
            "held_out_access_remains_blocked": True,
            "model_inference_remains_blocked": True,
        },
        "limitations": [
            "premeasurement software contract only; no reserved support or metric value was read",
            "sentinel checks establish deterministic algorithm semantics but not topology or OOD validity",
            "passing validation authorizes no development held-out replication or model execution",
        ],
    }


def validate_stage2g_v2_analysis_spec(
    payload: dict[str, Any],
    *,
    redesign_spec: dict[str, Any],
    generator_spec: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    try:
        expected = build_stage2g_v2_analysis_spec(
            redesign_spec=redesign_spec, generator_spec=generator_spec
        )
    except (KeyError, TypeError, ValueError) as error:
        expected = None
        errors.append(f"upstream_or_sentinel_validation_error:{type(error).__name__}")
    if payload.get("schema_version") != V2_ANALYSIS_SCHEMA_VERSION:
        errors.append("invalid_stage2g_v2_analysis_schema_version")
    if payload.get("analysis_spec_id") != V2_ANALYSIS_SPEC_ID:
        errors.append("invalid_stage2g_v2_analysis_spec_id")
    if payload.get("evidence_class") != V2_ANALYSIS_EVIDENCE_CLASS:
        errors.append("invalid_stage2g_v2_analysis_evidence_class")
    if payload.get("claim_classification") != V2_ANALYSIS_CLAIM_CLASSIFICATION:
        errors.append("invalid_stage2g_v2_analysis_claim_classification")
    if payload.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("stage2g_v2_analysis_contains_result_payload_parameter_or_model_fields")
    try:
        development = payload["development_candidate_contract"]
        if development.get("support_role") != "V2_REDESIGN_DEVELOPMENT" or (
            development.get("numeric_candidate_selected_in_this_spec") is not False
        ):
            errors.append("stage2g_v2_analysis_development_boundary_mismatch")
        if development.get("v1_metric_or_parameter_feedback") != "forbidden" or (
            development.get("held_out_feedback") != "forbidden"
        ):
            errors.append("stage2g_v2_analysis_selection_leakage_boundary_mismatch")
        distance = payload["distance_endpoint_contract"]
        if distance.get("decision_rule_id") != "matched_within_cluster_ordering_margin_v1" or (
            distance.get("absolute_PS_v1_threshold_classifier")
            != "negative_baseline_only"
        ):
            errors.append("stage2g_v2_analysis_distance_rule_mismatch")
        topology = payload["topology_endpoint_contract"]
        if (
            topology.get("confirmatory_missing_point_counts") != [0]
            or topology.get("degree_preserving_rewiring_class_change_required") is not False
            or topology.get("degree_preserving_rewiring_edge_change_required") is not True
            or topology.get("audit_edges_used_after_reconstruction_for_scoring_only")
            is not True
        ):
            errors.append("stage2g_v2_analysis_topology_rule_mismatch")
        missingness = payload["missingness_contract"]
        if (
            missingness.get("positive_missing")
            != "ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION"
            or missingness.get("silent_complete_case_deletion") != "forbidden"
            or missingness.get("partial_abstention_counts_as_success") is not False
            or missingness.get("partial_abstention_counts_as_failure") is not False
        ):
            errors.append("stage2g_v2_analysis_missingness_rule_mismatch")
        ood = payload["OOD_contract"]
        if (
            ood.get("method_id") != "observer_feature_split_conformal_v1"
            or ood.get("features_are_observer_computable") is not True
            or ood.get("family_id_available_to_decision") is not False
            or ood.get("broader_open_set_claim") != "forbidden"
        ):
            errors.append("stage2g_v2_analysis_OOD_rule_mismatch")
        output = payload["aggregate_output_contract"]
        if (
            output.get("family_by_frame_by_cell_required") is not True
            or output.get("raw_or_per_case_records") != "forbidden"
            or output.get("primary_and_replication_documents") != "separate"
        ):
            errors.append("stage2g_v2_analysis_aggregate_output_mismatch")
        sentinel = payload["sentinel_software_validation"]
        if any(
            sentinel.get(field) != 0
            for field in (
                "clean_topology_class_failure_count",
                "partial_topology_abstention_failure_count",
                "degree_rewire_class_failure_count",
                "degree_rewire_edge_failure_count",
                "observer_feature_failure_count",
            )
        ) or any(
            sentinel.get(field) is not False
            for field in (
                "reserved_support_read",
                "metric_values_read",
                "raw_or_per_case_payloads_persisted",
            )
        ):
            errors.append("stage2g_v2_analysis_sentinel_validation_failed")
        boundary = payload["runtime_boundary"]
        if boundary.get("contract_only") is not True or any(
            boundary.get(field) is not False
            for field in (
                "reserved_support_generated",
                "reserved_support_read",
                "metric_values_read",
                "numeric_parameters_selected",
                "development_executed",
                "calibration_executed",
                "primary_executed",
                "replication_executed",
                "model_inference_used",
                "execution_authorized",
            )
        ):
            errors.append("stage2g_v2_analysis_runtime_boundary_mismatch")
    except (KeyError, TypeError):
        errors.append("invalid_stage2g_v2_analysis_contract_shape")

    actual_sha256 = canonical_json_sha256(payload)
    expected_sha256 = canonical_json_sha256(expected) if expected is not None else None
    if expected is not None and payload != expected:
        errors.append("stage2g_v2_analysis_does_not_match_frozen_builder")
    if expected_sha256 != V2_ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("frozen_stage2g_v2_analysis_builder_sha256_mismatch")
    if actual_sha256 != V2_ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_v2_analysis_canonical_sha256_mismatch")
    return {
        "schema_version": V2_ANALYSIS_VALIDATION_SCHEMA_VERSION,
        "evidence_class": V2_ANALYSIS_EVIDENCE_CLASS,
        "claim_classification": V2_ANALYSIS_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "analysis_spec_id": payload.get("analysis_spec_id"),
        "expected_analysis_spec_sha256": V2_ANALYSIS_SPEC_CANONICAL_SHA256,
        "builder_analysis_spec_sha256": expected_sha256,
        "actual_analysis_spec_sha256": actual_sha256,
        "reserved_support_generated": False,
        "reserved_support_read": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "development_execution_authorized": False,
        "held_out_access_authorized": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_authorized_artifact": "payload_free_stage2g_v2_development_execution_plan_and_guarded_runner",
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Stage 2G v2 premeasurement analysis spec."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--analysis-spec", type=Path, default=V2_ANALYSIS_SPEC_PATH)
    parser.add_argument("--generator-spec", type=Path, default=V2_GENERATOR_SPEC_PATH)
    parser.add_argument("--redesign-spec", type=Path, default=STAGE2G_V2_REDESIGN_SPEC_PATH)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        payload = load_json_object(_resolve(repo_root, args.analysis_spec))
        generator_spec = load_json_object(_resolve(repo_root, args.generator_spec))
        redesign_spec = load_json_object(_resolve(repo_root, args.redesign_spec))
        validation = validate_stage2g_v2_analysis_spec(
            payload,
            redesign_spec=redesign_spec,
            generator_spec=generator_spec,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        validation = {
            "schema_version": V2_ANALYSIS_VALIDATION_SCHEMA_VERSION,
            "evidence_class": V2_ANALYSIS_EVIDENCE_CLASS,
            "claim_classification": V2_ANALYSIS_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_v2_analysis_input_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "reserved_support_read": False,
            "metric_values_read": False,
            "numeric_parameters_selected": False,
            "development_execution_authorized": False,
            "held_out_access_authorized": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(validation)


if __name__ == "__main__":
    main()
