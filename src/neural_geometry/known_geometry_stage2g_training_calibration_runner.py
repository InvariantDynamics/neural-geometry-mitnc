from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.formal_metrics import (
    formal_calibration_scale,
    formal_local_geodesic_distortion,
    formal_projection_shadow,
    validate_formal_metric_protocol,
)
from neural_geometry.known_geometry_stage2g_analysis_spec import (
    ANALYSIS_SPEC_CANONICAL_SHA256,
    ANALYSIS_SPEC_ID,
    ANALYSIS_SPEC_PATH,
    validate_stage2g_analysis_spec,
)
from neural_geometry.known_geometry_stage2g_generator import (
    ALL_FRAME_TRANSFORMS,
    GENERATOR_SPEC_CANONICAL_SHA256,
    GENERATOR_SPEC_ID,
    GENERATOR_SPEC_PATH,
    OUT_OF_LIBRARY_FAMILY,
    REQUIRED_FAMILIES,
    generate_reserved_bundle,
    reserved_observer_adapter_input,
    validate_stage2g_generator_spec,
)
from neural_geometry.known_geometry_stage2g_preregistration import (
    FORMAL_METRIC_PROTOCOL_PATH,
    STAGE2G_SPEC_CANONICAL_SHA256,
    STAGE2G_SPEC_ID,
    STAGE2G_SPEC_PATH,
)


RUNNER_PREFLIGHT_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_training_calibration_runner_preflight.v1"
)
METRIC_TRAINING_LOCK_SCHEMA_VERSION = (
    "sno.known_geometry_stage2g_metric_training_lock.v1"
)
CALIBRATION_LOCK_SCHEMA_VERSION = "sno.known_geometry_stage2g_calibration_lock.v1"
LOCK_VALIDATION_SCHEMA_VERSION = "sno.known_geometry_stage2g_lock_validation.v1"
PACKAGE_MANIFEST_SCHEMA_VERSION = "sno.known_geometry_stage2g_lock_package_manifest.v1"
PACKAGE_VALIDATION_SCHEMA_VERSION = "sno.known_geometry_stage2g_lock_package_validation.v1"
RUNNER_IMPLEMENTATION_ID = "known_geometry_stage2g_training_calibration_runner_v1"
RUNNER_EVIDENCE_CLASS = "STAGE2G_TRAINING_CALIBRATION_RUNNER_SOFTWARE_PREFLIGHT"
RUNNER_CLAIM_CLASSIFICATION = (
    "runner_preflight_not_metric_training_calibration_heldout_model_or_scientific_evidence"
)
METRIC_TRAINING_LOCK_FILENAME = "metric_training_lock.json"
CALIBRATION_LOCK_FILENAME = "calibration_lock.json"
MANIFEST_FILENAME = "report_package_manifest.json"
METRIC_TRAINING_PACKAGE_FILES = {
    METRIC_TRAINING_LOCK_FILENAME,
    MANIFEST_FILENAME,
}
CALIBRATION_PACKAGE_FILES = {CALIBRATION_LOCK_FILENAME, MANIFEST_FILENAME}
METRIC_TRAINING_AUTHORIZATION_FLAG = (
    "--authorize-stage2g-metric-training-execution"
)
CALIBRATION_AUTHORIZATION_FLAG = "--authorize-stage2g-calibration-execution"
NUMERIC_ROUND_DIGITS = 12
TOPOLOGY_QUANTILE_PROBABILITIES = tuple(index / 20.0 for index in range(1, 20))
PRESERVING_FRAME_IDS = (
    "identity",
    "coordinate_permutation",
    "seeded_gaussian_random_projection",
)
DESTRUCTIVE_FRAME_IDS = (
    "edge_rewiring",
    "degree_preserving_rewiring",
    "collapse_to_point",
)
TOPOLOGY_SELECTION_FRAME_IDS = PRESERVING_FRAME_IDS

RUNNER_CONFIGURATION: dict[str, Any] = {
    "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
    "metric_training_split_role": "METRIC_TRAINING",
    "calibration_split_role": "CALIBRATION",
    "cluster_count_per_family": 16,
    "nuisance_cell_count": 12,
    "metric_training_eligible_frame_ids": ["identity"],
    "metric_training_case_count": 576,
    "calibration_case_count": 5184,
    "calibration_metric_case_count": 4032,
    "calibration_out_of_library_case_count": 1152,
    "topology_selection_case_count": 1728,
    "topology_candidate_quantile_probabilities": list(
        TOPOLOGY_QUANTILE_PROBABILITIES
    ),
    "numeric_round_digits": NUMERIC_ROUND_DIGITS,
    "primary_or_replication_access": "forbidden",
    "model_inference": "forbidden",
}

PROHIBITED_LOCK_FIELDS = {
    "activation",
    "case_records",
    "coordinates",
    "expected_distances",
    "hidden_state",
    "logit",
    "metric_records",
    "model_key",
    "observed_distances",
    "primary_result",
    "raw_payload",
    "replication_result",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list):
        for child in value:
            yield from _iter_field_names(child)


def _finite_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field} must be finite")
    return numeric


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _type7_quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        raise ValueError("type-7 quantile requires nonempty support")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("type-7 quantile probability must lie in [0, 1]")
    ordered = sorted(_finite_number(value, field="quantile_value") for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return ordered[lower] + weight * (ordered[upper] - ordered[lower])


def _nuisance_cells(preregistration: dict[str, Any]) -> list[dict[str, Any]]:
    cells: list[dict[str, Any]] = []
    for noise in preregistration["nuisance_contract"]["observation_noise_amplitudes"]:
        for missing in preregistration["nuisance_contract"]["missing_point_counts"]:
            cells.append(
                {
                    "cell_id": f"noise_{str(noise).replace('.', '_')}_missing_{missing}",
                    "observation_noise_amplitude": float(noise),
                    "missing_point_count": int(missing),
                }
            )
    if len(cells) != 12:
        raise ValueError("Stage 2G nuisance grid must contain exactly 12 cells")
    return cells


def _expected_decision(
    *, family_id: str, frame_transform_id: str, no_geometry_control: bool
) -> str:
    if family_id == OUT_OF_LIBRARY_FAMILY:
        return "ABSTAIN"
    if no_geometry_control or frame_transform_id in DESTRUCTIVE_FRAME_IDS:
        return "REJECT"
    if frame_transform_id in PRESERVING_FRAME_IDS:
        return "PRESERVE"
    raise ValueError(f"unsupported Stage 2G decision condition: {frame_transform_id}")


def _case_vectors(bundle: dict[str, Any]) -> tuple[list[float], list[float]]:
    expected_matrix = bundle["latent_truth"].get("expected_distances")
    observed_frame = reserved_observer_adapter_input(
        bundle, authorize_reserved_generation=True
    )["observed_frame"]
    observed_matrix = observed_frame.get("observer_distances")
    present_mask = observed_frame.get("present_mask")
    if (
        not isinstance(expected_matrix, list)
        or not isinstance(observed_matrix, list)
        or not isinstance(present_mask, list)
        or len(expected_matrix) != len(observed_matrix)
        or len(expected_matrix) != len(present_mask)
    ):
        raise ValueError("reserved Stage 2G bundle has invalid scoring matrices")
    expected: list[float] = []
    observed: list[float] = []
    for left in range(len(present_mask)):
        for right in range(left + 1, len(present_mask)):
            if present_mask[left] is not True or present_mask[right] is not True:
                continue
            intrinsic = _finite_number(
                expected_matrix[left][right], field="expected_distance"
            )
            frame_value = _finite_number(
                observed_matrix[left][right], field="observed_distance"
            )
            if intrinsic < 0.0 or frame_value < 0.0:
                raise ValueError("Stage 2G distances must be nonnegative")
            expected.append(intrinsic)
            observed.append(frame_value)
    if not expected:
        raise ValueError("Stage 2G case contains no observed pair support")
    return expected, observed


def _case_metadata(
    bundle: dict[str, Any], *, cell: dict[str, Any], expected_decision: str
) -> dict[str, Any]:
    identity = {
        "split_role": bundle["split_role"],
        "cluster_index": bundle["cluster_index"],
        "family_id": bundle["family_id"],
        "frame_transform_id": bundle["frame_transform_id"],
        "control_id": bundle["control_id"],
        "cell_id": cell["cell_id"],
        "seeds": bundle["seeds"],
        "expected_decision": expected_decision,
        "expected_topology": bundle["latent_truth"]["expected_topology"],
        "intrinsic_distance_digest": bundle["latent_truth"][
            "intrinsic_distance_digest"
        ],
        "observer_frame_sha256": canonical_json_sha256(bundle["observed_frame"]),
    }
    digest = canonical_json_sha256(identity)
    return {
        **identity,
        "support_case_id": f"stage2g_case_{digest[:20]}",
        "support_case_canonical_sha256": digest,
    }


def _threshold_graph_classification(
    observed_frame: dict[str, Any], *, threshold: float
) -> tuple[str, float]:
    threshold_value = _finite_number(threshold, field="topology_threshold")
    if threshold_value <= 0.0:
        raise ValueError("topology threshold must be positive")
    matrix = observed_frame["observer_distances"]
    mask = observed_frame["present_mask"]
    active = [index for index, present in enumerate(mask) if present is True]
    if len(active) < 3:
        return "unclassified", 0.0
    adjacency = {index: set() for index in active}
    for offset, left in enumerate(active):
        for right in active[offset + 1 :]:
            distance = _finite_number(matrix[left][right], field="topology_distance")
            if 0.0 < distance <= threshold_value:
                adjacency[left].add(right)
                adjacency[right].add(left)
    edge_count = sum(len(neighbors) for neighbors in adjacency.values()) // 2
    seen = {active[0]}
    pending = [active[0]]
    while pending:
        node = pending.pop()
        for neighbor in adjacency[node] - seen:
            seen.add(neighbor)
            pending.append(neighbor)
    density = edge_count / (len(active) * (len(active) - 1) / 2.0)
    if len(seen) != len(active):
        return "unclassified", density
    degrees = sorted(len(adjacency[index]) for index in active)
    if edge_count == len(active) and all(degree == 2 for degree in degrees):
        return "cycle_graph", density
    if edge_count == len(active) - 1:
        if degrees.count(1) == 2 and all(degree in {1, 2} for degree in degrees):
            return "path_graph", density
        return "tree_graph", density
    return "unclassified", density


def _balanced_accuracy(records: Sequence[dict[str, Any]], threshold: float) -> float:
    recalls: list[float] = []
    for decision in ("PRESERVE", "REJECT"):
        rows = [record for record in records if record["expected_decision"] == decision]
        if not rows:
            raise ValueError("balanced accuracy requires both decision classes")
        correct = sum(
            (
                "PRESERVE"
                if float(record["PS_v1"]) >= threshold
                else "REJECT"
            )
            == decision
            for record in rows
        )
        recalls.append(correct / len(rows))
    return sum(recalls) / len(recalls)


def select_ps_threshold(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("PS_v1 threshold selection requires calibration records")
    observed_values = sorted(
        {_finite_number(record["PS_v1"], field="PS_v1") for record in records}
    )
    if any(value < 0.0 or value > 1.0 for value in observed_values):
        raise ValueError("PS_v1 threshold support must lie in [0, 1]")
    midpoints = {
        left + (right - left) / 2.0
        for left, right in zip(observed_values, observed_values[1:])
    }
    candidates = sorted({0.0, 1.0, *observed_values, *midpoints})
    family_ids = sorted({str(record["family_id"]) for record in records})
    best: tuple[tuple[float, float, float, float], float, dict[str, float]] | None = None
    for candidate in candidates:
        family_scores = {
            family_id: _balanced_accuracy(
                [record for record in records if record["family_id"] == family_id],
                candidate,
            )
            for family_id in family_ids
        }
        global_score = _balanced_accuracy(records, candidate)
        preserve_values = [
            float(record["PS_v1"])
            for record in records
            if record["expected_decision"] == "PRESERVE"
        ]
        reject_values = [
            float(record["PS_v1"])
            for record in records
            if record["expected_decision"] == "REJECT"
        ]
        margin = min(min(preserve_values) - candidate, candidate - max(reject_values))
        objective = (min(family_scores.values()), global_score, margin, -candidate)
        if best is None or objective > best[0]:
            best = (objective, candidate, family_scores)
    assert best is not None
    return {
        "candidate": round(best[1], NUMERIC_ROUND_DIGITS),
        "minimum_family_balanced_accuracy": round(best[0][0], NUMERIC_ROUND_DIGITS),
        "global_balanced_accuracy": round(best[0][1], NUMERIC_ROUND_DIGITS),
        "minimum_two_sided_class_margin": round(best[0][2], NUMERIC_ROUND_DIGITS),
        "family_balanced_accuracy": {
            key: round(value, NUMERIC_ROUND_DIGITS)
            for key, value in best[2].items()
        },
    }


def select_topology_parameter(
    records: Sequence[dict[str, Any]], candidates: Sequence[float]
) -> dict[str, Any]:
    if not records or not candidates:
        raise ValueError("topology selection requires records and candidates")
    family_ids = list(REQUIRED_FAMILIES)
    best: tuple[tuple[float, float, float, float], float, dict[str, float]] | None = None
    for candidate in candidates:
        class_scores: dict[str, float] = {}
        densities: list[float] = []
        for family_id in family_ids:
            rows = [record for record in records if record["family_id"] == family_id]
            if not rows:
                raise ValueError("topology selection lacks a required family")
            correct = 0
            for record in rows:
                classification, density = _threshold_graph_classification(
                    record["observed_frame"], threshold=float(candidate)
                )
                densities.append(density)
                correct += classification == record["expected_topology"]
            class_scores[family_id] = correct / len(rows)
        macro = sum(class_scores.values()) / len(class_scores)
        mean_density = sum(densities) / len(densities)
        objective = (min(class_scores.values()), macro, -mean_density, -float(candidate))
        if best is None or objective > best[0]:
            best = (objective, float(candidate), class_scores)
    assert best is not None
    return {
        "candidate": round(best[1], NUMERIC_ROUND_DIGITS),
        "minimum_topology_class_accuracy": round(best[0][0], NUMERIC_ROUND_DIGITS),
        "macro_topology_class_accuracy": round(best[0][1], NUMERIC_ROUND_DIGITS),
        "mean_edge_density": round(-best[0][2], NUMERIC_ROUND_DIGITS),
        "family_topology_accuracy": {
            key: round(value, NUMERIC_ROUND_DIGITS)
            for key, value in best[2].items()
        },
    }


def build_runner_preflight(
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    generator_validation = validate_stage2g_generator_spec(
        generator_spec, preregistration=preregistration
    )
    if not generator_validation["valid"]:
        errors.extend(f"generator:{error}" for error in generator_validation["errors"])
    analysis_validation = validate_stage2g_analysis_spec(
        analysis_spec,
        preregistration=preregistration,
        generator_spec=generator_spec,
    )
    if not analysis_validation["valid"]:
        errors.extend(f"analysis:{error}" for error in analysis_validation["errors"])
    formal_validation = validate_formal_metric_protocol(formal_metric_protocol)
    if not formal_validation["valid"]:
        errors.append("formal_metric_protocol_validation_failed")
    if preregistration.get("preregistration_spec_id") != STAGE2G_SPEC_ID:
        errors.append("invalid_stage2g_preregistration_id")
    if canonical_json_sha256(preregistration) != STAGE2G_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_preregistration_digest_mismatch")
    if generator_spec.get("generator_spec_id") != GENERATOR_SPEC_ID:
        errors.append("invalid_stage2g_generator_spec_id")
    if canonical_json_sha256(generator_spec) != GENERATOR_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_generator_digest_mismatch")
    if analysis_spec.get("analysis_spec_id") != ANALYSIS_SPEC_ID:
        errors.append("invalid_stage2g_analysis_spec_id")
    if canonical_json_sha256(analysis_spec) != ANALYSIS_SPEC_CANONICAL_SHA256:
        errors.append("stage2g_analysis_digest_mismatch")
    try:
        parameters = analysis_spec["parameter_estimation"]
        if parameters["PS_v1_scale"]["estimator"] != (
            "formal_calibration_scale_v1_least_squares_through_origin"
        ):
            errors.append("stage2g_scale_estimator_mismatch")
        if parameters["PS_v1_scale"]["support_role"] != "METRIC_TRAINING":
            errors.append("stage2g_scale_role_mismatch")
        if parameters["PS_v1_threshold"]["support_role"] != "CALIBRATION":
            errors.append("stage2g_threshold_role_mismatch")
        if parameters["topology_adapter_parameter"]["selection_role"] != "CALIBRATION":
            errors.append("stage2g_topology_selection_role_mismatch")
        if parameters["topology_adapter_parameter"]["selection_frame_ids"] != list(
            TOPOLOGY_SELECTION_FRAME_IDS
        ):
            errors.append("stage2g_topology_selection_frames_mismatch")
        if analysis_spec["analysis_population"]["primary_and_replication_pooling"] != "forbidden":
            errors.append("stage2g_primary_replication_pooling_must_be_forbidden")
        if len(_nuisance_cells(preregistration)) != RUNNER_CONFIGURATION[
            "nuisance_cell_count"
        ]:
            errors.append("stage2g_nuisance_cell_count_mismatch")
    except (KeyError, TypeError, ValueError) as error:
        errors.append(f"runner_contract_binding_error:{type(error).__name__}")
    return {
        "schema_version": RUNNER_PREFLIGHT_SCHEMA_VERSION,
        "evidence_class": RUNNER_EVIDENCE_CLASS,
        "claim_classification": RUNNER_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "runner_configuration_canonical_sha256": canonical_json_sha256(
            RUNNER_CONFIGURATION
        ),
        "metric_training_runner_ready": not errors,
        "calibration_runner_ready": not errors,
        "metric_training_execution_authorized": False,
        "calibration_execution_authorized": False,
        "required_metric_training_authorization_flag": METRIC_TRAINING_AUTHORIZATION_FLAG,
        "required_calibration_authorization_flag": CALIBRATION_AUTHORIZATION_FLAG,
        "reserved_support_generated": False,
        "metric_values_read": False,
        "numeric_parameters_selected": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
        "next_step": "explicit_authorization_for_stage2g_metric_training_execution",
        "limitations": [
            "validates runner software and frozen bindings using nonreserved sentinel evidence only",
            "does not generate reserved support, select parameters, or authorize calibration or held-out access",
        ],
    }


def _lock_id(prefix: str, lock: dict[str, Any]) -> str:
    payload = {key: value for key, value in lock.items() if not key.endswith("_id")}
    return f"{prefix}_{canonical_json_sha256(payload)[:20]}"


def _metric_training_lock(
    *,
    preregistration: dict[str, Any],
    support_records: list[dict[str, Any]],
    selected_scale: float | None,
    selected_radius: float | None,
    topology_candidates: list[float],
    pair_count: int,
    outcome_status: str,
    failure_code: str | None,
) -> dict[str, Any]:
    lock: dict[str, Any] = {
        "schema_version": METRIC_TRAINING_LOCK_SCHEMA_VERSION,
        "evidence_class": "STAGE2G_METRIC_TRAINING_PARAMETER_LOCK",
        "claim_classification": "metric_training_lock_not_calibration_heldout_model_or_scientific_evidence",
        "preregistration_binding": {
            "preregistration_spec_id": STAGE2G_SPEC_ID,
            "canonical_sha256": STAGE2G_SPEC_CANONICAL_SHA256,
        },
        "generator_binding": {
            "generator_spec_id": GENERATOR_SPEC_ID,
            "canonical_sha256": GENERATOR_SPEC_CANONICAL_SHA256,
        },
        "analysis_binding": {
            "analysis_spec_id": ANALYSIS_SPEC_ID,
            "canonical_sha256": ANALYSIS_SPEC_CANONICAL_SHA256,
        },
        "split_role": "METRIC_TRAINING",
        "support_digest": canonical_json_sha256(support_records),
        "support_case_count": len(support_records),
        "support_pair_count": pair_count,
        "selected_PS_v1_scale": selected_scale,
        "selected_LGD_v1_local_radius": selected_radius,
        "topology_adapter_candidate_values": topology_candidates,
        "topology_adapter_candidate_digest": canonical_json_sha256(
            topology_candidates
        ),
        "outcome_status": outcome_status,
        "failure_code": failure_code,
        "metric_training_gate_passed": outcome_status == "PASS_METRIC_TRAINING_LOCK",
        "runtime_boundary": {
            "metric_training_support_generated": True,
            "metric_training_metric_values_read": True,
            "calibration_payloads_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "raw_or_per_case_payloads_persisted": False,
        },
        "failure_preservation_required": True,
        "retry_under_same_contract_authorized": False,
        "calibration_execution_authorized": False,
        "primary_execution_authorized": False,
        "replication_execution_authorized": False,
        "scientific_claim_ready": False,
        "next_step": (
            "explicit_authorization_for_stage2g_calibration_execution"
            if outcome_status == "PASS_METRIC_TRAINING_LOCK"
            else "preserve_failure_and_stop_without_retry"
        ),
    }
    lock["metric_training_lock_id"] = _lock_id("stage2g_metric_training_lock", lock)
    return lock


def execute_metric_training(
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    authorize_metric_training_execution: bool,
) -> dict[str, Any]:
    if authorize_metric_training_execution is not True:
        raise ValueError("METRIC_TRAINING requires explicit Stage 2G execution authorization")
    preflight = build_runner_preflight(
        preregistration=preregistration,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
    )
    if not preflight["valid"]:
        raise ValueError("Stage 2G runner preflight failed: " + ", ".join(preflight["errors"]))
    support_records: list[dict[str, Any]] = []
    scale_expected: list[float] = []
    scale_observed: list[float] = []
    radius_support: list[float] = []
    topology_support: list[float] = []
    pair_count = 0
    try:
        for cell in _nuisance_cells(preregistration):
            for cluster_index in range(16):
                for family_id in REQUIRED_FAMILIES:
                    bundle = generate_reserved_bundle(
                        preregistration,
                        split_role="METRIC_TRAINING",
                        cluster_index=cluster_index,
                        family_id=family_id,
                        frame_transform_id="identity",
                        noise_amplitude=cell["observation_noise_amplitude"],
                        missing_point_count=cell["missing_point_count"],
                        authorize_reserved_generation=True,
                    )
                    expected, observed = _case_vectors(bundle)
                    metadata = _case_metadata(
                        bundle, cell=cell, expected_decision="PRESERVE"
                    )
                    metadata["pair_count"] = len(expected)
                    support_records.append(metadata)
                    pair_count += len(expected)
                    scale_expected.extend(expected)
                    scale_observed.extend(observed)
                    radius_support.extend(value for value in expected if value > 0.0)
                    topology_support.extend(value for value in observed if value > 0.0)
        if len(support_records) != RUNNER_CONFIGURATION["metric_training_case_count"]:
            raise ValueError("metric-training case count does not match the frozen workload")
        selected_scale = round(
            formal_calibration_scale(scale_expected, scale_observed),
            NUMERIC_ROUND_DIGITS,
        )
        selected_radius = round(
            _type7_quantile(radius_support, 0.25), NUMERIC_ROUND_DIGITS
        )
        topology_candidates = sorted(
            {
                round(
                    _type7_quantile(topology_support, probability),
                    NUMERIC_ROUND_DIGITS,
                )
                for probability in TOPOLOGY_QUANTILE_PROBABILITIES
            }
        )
        if selected_scale <= 0.0 or selected_radius <= 0.0 or not topology_candidates:
            raise ValueError("metric-training lock produced invalid numeric parameters")
        return _metric_training_lock(
            preregistration=preregistration,
            support_records=support_records,
            selected_scale=selected_scale,
            selected_radius=selected_radius,
            topology_candidates=topology_candidates,
            pair_count=pair_count,
            outcome_status="PASS_METRIC_TRAINING_LOCK",
            failure_code=None,
        )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return _metric_training_lock(
            preregistration=preregistration,
            support_records=support_records,
            selected_scale=None,
            selected_radius=None,
            topology_candidates=[],
            pair_count=pair_count,
            outcome_status="FAIL_METRIC_TRAINING_LOCK",
            failure_code=f"{type(error).__name__}:{error}",
        )


def _calibration_lock(
    *,
    metric_training_lock: dict[str, Any],
    support_records: list[dict[str, Any]],
    threshold_selection: dict[str, Any] | None,
    topology_selection: dict[str, Any] | None,
    cell_summaries: list[dict[str, Any]],
    outcome_status: str,
    failure_code: str | None,
) -> dict[str, Any]:
    lock: dict[str, Any] = {
        "schema_version": CALIBRATION_LOCK_SCHEMA_VERSION,
        "evidence_class": "STAGE2G_CALIBRATION_PARAMETER_LOCK",
        "claim_classification": "calibration_lock_not_heldout_model_or_scientific_evidence",
        "metric_training_lock_binding": {
            "metric_training_lock_id": metric_training_lock[
                "metric_training_lock_id"
            ],
            "canonical_sha256": canonical_json_sha256(metric_training_lock),
        },
        "preregistration_binding": metric_training_lock["preregistration_binding"],
        "generator_binding": metric_training_lock["generator_binding"],
        "analysis_binding": metric_training_lock["analysis_binding"],
        "split_role": "CALIBRATION",
        "support_digest": canonical_json_sha256(support_records),
        "support_case_count": len(support_records),
        "selected_PS_v1_scale": metric_training_lock["selected_PS_v1_scale"],
        "selected_LGD_v1_local_radius": metric_training_lock[
            "selected_LGD_v1_local_radius"
        ],
        "selected_PS_v1_threshold": (
            threshold_selection["candidate"] if threshold_selection else None
        ),
        "selected_topology_adapter_parameter": (
            topology_selection["candidate"] if topology_selection else None
        ),
        "PS_v1_threshold_selection_summary": threshold_selection,
        "topology_parameter_selection_summary": topology_selection,
        "aggregate_cell_summaries": cell_summaries,
        "outcome_status": outcome_status,
        "failure_code": failure_code,
        "calibration_gate_passed": outcome_status == "PASS_CALIBRATION_LOCK",
        "runtime_boundary": {
            "metric_training_lock_read": True,
            "metric_training_support_regenerated": False,
            "calibration_support_generated": True,
            "calibration_metric_values_read": True,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "raw_or_per_case_payloads_persisted": False,
        },
        "failure_preservation_required": True,
        "retry_under_same_contract_authorized": False,
        "primary_execution_authorized": False,
        "replication_execution_authorized": False,
        "scientific_claim_ready": False,
        "next_step": (
            "implement_guarded_stage2g_primary_evaluator_without_execution"
            if outcome_status == "PASS_CALIBRATION_LOCK"
            else "preserve_failure_and_stop_without_retry"
        ),
    }
    lock["calibration_lock_id"] = _lock_id("stage2g_calibration_lock", lock)
    return lock


def execute_calibration(
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    metric_training_lock: dict[str, Any],
    authorize_calibration_execution: bool,
) -> dict[str, Any]:
    if authorize_calibration_execution is not True:
        raise ValueError("CALIBRATION requires explicit Stage 2G execution authorization")
    preflight = build_runner_preflight(
        preregistration=preregistration,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
    )
    if not preflight["valid"]:
        raise ValueError("Stage 2G runner preflight failed: " + ", ".join(preflight["errors"]))
    training_validation = validate_metric_training_lock(
        metric_training_lock, preregistration=preregistration
    )
    if not training_validation["valid"] or metric_training_lock.get(
        "outcome_status"
    ) != "PASS_METRIC_TRAINING_LOCK":
        raise ValueError("calibration requires an exact valid passing metric-training lock")
    selected_scale = float(metric_training_lock["selected_PS_v1_scale"])
    selected_radius = float(metric_training_lock["selected_LGD_v1_local_radius"])
    support_records: list[dict[str, Any]] = []
    ps_records: list[dict[str, Any]] = []
    topology_records: list[dict[str, Any]] = []
    try:
        for cell in _nuisance_cells(preregistration):
            for cluster_index in range(16):
                for family_id in (*REQUIRED_FAMILIES, OUT_OF_LIBRARY_FAMILY):
                    for frame_transform_id in ALL_FRAME_TRANSFORMS:
                        bundle = generate_reserved_bundle(
                            preregistration,
                            split_role="CALIBRATION",
                            cluster_index=cluster_index,
                            family_id=family_id,
                            frame_transform_id=frame_transform_id,
                            noise_amplitude=cell["observation_noise_amplitude"],
                            missing_point_count=cell["missing_point_count"],
                            authorize_reserved_generation=True,
                        )
                        decision = _expected_decision(
                            family_id=family_id,
                            frame_transform_id=frame_transform_id,
                            no_geometry_control=False,
                        )
                        metadata = _case_metadata(
                            bundle, cell=cell, expected_decision=decision
                        )
                        metadata["pre_metric_decision"] = bundle[
                            "pre_metric_decision"
                        ]
                        if decision != "ABSTAIN":
                            expected, observed = _case_vectors(bundle)
                            projection = formal_projection_shadow(
                                expected, observed, scale_fit=selected_scale
                            )
                            local = formal_local_geodesic_distortion(
                                expected,
                                observed,
                                scale_fit=selected_scale,
                                local_radius=selected_radius,
                            )
                            metadata.update(
                                {
                                    "PS_v1": round(
                                        float(projection["ps"]), NUMERIC_ROUND_DIGITS
                                    ),
                                    "PSE_v1": round(
                                        float(projection["pse"]), NUMERIC_ROUND_DIGITS
                                    ),
                                    "LGD_v1": round(
                                        float(local["value"]), NUMERIC_ROUND_DIGITS
                                    ),
                                }
                            )
                            ps_records.append(metadata)
                            if frame_transform_id in TOPOLOGY_SELECTION_FRAME_IDS:
                                topology_records.append(
                                    {**metadata, "observed_frame": bundle["observed_frame"]}
                                )
                        support_records.append(
                            {
                                key: value
                                for key, value in metadata.items()
                                if key != "observed_frame"
                            }
                        )
                for family_id in REQUIRED_FAMILIES:
                    bundle = generate_reserved_bundle(
                        preregistration,
                        split_role="CALIBRATION",
                        cluster_index=cluster_index,
                        family_id=family_id,
                        frame_transform_id="identity",
                        noise_amplitude=cell["observation_noise_amplitude"],
                        missing_point_count=cell["missing_point_count"],
                        no_geometry_control=True,
                        authorize_reserved_generation=True,
                    )
                    expected, observed = _case_vectors(bundle)
                    projection = formal_projection_shadow(
                        expected, observed, scale_fit=selected_scale
                    )
                    metadata = _case_metadata(
                        bundle, cell=cell, expected_decision="REJECT"
                    )
                    metadata.update(
                        {
                            "pre_metric_decision": bundle["pre_metric_decision"],
                            "PS_v1": round(
                                float(projection["ps"]), NUMERIC_ROUND_DIGITS
                            ),
                            "PSE_v1": round(
                                float(projection["pse"]), NUMERIC_ROUND_DIGITS
                            ),
                            "LGD_v1": None,
                        }
                    )
                    ps_records.append(metadata)
                    support_records.append(metadata)
        if len(support_records) != RUNNER_CONFIGURATION["calibration_case_count"]:
            raise ValueError("calibration case count does not match the frozen workload")
        if len(ps_records) != RUNNER_CONFIGURATION["calibration_metric_case_count"]:
            raise ValueError("calibration metric case count does not match the frozen workload")
        if (
            sum(
                record["expected_decision"] == "ABSTAIN"
                for record in support_records
            )
            != RUNNER_CONFIGURATION["calibration_out_of_library_case_count"]
        ):
            raise ValueError("calibration abstention case count does not match the frozen workload")
        if len(topology_records) != RUNNER_CONFIGURATION[
            "topology_selection_case_count"
        ]:
            raise ValueError("topology case count does not match the frozen workload")
        threshold_selection = select_ps_threshold(ps_records)
        topology_selection = select_topology_parameter(
            topology_records,
            metric_training_lock["topology_adapter_candidate_values"],
        )
        # Attach observer frames transiently only while computing cell topology rates.
        topology_by_id = {
            record["support_case_id"]: record for record in topology_records
        }
        summary_rows: list[dict[str, Any]] = []
        for cell in _nuisance_cells(preregistration):
            cell_id = cell["cell_id"]
            decision_rows = [row for row in ps_records if row["cell_id"] == cell_id]
            abstain_rows = [
                row
                for row in support_records
                if row["cell_id"] == cell_id and row["expected_decision"] == "ABSTAIN"
            ]
            topology_rows = [
                row for row in topology_records if row["cell_id"] == cell_id
            ]
            topology_correct = sum(
                _threshold_graph_classification(
                    topology_by_id[row["support_case_id"]]["observed_frame"],
                    threshold=float(topology_selection["candidate"]),
                )[0]
                == row["expected_topology"]
                for row in topology_rows
            )
            summary_rows.append(
                {
                    "cell_id": cell_id,
                    "case_count": sum(
                        row["cell_id"] == cell_id for row in support_records
                    ),
                    "metric_case_count": len(decision_rows),
                    "balanced_accuracy": round(
                        _balanced_accuracy(
                            decision_rows, float(threshold_selection["candidate"])
                        ),
                        NUMERIC_ROUND_DIGITS,
                    ),
                    "out_of_library_abstention_rate": round(
                        sum(
                            row["pre_metric_decision"] == "ABSTAIN"
                            for row in abstain_rows
                        )
                        / len(abstain_rows),
                        NUMERIC_ROUND_DIGITS,
                    ),
                    "topology_accuracy": round(
                        topology_correct / len(topology_rows),
                        NUMERIC_ROUND_DIGITS,
                    ),
                }
            )
        gate_passed = (
            min(row["balanced_accuracy"] for row in summary_rows) == 1.0
            and min(row["out_of_library_abstention_rate"] for row in summary_rows)
            == 1.0
            and min(row["topology_accuracy"] for row in summary_rows) == 1.0
            and float(threshold_selection["minimum_two_sided_class_margin"]) > 0.0
        )
        return _calibration_lock(
            metric_training_lock=metric_training_lock,
            support_records=support_records,
            threshold_selection=threshold_selection,
            topology_selection=topology_selection,
            cell_summaries=summary_rows,
            outcome_status=(
                "PASS_CALIBRATION_LOCK" if gate_passed else "FAIL_CALIBRATION_LOCK"
            ),
            failure_code=None if gate_passed else "calibration_gate_not_satisfied",
        )
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        return _calibration_lock(
            metric_training_lock=metric_training_lock,
            support_records=support_records,
            threshold_selection=None,
            topology_selection=None,
            cell_summaries=[],
            outcome_status="FAIL_CALIBRATION_LOCK",
            failure_code=f"{type(error).__name__}:{error}",
        )


def validate_metric_training_lock(
    lock: dict[str, Any], *, preregistration: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    if lock.get("schema_version") != METRIC_TRAINING_LOCK_SCHEMA_VERSION:
        errors.append("invalid_metric_training_lock_schema_version")
    if lock.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_LOCK_FIELDS.intersection(_iter_field_names(lock)):
        errors.append("metric_training_lock_contains_raw_or_per_case_fields")
    if lock.get("preregistration_binding") != {
        "preregistration_spec_id": STAGE2G_SPEC_ID,
        "canonical_sha256": STAGE2G_SPEC_CANONICAL_SHA256,
    }:
        errors.append("metric_training_preregistration_binding_mismatch")
    if lock.get("generator_binding") != {
        "generator_spec_id": GENERATOR_SPEC_ID,
        "canonical_sha256": GENERATOR_SPEC_CANONICAL_SHA256,
    }:
        errors.append("metric_training_generator_binding_mismatch")
    if lock.get("analysis_binding") != {
        "analysis_spec_id": ANALYSIS_SPEC_ID,
        "canonical_sha256": ANALYSIS_SPEC_CANONICAL_SHA256,
    }:
        errors.append("metric_training_analysis_binding_mismatch")
    if lock.get("split_role") != "METRIC_TRAINING":
        errors.append("metric_training_split_role_mismatch")
    if lock.get("metric_training_lock_id") != _lock_id(
        "stage2g_metric_training_lock", lock
    ):
        errors.append("metric_training_lock_id_mismatch")
    try:
        outcome = lock["outcome_status"]
        if outcome not in {
            "PASS_METRIC_TRAINING_LOCK",
            "FAIL_METRIC_TRAINING_LOCK",
        }:
            errors.append("invalid_metric_training_outcome_status")
        passed = outcome == "PASS_METRIC_TRAINING_LOCK"
        if lock["metric_training_gate_passed"] is not passed:
            errors.append("metric_training_gate_status_mismatch")
        candidates = lock["topology_adapter_candidate_values"]
        if canonical_json_sha256(candidates) != lock[
            "topology_adapter_candidate_digest"
        ]:
            errors.append("topology_candidate_digest_mismatch")
        numeric_candidates = [
            _finite_number(candidate, field="topology_candidate")
            for candidate in candidates
        ]
        if (
            numeric_candidates != sorted(set(numeric_candidates))
            or any(candidate <= 0.0 for candidate in numeric_candidates)
            or len(numeric_candidates) > len(TOPOLOGY_QUANTILE_PROBABILITIES)
        ):
            errors.append("invalid_topology_candidates")
        support_count = lock["support_case_count"]
        if type(support_count) is not int or not 0 <= support_count <= RUNNER_CONFIGURATION[
            "metric_training_case_count"
        ]:
            errors.append("invalid_metric_training_support_case_count")
        if not _is_sha256(lock["support_digest"]):
            errors.append("invalid_metric_training_support_digest")
        if passed:
            if _finite_number(lock["selected_PS_v1_scale"], field="scale") <= 0.0:
                errors.append("invalid_selected_PS_v1_scale")
            if _finite_number(lock["selected_LGD_v1_local_radius"], field="radius") <= 0.0:
                errors.append("invalid_selected_LGD_v1_local_radius")
            if not isinstance(candidates, list) or not candidates:
                errors.append("missing_topology_candidates")
            if support_count != RUNNER_CONFIGURATION["metric_training_case_count"]:
                errors.append("metric_training_pass_support_count_mismatch")
            if lock.get("failure_code") is not None:
                errors.append("metric_training_pass_must_not_have_failure_code")
        elif (
            lock.get("selected_PS_v1_scale") is not None
            or lock.get("selected_LGD_v1_local_radius") is not None
            or candidates != []
            or not isinstance(lock.get("failure_code"), str)
            or not lock.get("failure_code")
        ):
            errors.append("metric_training_failure_shape_mismatch")
        boundary = lock["runtime_boundary"]
        if (
            boundary.get("metric_training_support_generated") is not True
            or boundary.get("metric_training_metric_values_read") is not True
            or boundary.get("calibration_payloads_read") is not False
            or boundary.get("primary_payloads_read") is not False
            or boundary.get("replication_payloads_read") is not False
            or boundary.get("model_inference_used") is not False
            or boundary.get("raw_or_per_case_payloads_persisted") is not False
        ):
            errors.append("metric_training_runtime_boundary_mismatch")
        if lock["retry_under_same_contract_authorized"] is not False:
            errors.append("metric_training_retry_must_be_forbidden")
    except (KeyError, TypeError, ValueError):
        errors.append("invalid_metric_training_lock_shape")
    return {
        "schema_version": LOCK_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "lock_kind": "metric_training",
        "lock_id": lock.get("metric_training_lock_id"),
        "canonical_sha256": canonical_json_sha256(lock),
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def validate_calibration_lock(
    lock: dict[str, Any],
    *,
    preregistration: dict[str, Any],
    metric_training_lock: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    training_validation = validate_metric_training_lock(
        metric_training_lock, preregistration=preregistration
    )
    if not training_validation["valid"]:
        errors.append("invalid_metric_training_lock_binding_source")
    if lock.get("schema_version") != CALIBRATION_LOCK_SCHEMA_VERSION:
        errors.append("invalid_calibration_lock_schema_version")
    if lock.get("scientific_claim_ready") is not False:
        errors.append("scientific_claim_ready_must_be_false")
    if PROHIBITED_LOCK_FIELDS.intersection(_iter_field_names(lock)):
        errors.append("calibration_lock_contains_raw_or_per_case_fields")
    expected_binding = {
        "metric_training_lock_id": metric_training_lock.get(
            "metric_training_lock_id"
        ),
        "canonical_sha256": canonical_json_sha256(metric_training_lock),
    }
    if lock.get("metric_training_lock_binding") != expected_binding:
        errors.append("calibration_metric_training_lock_binding_mismatch")
    if lock.get("preregistration_binding") != metric_training_lock.get(
        "preregistration_binding"
    ):
        errors.append("calibration_preregistration_binding_mismatch")
    if lock.get("generator_binding") != metric_training_lock.get("generator_binding"):
        errors.append("calibration_generator_binding_mismatch")
    if lock.get("analysis_binding") != metric_training_lock.get("analysis_binding"):
        errors.append("calibration_analysis_binding_mismatch")
    if lock.get("split_role") != "CALIBRATION":
        errors.append("calibration_split_role_mismatch")
    if lock.get("calibration_lock_id") != _lock_id(
        "stage2g_calibration_lock", lock
    ):
        errors.append("calibration_lock_id_mismatch")
    try:
        outcome = lock["outcome_status"]
        if outcome not in {"PASS_CALIBRATION_LOCK", "FAIL_CALIBRATION_LOCK"}:
            errors.append("invalid_calibration_outcome_status")
        passed = outcome == "PASS_CALIBRATION_LOCK"
        if lock["calibration_gate_passed"] is not passed:
            errors.append("calibration_gate_status_mismatch")
        if lock["selected_PS_v1_scale"] != metric_training_lock.get(
            "selected_PS_v1_scale"
        ):
            errors.append("calibration_scale_binding_mismatch")
        if lock["selected_LGD_v1_local_radius"] != metric_training_lock.get(
            "selected_LGD_v1_local_radius"
        ):
            errors.append("calibration_radius_binding_mismatch")
        support_count = lock["support_case_count"]
        if type(support_count) is not int or not 0 <= support_count <= RUNNER_CONFIGURATION[
            "calibration_case_count"
        ]:
            errors.append("invalid_calibration_support_case_count")
        if not _is_sha256(lock["support_digest"]):
            errors.append("invalid_calibration_support_digest")
        failure_code = lock.get("failure_code")
        completed_gate_evaluation = passed or (
            failure_code == "calibration_gate_not_satisfied"
        )
        if completed_gate_evaluation:
            threshold = _finite_number(
                lock["selected_PS_v1_threshold"], field="threshold"
            )
            topology = _finite_number(
                lock["selected_topology_adapter_parameter"], field="topology"
            )
            if not 0.0 <= threshold <= 1.0:
                errors.append("selected_PS_v1_threshold_out_of_bounds")
            if topology <= 0.0:
                errors.append("invalid_selected_topology_adapter_parameter")
            if topology not in metric_training_lock[
                "topology_adapter_candidate_values"
            ]:
                errors.append("selected_topology_parameter_not_in_training_lock")
            threshold_summary = lock["PS_v1_threshold_selection_summary"]
            topology_summary = lock["topology_parameter_selection_summary"]
            threshold_margin = float("nan")
            if not isinstance(threshold_summary, dict):
                errors.append("invalid_PS_v1_threshold_selection_summary")
            else:
                if threshold_summary.get("candidate") != threshold:
                    errors.append("calibration_threshold_selection_binding_mismatch")
                threshold_margin = _finite_number(
                    threshold_summary.get("minimum_two_sided_class_margin"),
                    field="minimum_two_sided_class_margin",
                )
                for field in (
                    "minimum_family_balanced_accuracy",
                    "global_balanced_accuracy",
                ):
                    value = _finite_number(threshold_summary.get(field), field=field)
                    if not 0.0 <= value <= 1.0:
                        errors.append(f"calibration_{field}_out_of_bounds")
                family_scores = threshold_summary.get("family_balanced_accuracy")
                if not isinstance(family_scores, dict) or set(family_scores) != set(
                    REQUIRED_FAMILIES
                ):
                    errors.append("calibration_threshold_family_scores_mismatch")
                else:
                    for value in family_scores.values():
                        score = _finite_number(value, field="family_balanced_accuracy")
                        if not 0.0 <= score <= 1.0:
                            errors.append(
                                "calibration_family_balanced_accuracy_out_of_bounds"
                            )
            if not isinstance(topology_summary, dict):
                errors.append("invalid_topology_parameter_selection_summary")
            else:
                if topology_summary.get("candidate") != topology:
                    errors.append("calibration_topology_selection_binding_mismatch")
                for field in (
                    "minimum_topology_class_accuracy",
                    "macro_topology_class_accuracy",
                    "mean_edge_density",
                ):
                    value = _finite_number(topology_summary.get(field), field=field)
                    if not 0.0 <= value <= 1.0:
                        errors.append(f"calibration_{field}_out_of_bounds")
                family_scores = topology_summary.get("family_topology_accuracy")
                if not isinstance(family_scores, dict) or set(family_scores) != set(
                    REQUIRED_FAMILIES
                ):
                    errors.append("calibration_topology_family_scores_mismatch")
                else:
                    for value in family_scores.values():
                        score = _finite_number(value, field="family_topology_accuracy")
                        if not 0.0 <= score <= 1.0:
                            errors.append(
                                "calibration_family_topology_accuracy_out_of_bounds"
                            )
            cell_gate_passed = True
            if not isinstance(lock["aggregate_cell_summaries"], list) or len(
                lock["aggregate_cell_summaries"]
            ) != 12:
                errors.append("calibration_cell_summary_count_mismatch")
                cell_gate_passed = False
            else:
                expected_cell_ids = {
                    cell["cell_id"] for cell in _nuisance_cells(preregistration)
                }
                actual_cell_ids = {
                    row.get("cell_id") for row in lock["aggregate_cell_summaries"]
                }
                if actual_cell_ids != expected_cell_ids:
                    errors.append("calibration_cell_ids_mismatch")
                for row in lock["aggregate_cell_summaries"]:
                    if row.get("case_count") != 432 or row.get(
                        "metric_case_count"
                    ) != 336:
                        errors.append("calibration_cell_summary_count_fields_mismatch")
                    for field in (
                        "balanced_accuracy",
                        "out_of_library_abstention_rate",
                        "topology_accuracy",
                    ):
                        value = _finite_number(row.get(field), field=field)
                        if not 0.0 <= value <= 1.0:
                            errors.append(f"calibration_{field}_out_of_bounds")
                        if value != 1.0:
                            cell_gate_passed = False
            if support_count != RUNNER_CONFIGURATION["calibration_case_count"]:
                errors.append("calibration_completed_support_count_mismatch")
            gate_evidence_passed = cell_gate_passed and threshold_margin > 0.0
            if passed and not gate_evidence_passed:
                errors.append("calibration_passing_gate_evidence_mismatch")
            if not passed and gate_evidence_passed:
                errors.append("calibration_failure_gate_evidence_mismatch")
            if passed and failure_code is not None:
                errors.append("calibration_pass_must_not_have_failure_code")
        else:
            if (
                lock.get("selected_PS_v1_threshold") is not None
                or lock.get("selected_topology_adapter_parameter") is not None
                or lock.get("PS_v1_threshold_selection_summary") is not None
                or lock.get("topology_parameter_selection_summary") is not None
                or lock.get("aggregate_cell_summaries") != []
                or not isinstance(failure_code, str)
                or not failure_code
            ):
                errors.append("calibration_failure_shape_mismatch")
        boundary = lock["runtime_boundary"]
        if (
            boundary.get("metric_training_lock_read") is not True
            or boundary.get("metric_training_support_regenerated") is not False
            or boundary.get("calibration_support_generated") is not True
            or boundary.get("calibration_metric_values_read") is not True
            or boundary.get("primary_payloads_read") is not False
            or boundary.get("replication_payloads_read") is not False
            or boundary.get("model_inference_used") is not False
            or boundary.get("raw_or_per_case_payloads_persisted") is not False
        ):
            errors.append("calibration_runtime_boundary_mismatch")
        if lock["retry_under_same_contract_authorized"] is not False:
            errors.append("calibration_retry_must_be_forbidden")
    except (KeyError, TypeError, ValueError):
        errors.append("invalid_calibration_lock_shape")
    return {
        "schema_version": LOCK_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "lock_kind": "calibration",
        "lock_id": lock.get("calibration_lock_id"),
        "canonical_sha256": canonical_json_sha256(lock),
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def _package_manifest(
    *, lock_path: Path, lock: dict[str, Any], lock_kind: str
) -> dict[str, Any]:
    lock_id_key = (
        "metric_training_lock_id" if lock_kind == "metric_training" else "calibration_lock_id"
    )
    filename = (
        METRIC_TRAINING_LOCK_FILENAME
        if lock_kind == "metric_training"
        else CALIBRATION_LOCK_FILENAME
    )
    expected_files = (
        METRIC_TRAINING_PACKAGE_FILES
        if lock_kind == "metric_training"
        else CALIBRATION_PACKAGE_FILES
    )
    return {
        "schema_version": PACKAGE_MANIFEST_SCHEMA_VERSION,
        "lock_kind": lock_kind,
        "lock_id": lock[lock_id_key],
        "lock_canonical_sha256": canonical_json_sha256(lock),
        "outcome_status": lock["outcome_status"],
        "exact_file_set": sorted(expected_files),
        "files": [{"path": filename, "sha256": _sha256_file(lock_path)}],
        "failure_preservation_required": True,
        "raw_or_per_case_payloads_persisted": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def _validate_output_dir(*, output_dir: Path, repo_root: Path) -> Path:
    declared = output_dir.expanduser()
    if declared.is_symlink():
        raise ValueError("Stage 2G output directory must not be a symlink")
    resolved = declared.resolve()
    assert_path_outside_repo(resolved, repo_root.resolve())
    if resolved.exists():
        if not resolved.is_dir() or any(resolved.iterdir()):
            raise ValueError("Stage 2G output directory must be absent or empty")
    else:
        resolved.mkdir(parents=True)
    return resolved


def write_metric_training_package(
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
    authorize_metric_training_execution: bool,
) -> dict[str, str]:
    if authorize_metric_training_execution is not True:
        raise ValueError("METRIC_TRAINING requires explicit Stage 2G execution authorization")
    resolved = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    lock = execute_metric_training(
        preregistration=preregistration,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        authorize_metric_training_execution=True,
    )
    validation = validate_metric_training_lock(lock, preregistration=preregistration)
    if not validation["valid"]:
        raise ValueError("metric-training lock validation failed: " + ", ".join(validation["errors"]))
    lock_path = resolved / METRIC_TRAINING_LOCK_FILENAME
    write_json_object(lock_path, lock)
    manifest_path = resolved / MANIFEST_FILENAME
    write_json_object(
        manifest_path,
        _package_manifest(lock_path=lock_path, lock=lock, lock_kind="metric_training"),
    )
    return {"report_dir": str(resolved), "lock": str(lock_path), "manifest": str(manifest_path)}


def write_calibration_package(
    *,
    preregistration: dict[str, Any],
    generator_spec: dict[str, Any],
    analysis_spec: dict[str, Any],
    formal_metric_protocol: dict[str, Any],
    metric_training_lock: dict[str, Any],
    output_dir: Path,
    repo_root: Path,
    authorize_calibration_execution: bool,
) -> dict[str, str]:
    if authorize_calibration_execution is not True:
        raise ValueError("CALIBRATION requires explicit Stage 2G execution authorization")
    resolved = _validate_output_dir(output_dir=output_dir, repo_root=repo_root)
    lock = execute_calibration(
        preregistration=preregistration,
        generator_spec=generator_spec,
        analysis_spec=analysis_spec,
        formal_metric_protocol=formal_metric_protocol,
        metric_training_lock=metric_training_lock,
        authorize_calibration_execution=True,
    )
    validation = validate_calibration_lock(
        lock,
        preregistration=preregistration,
        metric_training_lock=metric_training_lock,
    )
    if not validation["valid"]:
        raise ValueError("calibration lock validation failed: " + ", ".join(validation["errors"]))
    lock_path = resolved / CALIBRATION_LOCK_FILENAME
    write_json_object(lock_path, lock)
    manifest_path = resolved / MANIFEST_FILENAME
    write_json_object(
        manifest_path,
        _package_manifest(lock_path=lock_path, lock=lock, lock_kind="calibration"),
    )
    return {"report_dir": str(resolved), "lock": str(lock_path), "manifest": str(manifest_path)}


def validate_lock_package(
    report_dir: Path,
    *,
    repo_root: Path,
    preregistration: dict[str, Any],
    lock_kind: str,
    metric_training_lock: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    if lock_kind not in {"metric_training", "calibration"}:
        return {
            "schema_version": PACKAGE_VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": ["invalid_lock_kind"],
            "lock_kind": lock_kind,
            "report_dir": str(report_dir.expanduser().resolve()),
            "lock_id": None,
            "outcome_status": None,
            "reserved_support_recomputed": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    resolved = report_dir.expanduser().resolve()
    try:
        assert_path_outside_repo(resolved, repo_root.resolve())
    except RuntimeError:
        errors.append("report_dir_must_be_outside_repo")
    expected_files = (
        METRIC_TRAINING_PACKAGE_FILES
        if lock_kind == "metric_training"
        else CALIBRATION_PACKAGE_FILES
    )
    filename = (
        METRIC_TRAINING_LOCK_FILENAME
        if lock_kind == "metric_training"
        else CALIBRATION_LOCK_FILENAME
    )
    if report_dir.expanduser().is_symlink() or not resolved.is_dir():
        errors.append("report_dir_missing_or_symlinked")
    elif any(path.is_symlink() for path in resolved.rglob("*")):
        errors.append("package_contains_symlink")
    elif any(not path.is_file() for path in resolved.iterdir()):
        errors.append("package_contains_nonfile_entry")
    actual_files = (
        {path.name for path in resolved.iterdir() if path.is_file()}
        if resolved.is_dir()
        else set()
    )
    if actual_files != expected_files:
        errors.append("package_file_set_mismatch")
    lock: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            lock = load_json_object(resolved / filename)
            manifest = load_json_object(resolved / MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"package_json_load_error:{type(error).__name__}")
    if lock:
        validation = (
            validate_metric_training_lock(lock, preregistration=preregistration)
            if lock_kind == "metric_training"
            else validate_calibration_lock(
                lock,
                preregistration=preregistration,
                metric_training_lock=metric_training_lock or {},
            )
        )
        if not validation["valid"]:
            errors.extend(f"lock:{error}" for error in validation["errors"])
    if manifest and lock:
        expected_manifest = _package_manifest(
            lock_path=resolved / filename, lock=lock, lock_kind=lock_kind
        )
        if manifest != expected_manifest:
            errors.append("package_manifest_does_not_match_lock")
    return {
        "schema_version": PACKAGE_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "lock_kind": lock_kind,
        "report_dir": str(resolved),
        "lock_id": lock.get(
            "metric_training_lock_id"
            if lock_kind == "metric_training"
            else "calibration_lock_id"
        ),
        "outcome_status": lock.get("outcome_status"),
        "reserved_support_recomputed": False,
        "primary_payloads_read": False,
        "replication_payloads_read": False,
        "model_inference_used": False,
        "scientific_claim_ready": False,
    }


def _resolve(repo_root: Path, path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _load_inputs(
    *, repo_root: Path, preregistration_path: Path, generator_path: Path, analysis_path: Path, formal_path: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        load_json_object(_resolve(repo_root, preregistration_path)),
        load_json_object(_resolve(repo_root, generator_path)),
        load_json_object(_resolve(repo_root, analysis_path)),
        load_json_object(_resolve(repo_root, formal_path)),
    )


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--preregistration", type=Path, default=STAGE2G_SPEC_PATH)
    parser.add_argument("--generator-spec", type=Path, default=GENERATOR_SPEC_PATH)
    parser.add_argument("--analysis-spec", type=Path, default=ANALYSIS_SPEC_PATH)
    parser.add_argument(
        "--formal-metric-protocol", type=Path, default=FORMAL_METRIC_PROTOCOL_PATH
    )


def metric_training_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Execute the explicitly authorized Stage 2G metric-training lock.")
    _add_common_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(METRIC_TRAINING_AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        preregistration, generator, analysis, formal = _load_inputs(
            repo_root=repo_root,
            preregistration_path=args.preregistration,
            generator_path=args.generator_spec,
            analysis_path=args.analysis_spec,
            formal_path=args.formal_metric_protocol,
        )
        paths = write_metric_training_package(
            preregistration=preregistration,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            output_dir=args.output_dir,
            repo_root=repo_root,
            authorize_metric_training_execution=getattr(
                args, METRIC_TRAINING_AUTHORIZATION_FLAG[2:].replace("-", "_")
            ),
        )
        lock = load_json_object(Path(paths["lock"]))
        result = {
            "valid": True,
            **paths,
            "outcome_status": lock["outcome_status"],
            "metric_training_lock_id": lock["metric_training_lock_id"],
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = {
            "valid": False,
            "errors": [f"stage2g_metric_training_execution_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "metric_values_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(result)


def calibration_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Execute the explicitly authorized Stage 2G calibration lock.")
    _add_common_arguments(parser)
    parser.add_argument("--metric-training-report-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(CALIBRATION_AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        preregistration, generator, analysis, formal = _load_inputs(
            repo_root=repo_root,
            preregistration_path=args.preregistration,
            generator_path=args.generator_spec,
            analysis_path=args.analysis_spec,
            formal_path=args.formal_metric_protocol,
        )
        training_package = validate_lock_package(
            args.metric_training_report_dir,
            repo_root=repo_root,
            preregistration=preregistration,
            lock_kind="metric_training",
        )
        if not training_package["valid"]:
            raise ValueError("metric-training package validation failed")
        metric_training_lock = load_json_object(
            args.metric_training_report_dir.resolve() / METRIC_TRAINING_LOCK_FILENAME
        )
        paths = write_calibration_package(
            preregistration=preregistration,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
            metric_training_lock=metric_training_lock,
            output_dir=args.output_dir,
            repo_root=repo_root,
            authorize_calibration_execution=getattr(
                args, CALIBRATION_AUTHORIZATION_FLAG[2:].replace("-", "_")
            ),
        )
        lock = load_json_object(Path(paths["lock"]))
        result = {
            "valid": True,
            **paths,
            "outcome_status": lock["outcome_status"],
            "calibration_lock_id": lock["calibration_lock_id"],
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = {
            "valid": False,
            "errors": [f"stage2g_calibration_execution_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "metric_values_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(result)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Preflight Stage 2G training/calibration runners without reserved execution.")
    _add_common_arguments(parser)
    parser.add_argument("--metric-training-report-dir", type=Path)
    parser.add_argument("--calibration-report-dir", type=Path)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()
    try:
        preregistration, generator, analysis, formal = _load_inputs(
            repo_root=repo_root,
            preregistration_path=args.preregistration,
            generator_path=args.generator_spec,
            analysis_path=args.analysis_spec,
            formal_path=args.formal_metric_protocol,
        )
        result = build_runner_preflight(
            preregistration=preregistration,
            generator_spec=generator,
            analysis_spec=analysis,
            formal_metric_protocol=formal,
        )
        metric_training_lock: dict[str, Any] | None = None
        if args.metric_training_report_dir is not None:
            training_validation = validate_lock_package(
                args.metric_training_report_dir,
                repo_root=repo_root,
                preregistration=preregistration,
                lock_kind="metric_training",
            )
            result["metric_training_package_validation"] = training_validation
            result["valid"] = result["valid"] and training_validation["valid"]
            if training_validation["valid"]:
                metric_training_lock = load_json_object(
                    args.metric_training_report_dir.resolve()
                    / METRIC_TRAINING_LOCK_FILENAME
                )
        if args.calibration_report_dir is not None:
            if metric_training_lock is None:
                raise ValueError("calibration package validation requires a metric-training package")
            calibration_validation = validate_lock_package(
                args.calibration_report_dir,
                repo_root=repo_root,
                preregistration=preregistration,
                lock_kind="calibration",
                metric_training_lock=metric_training_lock,
            )
            result["calibration_package_validation"] = calibration_validation
            result["valid"] = result["valid"] and calibration_validation["valid"]
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result = {
            "schema_version": RUNNER_PREFLIGHT_SCHEMA_VERSION,
            "evidence_class": RUNNER_EVIDENCE_CLASS,
            "claim_classification": RUNNER_CLAIM_CLASSIFICATION,
            "valid": False,
            "errors": [f"stage2g_runner_input_error:{type(error).__name__}:{error}"],
            "reserved_support_generated": False,
            "metric_values_read": False,
            "primary_payloads_read": False,
            "replication_payloads_read": False,
            "model_inference_used": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(result)


if __name__ == "__main__":
    validate_main()
