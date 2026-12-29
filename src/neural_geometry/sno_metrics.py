from __future__ import annotations

from typing import Any, Sequence


CANONICAL_METRIC_SCHEMA_VERSION = "sno.canonical_metrics.v0"
CANONICAL_METRIC_IDS = ("PSE", "PS", "SO", "LGD", "LGDisc")
SYNTHETIC_CLAIM_BOUNDARY = "synthetic_observer_frame_contract_only_not_model_validity"
MODEL_ADAPTER_CLAIM_BOUNDARY = "model_facing_metric_adapter_contract_only_not_sno_validity"
ALLOWED_CLAIM_BOUNDARIES = {SYNTHETIC_CLAIM_BOUNDARY, MODEL_ADAPTER_CLAIM_BOUNDARY}


def bounded_inverse_error(error: float) -> float:
    if error < 0.0:
        raise ValueError("error metric values must be non-negative")
    return 1.0 / (1.0 + error)


def bounded_discordance(error: float) -> float:
    if error < 0.0:
        raise ValueError("error metric values must be non-negative")
    return error / (1.0 + error)


def bounded_correlation(value: float) -> float:
    return max(0.0, min(1.0, (value + 1.0) / 2.0))


def local_relative_errors(
    expected_distances: Sequence[float],
    observed_distances: Sequence[float],
    *,
    scale_fit: float,
    local_radius: float = 1.0,
    epsilon: float = 1e-9,
) -> list[float]:
    if len(expected_distances) != len(observed_distances) or not expected_distances:
        raise ValueError("local distortion requires non-empty equal-length distance vectors")
    if local_radius <= 0.0:
        raise ValueError("local_radius must be positive")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")
    errors = [
        abs(float(expected) - (scale_fit * float(observed))) / (float(expected) + epsilon)
        for expected, observed in zip(expected_distances, observed_distances)
        if 0.0 < float(expected) <= local_radius
    ]
    if not errors:
        raise ValueError("local distortion requires at least one positive expected local distance")
    return errors


def local_geodesic_distortion(
    expected_distances: Sequence[float],
    observed_distances: Sequence[float],
    *,
    scale_fit: float,
    local_radius: float = 1.0,
) -> dict[str, float | int]:
    errors = local_relative_errors(
        expected_distances,
        observed_distances,
        scale_fit=scale_fit,
        local_radius=local_radius,
    )
    value = sum(errors) / len(errors)
    return {
        "value": value,
        "max_relative_error": max(errors),
        "local_pair_count": len(errors),
        "local_radius": local_radius,
    }


def structural_observability_score(
    *,
    projection_shadow_score: float,
    distance_correlation: float,
    topology_preserved: bool | None,
) -> dict[str, Any]:
    components: dict[str, float] = {
        "projection_shadow_score": projection_shadow_score,
        "distance_correlation_score": bounded_correlation(distance_correlation),
    }
    if topology_preserved is not None:
        components["topology_preservation_score"] = 1.0 if topology_preserved else 0.0
    return {
        "value": sum(components.values()) / len(components),
        "components": components,
        "aggregation": "unweighted_mean_of_available_synthetic_observer_components",
    }


def build_canonical_sno_metrics(
    *,
    projection_shadow_error: float,
    scale_fit: float,
    max_projection_relative_error: float,
    expected_distances: Sequence[float],
    observed_distances: Sequence[float],
    distance_correlation: float,
    topology_preserved: bool | None,
    local_radius: float = 1.0,
    evidence_class: str = "SYNTHETIC_METRIC_SANITY",
    claim_boundary: str = SYNTHETIC_CLAIM_BOUNDARY,
) -> dict[str, Any]:
    if claim_boundary not in ALLOWED_CLAIM_BOUNDARIES:
        raise ValueError("unsupported canonical SNO metric claim boundary")
    ps = bounded_inverse_error(projection_shadow_error)
    lgd = local_geodesic_distortion(
        expected_distances,
        observed_distances,
        scale_fit=scale_fit,
        local_radius=local_radius,
    )
    lgdisc = bounded_discordance(float(lgd["value"]))
    so = structural_observability_score(
        projection_shadow_score=ps,
        distance_correlation=distance_correlation,
        topology_preserved=topology_preserved,
    )
    return {
        "schema_version": CANONICAL_METRIC_SCHEMA_VERSION,
        "metric_namespace": "canonical_sno_metrics_v0",
        "evidence_class": evidence_class,
        "claim_boundary": claim_boundary,
        "metrics": {
            "PSE": {
                "name": "Projection Shadow Error",
                "value": projection_shadow_error,
                "direction": "lower_is_better",
                "unit": "scale_fitted_mean_relative_distance_error",
                "scale_fit": scale_fit,
                "max_relative_error": max_projection_relative_error,
            },
            "PS": {
                "name": "Projection Shadow score",
                "value": ps,
                "direction": "higher_is_better",
                "unit": "bounded_score",
                "derived_from": "PSE",
                "transform": "1 / (1 + PSE)",
            },
            "SO": {
                "name": "Structural Observability",
                "value": so["value"],
                "direction": "higher_is_better",
                "unit": "bounded_synthetic_component_score",
                "components": so["components"],
                "aggregation": so["aggregation"],
            },
            "LGD": {
                "name": "Local Geodesic Distortion",
                "value": lgd["value"],
                "direction": "lower_is_better",
                "unit": "scale_fitted_mean_relative_local_edge_error",
                "local_radius": lgd["local_radius"],
                "local_pair_count": lgd["local_pair_count"],
                "max_relative_error": lgd["max_relative_error"],
            },
            "LGDisc": {
                "name": "Local Guidance Discordance",
                "value": lgdisc,
                "direction": "lower_is_better",
                "unit": "bounded_local_discordance_score",
                "derived_from": "LGD",
                "transform": "LGD / (1 + LGD)",
            },
        },
    }


def validate_canonical_sno_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    if payload.get("schema_version") != CANONICAL_METRIC_SCHEMA_VERSION:
        raise ValueError(f"canonical metrics schema_version must be {CANONICAL_METRIC_SCHEMA_VERSION}")
    if payload.get("metric_namespace") != "canonical_sno_metrics_v0":
        raise ValueError("canonical metrics metric_namespace must be canonical_sno_metrics_v0")
    if payload.get("claim_boundary") not in ALLOWED_CLAIM_BOUNDARIES:
        raise ValueError("canonical metrics claim_boundary must preserve an allowed non-validity evidence scope")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("canonical metrics payload must contain metrics object")
    missing = [metric_id for metric_id in CANONICAL_METRIC_IDS if metric_id not in metrics]
    if missing:
        raise ValueError(f"canonical metrics payload missing metrics: {', '.join(missing)}")
    expected_directions = {
        "PSE": "lower_is_better",
        "PS": "higher_is_better",
        "SO": "higher_is_better",
        "LGD": "lower_is_better",
        "LGDisc": "lower_is_better",
    }
    for metric_id, direction in expected_directions.items():
        metric = metrics.get(metric_id)
        if not isinstance(metric, dict):
            raise ValueError(f"canonical metric {metric_id} must be an object")
        value = metric.get("value")
        if not isinstance(value, int | float):
            raise ValueError(f"canonical metric {metric_id} must include a numeric value")
        if float(value) < 0.0:
            raise ValueError(f"canonical metric {metric_id} value must be non-negative")
        if metric.get("direction") != direction:
            raise ValueError(f"canonical metric {metric_id} direction must be {direction}")
    pse = float(metrics["PSE"]["value"])
    ps = float(metrics["PS"]["value"])
    lgd = float(metrics["LGD"]["value"])
    lgdisc = float(metrics["LGDisc"]["value"])
    if abs(ps - bounded_inverse_error(pse)) > 1e-9:
        raise ValueError("canonical metric PS must equal 1 / (1 + PSE)")
    if abs(lgdisc - bounded_discordance(lgd)) > 1e-9:
        raise ValueError("canonical metric LGDisc must equal LGD / (1 + LGD)")
    so = float(metrics["SO"]["value"])
    components = metrics["SO"].get("components")
    if not isinstance(components, dict) or not components:
        raise ValueError("canonical metric SO must include non-empty components")
    component_values: list[float] = []
    for name, value in components.items():
        if not isinstance(name, str) or not isinstance(value, int | float):
            raise ValueError("canonical metric SO components must map names to numeric values")
        numeric_value = float(value)
        if numeric_value < 0.0 or numeric_value > 1.0:
            raise ValueError("canonical metric SO components must be bounded in [0, 1]")
        component_values.append(numeric_value)
    expected_so = sum(component_values) / len(component_values)
    if abs(so - expected_so) > 1e-9:
        raise ValueError("canonical metric SO must equal the mean of its declared components")
    if so > 1.0 or ps > 1.0 or lgdisc > 1.0:
        raise ValueError("bounded canonical metric scores must be <= 1")
    return {
        "schema_version": "sno.canonical_metrics_validation.v0",
        "valid": True,
        "metric_namespace": payload.get("metric_namespace"),
        "metric_ids": list(CANONICAL_METRIC_IDS),
    }
