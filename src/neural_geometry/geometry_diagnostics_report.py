"""M2-R4 geometry diagnostics report: persistent homology stability and rho_geo alignment.

Runs deterministic synthetic sentinels through the Vietoris-Rips persistent
homology module and the behavior-manifold alignment module, producing a
fail-closed report with three preregistered gate families:

1. **Sentinels** (`known_geometry_persistence_suite`): circle recovers
   `beta_1 == 1`; line, tree, and the destructive projection recover
   `beta_1 == 0`.
2. **Count stability**: the bottleneck distance between nested count samples
   of the circle's finite dimension-1 interval (measured with
   `max_edge_length = 2.5` so the class dies) must not exceed the adjacent-chord
   length `2 sin(pi / count)` of the coarser sample — the geometric Hausdorff
   bound of the sampling, declared before any measurement.
3. **Behavior alignment**: `rho_geo` between circle activation geometry
   (Isomap geodesics) and circle-order behavior distributions (Hellinger)
   must be at least `0.5` and strictly above the shuffled-label control.

Synthetic conformance only: no model activations, no raw payloads, and no
scientific claim about any model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from neural_geometry.behavior_manifold import rho_geo
from neural_geometry.persistent_homology import (
    _circle_points,
    bottleneck_distance,
    known_geometry_persistence_suite,
    vietoris_rips_persistence,
)

REPORT_SCHEMA_VERSION = "sno.geometry_diagnostics_report.v0"
VALIDATION_SCHEMA_VERSION = "sno.geometry_diagnostics_report_validation.v0"
EVIDENCE_CLASS = "SYNTHETIC_GEOMETRY_DIAGNOSTICS_CONFORMANCE"
CLAIM_CLASSIFICATION = "synthetic_geometry_diagnostics_not_model_evidence"

STABILITY_COUNTS = (8, 16, 32)
STABILITY_MAX_EDGE_LENGTH = 2.5
ALIGNMENT_COUNT = 16
ALIGNMENT_CLASS_CENTERS = 4
ALIGNMENT_SIGMA = 0.6
ALIGNMENT_NEIGHBORS = 4
ALIGNMENT_MIN_RHO = 0.5

GATE_IDS = (
    "sentinel_circle_beta1",
    "sentinel_line_beta1_zero",
    "sentinel_tree_beta1_zero",
    "sentinel_destructive_projection_beta1_zero",
    "stability_bottleneck_within_chord_bound",
    "alignment_matched_rho_geo_minimum",
    "alignment_matched_beats_shuffled",
)

FORBIDDEN_MARKERS = (
    "prompt_text",
    ".safetensors",
    "raw_hidden_states",
    "raw_logits",
    "model_weights",
    "validated sno",
    "production ready",
    "steering safe",
)


def _chord_length(count: int) -> float:
    """Adjacent-chord length of the regular `count`-gon on the unit circle."""
    return float(2.0 * np.sin(np.pi / float(count)))


def _finite_dim1_pairs(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [pair for pair in report.get("pairs", []) if pair.get("dimension") == 1]


def _stability_section() -> dict[str, Any]:
    diagrams: dict[int, list[dict[str, Any]]] = {}
    betti: dict[int, int] = {}
    for count in STABILITY_COUNTS:
        report = vietoris_rips_persistence(
            _circle_points(count),
            max_dim=1,
            max_edge_length=STABILITY_MAX_EDGE_LENGTH,
        )
        diagrams[count] = _finite_dim1_pairs(report)
        betti[count] = int(report["betti_numbers"]["1"])

    comparisons: list[dict[str, Any]] = []
    passed = True
    for coarse, fine in zip(STABILITY_COUNTS, STABILITY_COUNTS[1:]):
        distance = float(
            bottleneck_distance(diagrams[coarse], diagrams[fine])["distance"]
        )
        bound = _chord_length(coarse)
        comparisons.append(
            {
                "coarse_count": int(coarse),
                "fine_count": int(fine),
                "bottleneck_distance": distance,
                "chord_bound": bound,
                "passed": bool(distance <= bound),
            }
        )
        passed = passed and bool(distance <= bound)
    return {
        "counts": list(STABILITY_COUNTS),
        "max_edge_length": STABILITY_MAX_EDGE_LENGTH,
        "beta_1_by_count": {str(count): betti[count] for count in STABILITY_COUNTS},
        "comparisons": comparisons,
        "passed": passed,
        "bound_rule": "bottleneck_distance <= 2*sin(pi/coarse_count) (adjacent-chord Hausdorff bound)",
    }


def _circle_order_distributions(
    count: int, *, centers: int, sigma: float
) -> list[np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    center_angles = np.linspace(0.0, 2.0 * np.pi, centers, endpoint=False)

    def wrap_distance(left: float, right: float) -> float:
        delta = abs(left - right) % (2.0 * np.pi)
        return min(delta, 2.0 * np.pi - delta)

    distributions: list[np.ndarray] = []
    for angle in angles:
        weights = np.array(
            [np.exp(-(wrap_distance(angle, center) ** 2) / (2.0 * sigma**2)) for center in center_angles]
        )
        distributions.append(weights / weights.sum())
    return distributions


def _alignment_section() -> dict[str, Any]:
    points = _circle_points(ALIGNMENT_COUNT)
    matched_distributions = _circle_order_distributions(
        ALIGNMENT_COUNT, centers=ALIGNMENT_CLASS_CENTERS, sigma=ALIGNMENT_SIGMA
    )
    matched = rho_geo(
        points, matched_distributions, neighbors=ALIGNMENT_NEIGHBORS
    )
    shuffled_distributions = [
        matched_distributions[(index * 7) % ALIGNMENT_COUNT]
        for index in range(ALIGNMENT_COUNT)
    ]
    shuffled = rho_geo(
        points, shuffled_distributions, neighbors=ALIGNMENT_NEIGHBORS
    )
    matched_rho = float(matched["rho_geo"])
    shuffled_rho = float(shuffled["rho_geo"])
    return {
        "activation_fixture": "circle",
        "count": ALIGNMENT_COUNT,
        "behavior_metric": "hellinger",
        "neighbors": ALIGNMENT_NEIGHBORS,
        "matched": {"rho_geo": matched_rho, "pearson": float(matched["pearson"])},
        "shuffled_control": {"rho_geo": shuffled_rho, "pearson": float(shuffled["pearson"])},
        "matched_minimum": ALIGNMENT_MIN_RHO,
        "passed": bool(matched_rho >= ALIGNMENT_MIN_RHO and matched_rho > shuffled_rho),
    }


def build_geometry_diagnostics_report() -> dict[str, Any]:
    """Build the deterministic synthetic geometry diagnostics report."""
    suite = known_geometry_persistence_suite()
    sentinels = [
        {
            "fixture_kind": case["fixture_kind"],
            "expected_beta_1": case["expected_beta_1"],
            "actual_beta_1": case["actual_beta_1"],
            "passed": bool(case["passed"]),
        }
        for case in suite["cases"]
    ]
    stability = _stability_section()
    alignment = _alignment_section()

    gates = {
        "sentinel_circle_beta1": next(
            s["passed"] for s in sentinels if s["fixture_kind"] == "circle"
        ),
        "sentinel_line_beta1_zero": next(
            s["passed"] for s in sentinels if s["fixture_kind"] == "line"
        ),
        "sentinel_tree_beta1_zero": next(
            s["passed"] for s in sentinels if s["fixture_kind"] == "tree"
        ),
        "sentinel_destructive_projection_beta1_zero": next(
            s["passed"] for s in sentinels if s["fixture_kind"] == "destructive_projection"
        ),
        "stability_bottleneck_within_chord_bound": bool(stability["passed"]),
        "alignment_matched_rho_geo_minimum": bool(
            alignment["matched"]["rho_geo"] >= ALIGNMENT_MIN_RHO
        ),
        "alignment_matched_beats_shuffled": bool(
            alignment["matched"]["rho_geo"] > alignment["shuffled_control"]["rho_geo"]
        ),
    }
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "gates": gates,
        "passed": all(gates.values()),
        "sentinels": sentinels,
        "stability": stability,
        "alignment": alignment,
        "limitations": [
            "Synthetic known-geometry conformance only; no model activations were read.",
            "Stability uses finite dimension-1 intervals (max_edge_length 2.5); "
            "sentinels use the suite filtration (max_edge_length 1.05).",
            "rho_geo alignment is a synthetic observer-frame sanity surface, not "
            "evidence about any model's behavior manifold.",
        ],
    }


def validate_geometry_diagnostics_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of a geometry diagnostics report."""
    errors: list[str] = []
    if report.get("schema_version") != REPORT_SCHEMA_VERSION:
        errors.append("unsupported_schema")
    if report.get("evidence_class") != EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    gates = report.get("gates")
    if not isinstance(gates, Mapping) or set(gates) != set(GATE_IDS):
        errors.append("gate_inventory_drift")
    elif not all(value is True for value in gates.values()):
        errors.append("gate_not_passed")
    if report.get("passed") is not True:
        errors.append("report_not_passed")

    stability = report.get("stability")
    if not isinstance(stability, Mapping):
        errors.append("missing_stability")
    else:
        comparisons = stability.get("comparisons", [])
        if len(comparisons) != len(STABILITY_COUNTS) - 1:
            errors.append("stability_comparison_count_drift")
        for comparison in comparisons:
            if comparison.get("passed") is not True:
                errors.append("stability_bound_exceeded")
        if stability.get("bound_rule") != (
            "bottleneck_distance <= 2*sin(pi/coarse_count) (adjacent-chord Hausdorff bound)"
        ):
            errors.append("stability_bound_rule_drift")

    alignment = report.get("alignment")
    if not isinstance(alignment, Mapping):
        errors.append("missing_alignment")
    else:
        matched = alignment.get("matched", {})
        control = alignment.get("shuffled_control", {})
        if not (float(matched.get("rho_geo", -1.0)) >= ALIGNMENT_MIN_RHO):
            errors.append("alignment_below_minimum")
        if not (float(matched.get("rho_geo", -1.0)) > float(control.get("rho_geo", 2.0))):
            errors.append("alignment_control_ordering_drifted")
        if alignment.get("passed") is not True:
            errors.append("alignment_not_passed")

    serialized = json.dumps(report, sort_keys=True).lower()
    for marker in FORBIDDEN_MARKERS:
        if marker in serialized:
            errors.append(f"prohibited_marker:{marker}")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "gate_count": len(GATE_IDS),
        "passed": report.get("passed"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    report = build_geometry_diagnostics_report()
    validation = validate_geometry_diagnostics_report(report)
    payload = {"report": report, "validation": validation}
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        if args.output.exists():
            raise SystemExit("report output must be absent")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if not validation["valid"]:
        raise SystemExit(1)
    return 0


def validate_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a geometry diagnostics report.")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if isinstance(report, Mapping) and "report" in report and "validation" in report:
        report = report["report"]
    validation = validate_geometry_diagnostics_report(report)
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0 if validation["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
