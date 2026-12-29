from __future__ import annotations

import json

import pytest

from neural_geometry.metric_reports import (
    build_metric_report,
    build_synthetic_experiment_summary,
    build_synthetic_report_package,
    build_synthetic_sensitivity_report_package,
    build_synthetic_sensitivity_summary,
    main,
    projection_shadow,
    validate_report_package,
    validate_sensitivity_report_package,
    write_report_package,
    write_sensitivity_report_package,
)
from neural_geometry.sno_metrics import validate_canonical_sno_metrics
from neural_geometry.synthetic_fixtures import build_fixture


def test_projection_shadow_is_zero_for_scaled_identical_distances() -> None:
    score = projection_shadow([2.0, 4.0, 6.0], [1.0, 2.0, 3.0])

    assert score["value"] == pytest.approx(0.0)
    assert score["scale_fit"] == pytest.approx(2.0)


def test_metric_report_passes_circle_fixture() -> None:
    report = build_metric_report(build_fixture("circle", count=8, seed=0))

    assert report["schema_version"] == "sno.metric_report.v0"
    assert report["evidence_class"] == "SYNTHETIC_METRIC_SANITY"
    assert report["gate"]["passed"] is True
    assert report["canonical_metrics"]["schema_version"] == "sno.canonical_metrics.v0"
    assert report["canonical_metrics"]["metrics"]["PSE"]["name"] == "Projection Shadow Error"
    assert report["canonical_metrics"]["metrics"]["PSE"]["direction"] == "lower_is_better"
    assert report["canonical_metrics"]["metrics"]["PS"]["direction"] == "higher_is_better"
    assert report["canonical_metrics"]["metrics"]["LGD"]["name"] == "Local Geodesic Distortion"
    assert report["canonical_metrics"]["metrics"]["LGDisc"]["name"] == "Local Guidance Discordance"
    assert report["canonical_metrics"]["metrics"]["SO"]["name"] == "Structural Observability"
    assert report["projection_shadow"]["value"] < 0.2
    assert report["projection_shadow"]["alias_of"] == "canonical_metrics.metrics.PSE"
    assert report["distance_correlation"]["spearman"] == pytest.approx(1.0)
    assert report["topology_preservation"]["preserved"] is True
    assert validate_canonical_sno_metrics(report["canonical_metrics"])["valid"] is True


def test_metric_report_passes_line_fixture() -> None:
    report = build_metric_report(build_fixture("line", count=8, seed=0))

    assert report["gate"]["passed"] is True
    assert report["projection_shadow"]["value"] == pytest.approx(0.0)


def test_metric_report_passes_tree_fixture() -> None:
    report = build_metric_report(build_fixture("tree", count=7, seed=0))

    assert report["gate"]["passed"] is True
    assert report["observer_frame"]["metric"] == "tree_shortest_path_distance"


def test_metric_report_fails_destructive_projection_control() -> None:
    report = build_metric_report(build_fixture("destructive_projection", count=8, seed=0))

    assert report["gate"]["passed"] is False
    assert report["projection_shadow"]["value"] > 0.35
    assert report["canonical_metrics"]["metrics"]["PSE"]["value"] > 0.35
    assert report["topology_preservation"]["preserved"] is False


def test_canonical_metric_validator_rejects_direction_confusion() -> None:
    report = build_metric_report(build_fixture("circle", count=8, seed=0))
    payload = json.loads(json.dumps(report["canonical_metrics"]))
    payload["metrics"]["PSE"]["direction"] = "higher_is_better"

    with pytest.raises(ValueError, match="PSE direction"):
        validate_canonical_sno_metrics(payload)


def test_canonical_metric_validator_rejects_stale_derived_score() -> None:
    report = build_metric_report(build_fixture("circle", count=8, seed=0))
    payload = json.loads(json.dumps(report["canonical_metrics"]))
    payload["metrics"]["PS"]["value"] = 0.0

    with pytest.raises(ValueError, match="PS must equal"):
        validate_canonical_sno_metrics(payload)


def test_canonical_metric_validator_rejects_stale_structural_observability() -> None:
    report = build_metric_report(build_fixture("circle", count=8, seed=0))
    payload = json.loads(json.dumps(report["canonical_metrics"]))
    payload["metrics"]["SO"]["value"] = 0.0

    with pytest.raises(ValueError, match="SO must equal"):
        validate_canonical_sno_metrics(payload)


def test_metric_report_package_validates_canonical_metrics(tmp_path) -> None:
    summary = build_synthetic_experiment_summary(seed=0)
    package = build_synthetic_report_package(summary)
    write_report_package(package, tmp_path)

    validation = validate_report_package(tmp_path)

    assert validation["valid"] is True


def test_metric_report_package_rejects_tampered_positive_case(tmp_path) -> None:
    summary = build_synthetic_experiment_summary(seed=0)
    package = build_synthetic_report_package(summary)
    package["source_summary"]["cases"][0]["actual_gate_passed"] = False
    write_report_package(package, tmp_path)

    with pytest.raises(ValueError, match="case has wrong actual gate"):
        validate_report_package(tmp_path)


def test_sensitivity_report_package_validates_canonical_metrics(tmp_path) -> None:
    summary = build_synthetic_sensitivity_summary(seeds=(0,))
    package = build_synthetic_sensitivity_report_package(summary)
    write_sensitivity_report_package(package, tmp_path)

    validation = validate_sensitivity_report_package(tmp_path)

    assert validation["valid"] is True


def test_metric_report_cli_writes_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "metric.json"
    main(["--fixture", "line", "--count", "8", "--output", str(output)])

    payload = json.loads(output.read_text())
    assert payload["input_fixture_id"] == "synthetic_line_n8_seed0"
    assert payload["gate"]["passed"] is True
