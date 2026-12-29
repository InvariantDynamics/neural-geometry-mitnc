from __future__ import annotations

import json

import pytest

from neural_geometry.synthetic_fixtures import build_fixture, main


def test_circle_fixture_is_deterministic_and_frame_indexed() -> None:
    first = build_fixture("circle", count=8, seed=0)
    second = build_fixture("circle", count=8, seed=0)

    assert first == second
    assert first["schema_version"] == "sno.synthetic_fixture_report.v0"
    assert first["observer_frame"]["projection"] == "identity"
    assert first["distance_preservation_spearman"] > 0.95
    assert first["evidence_class"] == "SYNTHETIC_METRIC_SANITY"


def test_line_fixture_preserves_line_distances() -> None:
    report = build_fixture("line", count=8, seed=0)

    assert report["expected_geometry"] == "line"
    assert report["distance_preservation_spearman"] == pytest.approx(1.0)
    assert report["points"][0] == [0.0, 0.0]
    assert report["points"][-1] == [7.0, 0.0]


def test_tree_fixture_uses_tree_graph_distances_as_golden_geometry() -> None:
    report = build_fixture("tree", count=7, seed=0)

    assert report["expected_geometry"] == "balanced_binary_tree"
    assert report["observer_frame"]["metric"] == "tree_shortest_path_distance"
    assert report["distance_preservation_spearman"] == pytest.approx(1.0)
    assert report["expected_graph_distance_matrix"][3][4] == 2.0
    assert report["expected_graph_distance_matrix"][3][6] == 4.0


def test_destructive_projection_is_a_distortion_control() -> None:
    report = build_fixture("destructive_projection", count=8, seed=0)

    assert report["observer_frame"]["projection"] == "x_axis"
    assert report["expected_result"] == "distortion_control"
    assert report["distance_preservation_spearman"] < 0.8


def test_fixture_rejects_too_few_points() -> None:
    with pytest.raises(ValueError, match="at least four points"):
        build_fixture("circle", count=3, seed=0)


def test_synthetic_fixture_cli_writes_json(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "circle.json"
    main(["--fixture", "circle", "--count", "8", "--output", str(output)])

    payload = json.loads(output.read_text())
    assert payload["fixture_id"] == "synthetic_circle_n8_seed0"
    assert "prompt_text" not in payload
