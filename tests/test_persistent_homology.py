from __future__ import annotations

import math

import numpy as np
import pytest

from neural_geometry.persistent_homology import (
    BOTTLENECK_SCHEMA_VERSION,
    PERSISTENT_HOMOLOGY_SCHEMA_VERSION,
    bottleneck_distance,
    known_geometry_persistence_suite,
    pairwise_euclidean_distances,
    vietoris_rips_persistence,
)


def _circle(count: int = 8) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    return np.column_stack([np.cos(angles), np.sin(angles)])


def test_known_geometry_persistence_suite_passes() -> None:
    suite = known_geometry_persistence_suite()
    assert suite["passed"] is True
    assert suite["case_count"] == 4
    by_kind = {case["fixture_kind"]: case for case in suite["cases"]}
    assert by_kind["circle"]["actual_beta_1"] == 1
    assert by_kind["line"]["actual_beta_1"] == 0
    assert by_kind["tree"]["actual_beta_1"] == 0
    assert by_kind["destructive_projection"]["actual_beta_1"] == 0


def test_vietoris_rips_circle_and_line_betti_numbers() -> None:
    circle = vietoris_rips_persistence(_circle(8), max_dim=1, max_edge_length=1.05)
    assert circle["schema_version"] == PERSISTENT_HOMOLOGY_SCHEMA_VERSION
    assert circle["betti_numbers"] == {"0": 1, "1": 1}
    assert circle["simplex_counts"]["2"] == 0
    assert {item["dimension"] for item in circle["essential"]} == {0, 1}

    line = vietoris_rips_persistence(
        np.column_stack([np.arange(6, dtype=float), np.zeros(6)]),
        max_dim=1,
        max_edge_length=1.05,
    )
    assert line["betti_numbers"] == {"0": 1, "1": 0}


def test_vietoris_rips_full_complex_is_deterministic_and_has_finite_pairs() -> None:
    points = np.column_stack([np.arange(6, dtype=float), np.zeros(6)])
    first = vietoris_rips_persistence(points, max_dim=1)
    second = vietoris_rips_persistence(points, max_dim=1)
    assert first == second
    assert first["betti_numbers"] == {"0": 1, "1": 0}
    assert len(first["pairs"]) >= 5
    assert all(pair["lifetime"] >= 0.0 for pair in first["pairs"])
    matrices = pairwise_euclidean_distances(points)
    assert matrices.shape == (6, 6)
    assert matrices[0, 5] == 5.0


def test_vietoris_rips_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        vietoris_rips_persistence(np.zeros((1, 2)))
    with pytest.raises(ValueError):
        vietoris_rips_persistence(
            distance_matrix=np.asarray([[0.0, 1.0], [0.0, 0.0]])
        )
    with pytest.raises(ValueError):
        vietoris_rips_persistence(
            distance_matrix=np.asarray([[0.0, -1.0], [-1.0, 0.0]])
        )
    with pytest.raises(ValueError):
        vietoris_rips_persistence(
            distance_matrix=np.asarray([[0.0, 1.0], [1.0, 0.0]]),
            max_edge_length=-1.0,
        )
    with pytest.raises(ValueError):
        vietoris_rips_persistence(
            distance_matrix=np.asarray([[0.0, float("nan")], [float("nan"), 0.0]])
        )


def test_bottleneck_distance_identity_diagonal_and_sensitivity() -> None:
    diagram = [(0.0, 2.0), (0.5, 1.5)]
    identical = bottleneck_distance(diagram, diagram)
    assert identical["schema_version"] == BOTTLENECK_SCHEMA_VERSION
    assert identical["distance"] == 0.0

    # Matching one essential interval to the diagonal costs (death - birth) / 2.
    one_to_empty = bottleneck_distance([(0.0, 2.0)], [])
    assert one_to_empty["distance"] == pytest.approx(1.0)

    # An extra short interval can be absorbed by the diagonal.
    extra = bottleneck_distance([(0.0, 2.0)], [(0.0, 2.0), (0.4, 0.5)])
    assert extra["distance"] == pytest.approx(0.05)

    moved = bottleneck_distance([(0.0, 2.0)], [(0.1, 2.0)])
    assert moved["distance"] == pytest.approx(0.1)


def test_bottleneck_distance_rejects_infinite_or_reversed_intervals() -> None:
    with pytest.raises(ValueError):
        bottleneck_distance([(0.0, float("inf"))], [])
    with pytest.raises(ValueError):
        bottleneck_distance([(2.0, 1.0)], [])
