from __future__ import annotations

import math

import numpy as np
import pytest

from neural_geometry.behavior_manifold import (
    BEHAVIOR_GEOMETRY_SCHEMA_VERSION,
    behavior_distance_matrix,
    fisher_rao_distance,
    hellinger_distance,
    isomap_geodesic_distances,
    normalize_distribution,
    rho_geo,
)


def test_distribution_validation_and_hellinger_fisher_endpoints() -> None:
    assert np.allclose(normalize_distribution([2.0, 2.0]), [0.5, 0.5])
    with pytest.raises(ValueError):
        normalize_distribution([0.0, 0.0])
    with pytest.raises(ValueError):
        normalize_distribution([-1.0, 2.0])
    with pytest.raises(ValueError):
        hellinger_distance([1.0, 0.0], [1.0, 0.0, 0.0])

    identical = [0.2, 0.3, 0.5]
    assert hellinger_distance(identical, identical) == pytest.approx(0.0)
    assert fisher_rao_distance(identical, identical) == pytest.approx(0.0)
    assert hellinger_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert fisher_rao_distance([1.0, 0.0], [0.0, 1.0]) == pytest.approx(math.pi / 2.0)
    assert 0.0 <= hellinger_distance([0.8, 0.2], [0.2, 0.8]) <= 1.0
    assert 0.0 <= fisher_rao_distance([0.8, 0.2], [0.2, 0.8]) <= math.pi / 2.0


def test_behavior_distance_matrix_is_symmetric_with_zero_diagonal() -> None:
    distributions = [[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]]
    matrix = behavior_distance_matrix(distributions, metric="hellinger")
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 0.0)
    assert matrix[0, 2] > matrix[0, 1] > 0.0
    fisher = behavior_distance_matrix(distributions, metric="fisher_rao")
    assert np.allclose(fisher, fisher.T)
    assert fisher[0, 2] > fisher[0, 1] > 0.0
    with pytest.raises(ValueError):
        behavior_distance_matrix(distributions, metric="unsupported")


def test_isomap_recovers_line_geodesics_and_fails_closed_when_disconnected() -> None:
    line = np.column_stack([np.arange(4, dtype=float), np.zeros(4)])
    geodesic = isomap_geodesic_distances(line, neighbors=1)
    assert np.allclose(geodesic, np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]))
    with pytest.raises(ValueError):
        isomap_geodesic_distances(line, neighbors=0)
    with pytest.raises(ValueError):
        isomap_geodesic_distances(line, neighbors=4)

    disconnected = np.asarray([[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]])
    with pytest.raises(ValueError, match="disconnected"):
        isomap_geodesic_distances(disconnected, neighbors=1)


def test_rho_geo_tracks_monotone_behavior_geometry() -> None:
    activation = np.column_stack([np.arange(4, dtype=float), np.zeros(4)])
    # Two-point distributions parameterized so Hellinger distance is strictly
    # increasing with |i - j| (arcsin(sqrt(t)) = i * 0.1).
    t_values = [math.sin(index * 0.1) ** 2 for index in range(4)]
    behaviors = [[1.0 - value, value] for value in t_values]
    report = rho_geo(activation, behaviors)
    assert report["schema_version"] == BEHAVIOR_GEOMETRY_SCHEMA_VERSION
    assert report["pair_count"] == 6
    assert report["rho_geo"] == pytest.approx(1.0)
    assert report["pearson"] > 0.9

    fisher_report = rho_geo(activation, behaviors, behavior_metric="fisher_rao")
    assert fisher_report["rho_geo"] == pytest.approx(1.0)

    geodesic_report = rho_geo(activation, behaviors, neighbors=1)
    assert geodesic_report["activation_distance_method"] == "isomap_geodesic"
    assert geodesic_report["rho_geo"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        rho_geo(activation[:2], behaviors[:2])
    with pytest.raises(ValueError):
        rho_geo(activation, behaviors[:3])
