from __future__ import annotations

import copy
import math
from pathlib import Path

import pytest

from neural_geometry.benchmark_contracts import validate_cross_split_prompt_text_uniqueness
from neural_geometry.capacity_jump_analysis_runner_contract import (
    family_label_permutation_max_stat_pvalues,
    leave_one_template_out_shape_error,
)
from neural_geometry.cyclic_benchmark_gates import layer_separation_pass, prompt_set_cluster_effect
from neural_geometry.cyclic_sno_metric_bridge import build_full_rank_formal_v1_target_vector
from neural_geometry.oster_active_tomography import (
    OBSERVATION_ACCURACY,
    build_oster_active_tomography_benchmark,
    evaluate_action,
    posterior_distribution,
    entropy,
)
from neural_geometry.signature_fidelity_mfkan_surrogate import (
    fit_feature_bounds,
    mfkan_feature_lift,
    ridge_fit_one_vs_rest,
)
from neural_geometry.signature_fidelity_point_field_observer import (
    fit_point_field_reference,
    transform_point_field_rows,
)
from neural_geometry.tomographic_feature_mfkan_observer import _comparison_for_split

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_cross_split_prompt_text_firewall_catches_compass_octants_alias_duplicate() -> None:
    report = validate_cross_split_prompt_text_uniqueness(
        REPO_ROOT,
        [
            {"prompt_set_id": "compass_octants_v0", "split_role": "CALIBRATION"},
            {"prompt_set_id": "compass_octants_fullword_v0", "split_role": "PRIMARY_EVALUATION"},
        ],
    )
    assert report["valid"] is False
    assert any(err.startswith("duplicate_prompt_sequence:") for err in report["errors"])
    assert report["cross_split_shared_text_count"] > 0


def test_cross_split_prompt_text_firewall_passes_disjoint_prompt_sets() -> None:
    report = validate_cross_split_prompt_text_uniqueness(
        REPO_ROOT,
        [
            {"prompt_set_id": "weekdays_v0", "split_role": "METRIC_TRAINING"},
            {"prompt_set_id": "months_v0", "split_role": "PRIMARY_EVALUATION"},
        ],
    )
    assert report["valid"] is True
    assert report["cross_split_shared_text_count"] == 0


def test_full_rank_formal_v1_target_vector_avoids_pse_lgd_duplication() -> None:
    expected = [1.0, 2.0, 3.0, 1.0, 2.0, 1.0]
    observed = [1.05, 2.5, 2.8, 0.95, 2.2, 1.3]
    neighbor_mask = [True, False, False, True, False, True]
    vec = build_full_rank_formal_v1_target_vector(
        expected_distances=expected,
        observed_distances=observed,
        neighbor_mask=neighbor_mask,
        scale_fit=1.0,
        local_radius=1.0,
    )
    assert vec["PSE_v1"] != vec["LGD_v1"]
    assert 0.0 <= vec["Spearman_fidelity"] <= 1.0
    assert 0.0 <= vec["neighbor_edge_recall"] <= 1.0


def test_point_field_transform_is_invariant_to_query_batch_size() -> None:
    def _row(val: float) -> dict:
        return {
            "feature_family_values": {
                "compatibility": {"top_compatibility": val, "compatible_frame_count": 2},
                "open_set": {"novelty_reasons": ["a"] if val < 0.5 else []},
                "residual": {"best_unexplained_residual_share": 1.0 - val, "low_margin_competition_present": False, "transition_volatility": 0.2},
                "structural_signature": {"best_full_r2": val},
            },
            "uncertainty": {"compatibility_margin": 0.2},
        }

    train_rows = [_row(0.1), _row(0.3), _row(0.6), _row(0.9)]
    query_a = _row(0.4)
    query_b = _row(0.85)
    ref = fit_point_field_reference(train_rows, k=2)
    single = transform_point_field_rows([query_a], ref)[0]
    batched = transform_point_field_rows([query_a, query_b], ref)[0]
    assert single == pytest.approx(batched)


def test_mfkan_feature_lift_preserves_count_features_with_train_bounds() -> None:
    train_vecs = [[0.2, 1.0, 0.1, 0.0], [0.8, 5.0, 0.4, 4.0], [0.9, 8.0, 0.5, 7.0]]
    bounds = fit_feature_bounds(train_vecs)
    lifted_low = mfkan_feature_lift([0.5, 2.0, 0.2, 1.0], feature_bounds=bounds)
    lifted_high = mfkan_feature_lift([0.5, 7.0, 0.2, 6.0], feature_bounds=bounds)
    assert lifted_low != lifted_high  # Previously both clipped to 1.0!


def test_ridge_intercept_is_not_shrunk_toward_zero() -> None:
    # Constant features with label == TARGET_LABELS[0]: intercept should stay ~1.0 even at large ridge
    features = [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
    labels = ["current_frame_compatible"] * 4
    weights = ridge_fit_one_vs_rest(features, labels, ridge=1000.0)
    assert weights["current_frame_compatible"][0] == pytest.approx(1.0, abs=1e-6)


def test_cyclic_cluster_effect_not_swamped_by_euclidean_scale() -> None:
    # Huge Euclidean scale (100x) with tiny negative cosine margin should NOT produce effect ~10.0
    summary = {
        "layer_index": 12,
        "structure_neighbor_cosine_distance_mean": 0.5,
        "non_neighbor_cosine_distance_mean": 0.6,
        "structure_neighbor_euclidean_distance_mean": 90.0,
        "non_neighbor_euclidean_distance_mean": 100.0,
    }
    res = layer_separation_pass(summary)
    effect = prompt_set_cluster_effect([res])
    # Both cosine margin (0.1) and normalized Euclidean margin (10/100 = 0.1) are O(0.1)
    assert effect == pytest.approx(0.1, abs=1e-6)


def test_oster_active_tomography_bayesian_eig_strictly_nonnegative() -> None:
    candidates = {
        "c1": {("a", "b"), ("b", "c")},
        "c2": {("a", "b"), ("c", "d")},
        "c3": {("b", "c"), ("c", "d")},
    }
    prior = posterior_distribution(candidates, positive_edges=set(), negative_edges=set())
    ev = evaluate_action(
        candidates,
        hidden_edges={("a", "b"), ("b", "c")},
        positive_edges=set(),
        negative_edges=set(),
        prior_probabilities=prior,
        prior_entropy=entropy(prior),
        query_edge=("b", "c"),
        action_identifier="query_action_000",
    )
    assert ev["expected_entropy_reduction"] >= 0.0
    assert 0.0 < OBSERVATION_ACCURACY < 1.0
    report = build_oster_active_tomography_benchmark()
    for fixture in report["fixtures"]:
        for rec in fixture["records"]:
            assert rec["uncertainty"]["confidence_score"] not in (0.92, 0.88)


def test_tomographic_feature_mfkan_fails_closed_when_baseline_missing() -> None:
    comp = _comparison_for_split(
        {"accuracy": 0.9, "brier_score": 0.1},
        {"evaluation_reports": {"test_heldout_model": []}},
        "test_heldout_model",
    )
    assert comp["baseline_missing_fail_closed"] is True
    assert comp["beats_nearest_centroid_accuracy"] is False
    assert comp["beats_nearest_centroid_brier"] is False
    assert comp["accuracy_minus_nearest_centroid"] is None


def test_capacity_jump_coupled_label_permutation_and_loto_shape_error() -> None:
    # Structured 7-cycle across 3 templates should yield low p-value under coupled family permutation
    base_indices = list(range(7))
    expected_dists = []
    for i in range(7):
        for j in range(i + 1, 7):
            d = abs(i - j)
            expected_dists.append(float(min(d, 7 - d)))
    obs_templates = [
        [d * 0.5 + 0.02 * (k % 3) for k, d in enumerate(expected_dists)],
        [d * 0.6 + 0.01 * (k % 5) for k, d in enumerate(expected_dists)],
        [d * 0.55 + 0.015 * (k % 2) for k, d in enumerate(expected_dists)],
    ]
    pvals = family_label_permutation_max_stat_pvalues(
        {
            "cell_cycle": {
                "family_id": "weekdays",
                "structure": {"type": "cycle", "cycle_size": 7},
                "label_count": 7,
                "observed_distance_vectors": obs_templates,
                "positive_indices": base_indices,
            }
        },
        resample_count=200,
        seed=42,
    )
    assert pvals["cell_cycle"] <= 0.05

    loto_err = leave_one_template_out_shape_error([expected_dists] * 3, obs_templates)
    assert 0.0 <= loto_err < 0.25
