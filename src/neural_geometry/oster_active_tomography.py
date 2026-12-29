from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.oster_object_model_contract import build_oster_object_model_contract, validate_oster_object_model_contract, validate_oster_record
from neural_geometry.oster_synthetic_partial_geography_benchmark import dict_value, graph_fingerprint, list_value, raw_payload_policy, score_margin
from neural_geometry.oster_synthetic_reconstruction_ladder import REQUIRED_FIXTURES, fixture_specs
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


OSTER_ACTIVE_TOMOGRAPHY_SCHEMA_VERSION = "sno.oster_active_tomography_benchmark.v0"
OSTER_ACTIVE_TOMOGRAPHY_EVIDENCE_CLASS = "OSTER_ACTIVE_TOMOGRAPHY_BENCHMARK"
OSTER_ACTIVE_TOMOGRAPHY_CLAIM_CLASSIFICATION = "oster_active_tomography_benchmark_not_research_evidence"
OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_SCHEMA_VERSION = "sno.oster_active_tomography_benchmark_validation.v0"
OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_EVIDENCE_CLASS = "OSTER_ACTIVE_TOMOGRAPHY_BENCHMARK_VALIDATION"
OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_CLAIM_CLASSIFICATION = "oster_active_tomography_benchmark_validation_not_research_evidence"


ACTIVE_POLICY_ID = "max_expected_entropy_reduction_v0"
RANDOM_BASELINE_ID = "mean_over_available_observation_actions_control_v0"
# Exact observation accuracy implied by exp(+1) match / exp(-1) mismatch Boltzmann likelihood
OBSERVATION_ACCURACY = math.exp(1.0) / (math.exp(1.0) + math.exp(-1.0))


def action_ids_for_space(edges: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    return {edge: f"query_action_{index:03d}" for index, edge in enumerate(edges)}


def candidate_ids(candidates: dict[str, set[tuple[str, str]]]) -> list[str]:
    return sorted(candidates)


def _raw_entropy(probabilities: dict[str, float]) -> float:
    return -sum(probability * math.log2(probability) for probability in probabilities.values() if probability > 0.0)


def entropy(probabilities: dict[str, float]) -> float:
    return round(_raw_entropy(probabilities), 6)


def _raw_posterior_distribution(
    candidates: dict[str, set[tuple[str, str]]],
    *,
    positive_edges: set[tuple[str, str]],
    negative_edges: set[tuple[str, str]],
) -> dict[str, float]:
    weighted: list[tuple[str, float]] = []
    for candidate_id, candidate_edges in sorted(candidates.items()):
        positive_matches = sum(1 for observed_edge in positive_edges if observed_edge in candidate_edges)
        negative_matches = sum(1 for absent_edge in negative_edges if absent_edge not in candidate_edges)
        positive_misses = len(positive_edges) - positive_matches
        negative_misses = len(negative_edges) - negative_matches
        consistency_score = positive_matches + negative_matches - positive_misses - negative_misses
        weighted.append((candidate_id, math.exp(consistency_score)))
    normalizer = sum(weight for _, weight in weighted)
    return {candidate_id: weight / normalizer for candidate_id, weight in weighted}


def posterior_distribution(
    candidates: dict[str, set[tuple[str, str]]],
    *,
    positive_edges: set[tuple[str, str]],
    negative_edges: set[tuple[str, str]],
) -> dict[str, float]:
    return {k: round(v, 6) for k, v in _raw_posterior_distribution(candidates, positive_edges=positive_edges, negative_edges=negative_edges).items()}


def update_posterior(
    candidates: dict[str, set[tuple[str, str]]],
    *,
    positive_edges: set[tuple[str, str]],
    negative_edges: set[tuple[str, str]],
    query_edge: tuple[str, str],
    edge_present: bool,
) -> dict[str, float]:
    updated_positive = set(positive_edges)
    updated_negative = set(negative_edges)
    if edge_present:
        updated_positive.add(query_edge)
    else:
        updated_negative.add(query_edge)
    return posterior_distribution(candidates, positive_edges=updated_positive, negative_edges=updated_negative)


def action_space(candidates: dict[str, set[tuple[str, str]]], *, positive_edges: set[tuple[str, str]], negative_edges: set[tuple[str, str]]) -> list[tuple[str, str]]:
    union_edges = set().union(*candidates.values()) if candidates else set()
    return sorted(union_edges - positive_edges - negative_edges)


def edge_presence_probability(candidates: dict[str, set[tuple[str, str]]], probabilities: dict[str, float], query_edge: tuple[str, str]) -> float:
    """Bayesian-consistent predictive P(obs=1) under the Boltzmann observation model."""
    prob_present = sum(
        probabilities.get(candidate_id, 0.0)
        * (OBSERVATION_ACCURACY if query_edge in candidate_edges else (1.0 - OBSERVATION_ACCURACY))
        for candidate_id, candidate_edges in candidates.items()
    )
    return prob_present


def evaluate_action(
    candidates: dict[str, set[tuple[str, str]]],
    *,
    hidden_edges: set[tuple[str, str]],
    positive_edges: set[tuple[str, str]],
    negative_edges: set[tuple[str, str]],
    prior_probabilities: dict[str, float],
    prior_entropy: float,
    query_edge: tuple[str, str],
    action_identifier: str,
) -> dict[str, Any]:
    raw_prior = _raw_posterior_distribution(
        candidates, positive_edges=positive_edges, negative_edges=negative_edges
    )
    raw_prior_entropy = _raw_entropy(raw_prior)
    present_probability = edge_presence_probability(candidates, raw_prior, query_edge)
    raw_present_posterior = _raw_posterior_distribution(
        candidates,
        positive_edges=set(positive_edges) | {query_edge},
        negative_edges=negative_edges,
    )
    raw_absent_posterior = _raw_posterior_distribution(
        candidates,
        positive_edges=positive_edges,
        negative_edges=set(negative_edges) | {query_edge},
    )
    present_entropy = _raw_entropy(raw_present_posterior)
    absent_entropy = _raw_entropy(raw_absent_posterior)
    expected_posterior_entropy = (present_probability * present_entropy) + ((1.0 - present_probability) * absent_entropy)
    actual_edge_present = query_edge in hidden_edges
    raw_actual_posterior = raw_present_posterior if actual_edge_present else raw_absent_posterior
    raw_actual_entropy = present_entropy if actual_edge_present else absent_entropy
    return {
        "action_id": action_identifier,
        "action_edge_rendered": False,
        "policy_id": ACTIVE_POLICY_ID,
        "candidate_presence_probability": round(present_probability, 6),
        "expected_posterior_entropy": round(expected_posterior_entropy, 6),
        "expected_entropy_reduction": round(max(0.0, raw_prior_entropy - expected_posterior_entropy), 6),
        "actual_edge_presence": actual_edge_present,
        "actual_posterior_entropy": round(raw_actual_entropy, 6),
        "actual_entropy_reduction": round(raw_prior_entropy - raw_actual_entropy, 6),
        "posterior_if_present": {k: round(v, 6) for k, v in raw_present_posterior.items()},
        "posterior_if_absent": {k: round(v, 6) for k, v in raw_absent_posterior.items()},
        "actual_posterior": {k: round(v, 6) for k, v in raw_actual_posterior.items()},
    }


def select_active_action(
    candidates: dict[str, set[tuple[str, str]]],
    *,
    hidden_edges: set[tuple[str, str]],
    positive_edges: set[tuple[str, str]],
    negative_edges: set[tuple[str, str]],
    prior_probabilities: dict[str, float],
    prior_entropy: float,
) -> tuple[tuple[str, str], dict[str, Any], list[dict[str, Any]]]:
    query_edges = action_space(candidates, positive_edges=positive_edges, negative_edges=negative_edges)
    action_ids = action_ids_for_space(query_edges)
    evaluations = [
        evaluate_action(
            candidates,
            hidden_edges=hidden_edges,
            positive_edges=positive_edges,
            negative_edges=negative_edges,
            prior_probabilities=prior_probabilities,
            prior_entropy=prior_entropy,
            query_edge=query_edge,
            action_identifier=action_ids[query_edge],
        )
        for query_edge in query_edges
    ]
    query_edges_by_action_id = {identifier: query_edge for query_edge, identifier in action_ids.items()}
    selected = sorted(evaluations, key=lambda item: (-float(item["expected_entropy_reduction"]), str(item["action_id"])))[0]
    return query_edges_by_action_id[str(selected["action_id"])], selected, evaluations


def top_candidate(probabilities: dict[str, float]) -> str:
    return sorted(probabilities, key=lambda candidate_id: (-probabilities[candidate_id], candidate_id))[0]


def rank_from_probabilities(probabilities: dict[str, float], candidates: dict[str, set[tuple[str, str]]], *, heldout_edges: set[tuple[str, str]]) -> list[dict[str, Any]]:
    rankings: list[dict[str, Any]] = []
    for candidate_id in candidate_ids(candidates):
        candidate_edges = candidates[candidate_id]
        heldout_hits = heldout_edges & candidate_edges
        rankings.append(
            {
                "candidate_geometry_id": candidate_id,
                "assembly_method": "active_entropy_posterior_ranking_v0",
                "posterior_probability": round(probabilities[candidate_id], 6),
                "heldout_edge_recall": round(len(heldout_hits) / len(heldout_edges), 6) if heldout_edges else 0.0,
                "fingerprint": graph_fingerprint(candidate_edges),
                "candidate_edges_rendered": False,
            }
        )
    return sorted(rankings, key=lambda item: (-float(item["posterior_probability"]), str(item["candidate_geometry_id"])))


def common_observer_frame(fixture_id: str, *, component: str, projection_operator: str, measurement_operator: str) -> dict[str, Any]:
    return {
        "model_id": "synthetic_active_tomography_v0",
        "run_id": f"oster_active_tomography_{fixture_id}_run_v0",
        "prompt_family": "synthetic_active_partial_geometry_probe",
        "layer_or_state_index": 0,
        "token_or_time_index": 0,
        "component": component,
        "projection_operator": projection_operator,
        "metric_family": "candidate_entropy_reduction",
        "measurement_operator": measurement_operator,
    }


def common_provenance(fixture_id: str, source_record_ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "source_record_ids": source_record_ids or [],
        "source_manifest_ids": [f"oster_active_tomography_{fixture_id}_manifest_v0"],
        "producer": "neural_geometry.oster_active_tomography",
        "code_version_ref": "repo_worktree",
        "artifact_hashes": {},
    }


def common_uncertainty(*, coverage_fraction: float, confidence_score: float, missingness_policy: str) -> dict[str, Any]:
    return {
        "measurement_uncertainty": round(1.0 - confidence_score, 6),
        "coverage_fraction": round(coverage_fraction, 6),
        "missingness_policy": missingness_policy,
        "confidence_score": round(confidence_score, 6),
    }


def common_record_fields(
    *,
    fixture_id: str,
    object_type: str,
    record_id: str,
    structure_status: str,
    observer_frame: dict[str, Any],
    provenance: dict[str, Any],
    uncertainty: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": "sno.oster_record.v0",
        "object_type": object_type,
        "record_id": record_id,
        "created_at": utc_timestamp(),
        "evidence_class": "OSTER_ACTIVE_TOMOGRAPHY_RECORD",
        "claim_classification": "oster_active_tomography_record_not_research_evidence",
        "observer_frame": observer_frame,
        "provenance": provenance,
        "uncertainty": uncertainty,
        "raw_payload_policy": raw_payload_policy(),
        "structure_status": structure_status,
        "limitations": [
            "not research evidence",
            "not true latent geometry",
            f"synthetic active tomography fixture {fixture_id} only; no model, behavior, steering, production, or quantum validity",
        ],
    }


def build_active_records(
    fixture_id: str,
    spec: dict[str, Any],
    *,
    selected_edge: tuple[str, str],
    selected: dict[str, Any],
    prior_rankings: list[dict[str, Any]],
    posterior_rankings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    initial_edges = set(spec["destructive_observed_edges"])
    hidden_edges = set(spec["hidden_edges"])
    active_positive_edges = set(initial_edges)
    if selected_edge in hidden_edges:
        active_positive_edges.add(selected_edge)
    coverage = len(active_positive_edges) / len(hidden_edges) if hidden_edges else 0.0
    prior_attempt = {
        **common_record_fields(
            fixture_id=fixture_id,
            object_type="ReconstructionAttempt",
            record_id=f"reconstruction_attempt_{fixture_id}_pre_active_ambiguous_v0",
            structure_status="inferred",
            observer_frame=common_observer_frame(
                fixture_id,
                component="graph_assembly_baseline",
                projection_operator="minimal_patch_before_active_query_v0",
                measurement_operator="candidate_entropy_before_active_query",
            ),
            provenance=common_provenance(fixture_id),
            uncertainty=common_uncertainty(
                coverage_fraction=len(initial_edges) / len(hidden_edges) if hidden_edges else 0.0,
                confidence_score=float(prior_rankings[0]["posterior_probability"]),
                missingness_policy="minimal_patch_intentionally_ambiguous_before_active_query",
            ),
        ),
        "reconstruction_attempt_id": f"reconstruction_attempt_{fixture_id}_pre_active_ambiguous_v0",
        "source_geographies": [],
        "candidate_geometry_ids": [item["candidate_geometry_id"] for item in prior_rankings],
        "method": "pre_active_entropy_posterior_ranking_v0",
        "status": "ambiguous_before_active_observation",
        "failure_modes": ["insufficient_partial_geography_coverage", "active_observation_required"],
    }
    observation = {
        **common_record_fields(
            fixture_id=fixture_id,
            object_type="TomographyObservation",
            record_id=f"observation_{fixture_id}_active_query_v0",
            structure_status="observed",
            observer_frame=common_observer_frame(
                fixture_id,
                component="synthetic_graph_edge_presence",
                projection_operator="active_entropy_selected_edge_query_v0",
                measurement_operator="active_edge_presence_observation",
            ),
            provenance=common_provenance(fixture_id, [str(prior_attempt["record_id"])]),
            uncertainty=common_uncertainty(
                coverage_fraction=coverage,
                confidence_score=round(OBSERVATION_ACCURACY, 6),
                missingness_policy="one_active_query_observed_remaining_edges_masked",
            ),
        ),
        "observation_id": f"observation_{fixture_id}_active_query_v0",
        "run_id": f"oster_active_tomography_{fixture_id}_run_v0",
        "model_id": "synthetic_active_tomography_v0",
        "prompt_id": f"synthetic_active_probe_{fixture_id}_v0",
        "component": "synthetic_graph_edge_presence",
        "projection_operator": "active_entropy_selected_edge_query_v0",
        "measurement_ref": {
            "measurement_kind": "edge_presence_summary",
            "selected_action_id": selected["action_id"],
            "selected_edge_rendered": False,
            "edge_presence_observed": selected["actual_edge_presence"],
        },
    }
    partial_geography = {
        **common_record_fields(
            fixture_id=fixture_id,
            object_type="PartialGeography",
            record_id=f"partial_geography_{fixture_id}_after_active_query_v0",
            structure_status="derived",
            observer_frame=common_observer_frame(
                fixture_id,
                component="synthetic_graph_patch_after_active_query",
                projection_operator="active_entropy_selected_edge_query_v0",
                measurement_operator="active_graph_patch_derivation",
            ),
            provenance=common_provenance(fixture_id, [str(observation["record_id"])]),
            uncertainty=common_uncertainty(
                coverage_fraction=coverage,
                confidence_score=float(posterior_rankings[0]["posterior_probability"]),
                missingness_policy="derived_from_minimal_patch_plus_one_active_query",
            ),
        ),
        "geography_id": f"partial_geography_{fixture_id}_after_active_query_v0",
        "observation_ids": [observation["observation_id"]],
        "local_chart_type": "graph_patch_after_active_query",
        "invariants": {
            "metric": graph_fingerprint(active_positive_edges),
            "topological": {
                "candidate_entropy_reduced": selected["actual_entropy_reduction"] > 0.0,
                "selected_edge_rendered": False,
            },
            "uncertainty": {
                "remaining_candidate_action_count": max(0, len(set().union(*spec["candidates"].values()) - active_positive_edges) if spec.get("candidates") else 0),
                "edge_values_rendered": False,
            },
        },
        "confidence": float(posterior_rankings[0]["posterior_probability"]),
    }
    candidate_records = [
        {
            **common_record_fields(
                fixture_id=fixture_id,
                object_type="CandidateGeometry",
                record_id=f"candidate_geometry_{fixture_id}_{item['candidate_geometry_id']}_after_active_query_v0",
                structure_status="inferred",
                observer_frame=common_observer_frame(
                    fixture_id,
                    component="candidate_graph_atlas_after_active_query",
                    projection_operator="active_entropy_posterior_ranking_v0",
                    measurement_operator="candidate_geometry_scoring_after_active_query",
                ),
                provenance=common_provenance(fixture_id, [str(partial_geography["record_id"])]),
                uncertainty=common_uncertainty(
                    coverage_fraction=coverage,
                    confidence_score=float(item["posterior_probability"]),
                    missingness_policy="candidate_scored_after_one_active_observation",
                ),
            ),
            "candidate_geometry_id": item["candidate_geometry_id"],
            "source_geographies": [partial_geography["geography_id"]],
            "geometry_type": "graph_atlas",
            "assembly_method": item["assembly_method"],
            "posterior_score": item["posterior_probability"],
            "validation_metrics": {
                "heldout_edge_recall": item["heldout_edge_recall"],
                "candidate_edges_rendered": False,
            },
        }
        for item in posterior_rankings
    ]
    posterior_attempt = {
        **common_record_fields(
            fixture_id=fixture_id,
            object_type="ReconstructionAttempt",
            record_id=f"reconstruction_attempt_{fixture_id}_after_active_query_v0",
            structure_status="inferred",
            observer_frame=common_observer_frame(
                fixture_id,
                component="active_graph_assembly_baseline",
                projection_operator="active_entropy_posterior_ranking_v0",
                measurement_operator="candidate_ranking_after_active_query",
            ),
            provenance=common_provenance(fixture_id, [str(partial_geography["record_id"])]),
            uncertainty=common_uncertainty(
                coverage_fraction=coverage,
                confidence_score=float(posterior_rankings[0]["posterior_probability"]),
                missingness_policy="heldout_edges_used_for_validation_not_active_selection",
            ),
        ),
        "reconstruction_attempt_id": f"reconstruction_attempt_{fixture_id}_after_active_query_v0",
        "source_geographies": [partial_geography["geography_id"]],
        "candidate_geometry_ids": [item["candidate_geometry_id"] for item in posterior_rankings],
        "method": "active_entropy_posterior_ranking_v0",
        "status": "active_observation_completed",
        "failure_modes": [],
    }
    return [prior_attempt, observation, partial_geography, *candidate_records, posterior_attempt]


def build_fixture_active_report(fixture_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    candidates = spec["candidates"]
    hidden_edges = set(spec["hidden_edges"])
    positive_edges = set(spec["destructive_observed_edges"])
    negative_edges: set[tuple[str, str]] = set()
    heldout_edges = set(spec["heldout_edges"])
    prior_probabilities = posterior_distribution(candidates, positive_edges=positive_edges, negative_edges=negative_edges)
    prior_entropy = entropy(prior_probabilities)
    selected_edge, selected, evaluations = select_active_action(
        candidates,
        hidden_edges=hidden_edges,
        positive_edges=positive_edges,
        negative_edges=negative_edges,
        prior_probabilities=prior_probabilities,
        prior_entropy=prior_entropy,
    )
    posterior_probabilities = selected["actual_posterior"]
    posterior_entropy = entropy(posterior_probabilities)
    prior_rankings = rank_from_probabilities(prior_probabilities, candidates, heldout_edges=heldout_edges)
    posterior_rankings = rank_from_probabilities(posterior_probabilities, candidates, heldout_edges=heldout_edges)
    random_actual_reductions = [float(item["actual_entropy_reduction"]) for item in evaluations]
    mean_random_actual_reduction = round(sum(random_actual_reductions) / len(random_actual_reductions), 6) if random_actual_reductions else 0.0
    top_after_active = top_candidate(posterior_probabilities)
    expected_candidate = str(spec["expected_candidate_geometry_id"])
    records = build_active_records(
        fixture_id,
        spec,
        selected_edge=selected_edge,
        selected=selected,
        prior_rankings=prior_rankings,
        posterior_rankings=posterior_rankings,
    )
    return {
        "fixture_id": fixture_id,
        "expected_candidate_geometry_id": expected_candidate,
        "candidate_set": candidate_ids(candidates),
        "initial_partial_view": {
            "positive_edge_count": len(positive_edges),
            "negative_edge_count": len(negative_edges),
            "edge_values_rendered": False,
            "intentionally_ambiguous": True,
        },
        "prior": {
            "candidate_probabilities": prior_probabilities,
            "candidate_entropy": prior_entropy,
            "top_candidate_geometry_id": top_candidate(prior_probabilities),
            "rankings": prior_rankings,
            "score_margin": score_margin([{"score": item["posterior_probability"]} for item in prior_rankings]),
        },
        "selected_observation_action": {
            "action_id": selected["action_id"],
            "policy_id": ACTIVE_POLICY_ID,
            "action_edge_rendered": False,
            "rationale_fields": [
                "prior_candidate_probabilities",
                "candidate_edge_presence_disagreement",
                "expected_posterior_entropy",
                "expected_entropy_reduction",
            ],
            "candidate_presence_probability": selected["candidate_presence_probability"],
            "expected_entropy_reduction": selected["expected_entropy_reduction"],
            "actual_edge_presence": selected["actual_edge_presence"],
        },
        "posterior": {
            "candidate_probabilities": posterior_probabilities,
            "candidate_entropy": posterior_entropy,
            "actual_entropy_reduction": round(prior_entropy - posterior_entropy, 6),
            "top_candidate_geometry_id": top_after_active,
            "top_candidate_matches_expected": top_after_active == expected_candidate,
            "top_k_contains_expected": expected_candidate in [item["candidate_geometry_id"] for item in posterior_rankings[:3]],
            "rankings": posterior_rankings,
            "heldout_edge_recall_of_top": posterior_rankings[0]["heldout_edge_recall"],
        },
        "random_baseline_control": {
            "baseline_id": RANDOM_BASELINE_ID,
            "action_count": len(evaluations),
            "mean_actual_entropy_reduction": mean_random_actual_reduction,
            "max_actual_entropy_reduction": round(max(random_actual_reductions), 6) if random_actual_reductions else 0.0,
            "active_actual_entropy_reduction": selected["actual_entropy_reduction"],
            "active_beats_random_mean": float(selected["actual_entropy_reduction"]) > mean_random_actual_reduction,
            "random_actions_rendered": False,
        },
        "action_space_summary": {
            "candidate_action_count": len(evaluations),
            "actions_rendered": False,
            "evaluated_policy_id": ACTIVE_POLICY_ID,
        },
        "records": records,
        "limitations": [
            "synthetic active tomography fixture only; not research evidence",
            "active acquisition uses candidate entropy over toy graph candidates, not model activations or behavior",
            "does not validate SNO, topology recovery, DSSM truth, steering, production readiness, or quantum utility",
            "candidate geometries remain inferred structures and are not true latent geometry ground truth for real models",
        ],
    }


def build_oster_active_tomography_benchmark() -> dict[str, Any]:
    specs = fixture_specs()
    fixtures = [build_fixture_active_report(fixture_id, specs[fixture_id]) for fixture_id in REQUIRED_FIXTURES]
    object_model_contract = build_oster_object_model_contract()
    active_wins = sum(1 for fixture in fixtures if fixture["random_baseline_control"]["active_beats_random_mean"] is True)
    expected_top_matches = sum(1 for fixture in fixtures if fixture["posterior"]["top_candidate_matches_expected"] is True)
    expected_top_k_matches = sum(1 for fixture in fixtures if fixture["posterior"]["top_k_contains_expected"] is True)
    return {
        "schema_version": OSTER_ACTIVE_TOMOGRAPHY_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": OSTER_ACTIVE_TOMOGRAPHY_EVIDENCE_CLASS,
        "claim_classification": OSTER_ACTIVE_TOMOGRAPHY_CLAIM_CLASSIFICATION,
        "benchmark_id": "oster_active_tomography_one_step_synthetic_v0",
        "object_model_contract": object_model_contract,
        "object_model_contract_validation": validate_oster_object_model_contract(object_model_contract),
        "policy_id": ACTIVE_POLICY_ID,
        "baseline_id": RANDOM_BASELINE_ID,
        "fixtures": fixtures,
        "summary": {
            "fixture_count": len(fixtures),
            "active_beats_random_mean_count": active_wins,
            "all_active_beats_random_mean": active_wins == len(fixtures),
            "expected_candidate_top_after_active_count": expected_top_matches,
            "expected_candidate_top_k_after_active_count": expected_top_k_matches,
            "all_expected_candidates_top_k_after_active": expected_top_k_matches == len(fixtures),
            "failed_or_ambiguous_cases_preserved": all(
                any(record.get("status") == "ambiguous_before_active_observation" for record in fixture["records"]) for fixture in fixtures
            ),
        },
        "raw_payload_content_rendered": False,
        "limitations": [
            "synthetic active tomography benchmark only; not research evidence",
            "one-step active observation over toy graph candidates does not validate model-level SNO, topology recovery, behavior alignment, DSSM truth, steering, production readiness, or quantum utility",
            "active policy comparisons are diagnostic controls over known synthetic fixtures, not proof of latent geometry reconstruction in learned systems",
            "raw prompts, activations, logits, hidden states, model outputs, tensors, and edge payload values are not packaged",
        ],
    }


def validate_fixture_active_report(fixture: dict[str, Any], *, contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    fixture_id = str(fixture.get("fixture_id"))
    if fixture_id not in REQUIRED_FIXTURES:
        errors.append("unknown_fixture_id")
    expected_candidate = str(fixture.get("expected_candidate_geometry_id"))
    if expected_candidate not in fixture.get("candidate_set", []):
        errors.append("expected_candidate_missing_from_candidate_set")
    prior = dict_value(fixture.get("prior"))
    posterior = dict_value(fixture.get("posterior"))
    selected = dict_value(fixture.get("selected_observation_action"))
    if selected.get("policy_id") != ACTIVE_POLICY_ID:
        errors.append("invalid_active_policy_id")
    selected_action_id = str(selected.get("action_id", ""))
    action_suffix = selected_action_id.removeprefix("query_action_")
    if not selected_action_id.startswith("query_action_") or len(action_suffix) != 3 or not action_suffix.isdigit():
        errors.append("selected_action_id_renders_edge_endpoint")
    if selected.get("action_edge_rendered") is not False:
        errors.append("selected_action_edge_rendered")
    if float(selected.get("expected_entropy_reduction") or 0.0) <= 0.0:
        errors.append("selected_action_did_not_reduce_expected_entropy")
    if float(posterior.get("candidate_entropy") or 0.0) >= float(prior.get("candidate_entropy") or 0.0):
        errors.append("posterior_entropy_not_reduced")
    if posterior.get("top_k_contains_expected") is not True:
        errors.append("expected_candidate_not_in_top_k")
    control = dict_value(fixture.get("random_baseline_control"))
    if control.get("baseline_id") != RANDOM_BASELINE_ID:
        errors.append("invalid_random_baseline_id")
    if control.get("random_actions_rendered") is not False:
        errors.append("random_actions_rendered")
    if control.get("active_beats_random_mean") is not True:
        errors.append("active_did_not_beat_random_mean")
    if float(control.get("active_actual_entropy_reduction") or 0.0) <= float(control.get("mean_actual_entropy_reduction") or 0.0):
        errors.append("active_entropy_reduction_not_above_random_mean")
    action_summary = dict_value(fixture.get("action_space_summary"))
    if action_summary.get("actions_rendered") is not False:
        errors.append("action_space_rendered")
    record_errors: list[dict[str, Any]] = []
    statuses = []
    for record in list_value(fixture.get("records")):
        if isinstance(record, dict):
            statuses.append(record.get("status"))
            validation = validate_oster_record(record, contract=contract)
            if not validation["valid"]:
                record_errors.append(validation)
        else:
            record_errors.append({"valid": False, "errors": ["invalid_record_entry"]})
    if record_errors:
        errors.append("invalid_oster_records")
    if "ambiguous_before_active_observation" not in statuses:
        errors.append("missing_preserved_ambiguous_reconstruction_attempt")
    limitations = "\n".join(str(item) for item in fixture.get("limitations", [])).lower()
    for required_text in ["not research evidence", "does not validate sno", "not true latent geometry"]:
        if required_text not in limitations:
            errors.append("missing_required_fixture_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(fixture)
    combined = json.dumps(fixture, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "fixture_id": fixture_id,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "selected_action_id": selected.get("action_id"),
        "active_actual_entropy_reduction": control.get("active_actual_entropy_reduction"),
        "mean_random_actual_entropy_reduction": control.get("mean_actual_entropy_reduction"),
        "top_candidate_geometry_id": posterior.get("top_candidate_geometry_id"),
        "record_error_count": len(record_errors),
        "record_errors": record_errors,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def validate_oster_active_tomography_benchmark(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != OSTER_ACTIVE_TOMOGRAPHY_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != OSTER_ACTIVE_TOMOGRAPHY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != OSTER_ACTIVE_TOMOGRAPHY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("policy_id") != ACTIVE_POLICY_ID:
        errors.append("invalid_policy_id")
    if report.get("baseline_id") != RANDOM_BASELINE_ID:
        errors.append("invalid_baseline_id")
    if dict_value(report.get("object_model_contract_validation")).get("valid") is not True:
        errors.append("invalid_object_model_contract")
    fixtures = list_value(report.get("fixtures"))
    fixture_ids = sorted(str(fixture.get("fixture_id")) for fixture in fixtures if isinstance(fixture, dict))
    if fixture_ids != sorted(REQUIRED_FIXTURES):
        errors.append("missing_required_fixtures")
    contract = dict_value(report.get("object_model_contract"))
    fixture_validations = [validate_fixture_active_report(fixture, contract=contract) for fixture in fixtures if isinstance(fixture, dict)]
    if any(not validation["valid"] for validation in fixture_validations):
        errors.append("invalid_fixture_report")
    summary = dict_value(report.get("summary"))
    if summary.get("fixture_count") != len(REQUIRED_FIXTURES):
        errors.append("invalid_fixture_count")
    if summary.get("all_active_beats_random_mean") is not True:
        errors.append("not_all_active_beats_random_mean")
    if summary.get("all_expected_candidates_top_k_after_active") is not True:
        errors.append("not_all_expected_candidates_top_k_after_active")
    if summary.get("failed_or_ambiguous_cases_preserved") is not True:
        errors.append("failed_or_ambiguous_cases_not_preserved")
    if report.get("raw_payload_content_rendered") is not False:
        errors.append("raw_payload_content_rendered")
    limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    for required_text in ["not research evidence", "does not validate model-level sno", "not proof of latent geometry"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": OSTER_ACTIVE_TOMOGRAPHY_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "fixture_count": len(fixtures),
        "active_beats_random_mean_count": summary.get("active_beats_random_mean_count"),
        "expected_candidate_top_after_active_count": summary.get("expected_candidate_top_after_active_count"),
        "expected_candidate_top_k_after_active_count": summary.get("expected_candidate_top_k_after_active_count"),
        "fixture_validations": fixture_validations,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a synthetic OSTER active tomography benchmark report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    report = build_oster_active_tomography_benchmark()
    write_json(output, report)
    validation = validate_oster_active_tomography_benchmark(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic OSTER active tomography benchmark report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    validation = validate_oster_active_tomography_benchmark(load_json(Path(args.report).resolve()))
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
