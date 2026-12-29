from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.oster_object_model_contract import (
    build_oster_object_model_contract,
    validate_oster_object_model_contract,
    validate_oster_record,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


OSTER_SYNTHETIC_BENCHMARK_SCHEMA_VERSION = "sno.oster_synthetic_partial_geography_benchmark.v0"
OSTER_SYNTHETIC_BENCHMARK_EVIDENCE_CLASS = "OSTER_SYNTHETIC_PARTIAL_GEOGRAPHY_BENCHMARK"
OSTER_SYNTHETIC_BENCHMARK_CLAIM_CLASSIFICATION = "oster_synthetic_partial_geography_benchmark_not_research_evidence"
OSTER_SYNTHETIC_BENCHMARK_VALIDATION_SCHEMA_VERSION = "sno.oster_synthetic_partial_geography_benchmark_validation.v0"
OSTER_SYNTHETIC_BENCHMARK_VALIDATION_EVIDENCE_CLASS = "OSTER_SYNTHETIC_PARTIAL_GEOGRAPHY_BENCHMARK_VALIDATION"
OSTER_SYNTHETIC_BENCHMARK_VALIDATION_CLAIM_CLASSIFICATION = "oster_synthetic_partial_geography_benchmark_validation_not_research_evidence"

EXPECTED_FIXTURE_ID = "cycle_with_two_branches"
EXPECTED_CANDIDATES = ["pure_cycle", "tree", "cycle_with_one_branch", "cycle_with_two_branches", "grid_fragment"]
EXPECTED_CANDIDATE_ID = "cycle_with_two_branches"


def edge(left: str, right: str) -> tuple[str, str]:
    ordered = sorted((left, right))
    return (ordered[0], ordered[1])


def dict_value(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def list_value(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def edge_strings(edges: set[tuple[str, str]]) -> list[str]:
    return [f"{left}--{right}" for left, right in sorted(edges)]


def parse_edge(value: str) -> tuple[str, str]:
    left, right = value.split("--", 1)
    return edge(left, right)


def hidden_geometry() -> dict[str, Any]:
    cycle_nodes = [f"c{index}" for index in range(8)]
    nodes = [*cycle_nodes, "b0", "b1"]
    cycle_edges = {edge(cycle_nodes[index], cycle_nodes[(index + 1) % len(cycle_nodes)]) for index in range(len(cycle_nodes))}
    branch_edges = {edge("c2", "b0"), edge("c5", "b1")}
    edges = cycle_edges | branch_edges
    observed_edges = set(edges) - {edge("c3", "c4")}
    heldout_edges = {edge("c3", "c4")}
    destructive_observed_edges = {edge("c0", "c1"), edge("c1", "c2"), edge("c2", "b0")}
    return {
        "fixture_id": EXPECTED_FIXTURE_ID,
        "nodes": nodes,
        "hidden_edge_count": len(edges),
        "cycle_nodes": cycle_nodes,
        "hidden_edges": edge_strings(edges),
        "observed_edges": edge_strings(observed_edges),
        "heldout_edges": edge_strings(heldout_edges),
        "destructive_control_observed_edges": edge_strings(destructive_observed_edges),
        "ground_truth_candidate_id": EXPECTED_CANDIDATE_ID,
        "raw_payload_content_rendered": False,
    }


def candidate_catalog() -> dict[str, set[tuple[str, str]]]:
    cycle_nodes = [f"c{index}" for index in range(8)]
    cycle_edges = {edge(cycle_nodes[index], cycle_nodes[(index + 1) % len(cycle_nodes)]) for index in range(len(cycle_nodes))}
    path_edges = cycle_edges - {edge("c7", "c0")}
    return {
        "pure_cycle": cycle_edges,
        "tree": path_edges | {edge("c2", "b0"), edge("c5", "b1")},
        "cycle_with_one_branch": cycle_edges | {edge("c2", "b0")},
        "cycle_with_two_branches": cycle_edges | {edge("c2", "b0"), edge("c5", "b1")},
        "grid_fragment": {edge("c0", "c1"), edge("c1", "c2"), edge("c2", "c3"), edge("c0", "c4"), edge("c4", "c5"), edge("c5", "c6"), edge("c6", "c7"), edge("c3", "c7")},
    }


def graph_components(nodes: set[str], edges: set[tuple[str, str]]) -> int:
    adjacency = {node: set[str]() for node in nodes}
    for left, right in edges:
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    remaining = set(adjacency)
    components = 0
    while remaining:
        components += 1
        start = remaining.pop()
        queue: deque[str] = deque([start])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency[current]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    queue.append(neighbor)
    return components


def graph_fingerprint(edges: set[tuple[str, str]]) -> dict[str, Any]:
    nodes = {node for pair in edges for node in pair}
    degree = {node: 0 for node in nodes}
    for left, right in edges:
        degree[left] += 1
        degree[right] += 1
    components = graph_components(nodes, edges) if nodes else 0
    cycle_rank = len(edges) - len(nodes) + components if nodes else 0
    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "component_count": components,
        "cycle_rank": cycle_rank,
        "degree_one_count": sum(1 for value in degree.values() if value == 1),
        "degree_three_or_more_count": sum(1 for value in degree.values() if value >= 3),
    }


def rank_candidates(*, observed_edges: set[tuple[str, str]], heldout_edges: set[tuple[str, str]]) -> list[dict[str, Any]]:
    rankings: list[dict[str, Any]] = []
    for candidate_id, candidate_edges in candidate_catalog().items():
        observed_hits = observed_edges & candidate_edges
        heldout_hits = heldout_edges & candidate_edges
        observed_recall = len(observed_hits) / len(observed_edges) if observed_edges else 0.0
        heldout_recall = len(heldout_hits) / len(heldout_edges) if heldout_edges else 0.0
        score = observed_recall
        rankings.append(
            {
                "candidate_geometry_id": candidate_id,
                "assembly_method": "observed_edge_overlap_baseline_v0",
                "observed_edge_recall": round(observed_recall, 6),
                "heldout_edge_recall": round(heldout_recall, 6),
                "score": round(score, 6),
                "fingerprint": graph_fingerprint(candidate_edges),
                "candidate_edges_rendered": False,
            }
        )
    return sorted(rankings, key=lambda item: (-float(item["score"]), str(item["candidate_geometry_id"])))


def score_margin(rankings: list[dict[str, Any]]) -> float | None:
    if len(rankings) < 2:
        return None
    return round(float(rankings[0]["score"]) - float(rankings[1]["score"]), 6)


def common_observer_frame(*, component: str, projection_operator: str, measurement_operator: str) -> dict[str, Any]:
    return {
        "model_id": "synthetic_cycle_branch_system_v0",
        "run_id": "oster_synthetic_cycle_branch_run_v0",
        "prompt_family": "synthetic_partial_geometry_probe",
        "layer_or_state_index": 0,
        "token_or_time_index": 0,
        "component": component,
        "projection_operator": projection_operator,
        "metric_family": "graph_edge_overlap",
        "measurement_operator": measurement_operator,
    }


def common_provenance(source_record_ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "source_record_ids": source_record_ids or [],
        "source_manifest_ids": ["oster_synthetic_cycle_with_two_branches_manifest_v0"],
        "producer": "neural_geometry.oster_synthetic_partial_geography_benchmark",
        "code_version_ref": "repo_worktree",
        "artifact_hashes": {},
    }


def common_uncertainty(*, coverage_fraction: float, confidence_score: float, missingness_policy: str) -> dict[str, Any]:
    return {
        "measurement_uncertainty": round(1.0 - confidence_score, 6),
        "coverage_fraction": coverage_fraction,
        "missingness_policy": missingness_policy,
        "confidence_score": confidence_score,
    }


def raw_payload_policy() -> dict[str, bool]:
    return {
        "raw_payload_content_allowed": False,
        "raw_payload_content_packaged": False,
        "local_payload_paths_allowed": False,
        "raw_tensor_values_allowed": False,
        "raw_feature_vectors_allowed": False,
        "matrix_values_allowed": False,
        "prompt_content_allowed": False,
        "generated_text_allowed": False,
        "model_weights_allowed": False,
    }


def common_record_fields(*, object_type: str, record_id: str, structure_status: str, observer_frame: dict[str, Any], provenance: dict[str, Any], uncertainty: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "sno.oster_record.v0",
        "object_type": object_type,
        "record_id": record_id,
        "created_at": utc_timestamp(),
        "evidence_class": "OSTER_SYNTHETIC_PARTIAL_GEOGRAPHY_RECORD",
        "claim_classification": "oster_synthetic_partial_geography_record_not_research_evidence",
        "observer_frame": observer_frame,
        "provenance": provenance,
        "uncertainty": uncertainty,
        "raw_payload_policy": raw_payload_policy(),
        "structure_status": structure_status,
        "limitations": [
            "not research evidence",
            "not true latent geometry",
            "synthetic fixture only; no model, behavior, steering, or production validity",
        ],
    }


def build_observation_record(geometry: dict[str, Any]) -> dict[str, Any]:
    observed_edges = [parse_edge(value) for value in geometry["observed_edges"]]
    return {
        **common_record_fields(
            object_type="TomographyObservation",
            record_id="observation_cycle_with_two_branches_observed_edges_v0",
            structure_status="observed",
            observer_frame=common_observer_frame(
                component="synthetic_graph_edges",
                projection_operator="edge_mask_except_one_cycle_link_v0",
                measurement_operator="partial_edge_observation",
            ),
            provenance=common_provenance(),
            uncertainty=common_uncertainty(
                coverage_fraction=round(len(observed_edges) / int(geometry["hidden_edge_count"]), 6),
                confidence_score=0.9,
                missingness_policy="one_cycle_edge_held_out_for_validation",
            ),
        ),
        "observation_id": "observation_cycle_with_two_branches_observed_edges_v0",
        "run_id": "oster_synthetic_cycle_branch_run_v0",
        "model_id": "synthetic_cycle_branch_system_v0",
        "prompt_id": "synthetic_probe_cycle_branch_v0",
        "component": "synthetic_graph_edges",
        "projection_operator": "edge_mask_except_one_cycle_link_v0",
        "measurement_ref": {
            "measurement_kind": "edge_list_summary",
            "observed_edge_count": len(observed_edges),
            "heldout_edge_count": len(geometry["heldout_edges"]),
            "edge_values_rendered": False,
        },
    }


def build_partial_geography_record(geometry: dict[str, Any], observation: dict[str, Any]) -> dict[str, Any]:
    observed_edges = {parse_edge(value) for value in geometry["observed_edges"]}
    return {
        **common_record_fields(
            object_type="PartialGeography",
            record_id="partial_geography_cycle_with_two_branches_patch_v0",
            structure_status="derived",
            observer_frame=common_observer_frame(
                component="synthetic_graph_patch",
                projection_operator="edge_mask_except_one_cycle_link_v0",
                measurement_operator="graph_patch_derivation",
            ),
            provenance=common_provenance([str(observation["record_id"])]),
            uncertainty=common_uncertainty(
                coverage_fraction=float(observation["uncertainty"]["coverage_fraction"]),
                confidence_score=0.86,
                missingness_policy="derived_from_masked_edge_observation",
            ),
        ),
        "geography_id": "partial_geography_cycle_with_two_branches_patch_v0",
        "observation_ids": [observation["observation_id"]],
        "local_chart_type": "graph_patch",
        "invariants": {
            "metric": graph_fingerprint(observed_edges),
            "topological": {"cycle_closure_unresolved": True, "branch_signature_observed": True},
            "uncertainty": {"heldout_edge_count": len(geometry["heldout_edges"]), "edge_values_rendered": False},
        },
        "confidence": 0.86,
    }


def build_candidate_record(candidate: dict[str, Any], partial_geography: dict[str, Any]) -> dict[str, Any]:
    return {
        **common_record_fields(
            object_type="CandidateGeometry",
            record_id=f"candidate_geometry_{candidate['candidate_geometry_id']}_v0",
            structure_status="inferred",
            observer_frame=common_observer_frame(
                component="candidate_graph_atlas",
                projection_operator="observed_edge_overlap_baseline_v0",
                measurement_operator="candidate_geometry_scoring",
            ),
            provenance=common_provenance([str(partial_geography["record_id"])]),
            uncertainty=common_uncertainty(
                coverage_fraction=float(partial_geography["uncertainty"]["coverage_fraction"]),
                confidence_score=float(candidate["score"]),
                missingness_policy="candidate_scored_against_observed_edges_only",
            ),
        ),
        "candidate_geometry_id": candidate["candidate_geometry_id"],
        "source_geographies": [partial_geography["geography_id"]],
        "geometry_type": "graph_atlas",
        "assembly_method": candidate["assembly_method"],
        "posterior_score": candidate["score"],
        "validation_metrics": {
            "observed_edge_recall": candidate["observed_edge_recall"],
            "heldout_edge_recall": candidate["heldout_edge_recall"],
            "candidate_edges_rendered": False,
        },
    }


def build_reconstruction_attempt(rankings: list[dict[str, Any]], partial_geography: dict[str, Any]) -> dict[str, Any]:
    top = rankings[0]
    return {
        **common_record_fields(
            object_type="ReconstructionAttempt",
            record_id="reconstruction_attempt_cycle_with_two_branches_baseline_v0",
            structure_status="inferred",
            observer_frame=common_observer_frame(
                component="graph_assembly_baseline",
                projection_operator="observed_edge_overlap_baseline_v0",
                measurement_operator="candidate_ranking",
            ),
            provenance=common_provenance([str(partial_geography["record_id"])]),
            uncertainty=common_uncertainty(
                coverage_fraction=float(partial_geography["uncertainty"]["coverage_fraction"]),
                confidence_score=float(top["score"]),
                missingness_policy="heldout_edges_used_for_validation_not_ranking",
            ),
        ),
        "reconstruction_attempt_id": "reconstruction_attempt_cycle_with_two_branches_baseline_v0",
        "source_geographies": [partial_geography["geography_id"]],
        "candidate_geometry_ids": [item["candidate_geometry_id"] for item in rankings],
        "method": "observed_edge_overlap_baseline_v0",
        "status": "expected_candidate_ranked_top" if top["candidate_geometry_id"] == EXPECTED_CANDIDATE_ID else "expected_candidate_not_ranked_top",
        "failure_modes": [] if top["candidate_geometry_id"] == EXPECTED_CANDIDATE_ID else ["incorrect_top_candidate"],
    }


def build_oster_synthetic_partial_geography_benchmark(*, fixture: str = EXPECTED_FIXTURE_ID) -> dict[str, Any]:
    if fixture != EXPECTED_FIXTURE_ID:
        raise ValueError(f"unsupported OSTER synthetic fixture: {fixture!r}")
    geometry = hidden_geometry()
    observed_edges = {parse_edge(value) for value in geometry["observed_edges"]}
    heldout_edges = {parse_edge(value) for value in geometry["heldout_edges"]}
    primary_rankings = rank_candidates(observed_edges=observed_edges, heldout_edges=heldout_edges)
    destructive_edges = {parse_edge(value) for value in geometry["destructive_control_observed_edges"]}
    destructive_rankings = rank_candidates(observed_edges=destructive_edges, heldout_edges=heldout_edges)
    observation = build_observation_record(geometry)
    partial_geography = build_partial_geography_record(geometry, observation)
    candidate_records = [build_candidate_record(candidate, partial_geography) for candidate in primary_rankings]
    reconstruction_attempt = build_reconstruction_attempt(primary_rankings, partial_geography)
    object_model_contract = build_oster_object_model_contract()
    return {
        "schema_version": OSTER_SYNTHETIC_BENCHMARK_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": OSTER_SYNTHETIC_BENCHMARK_EVIDENCE_CLASS,
        "claim_classification": OSTER_SYNTHETIC_BENCHMARK_CLAIM_CLASSIFICATION,
        "fixture_id": fixture,
        "benchmark_id": "oster_synthetic_cycle_with_two_branches_partial_geography_v0",
        "object_model_contract": object_model_contract,
        "object_model_contract_validation": validate_oster_object_model_contract(object_model_contract),
        "hidden_geometry": geometry,
        "candidate_set": EXPECTED_CANDIDATES,
        "expected_candidate_geometry_id": EXPECTED_CANDIDATE_ID,
        "records": [observation, partial_geography, *candidate_records, reconstruction_attempt],
        "primary_reconstruction": {
            "ranking_method": "observed_edge_overlap_baseline_v0",
            "rankings": primary_rankings,
            "top_candidate_geometry_id": primary_rankings[0]["candidate_geometry_id"],
            "score_margin": score_margin(primary_rankings),
            "heldout_validation_used_for_ranking": False,
            "passed": primary_rankings[0]["candidate_geometry_id"] == EXPECTED_CANDIDATE_ID and float(primary_rankings[0]["heldout_edge_recall"]) == 1.0,
        },
        "destructive_masked_control": {
            "control_id": "minimal_patch_ambiguous_control_v0",
            "ranking_method": "observed_edge_overlap_baseline_v0",
            "observed_edge_count": len(destructive_edges),
            "rankings": destructive_rankings,
            "top_candidate_geometry_id": destructive_rankings[0]["candidate_geometry_id"],
            "score_margin": score_margin(destructive_rankings),
            "control_exposes_ambiguity": destructive_rankings[0]["candidate_geometry_id"] != EXPECTED_CANDIDATE_ID or float(score_margin(destructive_rankings) or 0.0) < 0.05,
        },
        "raw_payload_content_rendered": False,
        "limitations": [
            "synthetic partial-geography benchmark only; not research evidence",
            "candidate rankings use deterministic graph overlap on a toy fixture, not model activations or behavior",
            "correct synthetic reconstruction does not validate SNO, topology recovery, DSSM truth, steering, production readiness, or quantum utility",
            "candidate geometries remain inferred structures and are not true latent geometry ground truth for real models",
        ],
    }


def validate_oster_synthetic_partial_geography_benchmark(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != OSTER_SYNTHETIC_BENCHMARK_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != OSTER_SYNTHETIC_BENCHMARK_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != OSTER_SYNTHETIC_BENCHMARK_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if report.get("fixture_id") != EXPECTED_FIXTURE_ID:
        errors.append("invalid_fixture_id")
    if dict_value(report.get("object_model_contract_validation")).get("valid") is not True:
        errors.append("invalid_object_model_contract")
    if sorted(report.get("candidate_set", [])) != sorted(EXPECTED_CANDIDATES):
        errors.append("invalid_candidate_set")
    primary = dict_value(report.get("primary_reconstruction"))
    rankings = list_value(primary.get("rankings"))
    if not rankings:
        errors.append("missing_primary_rankings")
    else:
        top = rankings[0] if isinstance(rankings[0], dict) else {}
        if top.get("candidate_geometry_id") != EXPECTED_CANDIDATE_ID:
            errors.append("expected_candidate_not_top")
        if float(top.get("heldout_edge_recall") or 0.0) < 1.0:
            errors.append("expected_candidate_failed_heldout_validation")
    if primary.get("heldout_validation_used_for_ranking") is not False:
        errors.append("heldout_validation_must_not_be_used_for_ranking")
    if primary.get("passed") is not True:
        errors.append("primary_reconstruction_not_passed")
    control = dict_value(report.get("destructive_masked_control"))
    if control.get("control_exposes_ambiguity") is not True:
        errors.append("destructive_control_did_not_expose_ambiguity")
    record_errors: list[dict[str, Any]] = []
    for record in list_value(report.get("records")):
        if isinstance(record, dict):
            validation = validate_oster_record(record, contract=report.get("object_model_contract"))
            if not validation["valid"]:
                record_errors.append(validation)
        else:
            record_errors.append({"valid": False, "errors": ["invalid_record_entry"]})
    if record_errors:
        errors.append("invalid_oster_records")
    if report.get("raw_payload_content_rendered") is not False:
        errors.append("raw_payload_content_rendered")
    limitations = "\n".join(str(item) for item in report.get("limitations", [])).lower()
    for required_text in ["not research evidence", "does not validate sno", "not true latent geometry"]:
        if required_text not in limitations:
            errors.append("missing_required_limitations")
            break
    prohibited_keys = walk_for_prohibited_keys(report)
    combined = json.dumps(report, sort_keys=True).lower()
    prohibited_substrings = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited_keys or prohibited_substrings:
        errors.append("prohibited_raw_payload_or_claim_marker_present")
    return {
        "schema_version": OSTER_SYNTHETIC_BENCHMARK_VALIDATION_SCHEMA_VERSION,
        "evidence_class": OSTER_SYNTHETIC_BENCHMARK_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": OSTER_SYNTHETIC_BENCHMARK_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "fixture_id": report.get("fixture_id"),
        "top_candidate_geometry_id": primary.get("top_candidate_geometry_id"),
        "destructive_control_exposes_ambiguity": control.get("control_exposes_ambiguity"),
        "record_error_count": len(record_errors),
        "record_errors": record_errors,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a synthetic OSTER partial-geography benchmark report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--fixture", default=EXPECTED_FIXTURE_ID, choices=[EXPECTED_FIXTURE_ID])
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    report = build_oster_synthetic_partial_geography_benchmark(fixture=args.fixture)
    write_json(output, report)
    validation = validate_oster_synthetic_partial_geography_benchmark(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic OSTER partial-geography benchmark report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    validation = validate_oster_synthetic_partial_geography_benchmark(load_json(Path(args.report).resolve()))
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
